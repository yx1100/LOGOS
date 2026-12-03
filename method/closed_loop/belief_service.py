"""对局进行中的信念服务：给一个局面前缀，返回主模型在该时刻的世界后验与决策者视角下的候选信念。

流水线与离线完全相同，只是每次对前缀重算最后一个释放点：
  Qwen3.5-0.8B-Base 因果前向 → 座位自己发言 / 被提及处池化（extract_features 同一逻辑）
  关系特征（pair_features）、结构特征（struct_features）、发言行为（deepseek-flash 逐条解析，缓存）
  SLB（full_seed0..2 取平均）→ 10,080 个合法世界的后验 → 决策者私有知识硬掩码 + 座位视图软私有项
这里的 SLB 是不含 LoRA 编码器得分的原主模型 full（编码器要 4B 模型的多折前向，对局内每个决策点都跑代价太高），
离线 RIG 0.3877（带编码器 0.4146），论文里要写明闭环用的是这个版本。

    python -m method.closed_loop.belief_service replay N    # 用真实对局回放，核对与离线特征一致
"""
import json, pathlib, re, sys, threading, time
import urllib.request
import numpy as np
import torch

HERE = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(HERE))
import method.data_pipeline.seat_mentions as seat_mentions
import method.evaluation.eval_c1 as eval_c1
import method.features.parse_acts as parse_acts
from method.features.extract_features import mention_spans
from method.features.struct_features import game_features
from method.features.pair_features import game_pair_features
from method.features.private_features import game_private
from method.features.act_features import game_act_features
from method.belief.seat_view import SeatHead, hard_mask
import method.decision.dgi as dgi

import os
MODEL_ID = os.environ.get('W9_BACKBONE', 'Qwen/Qwen3.5-0.8B-Base')          # 远程机器上设为本地权重目录
CKPT = 'results/03_ablation_sensitivity/step2p64/full_seed{}.pt'
SEAT_HEAD = 'results/02_seat_view/seat_head.pt'
API_BASE = os.environ.get('OPENAI_BASE_URL', 'https://api.deepseek.com/v1').rstrip('/')
API_URL = os.environ.get('LLM_API_URL', f'{API_BASE}/chat/completions')
API_KEY = os.environ.get('OPENAI_API_KEY', os.environ.get('DEEPSEEK_API_KEY', ''))
LLM = os.environ.get('LLM_MODEL', 'deepseek-chat')
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']


class Parser:
    """发言行为解析（OpenAI 兼容接口，与离线同一提示词）。线程安全，按 (game_id, 事件序号) 缓存，缺失的并发补齐。"""
    def __init__(self, workers=16):
        from concurrent.futures import ThreadPoolExecutor
        self.cache, self.lock = {}, threading.Lock()
        self.ex = ThreadPoolExecutor(workers)

    def one(self, g, i):
        e = g['events'][i]
        item = {'id': 0, 'speaker': int(e['seat']), 'text': e['text'].split('] ', 1)[-1]}
        body = {'model': LLM, 'temperature': 0.0, 'max_tokens': 400, 'thinking': {'type': 'disabled'},
                'messages': [{'role': 'system', 'content': parse_acts.SYSTEM},
                             {'role': 'user', 'content': parse_acts.GUIDE + json.dumps([item], ensure_ascii=False)}]}
        for k in range(4):
            try:
                req = urllib.request.Request(API_URL, json.dumps(body, ensure_ascii=False).encode(),
                                             headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {API_KEY or "EMPTY"}'})
                txt = json.load(urllib.request.urlopen(req, timeout=120))['choices'][0]['message']['content']
                m = re.search(r'\{.*\}', txt, re.S)
                items = json.loads(m.group()).get('items', []) if m else []
                return parse_acts.clean(items[0].get('a') if items else [])
            except Exception:
                time.sleep(2 ** k)
        return []

    def acts_for(self, g):
        need = [i for i, e in enumerate(g['events']) if e['kind'] == 'speech' and e['seat'] and (g['game_id'], i) not in self.cache]
        futs = {i: self.ex.submit(self.one, g, i) for i in need}
        for i, f in futs.items():
            with self.lock:
                self.cache[(g['game_id'], i)] = f.result()
        return {i: self.cache[(g['game_id'], i)] for i, e in enumerate(g['events']) if e['kind'] == 'speech' and e['seat']}


class BeliefService:
    def __init__(self, device=None, dtype=torch.bfloat16, parse_via_llm=True):
        from transformers import AutoModel, AutoTokenizer
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(MODEL_ID, dtype=dtype, trust_remote_code=True).to(self.dev).eval()
        self.lock = threading.Lock()                       # 前向与 SLB 打分串行
        self.parsed = {}                                   # (game_id, event) -> acts
        self.post_cache = {}
        self.parser = Parser() if parse_via_llm else None
        self.sh = SeatHead().to(eval_c1.DEV); self.sh.load_state_dict(torch.load(HERE / SEAT_HEAD, map_location=eval_c1.DEV)); self.sh.eval()
        self.ck = [torch.load(HERE / CKPT.format(s), map_location=eval_c1.DEV, weights_only=False) for s in range(3)]

    # ---------- Qwen 特征（最后一个释放点） ----------
    @torch.inference_mode()
    def lang_feature(self, g):
        ids, own, men, bounds = [], [], [], []
        for e in g['events']:
            txt = e['text'] + '\n'
            enc = self.tok(txt, add_special_tokens=False, return_offsets_mapping=True)
            base = len(ids); ids += enc.input_ids
            speaker = e['seat'] if e['kind'] == 'speech' else None
            skip = 0
            if speaker:
                own.append((speaker, base, len(ids), e['day'])); skip = seat_mentions.speaker_skip(txt)
            for s, a, b in mention_spans(txt, skip, enc.offset_mapping):
                if s != speaker:
                    men.append((s, base + a, base + b, e['day']))
            if e['release']:
                bounds.append((len(own), len(men), e['day']))
        h = self.model(torch.tensor([ids], device=self.dev), output_hidden_states=True).hidden_states[-1][0].float()
        H = h.shape[1]
        osum = torch.zeros(10, H, device=h.device); ocnt = torch.zeros(10, device=h.device)
        msum = torch.zeros(10, H, device=h.device); mcnt = torch.zeros(10, device=h.device)
        for s, a, b, _ in own[:bounds[-1][0]]:
            osum[s] += h[a:b].sum(0); ocnt[s] += b - a
        for s, a, b, _ in men[:bounds[-1][1]]:
            msum[s] += h[a:b].sum(0); mcnt[s] += b - a
        op = osum[1:10] / ocnt[1:10].clamp_min(1)[:, None]
        mp = msum[1:10] / mcnt[1:10].clamp_min(1)[:, None]
        return torch.cat([op, mp], 1).cpu().numpy().astype(np.float16)

    # ---------- 后验 ----------
    def posterior(self, g, parsed=None):
        """g 是截到当前的局面（events 与 nights 已按可见范围截断）。返回 (post (10080,), K (9,9,6), own (9,))。
        同一局面（同一对局、同样的事件数与夜晚数）的结果缓存，同一轮投票的多个投票人只算一次。"""
        ck = (g['game_id'], len(g['events']), len(g['nights']))
        if parsed is None and self.parser is not None and ck not in self.post_cache:
            parsed = self.parser.acts_for(g)                  # 解析在锁外并发做
        with self.lock:
            if ck in self.post_cache and not getattr(self, 'no_cache', False):
                return self.post_cache[ck]
            out = self._posterior(g, parsed)
            self.post_cache[ck] = out
            return out

    def _posterior(self, g, parsed=None):
        if True:
            S_lang = self.lang_feature(g)
            Pm = game_pair_features(g)[-1].astype(np.float16)
            acts_at = parsed if parsed is not None else self.parser.acts_for(g)
            sa, pa = game_act_features(g, acts_at)
            st = game_features(g)[-1]
            feats = {'S': S_lang[None], 'P': Pm[None]}
            acts = {'S': np.concatenate([sa[-1], st.astype(np.float32)], -1)[None].astype(np.float32), 'P': pa[-1][None].astype(np.float32)}
            keep = np.array([True])
            post = sum(torch.softmax(eval_c1.slb_scores(None, feats, acts, keep, ck=c), -1) for c in self.ck)[0] / len(self.ck)
            K, own = game_private(g)
            return post, K[-1], own

    def cand_belief(self, g, p, acts=None):
        """局面前缀 g 与决策点 p -> 候选上目标身份概率 b。acts 为已解析的发言行为（远程后端用）；不给就用本机解析器。"""
        post, K, own = self.posterior(g, acts)
        return self.candidate(post, K, own, p)[1]

    def candidate(self, post, K, own, p):
        """决策点 p（dgi.points 的字段约定：seat, kind, victim, wolves, checks）→ 身份表 (9,5) 与候选上目标身份概率。"""
        W = eval_c1.W
        s = p['seat'] - 1
        Kt = torch.tensor(K[None], device=post.device); ownt = torch.tensor(own[None].astype(np.int64), device=post.device)
        with torch.no_grad():
            q = torch.softmax(torch.log(post + 1e-30) + hard_mask(Kt, ownt, W)[0, s] + self.sh.adjust(Kt, W)[0, s], 0)
        q = q * dgi.mask({**p, 'kind': p.get('mask_kind', p['kind'])}, W)       # 决策者不是平民时，用其自身角色对应的掩码
        tab = (q[:, None, None] * eval_c1.ONEHOT).sum(0) / q.sum()
        tgt = tab[:, dgi.TARGET[p['kind']]].sum(1).cpu().numpy()
        b = np.array([tgt[c - 1] for c in p['cand']])
        return tab.cpu().numpy(), b / b.sum()


def prefix(g, n_events, last_night_day=None):
    """截到前 n_events 个事件的局面；夜间信息只保留到 last_night_day（含）。"""
    h = dict(g)
    h['events'] = g['events'][:n_events]
    h['nights'] = [n for n in g['nights'] if last_night_day is None or n['day'] <= last_night_day]
    return h


def replay(n_games=3, points_per_game=4):
    """真实对局回放：前缀重算的后验 vs 离线整局特征算出的后验（同一 full 检查点）。解析用官方缓存，只核对数值流水线。"""
    feats = np.load(HERE / 'data/men08v3_conf_1100.npz'); acts = np.load(HERE / 'data/actsstruct_conf_1100.npz')
    idx = feats['index']
    games = [g for g in (json.loads(l) for l in open(HERE / 'data/games.jsonl', encoding='utf-8')) if g['split'] == 'conf'][:n_games]
    cache = {}
    for l in open(HERE / 'data/acts_raw_conf.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if not r['failed']:
            cache[(r['game_id'], r['event'])] = r['acts']
    svc = BeliefService()
    rows = []
    for gi, g in enumerate(games):
        rel = [i for i, e in enumerate(g['events']) if e['release']]
        for t in np.linspace(2, len(rel) - 1, points_per_game).astype(int):
            n = rel[t] + 1
            pre = prefix(g, n)
            day = g['events'][rel[t]]['day']
            pre['nights'] = [x for x in g['nights'] if x['day'] <= day]
            parsed = {i: cache.get((g['game_id'], i), []) for i in range(n)}
            t0 = time.time()
            post, K, own = svc.posterior(pre, parsed)
            dt = time.time() - t0
            row = int(np.flatnonzero((idx[:, 0] == gi) & (idx[:, 1] == t))[0])
            keep = np.zeros(len(idx), bool); keep[row] = True
            off = sum(torch.softmax(eval_c1.slb_scores(HERE / CKPT.format(s), feats, acts, keep), -1) for s in range(3))[0] / 3
            tv = 0.5 * float((post - off).abs().sum())
            truth = [ROLES.index(g['roles'][str(s)]) for s in range(1, 10)]
            w = int(np.flatnonzero((eval_c1.W.cpu().numpy() == np.array(truth)).all(1))[0])
            rows.append((gi, int(t), tv, int(post.argmax() == off.argmax()), float(-torch.log(post[w] + 1e-30)), float(-torch.log(off[w] + 1e-30)), dt))
            print('game %d point %d  TV %.4f  argmax-same %d  NLL online %.3f offline %.3f  (%.1fs)' % rows[-1], flush=True)
    r = np.array(rows)
    print('mean TV %.4f  argmax agree %.2f  NLL online %.3f offline %.3f' % (r[:, 2].mean(), r[:, 3].mean(), r[:, 4].mean(), r[:, 5].mean()))


if __name__ == '__main__':
    if sys.argv[1:2] == ['replay']:
        replay(int(sys.argv[2]) if len(sys.argv) > 2 else 3)


class RemoteBelief:
    """另一台机器上的信念服务（belief_server）的客户端。发言行为在本机解析后随请求发送。"""
    def __init__(self, url, parser):
        self.url, self.parser = url, parser
        self.inflight = 0

    def cand_belief(self, g, p, acts=None):
        acts = acts if acts is not None else self.parser.acts_for(g)
        body = json.dumps({'game': g, 'acts': {str(i): a for i, a in acts.items()}, 'p': p}, ensure_ascii=False).encode()
        last = None
        for k in range(3):
            try:
                req = urllib.request.Request(self.url, body, headers={'Content-Type': 'application/json'})
                return np.array(json.load(urllib.request.urlopen(req, timeout=300))['b'])
            except Exception as e:
                last = e; time.sleep(2 ** k)
        raise RuntimeError('remote belief failed: ' + repr(last))


class BeliefPool:
    """多个后端（本机 MPS、远程 GPU）按在途请求最少的一个分发。"""
    def __init__(self, backends, parser):
        self.backends, self.parser, self.lock = backends, parser, threading.Lock()
        self.busy = [0] * len(backends)

    def cand_belief(self, g, p):
        acts = self.parser.acts_for(g)
        with self.lock:
            i = min(range(len(self.backends)), key=lambda j: self.busy[j]); self.busy[i] += 1
        try:
            return self.backends[i].cand_belief(g, p, acts)
        finally:
            with self.lock:
                self.busy[i] -= 1
