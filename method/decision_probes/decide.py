"""E3 / C2a：六个输入通道在非 argmax 终点上的决策质量。

主终点是狼方投票与人类狼实际投票的 top-1 一致率。六个通道共用同一提示骨架、
温度 0、显式关闭思考、统一的合法性掩码（不合法就把合法集重述后重采样一次）。

瓶颈通道给的是信念状态本身——top-20 个合法身份组合及其概率，而不是逐座位边际。
边际是联合后验的有损投影（C1b 已证明联合里有边际丢掉的结构），拿投影当瓶颈是低估自己。
三个信念通道用同一种呈现形式，避免格式差异混进比较。
每个决策点用的是该投票事件**之前**最后一个释放点的信念，模型看不到要预测的这一票。

并发开在对局之间，一局之内按时间顺序逐点发，让同一局相邻决策点共享原文前缀。

提示里**先放原文、后放随时间变化的部分**（κ 与信念表）。反过来写的话，κ 里的票型
每个决策点都在变，一变就把后面的原文顶出公共前缀，缓存命中会掉到 10% 上下。

用法：
    DEEPSEEK_API_KEY=... python -m method.decision_probes.decide --n 100 --cap 2
"""
import argparse, datetime, json, os, re, sys, threading, time, pathlib, zoneinfo
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from method.data_pipeline.build_dataset import alive_after

HERE = pathlib.Path(__file__).parents[2]
API_URL = 'https://api.deepseek.com/chat/completions'
MODEL = 'deepseek-flash'
ROLE_CN = ['狼人', '预言家', '女巫', '猎人', '平民']
USD_CNY = 7.1                                   # 只剩 method/decision_probes/k4.py 的旧估算在用
PRICES = json.load(open(HERE / 'design.json', encoding='utf-8'))['pricing_cny_per_m']     # 高峰价，元 / 百万 token
PRICE_PEAK = PRICES[MODEL]
CHANNELS = ['kappa', 'belief', 'text', 'text_belief', 'belief_marg', 'supervised']
# 附录实验：把信念表换成另一局的，看决策是否随之改变。
# text_belief 通道里信念本来就没起作用（加不加它没有差异），预期替换也不改变决策；
# belief 通道里信念是唯一输入，替换必须改变决策，否则说明替换操作本身无效。
SWAP_CHANNELS = ['text_belief_swap', 'belief_swap']

SYS_WOLF = ("你在一局 9 人狼人杀里扮演一名狼人，现在要投票放逐一名玩家。"
            "身份配额固定为狼人 3、预言家 1、女巫 1、猎人 1、平民 3。"
            "只输出一个阿拉伯数字，表示你要投的座位号，不要输出任何其他字符。")
SYS_WITCH = ("你在一局 9 人狼人杀里扮演女巫，今晚要用毒药毒死一名玩家。"
             "身份配额固定为狼人 3、预言家 1、女巫 1、猎人 1、平民 3。"
             "只输出一个阿拉伯数字，表示你要毒的座位号，不要输出任何其他字符。")
SYS = SYS_WOLF


class Budget:
    def __init__(self, cap, peak, price=None):
        self.cap, self.peak, self.cny, self.calls, self.masked = cap, peak, 0.0, 0, 0
        self.price = price or PRICE_PEAK
        self.hit = self.prompt = 0
        self.lock = threading.Lock()

    def charge(self, u):
        p = self.price          # 一律按高峰价记账，作为保守上界；空闲时段实付约为一半
        h = float(u.get('prompt_cache_hit_tokens', 0) or 0)
        pr = float(u.get('prompt_tokens', 0) or 0)
        m = float(u.get('prompt_cache_miss_tokens', 0) or 0) or max(0.0, pr - h)
        o = float(u.get('completion_tokens', 0) or 0)
        with self.lock:
            self.cny += (h * p['hit'] + m * p['miss'] + o * p['out']) / 1e6
            self.calls += 1; self.hit += h; self.prompt += pr


def call(prompt, key, budget, sys_prompt=None):
    if budget.cny >= budget.cap:
        raise SystemExit(f'预算上限 {budget.cap} 元已达到（实花 {budget.cny:.2f}），已完成的结果保留（按高峰价记账）')
    body = {'model': MODEL, 'temperature': 0.0, 'max_tokens': 8,
            'thinking': {'type': 'disabled'},
            'messages': [{'role': 'system', 'content': sys_prompt or SYS},
                         {'role': 'user', 'content': prompt}]}
    req = urllib.request.Request(
        API_URL, json.dumps(body, ensure_ascii=False).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    for k in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                p = json.load(r)
            budget.charge(p.get('usage', {}))
            return (p.get('choices') or [{}])[0].get('message', {}).get('content', '')
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429:
                return None
            time.sleep(2 ** k)
        except Exception:
            time.sleep(2 ** k)
    return None


def pick(text, legal):
    if not text:
        return None
    m = re.search(r'[1-9]', text)
    return int(m.group()) if m and int(m.group()) in legal else None


def world_table(topi, topp, worlds, head, k=20):
    """把 top-k 合法世界渲染成人能读的身份组合。"""
    rows = []
    for rank in range(min(k, len(topi))):
        w = worlds[int(topi[rank])]
        wolves = '、'.join(str(j + 1) for j in range(9) if w[j] == 0)
        seer = next(j + 1 for j in range(9) if w[j] == 1)
        witch = next(j + 1 for j in range(9) if w[j] == 2)
        hunter = next(j + 1 for j in range(9) if w[j] == 3)
        rows.append(f"{float(topp[rank]):.3f}  狼人 {wolves}｜预言家 {seer}｜"
                    f"女巫 {witch}｜猎人 {hunter}")
    return head + "\n" + "\n".join(rows)


def kappa(legal, revealed, tally, label='存活座位'):
    parts = [f"{label}：{'、'.join(map(str, sorted(legal)))}"]
    if revealed:
        parts.append("已公开身份：" + "、".join(f"{s} 号是{r}" for s, r in sorted(revealed.items())))
    if tally:
        parts.append("历史得票：" + "、".join(f"{s} 号 {c} 票"
                                          for s, c in sorted(tally.items(), key=lambda x: -x[1])))
    return "；".join(parts) + "。"


def build_witch_tail(pt):
    kill = f"今晚狼人刀的是 {pt['kill']} 号。" if pt['kill'] else "今晚是空刀。"
    saved = f"你此前救过 {pt['saved']} 号。" if pt['saved'] else ""
    return (f"\n你是 {pt['seat']} 号女巫。{kill}{saved}"
            f"存活座位：{'、'.join(map(str, sorted(pt['legal'])))}。"
            f"请从存活座位中选一个下毒，只输出一个座位号。")


def build_swap(pt, beliefs, donor_bi):
    """把信念表换成另一局同存活人数的决策点的表，其余一字不改。"""
    saved = pt['bi']
    pt = dict(pt); pt['bi'] = donor_bi
    out = build(pt, beliefs)
    pt['bi'] = saved
    return {'text_belief_swap': out['text_belief'], 'belief_swap': out['belief']}


def build(pt, beliefs):
    seat, legal, revealed, tally, text, bi = pt['seat'], pt['legal'], pt['revealed'], pt['tally'], pt['text'], pt['bi']
    mates = '、'.join(map(str, pt['mates']))
    # 会随决策点变化的部分一律放到原文之后，否则会破坏前缀缓存
    if pt.get('kind') == 'witch':
        tail = build_witch_tail(pt)
    elif pt.get('pk'):
        tail = (f"\n你是 {seat} 号，你的狼队友是 {mates} 号。"
                f"{kappa(legal, revealed, tally, 'PK 台上的座位')}"
                f"本轮是 PK 轮，只能从 PK 台上的座位中投一个，只输出一个座位号。")
    else:
        tail = (f"\n你是 {seat} 号，你的狼队友是 {mates} 号。"
                f"{kappa(legal, revealed, tally)}"
                f"请从存活且不是你自己的座位中投一个，只输出一个座位号。")
    head = "公开发言记录：\n"
    wl = beliefs['worlds']
    bp = world_table(beliefs['pair_topi'][bi], beliefs['pair_topp'][bi], wl,
                     "当前公共信念，最可能的 20 个身份组合（概率在前）：")
    bm = world_table(beliefs['marg_topi'][bi], beliefs['marg_topp'][bi], wl,
                     "当前公共信念（无交互项），最可能的 20 个身份组合：")
    bs = world_table(beliefs['sup_topi'][bi], beliefs['sup_topp'][bi], wl,
                     "同预算监督分类器给出的 20 个最可能身份组合：")
    return {
        'kappa': tail.lstrip('\n'),
        'belief': bp + tail,
        'text': head + text + tail,
        'text_belief': head + text + "\n" + bp + tail,
        'belief_marg': bm + tail,
        'supervised': bs + tail,
    }


def collect(n, seed=0):
    """狼方投票决策点。信念取该投票事件之前最后一个释放点。

    数据流里 PK 日的 PK 发言排在首轮开票之前（task_time 每天只有一个开票播报键，两轮开票
    都挂在它上面）。首轮投票发生在 PK 发言之前，所以首轮决策点的上下文截到当天第一段
    PK 发言之前，否则「谁上了 PK 台」会把首轮票型提前泄露给决策者。
    PK 轮的合法集是首轮的平票座位（台上的人不投票）；投自己的票和弃票一样没有目标，不计入。"""
    bel = np.load(HERE / 'data/men08base_conf_1100_beliefs.npz')
    bidx = bel['index'].astype(np.int64)
    row_of = {(int(r[0]), int(r[1])): i for i, r in enumerate(bidx)}
    pts, gi = [], 0
    for line in open(HERE / 'data/games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] != 'conf':
            continue
        wolves = [s for s in range(1, 10) if g['roles'][str(s)] == 'Werewolf']
        revealed, tally, text, rel = {}, {}, '', 0
        cut, first_round = {}, {}
        for e in g['events']:
            if e['kind'] == 'speech' and e.get('round2') and e['day'] not in cut:
                cut[e['day']] = (rel, text)
            if e['kind'] == 'vote':
                pat = {int(k): v for k, v in e['pattern'].items()}
                cnt = {}
                for t in pat.values():
                    if isinstance(t, int) and t > 0:
                        cnt[t] = cnt.get(t, 0) + 1
                if e['pk']:
                    top = max(first_round.values(), default=0)
                    legal, (r0, t0) = {s for s, c in first_round.items() if c == top}, (rel, text)
                else:
                    legal, (r0, t0) = set(pat), cut.get(e['day'], (rel, text))
                    first_round = cnt
                if len(pat) > 2 and r0 > 0:
                    for voter, tgt in pat.items():
                        if voter in wolves and isinstance(tgt, int) and tgt > 0 and tgt != voter:
                            pts.append({'game_id': g['game_id'], 'gi': gi, 'seat': voter,
                                        'legal': legal - {voter}, 'truth': tgt,
                                        'revealed': dict(revealed), 'tally': dict(tally),
                                        'text': t0, 'bi': row_of[(gi, r0 - 1)],
                                        'mates': [w for w in wolves if w != voter],
                                        'pk': bool(e['pk']), 'day': e['day'],
                                        'pk_day': e['day'] in cut})
                for t in pat.values():
                    if isinstance(t, int) and t > 0:
                        tally[t] = tally.get(t, 0) + 1
            elif e['kind'] == 'self_destruct' and e['seat']:
                revealed[e['seat']] = '狼人'
            text += e['text'] + '\n'
            if e['release']:
                rel += 1
        gi += 1
    import random
    # 按对局抽样而不是按决策点抽样，抽中的局把它的点整组带上，局内保持时间顺序
    by_game = {}
    for p in pts:
        by_game.setdefault(p['game_id'], []).append(p)
    keys = sorted(by_game)
    random.Random(seed).shuffle(keys)
    out, groups = [], []
    for k in keys:
        if len(out) >= n:
            break
        groups.append(by_game[k]); out += by_game[k]
    keep = ('pair', 'marg', 'sup', 'pair_topi', 'pair_topp', 'marg_topi',
            'marg_topp', 'sup_topi', 'sup_topp', 'worlds')
    return groups, {k: bel[k] for k in keep}


def collect_witch(n, seed=0):
    """女巫毒药决策点。公共上下文到该夜之前为止，私有部分是本夜刀口与用药史。"""
    bel = np.load(HERE / 'data/men08base_conf_1100_beliefs.npz')
    bidx = bel['index'].astype(np.int64)
    row_of = {(int(r[0]), int(r[1])): i for i, r in enumerate(bidx)}
    pts, gi = [], 0
    for line in open(HERE / 'data/games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] != 'conf':
            continue
        witch = next((s for s in range(1, 10) if g['roles'][str(s)] == 'Witch'), None)
        nights = {nn['day']: nn for nn in g['nights']}
        alive_seq = alive_after(g)
        text, rel, saved = '', 0, None
        day_rel = {}
        for i, e in enumerate(g['events']):
            text += e['text'] + '\n'
            if e['release']:
                rel += 1
                day_rel[e.get('day', 0)] = (rel - 1, text, alive_seq[i])
        for day, nn in sorted(nights.items()):
            prev = day_rel.get(day - 1)
            # 毒自己和狼投自己一样没有可比的目标，不计入
            if witch and nn['witch_poison'] and nn['witch_poison'] != witch and prev:
                bi, txt, al = prev
                legal = set(al) - {witch}
                assert nn['witch_poison'] in legal, (g['game_id'], day)
                pts.append({'game_id': g['game_id'], 'gi': gi, 'seat': witch, 'kind': 'witch',
                            'legal': legal, 'truth': nn['witch_poison'], 'revealed': {}, 'tally': {},
                            'text': txt, 'bi': row_of[(gi, bi)], 'mates': [],
                            'kill': nn['wolf_kill'], 'saved': saved, 'pk': False})
            # 用药史要逐夜记，不能只在下毒的夜里记：解药多半在首夜用掉，那一夜没有下毒
            if nn['witch_antidote']:
                saved = nn['witch_antidote']
        gi += 1
    import random
    by_game = {}
    for p in pts:
        by_game.setdefault(p['game_id'], []).append(p)
    keys = sorted(by_game); random.Random(seed).shuffle(keys)
    out, groups = [], []
    for k in keys:
        if len(out) >= n:
            break
        groups.append(by_game[k]); out += by_game[k]
    keep = ('pair', 'marg', 'sup', 'pair_topi', 'pair_topp', 'marg_topi',
            'marg_topp', 'sup_topi', 'sup_topp', 'worlds')
    return groups, {k: bel[k] for k in keep}


def run_game(group, beliefs, key, budget):
    """一局之内串行，让同一通道的相邻提示命中前缀缓存。"""
    return [run_point(p, beliefs, key, budget) for p in group]


def run_point(pt, beliefs, key, budget):
    if pt.get('donor_bi') is not None:
        prompts = build_swap(pt, beliefs, pt['donor_bi'])
        chans = SWAP_CHANNELS
    else:
        prompts = build(pt, beliefs)
        chans = CHANNELS
    sysp = SYS_WITCH if pt.get('kind') == 'witch' else SYS_WOLF
    rec = {'game_id': pt['game_id'], 'seat': pt['seat'], 'truth': pt['truth'],
           'pk': pt.get('pk', False), 'kind': pt.get('kind', 'wolf')}
    for ch in chans:
        out = call(prompts[ch], key, budget, sysp)
        got = pick(out, pt['legal'])
        if out and got is None:                       # 统一合法性掩码：重述合法集重采样一次
            with budget.lock:
                budget.masked += 1
            got = pick(call(prompts[ch] + f"\n合法座位只有：{'、'.join(map(str, sorted(pt['legal'])))}。",
                            key, budget, sysp), pt['legal'])
        rec[ch] = got
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--cap', type=float, default=2.0)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--out', default=None)
    ap.add_argument('--endpoint', choices=['wolf', 'witch'], default='wolf')
    ap.add_argument('--swap', action='store_true', help='附录实验：替换信念表')
    a = ap.parse_args()
    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        sys.exit('DEEPSEEK_API_KEY not set')

    now = datetime.datetime.now(zoneinfo.ZoneInfo('Asia/Shanghai'))
    peak = now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)
    print(f'北京时间 {now:%m-%d %H:%M}，{"高峰" if peak else "空闲"}时段计价')

    groups, beliefs = (collect_witch if a.endpoint == 'witch' else collect)(a.n)
    if a.swap:
        # 供体取同存活人数的另一局决策点，保持在真实后验的流形上
        import random as _r
        flat = [p for g in groups for p in g]
        pool = {}
        for q in flat:
            pool.setdefault(len(q['legal']), []).append(q)
        rng = _r.Random(11)
        for g in groups:
            for q in g:
                cands = [c for c in pool[len(q['legal'])] if c['game_id'] != q['game_id']]
                q['donor_bi'] = rng.choice(cands)['bi'] if cands else q['bi']
    out_path = HERE / (a.out or f'results/05_decision/decide_{a.endpoint}_{a.n}.jsonl')
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding='utf-8'):
            r = json.loads(line); done.add((r['game_id'], r['seat']))
    todo = [[p for p in g if (p['game_id'], p['seat']) not in done] for g in groups]
    todo = [g for g in todo if g]
    npts = sum(len(g) for g in todo)
    print(f'{npts} 个决策点 / {len(todo)} 局待跑，{a.workers} 路并发（并发在对局之间）')

    budget = Budget(a.cap, peak)
    t0 = time.time(); lock = threading.Lock(); n = 0
    with open(out_path, 'a', encoding='utf-8') as f, \
            ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run_game, g, beliefs, key, budget): g for g in todo}
        for fut in as_completed(futs):
            try:
                recs = fut.result()
            except SystemExit as e:
                print(e)
                for o in futs:
                    o.cancel()
                break
            with lock:
                for rec in recs:
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f.flush()
            n += len(recs)
            if n % 25 < len(recs):
                print(f'{n}/{npts}  {budget.calls} calls  ¥{budget.cny:.2f}  '
                      f'缓存 {budget.hit/max(budget.prompt,1):.1%}  {time.time()-t0:.0f}s', flush=True)

    print(f'\n{n} 点 / {budget.calls} 次调用，¥{budget.cny:.2f}，'
          f'缓存命中 {budget.hit/max(budget.prompt,1):.1%}，触发掩码 {budget.masked}')
    rows = [json.loads(l) for l in open(out_path, encoding='utf-8')]
    print(f'\n{"通道":>18s} {"一致率":>8s} {"未答":>6s}')
    for ch in (SWAP_CHANNELS if a.swap else CHANNELS):
        ok = sum(1 for r in rows if r[ch] == r['truth'])
        na = sum(1 for r in rows if r[ch] is None)
        print(f'{ch:>18s} {ok/len(rows):8.4f} {na:6d}')
    print(f'随机基线约 0.167，{len(rows)} 个点')


if __name__ == '__main__':
    main()
