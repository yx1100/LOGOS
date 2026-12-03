"""E1 的对手：加强后的每前缀 LLM 审计。

在每个信息释放点让 deepseek-flash 输出一次九座位的角色分布。原始输出落盘，
温度缩放、逐角色仿射校准与合法世界投影都留给 baselines/auditing/audit_eval.py 离线做——
API 只付一次钱，校准可以免费反复调。

提示按累积前缀构造，系统提示恒定，这样前缀缓存才命中（R001 实测 0.8825）。

`--relational` 是全局复盘发现要补的对照：把 SLB 拿到的那份关系特征原样附在提示末尾。
SLB 相对本基线的全部优势都来自这份特征（去掉后两者差 −0.0070 不显著），
所以必须问一句「把同样的特征给基线，它会不会也涨上来」。附在**末尾**是为了不破坏前缀缓存。

并发只开在对局之间，**一局之内必须串行**：同一局的相邻前缀差一段发言，后一次调用
要命中前一次留下的缓存。整局一起发出去，谁也等不到谁的缓存，命中率会塌，成本涨约 7 倍。

用法：
    DEEPSEEK_API_KEY=... python -m baselines.auditing.audit_baseline <split> <n_games> [--cap 40] [--workers 16]
        [--relational] [--acts] [--out results/09_baselines/audit/audit_conf_300_v3.jsonl]

`--acts` 是方法主线改成「发言行为因子」之后要补的对照：把信念模型读到的同一份发言解析
按说话者汇总附在提示末尾，检验大模型拿到同样的结构化信息后能否追上。
"""
import argparse, json, os, re, sys, threading, time, pathlib, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from method.features.pair_features import PAIRS, FEATURES, game_pair_features
from method.decision_probes.decide import PRICES

HERE = pathlib.Path(__file__).parents[2]
API_URL = 'https://api.deepseek.com/chat/completions'
MODEL = 'deepseek-flash'
ROLE_CN = ['狼人', '预言家', '女巫', '猎人', '平民']

SYS = """你在观察一局 9 人狼人杀的公开记录，要判断每个座位的身份。
身份配额固定：狼人 3、预言家 1、女巫 1、猎人 1、平民 3。

输出恰好 9 行，第 i 行是座位 i 的身份概率，格式为
i: 狼人,预言家,女巫,猎人,平民
五个数是 0 到 100 的整数，和为 100。不要输出任何其他内容。

示例（仅示意格式）：
1: 30,10,10,10,40
2: 55,5,5,5,30"""

ROW = re.compile(r'^\s*([1-9])\s*[:：]\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', re.M)


def parse(text):
    """返回 (9, 5) 的概率表；缺行或解析不出就返回 None，由调用方按 ITT 记账。"""
    out = [None] * 9
    for m in ROW.finditer(text or ''):
        seat = int(m.group(1)) - 1
        v = [int(m.group(i)) for i in range(2, 7)]
        s = sum(v)
        if s > 0:
            out[seat] = [x / s for x in v]
    return out if all(r is not None for r in out) else None


class Budget:
    def __init__(self, cap_cny, peak):
        self.cap, self.peak, self.cny, self.calls, self.fail = cap_cny, peak, 0.0, 0, 0
        self.lock = threading.Lock()
        self.hit_tokens = self.prompt_tokens = 0

    def charge(self, u):
        p = PRICES[MODEL]       # 一律按高峰价记账，作为保守上界；空闲时段实付约为一半
        hit = float(u.get('prompt_cache_hit_tokens', 0) or 0)
        prompt = float(u.get('prompt_tokens', 0) or 0)
        miss = float(u.get('prompt_cache_miss_tokens', 0) or 0) or max(0.0, prompt - hit)
        out = float(u.get('completion_tokens', 0) or 0)
        with self.lock:
            self.cny += (hit * p['hit'] + miss * p['miss'] + out * p['out']) / 1e6
            self.calls += 1
            self.hit_tokens += hit
            self.prompt_tokens += prompt

    def check(self):
        if self.cny >= self.cap:
            raise SystemExit(f'预算上限 {self.cap} 元已达到，实花 {self.cny:.2f}，已写出的结果保留')


def call(prompt, key, budget):
    budget.check()
    body = {'model': MODEL, 'temperature': 0.0, 'max_tokens': 220,
            'thinking': {'type': 'disabled'},
            'messages': [{'role': 'system', 'content': SYS},
                         {'role': 'user', 'content': prompt}]}
    req = urllib.request.Request(
        API_URL, json.dumps(body, ensure_ascii=False).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                p = json.load(r)
            budget.charge(p.get('usage', {}))
            return (p.get('choices') or [{}])[0].get('message', {}).get('content', '')
        except urllib.error.HTTPError as e:
            if e.code == 402:                    # 余额不足：后面的调用全会失败，直接停
                raise SystemExit('账户余额不足，已停止；已写出的结果保留，重跑会续上')
            if e.code < 500 and e.code != 429:
                with budget.lock:
                    budget.fail += 1
                return None
            time.sleep(2 ** attempt + 0.5 * attempt)
        except Exception:
            time.sleep(2 ** attempt + 0.5 * attempt)
    with budget.lock:
        budget.fail += 1
    return None


def render_relational(P_row):
    """把该释放点的 36 对关系特征渲染成文本，只列有内容的对。"""
    lines = []
    for i, (j, k) in enumerate(PAIRS):
        v = P_row[i]
        if not v.any():
            continue
        bits = []
        if v[0]: bits.append(f"{j+1}投{k+1} {int(v[0])}次")
        if v[1]: bits.append(f"{k+1}投{j+1} {int(v[1])}次")
        if v[2]: bits.append(f"同投 {int(v[2])}次")
        if v[4]: bits.append(f"{j+1}提到{k+1} {int(v[4])}次")
        if v[5]: bits.append(f"{k+1}提到{j+1} {int(v[5])}次")
        if v[6]: bits.append(f"第三方同时提到 {int(v[6])}次")
        if v[7]: bits.append(f"得票差 {int(v[7])}")
        if bits:
            lines.append(f"{j+1}-{k+1}：" + "，".join(bits))
    return "\n\n座位两两之间的互动统计：\n" + "\n".join(lines) if lines else ""


ACT_CN = {'check': '报查验', 'save': '报银水', 'accuse': '指控', 'defend': '维护', 'vote': '归票'}
CLAIM_CN = {'seer': '预言家', 'witch': '女巫', 'hunter': '猎人', 'villager': '平民', 'werewolf': '狼人'}


def render_acts(claim, acts):
    """把截至当前的发言行为（与信念模型读到的同一份解析）渲染成文本，按说话者汇总。"""
    lines = []
    for s in range(1, 10):
        bits = [f'自报{CLAIM_CN[claim[s]]}'] if s in claim else []
        for kind in ('check', 'save', 'accuse', 'defend', 'vote'):
            ts = [(t, r) for (a, k, t, r) in acts if a == s and k == kind]
            if ts:
                if kind == 'check':                     # 同一查验重复报多次只列一次
                    bits.append('报查验 ' + '、'.join(f"{t}号{'查杀' if r == 'wolf' else '金水'}" for t, r in dict.fromkeys(ts)))
                else:
                    cnt = {}
                    for t, _ in ts:
                        cnt[t] = cnt.get(t, 0) + 1
                    bits.append(ACT_CN[kind] + ' ' + '、'.join(f'{t}号' + (f'×{c}' if c > 1 else '') for t, c in cnt.items()))
        if bits:
            lines.append(f'{s}号：' + '；'.join(bits))
    return '\n\n每位玩家到目前为止的发言要点（自动解析）：\n' + '\n'.join(lines) if lines else ''


def game_prompts(g, relational=False, parsed=None):
    """逐释放点的用户提示。parsed 给定时在末尾附上发言要点（附在末尾不破坏前缀缓存）。"""
    out, text = [], ''
    P = game_pair_features(g) if relational else None
    rel = 0; claim = {}; acts = []
    for i, e in enumerate(g['events']):
        text += e['text'] + '\n'
        if parsed is not None and e['kind'] == 'speech' and e['seat']:
            s, first = int(e['seat']), True
            for a, t, r in parsed.get(i, []):
                if a == 'claim':
                    if first:                           # 与 method/features/act_features.py 相同：一条发言只取第一个自报身份
                        claim[s] = r; first = False
                elif t != s:
                    acts.append((s, a, t, r))
        if e['release']:
            extra = render_relational(P[rel]) if relational else ''
            if parsed is not None:
                extra += render_acts(claim, acts)
            out.append(text + extra)
            rel += 1
    return out


def load_parsed(split):
    """method/features/parse_acts.py 的结果：{game_id: {事件序号: 行为列表}}，同一条发言取最后一次成功的解析。"""
    out = {}
    for line in open(HERE / f'data/acts_raw_{split}.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if not r['failed']:
            out.setdefault(r['game_id'], {})[r['event']] = r['acts']
    return out


def run_game(g, key, budget, relational=False, parsed=None):
    """一局之内串行，靠前缀缓存省钱。"""
    rows = [parse(call(p, key, budget)) for p in game_prompts(g, relational, parsed)]
    return {'game_id': g['game_id'], 'roles': g['roles'], 'posteriors': rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('split'); ap.add_argument('n_games', type=int)
    ap.add_argument('--cap', type=float, default=40.0)
    ap.add_argument('--workers', type=int, default=16, help='并发的是对局，不是一局内的调用')
    ap.add_argument('--relational', action='store_true', help='把 SLB 用的关系特征附在提示末尾')
    ap.add_argument('--acts', action='store_true', help='把信念模型读到的同一份发言行为解析附在提示末尾')
    ap.add_argument('--out', default=None, help='结果文件路径（默认按 split、局数与选项命名）')
    a = ap.parse_args()

    key = os.environ.get('DEEPSEEK_API_KEY')
    if not key:
        sys.exit('DEEPSEEK_API_KEY not set')

    import datetime, zoneinfo
    now = datetime.datetime.now(zoneinfo.ZoneInfo('Asia/Shanghai'))
    peak = now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)
    print(f'北京时间 {now:%Y-%m-%d %H:%M}，{"高峰" if peak else "空闲"}时段计价')

    out_path = pathlib.Path(a.out) if a.out else HERE / (f'results/09_baselines/audit/audit_{a.split}_{a.n_games}'
                       f'{"_rel" if a.relational else ""}{"_acts" if a.acts else ""}.jsonl')
    out_path.parent.mkdir(exist_ok=True)
    done = set()
    if out_path.exists():                       # 断点续跑，已经付过钱的不再重调
        for line in open(out_path, encoding='utf-8'):
            done.add(json.loads(line)['game_id'])
        print(f'已有 {len(done)} 局，跳过')

    games = []
    for line in open(HERE / 'data/games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] == a.split:
            games.append(g)
            if len(games) >= a.n_games:
                break

    todo = [g for g in games if g['game_id'] not in done]
    budget = Budget(a.cap, peak)
    t0 = time.time()
    write_lock = threading.Lock()
    n_done = miss = 0
    print(f'{len(todo)} 局待跑，{a.workers} 路并发（并发在对局之间，局内串行保缓存）')

    with open(out_path, 'a', encoding='utf-8') as f, \
            ThreadPoolExecutor(max_workers=a.workers) as pool:
        parsed = load_parsed(a.split) if a.acts else {}
        futures = {pool.submit(run_game, g, key, budget, a.relational,
                               parsed.get(g['game_id'], {}) if a.acts else None): g for g in todo}
        for fut in as_completed(futures):
            try:
                rec = fut.result()
            except SystemExit:               # 触到预算闸
                for other in futures:
                    other.cancel()
                break
            miss += sum(1 for r in rec['posteriors'] if r is None)
            with write_lock:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
            n_done += 1
            if n_done % 20 == 0:
                rate = budget.hit_tokens / max(budget.prompt_tokens, 1)
                print(f'{n_done}/{len(todo)}  {budget.calls} calls  ¥{budget.cny:.2f}  '
                      f'缓存命中 {rate:.1%}  解析失败 {miss}  '
                      f'{time.time()-t0:.0f}s', flush=True)

    rate = budget.hit_tokens / max(budget.prompt_tokens, 1)
    print(f'\n完成：{n_done} 局 / {budget.calls} 次调用，¥{budget.cny:.2f}，'
          f'缓存命中 {rate:.1%}，解析失败 {miss}，HTTP 失败 {budget.fail}')
    print(f'-> {out_path}')


if __name__ == '__main__':
    main()
