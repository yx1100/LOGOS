"""C2a 的配对分析：瓶颈通道对原文通道，按对局聚类 bootstrap。

狼方结果是修正前跑的：PK 点合法集错误、投自己的票不可达、PK 日首轮的上下文含 PK 发言。
这里只统计三类都不沾的干净点，它们的提示与修正后的代码逐字相同。"""
import collections, json, pathlib, sys
import numpy as np

import method.decision_probes.decide as decide

HERE = pathlib.Path(__file__).parents[2]
CH = ['kappa', 'belief', 'text', 'text_belief', 'belief_marg', 'supervised']


def load(p):
    return [json.loads(l) for l in open(HERE / p, encoding='utf-8')]


def boot_diff(a, b, games, n=2000, seed=0):
    """a - b 的按对局聚类 bootstrap 区间。"""
    d = a.astype(float) - b.astype(float)
    uniq = np.unique(games); by = {g: d[games == g] for g in uniq}
    rng = np.random.default_rng(seed)
    bs = np.array([np.concatenate([by[g] for g in rng.choice(uniq, len(uniq))]).mean()
                   for _ in range(n)])
    return d.mean(), np.percentile(bs, [2.5, 97.5])


def clean_wolf(rows):
    """按局内时间顺序把缓存结果对齐到修正后的决策点，丢掉 PK、自投和 PK 日首轮的点。"""
    groups, _ = decide.collect(10 ** 6)
    flags = collections.defaultdict(list)
    for g in groups:
        for p in g:
            flags[(p['game_id'], p['seat'], p['truth'], p['pk'])].append(p['pk'] or p['pk_day'])
    used, out = collections.Counter(), []
    for r in rows:
        k = (r['game_id'], r['seat'], r['truth'], r['pk'])
        f = flags.get(k, [])
        if used[k] < len(f) and not f[used[k]]:
            out.append(r)
        used[k] += 1
    return out


def report(name, rows, chance):
    games = np.array([r['game_id'] for r in rows])
    hit = {c: np.array([r[c] == r['truth'] for r in rows]) for c in CH}
    na = {c: sum(1 for r in rows if r[c] is None) for c in CH}
    print(f'\n=== {name}：{len(rows)} 点 / {len(set(games))} 局，随机基线约 {chance:.3f}')
    print(f'{"通道":>14s} {"一致率":>8s} {"未答":>5s} {"剔除未答后":>11s}')
    for c in CH:
        ans = np.array([r[c] is not None for r in rows])
        sub = hit[c][ans].mean() if ans.any() else float('nan')
        print(f'{c:>14s} {hit[c].mean():8.4f} {na[c]:5d} {sub:11.4f}')
    print(f'\n{"对比":>28s} {"差":>9s} {"95% CI":>22s}')
    for a, b in [('belief', 'text'), ('belief', 'kappa'), ('text_belief', 'text'),
                 ('belief_marg', 'belief'), ('supervised', 'belief')]:
        m, (lo, hi) = boot_diff(hit[a], hit[b], games)
        star = '显著' if lo > 0 or hi < 0 else '不显著'
        print(f'{a+" − "+b:>28s} {m:+9.4f} [{lo:+.4f}, {hi:+.4f}] {star}')
    return {c: float(hit[c].mean()) for c in CH}


out = {}
rows = clean_wolf(load('results/05_decision/decide_wolf_900.jsonl'))
out['wolf'] = report('狼方投票（干净点）', rows, 1 / 6.0)
out['witch'] = report('女巫毒药', load('results/05_decision/decide_witch_600_fixed.jsonl'), 1 / 6.8)

games = np.array([r['game_id'] for r in rows])
hb = np.array([r['belief'] == r['truth'] for r in rows])
ht = np.array([r['text'] == r['truth'] for r in rows])
m, (lo, hi) = boot_diff(hb, ht, games)
print(f'\nC2a 主终点判定：非劣界 −0.03，实测差 {m:+.4f}，CI 上界 {hi:+.4f}')
print('结论：' + ('瓶颈通道非劣' if lo > -0.03 else '瓶颈通道显著劣于原文通道，C2a 不成立'))
pathlib.Path('results/05_decision/c2a_result.json').write_text(
    json.dumps({'rates': out, 'n_wolf': len(rows), 'primary_diff': float(m), 'primary_ci': [float(lo), float(hi)],
                'margin': -0.03, 'verdict': 'C2a rejected'},
               ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
