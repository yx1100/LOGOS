"""闭环结果汇总：配对好人阵营胜率、非劣效检验（design.json 的 G4，边际 13 个百分点）与融合决策统计。

按种子配对（同一种子两个条件的身份分配相同）。置信区间用种子级 bootstrap 2,000 次。

    python -m method.closed_loop.analyze     # -> results/11_closed_loop/summary.json
"""
import json, pathlib
import numpy as np

HERE = pathlib.Path(__file__).parents[2]
OUT = HERE / 'results/11_closed_loop'
MARGIN = 0.13


def load(cond):
    out = {}
    for f in (OUT / cond).glob('*.json'):
        r = json.loads(f.read_text(encoding='utf-8'))
        out[int(f.stem)] = r
    return out


def arms(base, fus):
    """对照臂 sc（4 次采样多数票，无信念）与 pointer（信念首选写进提示，单次采样）相对 base 与 fusion 的配对差。"""
    out = {}
    wins = lambda r: float(r['result'] == 'Villagers Win')
    rng = np.random.default_rng(1)
    for cond in ('sc', 'pointer'):
        if not (OUT / cond).exists():
            continue
        c = load(cond)
        seeds = sorted(set(base) & set(fus) & set(c))
        if not seeds:
            continue
        w = {'base': np.array([wins(base[s]) for s in seeds]), 'fusion': np.array([wins(fus[s]) for s in seeds]), cond: np.array([wins(c[s]) for s in seeds])}
        def diff(x, y):
            d = w[x] - w[y]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            return {'diff': float(d.mean()), 'ci95': np.percentile(bs, [2.5, 97.5]).tolist()}
        out[cond] = {'n_pairs': len(seeds), 'good_win': float(w[cond].mean()), 'vs_base': diff(cond, 'base'), 'fusion_minus_arm': diff('fusion', cond)}
        out[cond]['fusion_good_win_on_same_seeds'] = float(w['fusion'].mean())
    return out


def main():
    base, fus = load('base'), load('fusion')
    seeds = sorted(set(base) & set(fus))
    ok = [s for s in seeds if base[s]['result'] in ('Villagers Win', 'Werewolves Win') and fus[s]['result'] in ('Villagers Win', 'Werewolves Win')]
    b = np.array([base[s]['result'] == 'Villagers Win' for s in ok], float)
    f = np.array([fus[s]['result'] == 'Villagers Win' for s in ok], float)
    d = f - b
    rng = np.random.default_rng(0)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    n01, n10 = int(((b == 0) & (f == 1)).sum()), int(((b == 1) & (f == 0)).sum())
    fl = [x for s in ok for x in fus[s]['fusion_log'] if 'fused' in x]
    res = {'n_pairs': len(ok), 'n_unfinished_or_draw': len(seeds) - len(ok),
           'good_win_base': float(b.mean()), 'good_win_fusion': float(f.mean()),
           'diff_fusion_minus_base': float(d.mean()), 'ci95': [float(lo), float(hi)],
           'discordant': {'base_lose_fusion_win': n01, 'base_win_fusion_lose': n10},
           'non_inferior_margin': MARGIN, 'non_inferior': bool(lo > -MARGIN), 'superior': bool(lo > 0),
           'days_mean': {'base': float(np.mean([base[s]['events'][-1]['day'] for s in ok])), 'fusion': float(np.mean([fus[s]['events'][-1]['day'] for s in ok]))},
           'llm_calls_mean': {'base': float(np.mean([base[s]['llm_calls'] for s in ok])), 'fusion': float(np.mean([fus[s]['llm_calls'] for s in ok]))},
           'fusion_decisions': {'n': len(fl), 'fused_differs_from_llm': float(np.mean([x['fused'] != x['llm_choice'] for x in fl])) if fl else None,
                                'fused_equals_belief': float(np.mean([x['fused'] == x['belief_choice'] for x in fl])) if fl else None,
                                'belief_equals_llm': float(np.mean([x['belief_choice'] == x['llm_choice'] for x in fl])) if fl else None,
                                'errors_fallback': int(sum('error' in x for s in ok for x in fus[s]['fusion_log']))}}
    res['arms'] = arms(base, fus)
    (OUT / 'summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
