"""C1a 的正式对比：SLB 对加强后的每前缀 LLM 审计，配对 bootstrap。

两边必须落在同一批释放点上。审计那边按 game_id 存，SLB 那边按枚举序号存，
这里用 games.jsonl 的顺序把序号翻译回 game_id 再对齐。

用法：
    python -m method.evaluation.compare_c1a <per_point.npz> [更多种子的 per_point.npz ...] [--audit 审计逐点文件] [--out 输出]

给多个 SLB 文件时（同一设置的不同训练种子），逐点 NLL 取平均再比，RIG 就是各种子 RIG 的均值。
"""
import json, sys, pathlib
import numpy as np

from method.belief.fit_probe import PRIOR_JOINT

HERE = pathlib.Path(__file__).parents[2]


def gid_by_index(split):
    out = []
    for line in open(HERE / 'data/games.jsonl', encoding='utf-8'):
        g = json.loads(line)
        if g['split'] == split:
            out.append(g['game_id'])
    return out


def main():
    args = sys.argv[1:]
    opt = {k: args[args.index(k) + 1] for k in ('--audit', '--out') if k in args}
    files = [a for a in args if a.endswith('.npz') and a not in opt.values()]
    runs = [np.load(f, allow_pickle=True) for f in files]
    assert all((r['game'] == runs[0]['game']).all() for r in runs), '各种子的释放点顺序必须一致'
    slb = {'game': runs[0]['game'], 'nll': np.mean([r['nll'] for r in runs], 0)}
    aud = np.load(HERE / opt.get('--audit', 'results/09_baselines/audit/audit_conf_per_point.npz'), allow_pickle=True)
    print(f'SLB 取 {len(files)} 个种子的逐点平均')

    gids = gid_by_index('conf')
    slb_gid = np.array([gids[i] for i in slb['game']])
    a_gid = aud['game_id'].astype(str)

    # 两边各自按 (game_id, 局内序号) 排一次，保证逐点对齐
    def order(g):
        out, seen = [], {}
        for x in g:
            seen[x] = seen.get(x, -1) + 1
            out.append((x, seen[x]))
        return np.array(out, dtype=object)

    s_key, a_key = order(slb_gid), order(a_gid)
    common = sorted(set(map(tuple, s_key)) & set(map(tuple, a_key)))
    si = {tuple(k): i for i, k in enumerate(s_key)}
    ai = {tuple(k): i for i, k in enumerate(a_key)}
    s_nll = slb['nll'][[si[k] for k in common]]
    a_nll = aud['nll'][[ai[k] for k in common]]
    games = np.array([k[0] for k in common])

    print(f'对齐后 {len(common)} 个释放点，{len(set(games))} 局')
    print(f'SLB    world-NLL {s_nll.mean():.4f}  RIG_joint {1-s_nll.mean()/PRIOR_JOINT:+.4f}')
    print(f'审计   world-NLL {a_nll.mean():.4f}  RIG_joint {1-a_nll.mean()/PRIOR_JOINT:+.4f}')

    diff = a_nll - s_nll                       # 正数表示 SLB 更好
    uniq = np.unique(games)
    by_game = {g: diff[games == g] for g in uniq}
    rng = np.random.default_rng(0)
    boot = np.array([np.concatenate([by_game[g] for g in rng.choice(uniq, len(uniq))]).mean()
                     for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f'\nNLL 差（审计 − SLB，正数 = SLB 更好）：{diff.mean():+.4f}  '
          f'95% CI [{lo:+.4f}, {hi:+.4f}]（按对局聚类 bootstrap，2000 次）')
    print('SLB 显著更好' if lo > 0 else ('审计显著更好' if hi < 0 else '两者无显著差异'))

    rig_gap = diff.mean() / PRIOR_JOINT
    print(f'折成 RIG 之差：{rig_gap:+.4f}  95% CI [{lo/PRIOR_JOINT:+.4f}, {hi/PRIOR_JOINT:+.4f}]')

    pathlib.Path(opt.get('--out', 'results/01_belief_main/c1a_compare.json')).write_text(json.dumps({
        'slb_files': files,
        'points': len(common), 'games': int(len(uniq)),
        'slb_rig': 1 - float(s_nll.mean()) / PRIOR_JOINT,
        'audit_rig': 1 - float(a_nll.mean()) / PRIOR_JOINT,
        'nll_diff_audit_minus_slb': float(diff.mean()),
        'ci95': [float(lo), float(hi)],
        'rig_diff': float(rig_gap), 'rig_ci95': [float(lo / PRIOR_JOINT), float(hi / PRIOR_JOINT)],
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
