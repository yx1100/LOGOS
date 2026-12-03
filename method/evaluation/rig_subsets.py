"""确认集各切分上的 RIG_joint：全部 1,100 局、房间不相交、玩家不相交、时间外推（2023-10/11）。

每个模型给多个种子的逐点 NLL 文件，逐点取平均后按局聚类 bootstrap 出区间。

用法：
    python -m method.evaluation.rig_subsets 名字=a_seed0.npz,a_seed1.npz [名字=...]
"""
import json, sys, pathlib
import numpy as np

from method.belief.fit_probe import PRIOR_JOINT

HERE = pathlib.Path(__file__).parents[2]
SUBSETS = [('全部', 'confirmation_full'), ('房间不相交', 'confirmation_room_disjoint'),
           ('玩家不相交', 'confirmation_player_disjoint'), ('时间外推', 'time_holdout_202310_202311')]


def main():
    splits = json.load(open(HERE / 'data/splits.json', encoding='utf-8'))
    gids = [json.loads(l)['game_id'] for l in open(HERE / 'data/games.jsonl', encoding='utf-8')
            if '"split": "conf"' in l]
    rng = np.random.default_rng(0)
    for spec in sys.argv[1:]:
        name, files = spec.split('=', 1)
        runs = [np.load(f) for f in files.split(',')]
        game = runs[0]['game']; nll = np.mean([r['nll'] for r in runs], 0)
        gid = np.array([gids[i] for i in game])
        row = [name]
        for label, key in SUBSETS:
            sel = np.isin(gid, splits[key])
            g, x = game[sel], nll[sel]
            uniq = np.unique(g); sums = np.array([x[g == u].sum() for u in uniq]); cnts = np.array([(g == u).sum() for u in uniq])
            boot = [1 - sums[i].sum() / cnts[i].sum() / PRIOR_JOINT
                    for i in (rng.integers(0, len(uniq), len(uniq)) for _ in range(1000))]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row.append(f'{label} {len(uniq)} 局 {1 - x.mean() / PRIOR_JOINT:.4f} [{lo:.4f}, {hi:.4f}]')
        print('  '.join(row))


if __name__ == '__main__':
    main()
