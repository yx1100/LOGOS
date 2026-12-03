"""Secondary result: the original GRAIL-style 455-game held-out split on AvalonLogs.

Matches `xgame.logs_main`'s split: permutation seed 0, first 455 games test,
remaining 1,822 games training pool.  This is *not* the primary 5-fold estimate;
it exists so the role-level adapter can be read next to the existing
`results/09_baselines/grail/grail_avalonlogs.json` 455-test camp-level comparison.
"""
import json, pathlib, sys
import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baselines.grail.xgame.grail_xgame as g

ROOT = pathlib.Path(__file__).resolve().parents[3]


def main():
    games, data = g.load('avalonlogs')
    R = len(games[0]['role_set'])
    perm = np.random.default_rng(0).permutation(len(data))
    k = len(data) // 5
    test = [data[i] for i in perm[:k]]
    pool = [data[i] for i in perm[k:]]
    models, infos = [], []
    cfg = g.DEFAULT_CONFIG['avalonlogs']
    for seed in (0, 1, 2):
        net, info = g.train_model(pool, seed=seed, cfg=cfg, use_pair=True)
        models.append(net)
        infos.append(info)
        print('trained seed', seed, info, flush=True)
    ev = g.xgame.evaluate(lambda d: g.ensemble_posterior(models, d), test, R)
    ev['model_infos'] = infos
    ev['split'] = {'seed': 0, 'n_test': len(test), 'n_pool': len(pool)}
    base = {
        'uniform': g.xgame.evaluate(lambda d: torch.full((len(d['U']), len(d['W'])), 1 / len(d['W'])), test, R),
        'csp_strict': g.xgame.evaluate(lambda d: g.xgame.csp_post(d, 'avalonlogs', {}), test, R),
    }
    out = {'dataset': 'avalonlogs', 'protocol': 'single 455-game held-out split (xgame.logs_main split), 3 seeds',
           'result': ev, 'baselines': base}
    path = HERE / 'result_avalonlogs_455.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float) + '\n', encoding='utf-8')
    print(json.dumps({k: ev[k] for k in ('rig', 'game_marginal_acc', 'game_map_acc', 'final_map_acc')}, indent=1))
    print('wrote', path)


if __name__ == '__main__':
    main()
