"""Attach uniform / CSP-strict baselines to result.json on the same 5 folds."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import baselines.thinker.native_belief.data as data  # noqa: E402
import method.belief.xgame as xgame  # noqa: E402


def fold_eval(post_of, D, folds, R):
    rows = []
    for f in folds:
        test = [D[i] for i in f]
        rows.append(xgame.evaluate(post_of, test, R))
    keys = ['rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc', 'game_map_acc', 'final_map_acc']
    return {'mean': {k: float(np.mean([r[k] for r in rows])) for k in keys},
            'std': {k: float(np.std([r[k] for r in rows])) for k in keys},
            'folds': [{**{k: r[k] for k in keys}, 'per_game': r['per_game']} for r in rows]}


def main():
    path = HERE / 'result.json'
    res = json.load(open(path, encoding='utf-8'))
    for ds in list(res['datasets']):
        games, D = data.build_dataset(ds)
        R = len(games[0]['role_set'])
        folds = data.fold_indices(len(D), 5)
        res['datasets'][ds]['baselines'] = {
            'uniform': fold_eval(lambda d: torch.full((len(d['X_state']), len(d['W'])), 1.0 / len(d['W'])), D, folds, R),
            'csp_strict': fold_eval(lambda d: torch.softmax(d['off'], -1), D, folds, R),
        }
        ref_path = ROOT / f'results/08_cross_game/xgame_{ds}.json'
        if ref_path.exists():
            ref = json.load(open(ref_path, encoding='utf-8'))
            if 'factor_graph_noacts' in ref:
                res['datasets'][ds]['baselines']['factor_graph_noacts_reference'] = {
                    'note': 'from results/08_cross_game/xgame_{}.json (3-seed 5-fold, xgame factor graph)'.format(ds),
                    'all': ref['factor_graph_noacts']['all'],
                    'truthful': ref['factor_graph_noacts'].get('truthful'),
                }
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('updated', path)


if __name__ == '__main__':
    main()
