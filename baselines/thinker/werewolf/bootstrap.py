"""Cluster-bootstrap 95% CI for the final eval metrics (resampling games)."""
from __future__ import annotations

import json
import pathlib

import numpy as np

from baselines.thinker.werewolf.build_features import get_points
from baselines.thinker.werewolf.run_thinker import apply_temp, eval_split
from baselines.thinker.werewolf.thinker_common import ROLE_ID, TARGET
from baselines.thinker.werewolf.train_thinker import load_arrays

HERE = pathlib.Path(__file__).resolve().parent


def main():
    arrays = load_arrays('rule')['eval']
    points, games = get_points('eval')
    report = json.loads((HERE / 'rule_seed0_train_report.json').read_text(encoding='utf-8'))
    cfg = report['best_configs']
    _, _, _, preds = eval_split(arrays, points, games, 'rule_seed0', cfg)
    res = json.loads((HERE / 'result_rule_seed0_tuned.json').read_text(encoding='utf-8'))
    temps = {k: v['temperature'] for k, v in res['temperature'].items()}
    hits, nlls, gis = [], [], []
    for p, q in zip(points, preds):
        q = apply_temp(q, temps[p['kind']])
        cand = [int(c) for c in p['cand']]
        roles = {int(s): ROLE_ID[x] for s, x in games[p['gi']]['roles'].items()}
        tgt = TARGET[p['kind']]
        mask = np.array([roles[c] in tgt for c in cand], bool)
        pick = int(np.argmax(q))
        hits.append(float(mask[pick]))
        nlls.append(float(-np.log(max(q[mask].sum(), 1e-12))))
        gis.append(p['gi'])
    hits, nlls, gis = np.array(hits), np.array(nlls), np.array(gis)
    uniq = np.unique(gis)
    rng = np.random.default_rng(0)
    boot_hit, boot_nll = [], []
    for _ in range(2000):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(gis == g) for g in take])
        boot_hit.append(hits[idx].mean())
        boot_nll.append(nlls[idx].mean())
    out = {
        'n_points': int(len(hits)), 'n_games': int(len(uniq)),
        'hit': float(hits.mean()), 'hit_ci95': [float(np.percentile(boot_hit, 2.5)), float(np.percentile(boot_hit, 97.5))],
        'target_nll': float(nlls.mean()),
        'target_nll_ci95': [float(np.percentile(boot_nll, 2.5)), float(np.percentile(boot_nll, 97.5))],
        'bootstrap': 2000, 'cluster': 'game',
    }
    (HERE / 'eval_bootstrap.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
