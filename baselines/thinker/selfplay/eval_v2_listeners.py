"""Thinker v2 main numbers under both Listener feature sets (rule fallback, cached LLM silver parse).

Candidates: v2 BC trained on rule features, v2 BC trained on silver features, and the v2 PPO checkpoints
(trained in the simulator from the rule-feature BC) scored on silver features.  Temperatures per kind are
tuned on gate only; eval is scored once per candidate.
"""
import json
import pathlib

import numpy as np
import torch

from baselines.thinker.selfplay.config import VARIANTS, load_cfg
from baselines.thinker.selfplay.final_eval import boot_ci, eval_candidate, load_models, per_point
from baselines.thinker.werewolf.build_features import get_points

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    cfg, var = load_cfg(), VARIANTS['v2']
    gp, gg = get_points('gate')
    ep, eg = get_points('eval')
    arr = {l: {s: dict(np.load(HERE / 'cache' / f'{s}_v2{"" if l == "rule" else "_silver"}.npz')) for s in ('gate', 'eval')}
           for l in ('rule', 'silver')}
    ck = HERE / 'checkpoints'
    cands = {
        'rule': {'bc_v2_rule': (HERE / 'cache/bcv2_wolf.pt', HERE / 'cache/bcv2_good.pt'),
                 'bc_v2_rule_extra_heads': (ck / 'v2_bc_wolf.pt', ck / 'v2_bc_good.pt'),
                 'ppo_v2_gate_best': (ck / 'v2_ppo_gate_best_wolf.pt', ck / 'v2_ppo_gate_best_good.pt'),
                 'ppo_v2_last': (ck / 'v2_ppo_last_wolf.pt', ck / 'v2_ppo_last_good.pt')},
        'silver': {'bc_v2_silver': (HERE / 'cache/bcv2_silver_wolf.pt', HERE / 'cache/bcv2_silver_good.pt'),
                   'bc_v2_rule_on_silver': (HERE / 'cache/bcv2_wolf.pt', HERE / 'cache/bcv2_good.pt'),
                   'ppo_v2_gate_best_on_silver': (ck / 'v2_ppo_gate_best_wolf.pt', ck / 'v2_ppo_gate_best_good.pt'),
                   'ppo_v2_last_on_silver': (ck / 'v2_ppo_last_wolf.pt', ck / 'v2_ppo_last_good.pt')}}
    gis = np.array([p['gi'] for p in ep])
    out = {}
    for lis, d in cands.items():
        out[lis], per = {}, {}
        for name, (w, g) in d.items():
            ms = load_models(str(w), str(g), cfg, var)
            r = eval_candidate(ms, (arr[lis]['gate'], gp, gg), (arr[lis]['eval'], ep, eg))
            h, n = per_point(r['preds_eval_tuned'], ep, eg)
            per[name] = (h, n)
            out[lis][name] = {k: v for k, v in r.items() if k != 'preds_eval_tuned'}
            out[lis][name]['eval_tuned_bootstrap'] = {'hit_ci95': boot_ci(h, gis), 'target_nll_ci95': boot_ci(n, gis)}
            print(lis, name, round(r['tuned']['eval']['hit'], 4), round(r['tuned']['eval']['target_nll'], 4), flush=True)
        base = list(d)[0]
        for name in list(d)[1:]:
            h, n = per[name]
            hb, nb = per[base]
            out[lis][name]['eval_tuned_paired_vs_' + base] = {
                'd_hit': float((h - hb).mean()), 'd_hit_ci95': boot_ci(h - hb, gis),
                'd_target_nll': float((n - nb).mean()), 'd_target_nll_ci95': boot_ci(n - nb, gis)}
    p = ROOT / 'results/09_baselines/head_to_head/thinker_v2_listeners.json'
    json.dump(out, open(p, 'w'), indent=1)
    print('wrote', p)


if __name__ == '__main__':
    main()
