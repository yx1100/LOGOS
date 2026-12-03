"""Two-seed BC ensemble ablation for the Thinker (population-style averaging)."""
from __future__ import annotations

import json
import pathlib

import numpy as np

from baselines.thinker.werewolf.build_features import get_points
from baselines.thinker.werewolf.run_thinker import apply_temp, eval_split, tune_temperatures
from baselines.thinker.werewolf.thinker_common import evaluate
from baselines.thinker.werewolf.train_thinker import load_arrays

HERE = pathlib.Path(__file__).resolve().parent


def main():
    arrays = load_arrays('rule')
    prefixes = {'rule_best': json.loads((HERE / 'rule_best_train_report.json').read_text())['best_configs'],
                'rule_seed0': json.loads((HERE / 'rule_seed0_train_report.json').read_text())['best_configs']}
    out = {'method': 'Thinker 2-seed BC ensemble (rule Listener)', 'members': list(prefixes)}
    preds_by_split = {}
    for split in ('gate', 'eval'):
        points, games = get_points(split)
        per = []
        for prefix, cfg in prefixes.items():
            _, _, _, p = eval_split(arrays[split], points, games, prefix, cfg)
            per.append(p)
        ens = [np.mean([p[i] for p in per], axis=0) for i in range(len(points))]
        preds_by_split[split] = (ens, points, games)
    temps = tune_temperatures(*preds_by_split['gate'])
    out['temperature'] = temps
    for split in ('gate', 'eval'):
        preds, points, games = preds_by_split[split]
        tp = [apply_temp(pr, temps[pt['kind']]['temperature']) for pr, pt in zip(preds, points)]
        out[split] = evaluate(tp, points, games)
        print(split, out[split]['hit'], out[split]['target_nll'])
    (HERE / 'result_ensemble.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
