"""Build the decision-point files used by the DVM adaptation.

- train: dev games 0-299 (and optionally all 600) — the training/tuning corpus
- gate:  confirmation games 300-599 (2,623 points) — model selection only
- eval:  confirmation games 0-299 (2,716 points) — held-out evaluation

The gate/eval point contents are copied verbatim from results/05_decision/dgi_points.json
(the benchmark file); only train points are rebuilt with the same rules.
"""
import argparse
import json
from pathlib import Path

from baselines.dvm.werewolf.dvm_common import ROOT, build_points, load_games, save_json

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev-games', type=int, default=300)
    ap.add_argument('--with-extra', type=int, default=0)
    args = ap.parse_args()

    dev = load_games('dev')
    train = build_points(dev, 0, min(args.dev_games, len(dev)))
    save_json(CACHE / f'points_train_dev{args.dev_games}.json', train)

    if args.with_extra:
        extra = load_games('extra')
        train_extra = build_points(extra, 0, min(args.with_extra, len(extra)))
        save_json(CACHE / f'points_train_extra{args.with_extra}.json', train_extra)

    d = json.load(open(ROOT / 'results/05_decision/dgi_points.json', encoding='utf-8'))
    save_json(CACHE / 'points_gate.json', d['gate'])
    save_json(CACHE / 'points_eval.json', d['eval'])

    from collections import Counter
    for name, pts in [('train', train), ('gate', d['gate']), ('eval', d['eval'])]:
        print(name, len(pts), Counter(p['kind'] for p in pts),
              'unique game-cut', len({(p['gi'], p['cut']) for p in pts}))


if __name__ == '__main__':
    main()
