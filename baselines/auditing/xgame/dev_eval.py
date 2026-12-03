"""Development grid over Auditing native-role rule configs (not final protocol)."""
import argparse
import itertools
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'baselines'))
sys.path.insert(0, str(HERE))

import method.belief.xgame as xgame  # noqa: E402
import baselines.auditing.xgame.auditing_rules as ar  # noqa: E402


def load(dataset):
    games = [json.loads(l) for l in open(ROOT / f'data/xgame_{dataset}.jsonl', encoding='utf-8')]
    data = xgame.prepare(games, dataset, use_acts=dataset in ('avalon', 'mafia'))
    parsed = xgame.parsed_acts(dataset)
    return games, data, parsed


def beliefs_for(data, dataset, parsed, version, scale, native_scale):
    return [ar.belief_series(d['g'], dataset, parsed.get(d['g']['game_id'], {}), version,
                             scale, native_scale) for d in data]


def eval_config(data, beliefs, R, alpha, rule_weight, quest_weight, night_weight, quest_q=0.6):
    posts = []
    for d, b in zip(data, beliefs):
        posts.append(torch.tensor(ar.posterior(d, b, alpha, rule_weight, quest_weight,
                                               night_weight, quest_q)))
    return xgame.evaluate(lambda d: posts[d['i']], data, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['avalon', 'mafia', 'avalonlogs'])
    ap.add_argument('--version', default='v1')
    ap.add_argument('--scales', default='0.1,0.2,0.3,0.5,1.0')
    ap.add_argument('--natives', default='0.5,1.0')
    ap.add_argument('--alphas', default='0.5,1.0')
    ap.add_argument('--rules', default='0.0,0.5,1.0')
    ap.add_argument('--quests', default='0.0')
    ap.add_argument('--nights', default='0.0')
    ap.add_argument('--qs', default='0.6')
    a = ap.parse_args()
    games, data, parsed = load(a.dataset)
    R = len(games[0]['role_set'])
    best = None
    rows = []
    for scale in [float(x) for x in a.scales.split(',')]:
        for native in [float(x) for x in a.natives.split(',')]:
            bl = beliefs_for(data, a.dataset, parsed, a.version, scale, native)
            for alpha in [float(x) for x in a.alphas.split(',')]:
                for rw in [float(x) for x in a.rules.split(',')]:
                    for qw in [float(x) for x in a.quests.split(',')]:
                        for qq in [float(x) for x in a.qs.split(',')]:
                            for nw in [float(x) for x in a.nights.split(',')]:
                                m = eval_config(data, bl, R, alpha, rw, qw, nw, qq)
                                row = dict(scale=scale, native=native, alpha=alpha, rule=rw,
                                           quest=qw, night=nw, q=qq, rig=m['rig'],
                                           round_map=m['round_map_acc'], final=m['final_map_acc'],
                                           marg=m['round_marginal_acc'])
                                rows.append(row)
                                print(json.dumps(row), flush=True)
                                if best is None or m['rig'] > best['rig']:
                                    best = row
    print('BEST', json.dumps(best))


if __name__ == '__main__':
    main()
