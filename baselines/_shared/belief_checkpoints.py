"""Checkpoints for Track-A (streaming belief) of LLM-based baselines on FanLang-9.

LLM baselines (DVM Predictor, MARBO state reconstruction) are too expensive to query at every release
point (23.8 per game). They are queried at a fixed set of public checkpoints per game, and the latest
checkpoint's belief is carried forward to later release points (never to earlier ones, so no future
information is used):

  * the last release event before each vote round (end of that round's discussion), and
  * every night report, vote result, self-destruct and hunter shot.

    python -m baselines._shared.belief_checkpoints          # writes results/09_baselines/track_a/points_*.json
"""
import json, pathlib
from baselines.dvm.werewolf.dvm_common import load_games, vote_rounds

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/09_baselines/track_a'
KINDS = ('night_report', 'vote', 'hunter_shot', 'self_destruct')


def game_cuts(g):
    ev = g['events']
    rel = [i for i, e in enumerate(ev) if e['release']]
    cuts = {i for i in rel if ev[i]['kind'] in KINDS}
    for v in vote_rounds(g):
        if v['r0'] >= 1:
            cuts.add(rel[v['r0'] - 1])
    return sorted(cuts)


def points(games, lo, hi):
    return [{'gi': gi, 'cut': c} for gi in range(lo, hi) for c in game_cuts(games[gi])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    conf, dev = load_games('conf'), load_games('dev')
    spec = {'conf300': (conf, 0, 300), 'dev100': (dev, 0, 100)}
    for name, (games, lo, hi) in spec.items():
        pts = points(games, lo, hi)
        (OUT / f'points_{name}.json').write_text(json.dumps(pts), encoding='utf-8')
        print(name, len(pts), 'checkpoints', round(len(pts) / (hi - lo), 2), 'per game')


if __name__ == '__main__':
    main()
