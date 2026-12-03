"""CSP4SDG (AAAI 2026) adapted to the 9-player Werewolf benchmark.

Official code: baselines/csp4sdg/official (Nortrom1213/CSP4SDG).
The official SDGModel is a generic constraint/potential model over a finite
role assignment space.  This adapter builds Werewolf constraints from the
same public event stream and the same speech-act parse used by SLB, then
evaluates the joint posterior over the 10,080 quota-legal worlds.

Constraint mapping (mirrors official add_evidence/add_assertion/add_hypothesis):
  hard evidence      self-destruct seat is a werewolf
  assertion (x A)    role claim: if speaker good, speaker has claimed role
                     check wolf/good: if speaker good, target is wolf/good
                     save: if speaker good, target is not wolf
  hypothesis (+ w)   accuse: if speaker good, target is wolf
                     defend: if speaker good, target is not wolf
                     vote: if speaker good, target is wolf
All constraints are cumulative up to each release point.  We tune A_base and
the three hypothesis weights on the development split by RIG_joint.

Usage:
  python -m baselines.csp4sdg.csp4sdg_werewolf tune
  python -m baselines.csp4sdg.csp4sdg_werewolf eval --split conf --games 300 --param ...
"""
import argparse
import json
import math
import multiprocessing as mp
import pathlib
import sys
import time
import itertools
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'baselines'))
import baselines._shared.common as common

ROLE_ID = common.ROLE_ID
GOOD = np.array([False, True, True, True, True])   # werewolf is evil


def world_arrays():
    W = common.WORLDS
    good = GOOD[W]                                  # (10080, 9) True if seat is good
    return W, good


W, GOOD_SEAT = world_arrays()


def _parse_act(act, speaker):
    """Return (kind, target, result) with speaker 1-based, target 1-based or None."""
    if not (isinstance(act, list) and len(act) == 3):
        return None
    kind, target, result = act
    if kind == 'claim':
        return ('claim', None, result)
    if kind not in ('check', 'save', 'accuse', 'defend', 'vote'):
        return None
    if target is None:
        return None
    try:
        target = int(target)
    except (TypeError, ValueError):
        return None
    if not 1 <= target <= 9 or target == speaker:
        return None
    return (kind, target, result)


def game_scores(g, acts, A_base=10000.0, w_accuse=1.0, w_defend=1.0, w_vote=0.2,
                dedupe=True):
    """Return (n_release, 10080) log scores for one game."""
    n = len(W)
    ok = np.ones(n, bool)
    m = np.zeros(n, np.int64)
    s = np.zeros(n, np.float64)
    out = []
    seen = set()

    def add_assert(speaker, pred):
        # official: (not good(speaker)) or pred
        m[:] += (~GOOD_SEAT[:, speaker - 1]) | pred

    def add_hypo(speaker, pred, weight):
        s[:] += weight * ((~GOOD_SEAT[:, speaker - 1]) | pred)

    for i, e in enumerate(g['events']):
        if e['kind'] == 'self_destruct' and e['seat']:
            ok &= W[:, int(e['seat']) - 1] == 0
        if e['kind'] == 'speech' and e['seat']:
            speaker = int(e['seat'])
            first_claim = True
            for act in acts.get((g['game_id'], i), []):
                pa = _parse_act(act, speaker)
                if pa is None:
                    continue
                kind, target, result = pa
                if kind == 'claim':
                    if not first_claim:
                        continue
                    first_claim = False
                    key = ('claim', speaker, result)
                    if dedupe and key in seen:
                        continue
                    seen.add(key)
                    role = str(result).lower()
                    if role not in ('seer', 'witch', 'hunter', 'villager', 'werewolf'):
                        continue
                    # A public claim of being a werewolf is overwhelmingly noise /
                    # joke in this corpus; do not use it as a hard assertion.
                    if role == 'werewolf':
                        continue
                    rid = ROLE_ID[role.capitalize()]
                    add_assert(speaker, W[:, speaker - 1] == rid)
                elif kind == 'check':
                    key = ('check', speaker, target, result)
                    if dedupe and key in seen:
                        continue
                    seen.add(key)
                    pred = (W[:, target - 1] == 0) if result == 'wolf' else (W[:, target - 1] != 0)
                    add_assert(speaker, pred)
                elif kind == 'save':
                    key = ('save', speaker, target)
                    if dedupe and key in seen:
                        continue
                    seen.add(key)
                    add_assert(speaker, W[:, target - 1] != 0)
                elif kind == 'accuse':
                    key = ('accuse', speaker, target)
                    if dedupe and key in seen:
                        continue
                    seen.add(key)
                    add_hypo(speaker, W[:, target - 1] == 0, w_accuse)
                elif kind == 'defend':
                    key = ('defend', speaker, target)
                    if dedupe and key in seen:
                        continue
                    seen.add(key)
                    add_hypo(speaker, W[:, target - 1] != 0, w_defend)
                elif kind == 'vote':
                    key = ('vote', speaker, target)
                    if dedupe and key in seen:
                        continue
                    seen.add(key)
                    add_hypo(speaker, W[:, target - 1] == 0, w_vote)
        if e['release']:
            score = np.where(ok, m.astype(np.float64) * math.log(A_base) + np.log1p(s), -np.inf)
            out.append(score)
    return np.stack(out) if out else np.zeros((0, n), np.float32)


def run_split(split, params, games_limit=None, n_jobs=1):
    games = common.load_games(split)
    if games_limit:
        games = games[:games_limit]
    acts = common.load_acts(split)
    args = [(g, acts, *params) for g in games]
    if n_jobs > 1:
        with mp.Pool(n_jobs) as pool:
            scores = pool.starmap(game_scores, args)
    else:
        scores = [game_scores(*a) for a in args]
    return np.concatenate(scores), games


def evaluate(split, params, games_limit=None, n_jobs=1):
    scores, games = run_split(split, params, games_limit, n_jobs)
    metrics = common.eval_scores(scores, games, limit=games_limit)
    return scores, games, metrics


def tune():
    # Grid used to produce results/09_baselines/head_to_head/csp4sdg_werewolf_tune.json.
    grid = []
    for A in (3.0, 4.0, 5.0, 6.0, 8.0):
        for wa in (0.1, 0.2, 0.5):
            for wd in (0.5, 1.0):
                for wv in (0.1, 0.2, 0.5):
                    grid.append((A, wa, wd, wv))
    games = common.load_games('dev')
    acts = common.load_acts('dev')
    print(f'dev games {len(games)}, configs {len(grid)}', flush=True)
    results = []
    t0 = time.time()
    for params in grid:
        sc = [game_scores(g, acts, *params) for g in games]
        scores = np.concatenate(sc)
        m = common.eval_scores(scores, games)
        results.append({'params': params, 'rig': m['rig_joint'], 'brier': m['brier'],
                        'map_ria': m['map_ria'], 'vote_hit': m['vote_hit']})
        print(params, f"RIG {m['rig_joint']:.4f}  Brier {m['brier']:.3f}  MAP {m['map_ria']:.3f}  {time.time()-t0:.0f}s", flush=True)
    results.sort(key=lambda r: -r['rig'])
    out = {'grid': results, 'best': results[0]}
    path = ROOT / 'results/09_baselines/head_to_head/csp4sdg_werewolf_tune.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('BEST', results[0])
    return results[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tune', 'eval'])
    ap.add_argument('--split', default='conf')
    ap.add_argument('--games', type=int, default=None)
    ap.add_argument('--params', default=None, help='A,w_accuse,w_defend,w_vote')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'tune':
        return tune()
    params = tuple(float(x) for x in a.params.split(',')) if a.params else (6.0, 0.1, 0.5, 0.2)
    scores, games, metrics = evaluate(a.split, params, a.games, a.jobs)
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    if a.out:
        np.savez_compressed(a.out, scores=scores.astype(np.float32),
                            nll=common.nll_per_point(scores, games)[0],
                            game=common.build_index(games)[:, 0].astype(np.int64))
        pathlib.Path(a.out).with_suffix('.json').write_text(
            json.dumps({'params': params, **metrics}, ensure_ascii=False, indent=1), encoding='utf-8')
        print('saved', a.out)


if __name__ == '__main__':
    main()
