"""Common utilities for head-to-head baseline experiments.

All baselines emit a world-level score array (N, 10080) in the same order as
the release points in data/games.jsonl, so they can be compared with SLB on
identical points.  The main benchmark is FanLang-9: dev 600 + extra 584 for
tuning, confirmation 1,100 for evaluation.
"""
import itertools
import json
import pathlib
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
ROLES = ['Werewolf', 'Seer', 'Witch', 'Hunter', 'Villager']
ROLE_ID = {r: i for i, r in enumerate(ROLES)}
QUOTA = {'Werewolf': 3, 'Seer': 1, 'Witch': 1, 'Hunter': 1, 'Villager': 3}


def legal_worlds():
    out = []
    for wolves in itertools.combinations(range(9), 3):
        rest = [s for s in range(9) if s not in wolves]
        for seer, witch, hunter in itertools.permutations(rest, 3):
            w = np.full(9, 4, dtype=np.int64)
            w[list(wolves)] = 0
            w[seer], w[witch], w[hunter] = 1, 2, 3
            out.append(w)
    return np.array(out)


WORLDS = legal_worlds()
WORLD_INDEX = {tuple(w): i for i, w in enumerate(WORLDS.tolist())}
PRIOR_JOINT = float(np.log(len(WORLDS)))


def load_games(split):
    return [json.loads(l) for l in open(ROOT / 'data/games.jsonl', encoding='utf-8')
            if json.loads(l)['split'] == split]


def load_acts(split):
    out = {}
    path = ROOT / f'data/acts_raw_{split}.jsonl'
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if not r['failed']:
            out[(r['game_id'], r['event'])] = r['acts']
    return out


def iter_release_points(games):
    """Yield (game_index, release_index, event_index) in exactly the order of
    method/features/extract_features.py / fit_probe index: every release event, every game."""
    for gi, g in enumerate(games):
        t = 0
        for ei, e in enumerate(g['events']):
            if e['release']:
                yield gi, t, ei
                t += 1


def build_index(games):
    rows = []
    for gi, t, ei in iter_release_points(games):
        g = games[gi]
        rows.append((gi, t, *[ROLE_ID[g['roles'][str(s)]] for s in range(1, 10)]))
    return np.array(rows, dtype=np.int64)


def truth_of(games):
    return np.array([[ROLE_ID[g['roles'][str(s)]] for s in range(1, 10)] for g in games], dtype=np.int64)


def eval_scores(scores, games, limit=None, with_vote=True):
    """scores: (N, 10080) log-scores or probabilities; returns metrics dict.
    limit: only evaluate first `limit` games (points ordered by game)."""
    import sys
    sys.path.insert(0, str(ROOT))
    import method.evaluation.eval_c1 as eval_c1
    idx = build_index(games)
    if limit is not None:
        keep = idx[:, 0] < limit
        idx = idx[keep]
        scores = scores[keep]
    truth = idx[:, 2:].astype(int)
    sc = torch.tensor(np.asarray(scores, dtype=np.float32), device=eval_c1.DEV)
    m, hits, where = eval_c1.metrics(sc, truth, idx, games, int(idx[:, 0].max()) + 1 if len(idx) else 0)
    m['n_points'] = int(len(idx))
    m['n_games'] = int(len(np.unique(idx[:, 0]))) if len(idx) else 0
    # world NLL / RIG on the same points
    sc_np = np.asarray(scores, dtype=np.float64)
    true_idx = np.array([WORLD_INDEX[tuple(t)] for t in truth.tolist()])
    mx = sc_np.max(1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(sc_np - mx).sum(1))
    nll = float((lse - sc_np[np.arange(len(sc_np)), true_idx]).mean())
    m['nll_world'] = nll
    m['rig_joint'] = float(1 - nll / PRIOR_JOINT)
    return m


def nll_per_point(scores, games):
    idx = build_index(games)
    truth = idx[:, 2:].astype(int)
    true_idx = np.array([WORLD_INDEX[tuple(t)] for t in truth.tolist()])
    sc = np.asarray(scores, dtype=np.float64)
    # stable logsumexp
    mx = sc.max(1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(sc - mx).sum(1))
    nll = lse - sc[np.arange(len(sc)), true_idx]
    return nll, idx[:, 0].astype(np.int64)


def save_per_point(scores, games, path):
    nll, game = nll_per_point(scores, games)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, nll=nll, game=game)
    return nll, game


def paired_rig_diff(base_npz, other_npz):
    """base - other per-game RIG difference (positive = other better). Uses paired_rig.diff."""
    import sys
    sys.path.insert(0, str(ROOT))
    from method.evaluation.paired_rig import diff
    b, o = np.load(base_npz), np.load(other_npz)
    assert (b['game'] == o['game']).all(), 'point order mismatch'
    return diff(b['game'], b['nll'], o['nll'])
