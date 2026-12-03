"""Shared data / evaluation utilities for the AvalonLogs native-role belief adapters.

AvalonLogs (WhoaWhoa, 2022) contains 2,277 six-player games with *no speech*.
Public events are only proposals, party votes and quest outcomes.  Every adapter
in this directory therefore uses structural features / public rule factors /
a role predictor over the structural log; no speech is fabricated.

Split protocol: exactly `xgame.logs_main` (seed 0, first 20% permutation =
455 test games, remaining 1,822 pool games).  Metrics: `xgame.evaluate`
(RIG = 1 - NLL_world / ln 360; round marginal / MAP; final MAP).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import method.belief.xgame as xgame  # noqa: E402

DATASET = 'avalonlogs'
N_WORLDS = 360


def load_games():
    path = ROOT / 'data/xgame_avalonlogs.jsonl'
    return [json.loads(line) for line in open(path, encoding='utf-8')]


def load_prepared():
    games = load_games()
    data = xgame.prepare(games, DATASET, use_acts=False)
    return games, data


def split_indices(n_games: int):
    """Reproduce xgame.logs_main: seed-0 permutation, first n//5 games are test."""
    perm = np.random.default_rng(0).permutation(n_games)
    k = n_games // 5
    return list(perm[:k]), list(perm[k:])


def dev_indices(pool_idx, n_dev=300, seed=12345):
    """Deterministic dev subset of the pool used only for adapter calibration."""
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(pool_idx))[:n_dev]
    return sorted(int(pool_idx[i]) for i in pick)


def quest_loglik(g, W, p=0.6):
    """Public quest-outcome likelihood as a function of the world.

    Each evil member independently plays a fail card with probability p=0.6
    (fixed a priori).  For a failed quest with f reported fail cards the
    likelihood is P(Binomial(k, p) >= f); for a success it is (1-p)^k.
    This is a public rule factor, not an identity label.
    """
    ev = xgame.is_evil(W, DATASET)
    s = torch.zeros(len(W))
    out = []
    for e in g['events']:
        if e['kind'] == 'quest' and e.get('members'):
            k = ev[:, [m - 1 for m in e['members']]].sum(1).float()
            if e['failed']:
                f = int(e.get('fails') or 1)
                # P(Bin(k, p) >= f), computed as 1 - P(Bin(k,p) <= f-1)
                cdf = torch.zeros_like(k)
                for i in range(0, f):
                    # C(k,i) p^i (1-p)^(k-i); k <= 6 so a direct loop is fine
                    logc = (torch.lgamma(k + 1) - torch.lgamma(torch.tensor(float(i + 1)))
                            - torch.lgamma(k - i + 1))
                    cdf = cdf + torch.exp(logc + i * math.log(p) + (k - i) * math.log(1 - p))
                prob = (1 - cdf).clamp_min(1e-9)
            else:
                prob = ((1 - p) ** k).clamp_min(1e-9)
            s = s + torch.log(prob)
        if e.get('release'):
            out.append(s.clone())
    return torch.stack(out)


def attach_factors(data):
    """Attach the fixed public quest likelihood used by all structural adapters."""
    for d in data:
        d['off_quest'] = quest_loglik(d['g'], d['W'])
    return data


def post_metrics(data, posts):
    """posts: dict i -> (T, Wn) tensor.  data: full prepared list, in canonical order."""
    return xgame.evaluate(lambda d: posts[d['i']], data, len(data[0]['g']['role_set']))


def uniform_post(d):
    return torch.full((len(d['U']), len(d['W'])), 1.0 / len(d['W']))


def csp_post(d, paper=False):
    return xgame.csp_post(d, DATASET, {}, paper=paper)


def summarize(ev):
    keys = ('rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc',
            'game_map_acc', 'final_map_acc', 'rounds', 'games')
    return {k: ev[k] for k in keys}


def pair_boot(a, b, n=2000, seed=0):
    return xgame.boot(a['per_game'], b['per_game'], n=n, seed=seed)


def evaluate_selection(data, idx, post_of, R=5, chunk=200):
    """Evaluate a subset without materializing every posterior at once.

    xgame.evaluate needs a post_of callable; we pass a dict for the subset.
    """
    subset = [data[i] for i in idx]
    posts = {d['i']: post_of(d) for d in subset}
    return xgame.evaluate(lambda d: posts[d['i']], subset, R)
