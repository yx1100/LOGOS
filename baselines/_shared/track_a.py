"""Streaming world belief (Track A) from sparse per-seat role beliefs.

A method that can only be queried at checkpoints supplies p[gi][cut] = (9, 5) role probabilities.
Release point t of game gi uses the latest checkpoint with event index <= t's event (no look-ahead);
before the first checkpoint the belief is the uniform legal-world prior.

    log score(w) = gamma * sum_seat log p[seat, w[seat]]     over the 10,080 quota-legal worlds

(product of per-seat marginals, normalised on the legal worlds by the evaluator). gamma and the label
smoothing are calibrated on dev games only.
"""
import numpy as np

import baselines._shared.common as common

W = common.WORLDS                                   # (10080, 9)
SEAT = np.arange(9)[None, :]


def world_logscore(p, gamma=1.0):
    return gamma * np.log(np.clip(p, 1e-6, None))[SEAT, W].sum(1)


def release_map(games):
    """For each release point (common.iter_release_points order): (gi, event index)."""
    return [(gi, ei) for gi, _, ei in common.iter_release_points(games)]


def assign(games, beliefs):
    """-> list over release points of the chosen checkpoint key (gi, cut) or None."""
    out, cache = [], {}
    for gi, ei in release_map(games):
        if gi not in cache:
            cache[gi] = sorted(beliefs.get(gi, {}))
        cuts = cache[gi]
        k = None
        for c in cuts:
            if c <= ei:
                k = c
            else:
                break
        out.append(None if k is None else (gi, k))
    return out


def dense_scores(games, beliefs, gamma=1.0, smooth_fn=None):
    """beliefs[gi][cut] = (9,5) probabilities -> (N_points, 10080) float32 log-scores."""
    keys = assign(games, beliefs)
    memo, rows = {}, []
    zero = np.zeros(len(W), np.float32)
    for k in keys:
        if k is None:
            rows.append(zero); continue
        if k not in memo:
            memo[k] = world_logscore(beliefs[k[0]][k[1]], gamma).astype(np.float32)
        rows.append(memo[k])
    return np.stack(rows)


def rig_fast(games, beliefs, gamma):
    """Mean world RIG over all release points without materialising the full matrix."""
    keys = assign(games, beliefs)
    idx = common.build_index(games)
    truth_world = np.array([common.WORLD_INDEX[tuple(t)] for t in idx[:, 2:].tolist()])
    nll_cache, nlls = {}, []
    for k, tw in zip(keys, truth_world):
        if k is None:
            nlls.append(common.PRIOR_JOINT); continue
        if k not in nll_cache:
            s = world_logscore(beliefs[k[0]][k[1]], gamma)
            nll_cache[k] = (s.max() + np.log(np.exp(s - s.max()).sum()), s)
        lse, s = nll_cache[k]
        nlls.append(lse - s[tw])
    return float(1 - np.mean(nlls) / common.PRIOR_JOINT)
