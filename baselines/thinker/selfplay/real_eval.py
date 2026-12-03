"""Evaluation of ThinkerRL models on the real-corpus decision points (Track B protocol).

Seat scores come from the original action head restricted to the candidate seats, exactly as in
baselines/thinker/werewolf/run_thinker.py; the wolf model scores `kill` points and the good model
all other kinds.  Temperature per kind is tuned on gate only.
"""
from __future__ import annotations

import numpy as np
import torch

from baselines.thinker.werewolf.run_thinker import apply_temp, tune_temperatures
from baselines.thinker.werewolf.thinker_common import evaluate
from baselines.thinker.selfplay.model import _masked

KIND_WOLF = 3


def _batch(arrays, ids):
    T = torch.from_numpy
    return {'speech': T(arrays['speech'][ids].astype(np.float32)), 'mask': T(arrays['mask'][ids].astype(np.float32)),
            'state': T(arrays['state'][ids].astype(np.float32)), 'gfeat': T(arrays['gfeat'][ids]),
            'stats': T(arrays['stats'][ids]), 'kind': T(arrays['kind_id'][ids].astype(np.int64)),
            'tmask': T(arrays['target_mask'][ids].astype(np.float32)),
            'actor': T(arrays['actor'][ids].astype(np.int64)), 'roles': T(arrays['roles'][ids].astype(np.int64))}


@torch.no_grad()
def predict(models, arrays, batch=256):
    """models: {'wolf': ThinkerRL, 'good': ThinkerRL}.  Returns list of candidate prob vectors."""
    n = len(arrays['label'])
    preds = [None] * n
    kind = arrays['kind_id']
    for fac, mask in (('wolf', kind == KIND_WOLF), ('good', kind != KIND_WOLF)):
        m = models[fac].eval()
        idx = np.flatnonzero(mask)
        for s in range(0, len(idx), batch):
            ids = idx[s:s + batch]
            b = _batch(arrays, ids)
            out = m.forward_ext(b)
            cm = torch.from_numpy(arrays['cand_mask'][ids].astype(np.float32))
            pr = torch.softmax(_masked(out['scores'], cm), -1).numpy()
            for row, j in zip(pr, ids):
                cand = np.flatnonzero(arrays['cand_mask'][j])
                preds[j] = row[cand] / row[cand].sum()
    return preds


def score(metrics):
    return metrics['hit'] - 0.05 * metrics['target_nll']
