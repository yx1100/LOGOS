"""Control for the BC-cross-entropy regulariser: continue behaviour cloning of the good model on the same
corpus records, with no reinforcement learning, and track the gate score.

Usage: python -m baselines.thinker.selfplay.bc_drift_control --lr 1e-4
"""
import argparse
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as Fn

from baselines.thinker.selfplay.model import dist_terms, new_model
from baselines.thinker.selfplay.real_eval import predict
from baselines.thinker.selfplay.updater import bc_for
from baselines.thinker.werewolf.build_features import get_points
from baselines.thinker.werewolf.thinker_common import evaluate

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--steps', type=int, default=800)
    a = ap.parse_args()
    torch.set_num_threads(6)
    gate = dict(np.load(HERE.parent / 'werewolf' / 'cache' / 'gate_rule.npz'))
    gp, gg = get_points('gate')
    i0, i1, st = bc_for('legacy')['good']
    models = {}
    for f in ('wolf', 'good'):
        m = new_model(256, 256, 0.0, 'ones')
        m.load_state_dict(torch.load(HERE / 'cache' / f'init_legacy_{f}.pt'))
        models[f] = m.eval()
    m = models['good']
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    rng = np.random.default_rng(0)
    rows = []

    def ev(step):
        r = evaluate(predict(models, gate), gp, gg)
        rows.append({'step': step, 'gate_hit': r['hit'], 'gate_target_nll': r['target_nll']})
        print(rows[-1], flush=True)
    ev(0)
    for step in range(1, a.steps + 1):
        idx = np.concatenate([i0[rng.integers(len(i0), size=128)], i1[rng.integers(len(i1), size=128)]])
        b = st.collate(idx)
        out = m.forward_ext(b)
        lp, _ = dist_terms(out, b, False)
        loss = -lp.mean() + 0.5 * Fn.cross_entropy(out['logits_id'].reshape(-1, 5), b['roles'].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5)
        opt.step()
        if step % 200 == 0:
            ev(step)
    json.dump({'lr': a.lr, 'rows': rows}, open(HERE / 'bc_drift_control.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
