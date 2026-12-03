"""Variant v2: repair the three feature / network defects of the original BC pipeline and retrain BC.

Repairs: per-seat alive/dead block of the player state, claim acts reaching the speech matrix,
per-sample relative-seat one-hot (instead of the batch-union / all-ones block).  Recipe otherwise as in
baselines/thinker/werewolf/train_thinker.py (hidden 256, id weight 0.5, dropout 0.1, lr 1e-3, wd 1e-4, batch 64,
30 epochs, checkpoint chosen on gate by hit - 0.05 NLL).

Usage: python -m baselines.thinker.selfplay.bcv2_train --seeds 0,1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as Fn

from baselines.thinker.selfplay.config import VARIANTS
from baselines.thinker.selfplay.corpus import claim_acts, orig_point_obs
from baselines.thinker.selfplay.model import _masked, new_model
from baselines.thinker.selfplay.obs import CorpusCtx
from baselines.thinker.selfplay.real_eval import KIND_WOLF, predict, score
from baselines.thinker.werewolf.build_features import get_points, load_listener_acts
from baselines.thinker.werewolf.thinker_common import KIND_ID, ROLE_ID, TARGET, evaluate

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / 'cache'


def build_arrays(split, variant='v2', listener='rule'):
    v = VARIANTS[variant]
    points, games = get_points(split)
    raw = load_listener_acts(split, listener)
    feat = claim_acts(raw) if v['claims'] else raw
    n = len(points)
    speech = np.zeros((n, 9, 10, 181), np.float16)
    mask = np.zeros((n, 9, 10), np.uint8)
    state = np.zeros((n, 9, 91), np.float16)
    gfeat = np.zeros((n, 11), np.float32)
    cand_mask = np.zeros((n, 9), np.uint8)
    stats = np.zeros((n, 9, 3), np.float32)
    kind_id = np.zeros(n, np.int8)
    actor = np.zeros(n, np.int8)
    label = np.zeros(n, np.int8)
    roles = np.zeros((n, 9), np.int8)
    tmask = np.zeros((n, 5), np.uint8)
    ctxs = {}
    for i, p in enumerate(points):
        g = games[p['gi']]
        ctx = ctxs.get(p['gi'])
        if ctx is None:
            ctxs.clear()
            ctx = ctxs[p['gi']] = CorpusCtx(g, feat, fix_alive=v['fix_alive'])
        f, m, s, gf, cm, st = orig_point_obs(ctx, g, p, v['fix_alive'])
        speech[i], mask[i], state[i], gfeat[i], cand_mask[i], stats[i] = f, m, s, gf, cm, st
        kind_id[i], actor[i], label[i] = KIND_ID[p['kind']], p['seat'] - 1, int(p['human']) - 1
        roles[i] = [ROLE_ID[g['roles'][str(s2)]] for s2 in range(1, 10)]
        tmask[i, TARGET[p['kind']]] = 1
    return dict(speech=speech, mask=mask, state=state, gfeat=gfeat, cand_mask=cand_mask, stats=stats,
                kind_id=kind_id, actor=actor, label=label, roles=roles, target_mask=tmask)


def batch_of(a, ids):
    T = torch.from_numpy
    return {'speech': T(a['speech'][ids].astype(np.float32)), 'mask': T(a['mask'][ids].astype(np.float32)),
            'state': T(a['state'][ids].astype(np.float32)), 'gfeat': T(a['gfeat'][ids]), 'stats': T(a['stats'][ids]),
            'kind': T(a['kind_id'][ids].astype(np.int64)), 'tmask': T(a['target_mask'][ids].astype(np.float32)),
            'actor': T(a['actor'][ids].astype(np.int64)), 'roles': T(a['roles'][ids].astype(np.int64))}


def train_faction(fac, train, gate, gate_pts, gate_games, seed, epochs, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = new_model(256, 256, 0.1, VARIANTS['v2']['dist_mode'])
    kind = train['kind_id']
    sel = np.flatnonzero(kind == KIND_WOLF) if fac == 'wolf' else np.flatnonzero(kind != KIND_WOLF)
    gsel = np.flatnonzero(gate['kind_id'] == KIND_WOLF) if fac == 'wolf' else np.flatnonzero(gate['kind_id'] != KIND_WOLF)
    sub_pts = [gate_pts[i] for i in gsel]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    best = None
    for ep in range(1, epochs + 1):
        m.train()
        rng.shuffle(sel)
        tl = []
        for s in range(0, len(sel), 64):
            ids = sel[s:s + 64]
            b = batch_of(train, ids)
            out = m.forward_ext(b)
            cm = torch.from_numpy(train['cand_mask'][ids].astype(np.float32))
            lp = torch.log_softmax(_masked(out['scores'], cm), -1)
            lab = torch.from_numpy(train['label'][ids].astype(np.int64))
            loss = -lp.gather(1, lab.unsqueeze(1)).mean() + 0.5 * Fn.cross_entropy(
                out['logits_id'].reshape(-1, 5), b['roles'].reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            tl.append(float(loss.detach()))
        m.eval()
        sub = {k: v[gsel] for k, v in gate.items()}
        preds = predict({'wolf': m, 'good': m}, sub)
        met = evaluate(preds, sub_pts, gate_games)
        sc = score(met)
        log.append({'faction': fac, 'seed': seed, 'epoch': ep, 'loss': float(np.mean(tl)), 'gate_hit': met['hit'],
                    'gate_nll': met['target_nll']})
        if best is None or sc > best['score']:
            best = {'score': sc, 'epoch': ep, 'state': {k: v.clone() for k, v in m.state_dict().items()},
                    'hit': met['hit'], 'nll': met['target_nll']}
        if ep % 5 == 0:
            print(f'  {fac} s{seed} ep{ep} loss {np.mean(tl):.4f} gate hit {met["hit"]:.4f} nll {met["target_nll"]:.4f}',
                  flush=True)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--listener', default='rule', choices=['rule', 'silver'])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    arrs = {}
    for split in ('dev', 'extra', 'gate', 'eval'):
        sfx = '' if a.listener == 'rule' else '_silver'
        p = CACHE / f'{split}_v2{sfx}.npz'
        if p.exists():
            arrs[split] = dict(np.load(p))
        else:
            arrs[split] = build_arrays(split, 'v2', a.listener)
            np.savez_compressed(p, **arrs[split])
        print(split, len(arrs[split]['label']), time.time() - t0, flush=True)
    train = {k: np.concatenate([arrs['dev'][k], arrs['extra'][k]]) for k in arrs['dev']}
    gate_pts, gate_games = get_points('gate')
    log, report = [], {}
    for fac in ('good', 'wolf'):
        cands = [train_faction(fac, train, arrs['gate'], gate_pts, gate_games, int(s), a.epochs, log)
                 for s in a.seeds.split(',')]
        best = max(cands, key=lambda c: c['score'])
        torch.save(best['state'], CACHE / f'bcv2{sfx}_{fac}.pt')
        report[fac] = {'epoch': best['epoch'], 'gate_hit': best['hit'], 'gate_nll': best['nll']}
        print(fac, report[fac], flush=True)
    json.dump({'report': report, 'log': log}, open(HERE / f'bcv2{sfx}_report.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
