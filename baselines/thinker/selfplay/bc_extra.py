"""Behaviour-clone the heads that the original BC checkpoint does not have (speech instruction,
antidote, poison-pass, wolf / god votes) from the real corpus, with the BC trunk, identity head and
action head frozen.  The resulting checkpoints are the 'BC' starting point of the self-play stage and,
because the frozen part is untouched, score exactly like the original BC checkpoint on the benchmark.

Usage: python -m baselines.thinker.selfplay.bc_extra --variant legacy
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from baselines.thinker.selfplay.config import VARIANTS, load_cfg
from baselines.thinker.selfplay.corpus import build_corpus_store, claim_acts
from baselines.thinker.selfplay.model import FrozenStore, dist_terms, load_bc
from baselines.thinker.werewolf.build_features import load_listener_acts
from baselines.thinker.werewolf.thinker_common import load_games

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / 'cache'


def make_stores(variant, n_train=None, seed=0):
    cfgv = VARIANTS[variant]
    cfg = load_cfg()
    sample = cfg['bc_sample']
    parts = []
    cnts = {}
    for split in ('dev', 'extra'):
        games = load_games(split)
        raw = load_listener_acts_split(split)
        feat = claim_acts(raw) if cfgv['claims'] else raw
        st, c = build_corpus_store(games, raw, feat, {int(k): int(v) for k, v in sample.items()}, seed=seed,
                                   claims=cfgv['claims'], fix_alive=cfgv['fix_alive'])
        parts.append(st)
        cnts[split] = c
    train = FrozenStore.merge(parts)
    conf = load_games('conf')
    raw = load_listener_acts_split('gate')
    feat = claim_acts(raw) if cfgv['claims'] else raw
    val, cv = build_corpus_store(conf, raw, feat, {int(k): int(v) // 4 for k, v in sample.items()}, seed=seed + 1,
                                 claims=cfgv['claims'], fix_alive=cfgv['fix_alive'], game_range=(300, 600))
    cnts['gate'] = cv
    return train, val, cnts


def load_listener_acts_split(split):
    return load_listener_acts(split, 'rule')


def train_heads(model, store, val, fac, cfg, use_claim, log):
    for n, p in model.named_parameters():
        p.requires_grad = n.split('.')[0] in ('sp_seat', 'sp_glob')
    model.eval()
    a = store.arr
    sel = np.flatnonzero((a['rtype'] > 0) & ((a['arole'] == 0) == (fac == 'wolf')))
    vsel = np.flatnonzero((val.arr['rtype'] > 0) & ((val.arr['arole'] == 0) == (fac == 'wolf')))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg['lr'])
    rng = np.random.default_rng(0)
    best, best_state = 1e9, None

    def val_loss():
        tot, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(vsel), 512):
                b = val.collate(vsel[s:s + 512])
                lp, _ = dist_terms(model.forward_ext(b), b, use_claim)
                tot += float(-lp.sum())
                n += len(lp)
        return tot / max(n, 1)
    for ep in range(1, cfg['epochs'] + 1):
        rng.shuffle(sel)
        tot, n = 0.0, 0
        for s in range(0, len(sel), cfg['batch']):
            b = store.collate(sel[s:s + cfg['batch']])
            lp, _ = dist_terms(model.forward_ext(b), b, use_claim)
            loss = -lp.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(lp)
            n += len(lp)
        vl = val_loss()
        log.append({'faction': fac, 'epoch': ep, 'train_nll': tot / n, 'gate_nll': vl})
        print(f'  {fac} ep{ep} train {tot / n:.4f} gate {vl:.4f}', flush=True)
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='legacy')
    a = ap.parse_args()
    cfgv = VARIANTS[a.variant]
    cfg = load_cfg()
    t0 = time.time()
    train, val, cnts = make_stores(a.variant)
    print('stores built', time.time() - t0, cnts, flush=True)
    log = []
    res = {}
    for fac in ('good', 'wolf'):
        m = load_bc(cfgv['bc_prefix'], fac, dist_mode=cfgv['dist_mode'])
        res[fac] = train_heads(m, train, val, fac, cfg['bc_extra'], cfgv['claims'], log)
        torch.save(m.state_dict(), CACHE / f'init_{a.variant}_{fac}.pt')
    json.dump({'variant': a.variant, 'counts': cnts, 'best_gate_nll': res, 'log': log},
              open(HERE / f'bc_extra_{a.variant}_report.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
