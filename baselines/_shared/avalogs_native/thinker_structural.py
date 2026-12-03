"""Thinker-style structural identity head for AvalonLogs (belief-only proxy).

The official Thinker (arXiv:2402.02330) is Listener -> Thinker -> identity head
with speech features.  AvalonLogs has **zero speech events**, so the Listener
branch cannot be instantiated: this adapter keeps Thinker's per-player / all-
player / identity-head structure and feeds it structural public features only
(proposal, party vote, quest) plus public rule factors.  It is a proxy, not an
official Thinker reproduction (no official weights / training code exist).

Protocol: xgame.logs_main split (455 held-out test games from 2,277); config and
calibration chosen on a 300-game dev subset of the 1,822-game pool; test is
touched once.  World score = shrink * sum_j log p(role_j) + rule_w * off
+ quest_w * off_quest.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import baselines._shared.avalogs_native.common as common  # noqa: E402
import method.belief.xgame as xgame  # noqa: E402

DEVICE = 'cpu'


class MLP(nn.Module):
    def __init__(self, dims, dropout=0.1):
        super().__init__()
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class StructuralThinker(nn.Module):
    """Thinker per-player + all-player + identity head, structural inputs only."""

    def __init__(self, d_state, d_social, d_global, n_roles, hidden=128, dropout=0.1):
        super().__init__()
        self.player = MLP([d_state + d_social, hidden, hidden], dropout)
        self.glob = MLP([2 * hidden + d_global, hidden, hidden], dropout)
        self.identity = MLP([2 * hidden, max(16, hidden // 2), n_roles], dropout)
        self.n_roles = n_roles

    def forward(self, batch):
        e = self.player(torch.cat([batch['X_state'], batch['X_social']], -1))
        pooled = torch.cat([e.mean(1), e.amax(1)], -1)
        gvec = self.glob(torch.cat([pooled, batch['X_global']], -1))
        return self.identity(torch.cat([e, gvec.unsqueeze(1).expand(-1, e.shape[1], -1)], -1))

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def build_game(g, prepared):
    """Structural cumulative features for one game, aligned to release points."""
    n = int(g['n'])
    # social dims: nominate_out, nominate_in, co_party, co_fail, co_succ,
    #             agree, disagree, vote_with_majority, vote_against_majority
    social = np.zeros((n, 9), dtype=np.float64)
    out_soc, out_global = [], []
    meta = {'proposal': 0, 'party_vote': 0, 'quest': 0}
    for e in g['events']:
        k = e['kind']
        if k == 'proposal':
            meta['proposal'] += 1
            lead = int(e['seat']) if e.get('seat') else None
            members = [int(m) for m in (e.get('members') or [])]
            for m in members:
                if lead:
                    social[lead - 1, 0] += 1
                    social[m - 1, 1] += 1
        elif k == 'party_vote':
            meta['party_vote'] += 1
            votes = {int(s): bool(v) for s, v in (e.get('votes') or {}).items()}
            if votes:
                yes = sum(votes.values())
                majority_yes = yes * 2 > len(votes)
                for s, v in votes.items():
                    social[s - 1, 7 if v == majority_yes else 8] += 1
            for (a, va), (b, vb) in itertools.combinations(sorted(votes.items()), 2):
                social[a - 1, 5 if va == vb else 6] += 1
                social[b - 1, 5 if va == vb else 6] += 1
            if yes * 2 > len(votes):
                members = [int(m) for m in (e.get('members') or [])]
                for m in members:
                    social[m - 1, 2] += 1
        elif k == 'quest':
            meta['quest'] += 1
            members = [int(m) for m in (e.get('members') or [])]
            idx = 3 if e.get('failed') else 4
            for a, b in itertools.combinations(members, 2):
                social[a - 1, idx] += 1
                social[b - 1, idx] += 1
        if e.get('release'):
            out_soc.append(np.log1p(social).copy())
            out_global.append([meta['proposal'], meta['party_vote'], meta['quest'],
                               float(e.get('round', 0))])
    soc = np.stack(out_soc).astype(np.float32)
    glob_raw = np.asarray(out_global, dtype=np.float32)
    T = len(glob_raw)
    max_round = max(1.0, float(glob_raw[:, 3].max()))
    max_event = max(1.0, float(glob_raw[:, :3].max()))
    gfeat = np.zeros((T, 8), dtype=np.float32)
    gfeat[:, 0] = glob_raw[:, 3] / max_round
    gfeat[:, 1] = np.arange(T) / max(1, T - 1)
    gfeat[:, 2] = glob_raw[:, 0] / max_event
    gfeat[:, 3] = glob_raw[:, 1] / max_event
    gfeat[:, 4] = glob_raw[:, 2] / max_event
    gfeat[:, 5] = n / 6.0
    # cumulative number of failed quests, normalised
    fail_aligned, cur = [], 0.0
    for e in g['events']:
        if e['kind'] == 'quest':
            cur += float(bool(e.get('failed')))
        if e.get('release'):
            fail_aligned.append(cur)
    gfeat[:, 6] = np.asarray(fail_aligned) / max(1.0, max_round)
    gfeat[:, 7] = soc[:, 2].mean(1)  # mean cumulative approved-party exposure
    y = np.array([g['role_set'].index(g['roles'][str(s)]) for s in range(1, n + 1)], dtype=np.int64)
    return {
        'i': prepared['i'],
        'g': g,
        'n': n,
        'R': len(g['role_set']),
        'X_state': torch.tensor(prepared['U'], dtype=torch.float32),
        'X_social': torch.tensor(soc, dtype=torch.float32),
        'X_global': torch.tensor(gfeat, dtype=torch.float32),
        'W': prepared['W'].cpu(),
        'off': prepared['off'].cpu(),
        'off_quest': prepared['off_quest'].cpu(),
        't': int(prepared['t']),
        'round': np.asarray(prepared['round']),
        'y': torch.tensor(y, dtype=torch.long),
        'game_id': g['game_id'],
    }


def stack(games):
    return {
        'X_state': torch.cat([d['X_state'] for d in games], 0),
        'X_social': torch.cat([d['X_social'] for d in games], 0),
        'X_global': torch.cat([d['X_global'] for d in games], 0),
        'y': torch.cat([d['y'].unsqueeze(0).repeat(len(d['X_state']), 1) for d in games], 0),
    }


def standardizer(games):
    st = {}
    for key in ('X_state', 'X_social'):
        X = torch.cat([d[key] for d in games], 0).reshape(-1, games[0][key].shape[-1]).numpy()
        mu = X.mean(0).astype(np.float32)
        sd = X.std(0).astype(np.float32)
        sd[sd < 1e-6] = 1.0
        st[key] = (mu, sd)
    return st


def normalize(games, st):
    out = []
    for d in games:
        dd = dict(d)
        for key, (mu, sd) in st.items():
            dd[key] = (d[key].numpy() - mu) / sd
            dd[key] = torch.tensor(dd[key], dtype=torch.float32)
        out.append(dd)
    return out


def train_model(train, config, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    R = train[0]['R']
    model = StructuralThinker(train[0]['X_state'].shape[-1], train[0]['X_social'].shape[-1],
                              train[0]['X_global'].shape[-1], R,
                              hidden=config['hidden'], dropout=config['dropout'])
    opt = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    batch = stack(train)
    n = batch['y'].numel()
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        opt.zero_grad()
        logits = model(batch)
        loss = F.cross_entropy(logits.reshape(-1, R), batch['y'].reshape(-1), reduction='mean')
        loss.backward()
        opt.step()
        if epoch % 10 == 0 or epoch == config['epochs']:
            print(f'      epoch {epoch}/{config["epochs"]} loss {loss.item():.4f}', flush=True)
    model.eval()
    return model


@torch.no_grad()
def seat_logsum(model, d):
    """(T, Wn) = sum_j log p_j(w_j) for all legal worlds."""
    logits = model({'X_state': d['X_state'], 'X_social': d['X_social'], 'X_global': d['X_global']})
    logp = torch.log_softmax(logits, -1)                          # (T,n,R)
    W = d['W']                                                     # (Wn,n)
    T, n, _ = logp.shape
    Wn = W.shape[0]
    gathered = torch.gather(logp.unsqueeze(1).expand(-1, Wn, -1, -1), 3,
                            W.unsqueeze(0).unsqueeze(-1).expand(T, -1, -1, -1)).squeeze(-1)
    return gathered.sum(-1)


def calibrated_score(d, ls, cal):
    return cal['shrink'] * ls + cal['rule_weight'] * d['off'] + cal['quest_weight'] * d['off_quest']


def score_rig(d, score):
    post = torch.softmax(score, -1)
    r = 1 + torch.log(post[:, d['t']].clamp_min(1e-12)) / math.log(len(d['W']))
    return float(r.mean())


def tune_calibration(items, grid):
    """items: list of dicts with ls/off/off_quest/t/W.  Returns (best_cal, dev_rig)."""
    best = (-1e9, None)
    for sh in grid['shrink']:
        for qw in grid['quest']:
            for rw in grid['rule']:
                cal = {'shrink': sh, 'quest_weight': qw, 'rule_weight': rw}
                vals = [score_rig(d, calibrated_score(d, d['ls'], cal)) for d in items]
                v = float(np.mean(vals))
                if v > best[0]:
                    best = (v, cal)
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'result_thinker.json'))
    ap.add_argument('--save-posts', default=str(HERE / 'world_thinker.npz'))
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--n-dev', type=int, default=300)
    ap.add_argument('--seeds', default='0,1,2')
    args = ap.parse_args()

    t0 = time.time()
    games, data = common.load_prepared()
    common.attach_factors(data)
    test_idx, pool_idx = common.split_indices(len(data))
    dev_idx = common.dev_indices(pool_idx, args.n_dev)
    dev_set = set(dev_idx)
    fit_idx = [i for i in pool_idx if i not in dev_set]
    print(f'games {len(games)} test {len(test_idx)} pool {len(pool_idx)} dev {len(dev_idx)} fit {len(fit_idx)}', flush=True)

    D = [build_game(g, d) for g, d in zip(games, data)]
    print(f'features built {time.time() - t0:.1f}s dims state={D[0]["X_state"].shape[-1]} '
          f'social={D[0]["X_social"].shape[-1]} global={D[0]["X_global"].shape[-1]}', flush=True)

    configs = [
        dict(hidden=64, dropout=0.1, lr=1e-3, weight_decay=1e-4),
        dict(hidden=128, dropout=0.1, lr=1e-3, weight_decay=1e-4),
        dict(hidden=128, dropout=0.2, lr=3e-4, weight_decay=1e-3),
        dict(hidden=256, dropout=0.2, lr=1e-3, weight_decay=1e-4),
    ]
    cal_grid = dict(shrink=(0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0),
                    quest=(0.0, 0.05, 0.1, 0.2, 0.35),
                    rule=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0))

    # --- config selection on the dev subset, trained on the remaining pool ---
    fit_norm_games = normalize([D[i] for i in fit_idx], standardizer([D[i] for i in fit_idx]))
    st_fit = standardizer([D[i] for i in fit_idx])
    dev_norm = normalize([D[i] for i in dev_idx], st_fit)
    fit_norm = normalize([D[i] for i in fit_idx], st_fit)
    dev_items = []
    selection = []
    for ci, cfg in enumerate(configs):
        cfg = dict(cfg, epochs=args.epochs)
        print(f'  config {ci}: {cfg}', flush=True)
        model = train_model(fit_norm, cfg, seed=ci)
        with torch.no_grad():
            for i, d in zip(dev_idx, dev_norm):
                dd = dict(d)
                dd['ls'] = seat_logsum(model, d)
                dev_items.append(dd)
        cal, rig = tune_calibration(dev_items, cal_grid)
        selection.append({'config_idx': ci, 'config': cfg, 'calibration': cal, 'dev_rig': rig,
                          'params': model.param_count()})
        print(f'    dev rig {rig:.4f} cal {cal}', flush=True)
        dev_items = []  # only keep current config's items
    best = max(selection, key=lambda x: x['dev_rig'])
    print(f'best config {best["config_idx"]} dev_rig={best["dev_rig"]:.4f}', flush=True)

    # --- final training on the whole pool; average seeds ---
    st = standardizer([D[i] for i in pool_idx])
    pool_norm = normalize([D[i] for i in pool_idx], st)
    test_norm = normalize([D[i] for i in test_idx], st)
    cfg = dict(best['config'])
    posts = []
    for seed in [int(s) for s in args.seeds.split(',')]:
        print(f'  final seed {seed}', flush=True)
        model = train_model(pool_norm, cfg, seed=seed)
        with torch.no_grad():
            p = []
            for d in test_norm:
                ls = seat_logsum(model, d)
                p.append(torch.softmax(calibrated_score(d, ls, best['calibration']), -1))
        posts.append(p)
    ensemble = [torch.stack([posts[s][i] for s in range(len(posts))], 0).mean(0)
                for i in range(len(test_idx))]

    test_data = [data[i] for i in test_idx]
    posts_dict = {d['i']: ensemble[k] for k, d in enumerate(test_data)}
    metrics = common.post_metrics(test_data, posts_dict)
    baselines = {
        'uniform': common.post_metrics(test_data, {d['i']: common.uniform_post(d) for d in test_data}),
        'csp_strict': common.post_metrics(test_data, {d['i']: common.csp_post(d) for d in test_data}),
        'csp_paper_weights': common.post_metrics(test_data, {d['i']: common.csp_post(d, paper=True) for d in test_data}),
    }
    res = {
        'method': 'Thinker-native-belief-structural-proxy',
        'dataset': 'avalonlogs',
        'split': 'logs_main seed0 20% test (455 games)',
        'n_games': len(games), 'n_test': len(test_data), 'n_pool': len(pool_idx), 'n_dev': len(dev_idx),
        'config_selection': selection,
        'best': {'config': cfg, 'calibration': best['calibration'], 'dev_rig': best['dev_rig']},
        'metrics': common.summarize(metrics),
        'baselines': {k: common.summarize(v) for k, v in baselines.items()},
        'boot_vs_csp_strict': common.pair_boot(metrics, baselines['csp_strict']),
        'runtime_sec': time.time() - t0,
    }
    pathlib.Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')

    # save world posteriors for test games (order = test_idx order)
    payload, offsets = {}, [0]
    for d in test_data:
        pp = posts_dict[d['i']].numpy().astype(np.float32)
        payload[f'p_{d["i"]}'] = pp
        offsets.append(offsets[-1] + len(pp))
    np.savez_compressed(args.save_posts, offsets=np.asarray(offsets, np.int32),
                        game_idx=np.asarray(test_idx, np.int32),
                        round=np.concatenate([np.asarray(d['round'], np.int32) for d in test_data]),
                        **payload)
    print('TEST', json.dumps(res['metrics'], indent=1), flush=True)
    print('CSP ', json.dumps(res['baselines']['csp_strict'], indent=1), flush=True)


if __name__ == '__main__':
    main()
