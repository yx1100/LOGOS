"""DVM-style Decider for the FanLang-9 decision benchmark.

Architecture follows the paper's Decider description as closely as an offline
benchmark allows:
  * three embedding tables encode each public event's subject / verb / object,
  * a GRU pools the event sequence (the paper uses per-event embeddings; no
    sequence encoder is specified, we use a GRU as the adaptation),
  * game state G_t (day, alive/candidate masks, own role, private knowledge),
  * Predictor output P_t vectorised to a per-seat 5-role distribution,
  * one scalar WR_cons input (constant 1.0; controllability is not trained),
  * an action scorer over the 9 seats with an illegal-action mask (-1e9).

Training is supervised (SFT stage proxy).  PPO / decision-chain reward / the
win-rate-constrained reward are not implemented (no environment; no official
code).  Labels are either the human action (imitation) or the target-role
indicator (an offline proxy for the game reward).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from baselines.dvm.werewolf.dvm_common import KINDS, ROLE_ID, TARGET, evaluate, labels_to_probs

HERE = Path(__file__).resolve().parent
VERB = {'speech': 1, 'night_report': 2, 'vote': 3, 'hunter_shot': 4, 'self_destruct': 5}
N_GLOBAL = 5 + 1 + 9 + 9 + 5 + 9 + 9 + 9 + 9 + 2  # 67
N_SEAT = 12
EPS = 1e-9


def event_tokens(g, cut):
    toks = []
    for e in g['events'][:cut + 1]:
        if not e['release']:
            continue
        d = int(e.get('day') or 0)
        kind = e['kind']
        if kind == 'speech':
            toks.append((int(e['seat'] or 0), VERB['speech'], 0, d))
        elif kind == 'night_report':
            seats = [int(x) for x in re.findall(r'(\d+) 号', e.get('text', ''))] if '倒牌' in e.get('text', '') else []
            if seats:
                for s in seats:
                    toks.append((0, VERB['night_report'], s, d))
            else:
                toks.append((0, VERB['night_report'], 0, d))
        elif kind == 'vote':
            for v, t in e.get('pattern', {}).items():
                v, t = int(v), int(t)
                if 1 <= v <= 9 and 1 <= t <= 9:
                    toks.append((v, VERB['vote'], t, d))
        elif kind == 'hunter_shot':
            toks.append((0, VERB['hunter_shot'], int(e['seat'] or 0), d))
        elif kind == 'self_destruct':
            toks.append((int(e['seat'] or 0), VERB['self_destruct'], 0, d))
    return np.asarray(toks, dtype=np.int64) if toks else np.zeros((1, 4), dtype=np.int64)


def public_stats(g, cut):
    """Per-seat public activity: cumulative votes received, last-round votes
    received, speech count, vote count (all normalised to [0,1])."""
    recv_total = np.zeros(9, np.float32)
    recv_last = np.zeros(9, np.float32)
    speech_cnt = np.zeros(9, np.float32)
    vote_cnt = np.zeros(9, np.float32)
    for e in g['events'][:int(cut) + 1]:
        if not e['release']:
            continue
        if e['kind'] == 'speech' and e.get('seat'):
            speech_cnt[int(e['seat']) - 1] += 1
        elif e['kind'] == 'vote':
            last = np.zeros(9, np.float32)
            for v, t in e.get('pattern', {}).items():
                v, t = int(v), int(t)
                if 1 <= v <= 9:
                    vote_cnt[v - 1] += 1
                if 1 <= t <= 9:
                    last[t - 1] += 1
            recv_last = last
            recv_total += last
    out = []
    for arr in (recv_total, recv_last, speech_cnt, vote_cnt):
        m = float(arr.max())
        out.append(arr / m if m > 0 else arr)
    return np.stack(out)  # (4,9)


def seat_features(p, g):
    """Candidate-level features (9, N_SEAT): public activity plus what this
    decision seat privately knows about each player."""
    x = np.zeros((9, N_SEAT), dtype=np.float32)
    x[:, :4] = public_stats(g, int(p['cut'])).T
    alive = set(int(s) for s in p['alive'])
    cand = set(int(c) for c in p['cand'])
    for s in range(1, 10):
        x[s - 1, 4] = float(s in alive)
        x[s - 1, 5] = float(s in cand)
        x[s - 1, 6] = float(s == int(p['seat']))
        x[s - 1, 11] = (s - 5.0) / 4.0
    for s in p.get('mates', []):
        x[int(s) - 1, 7] = 1.0
    for t, wolf in p.get('checks', []):
        x[int(t) - 1, 8] = 1.0 if wolf else -1.0
    if p.get('saved'):
        x[int(p['saved']) - 1, 9] = 1.0
    if p.get('victim'):
        x[int(p['victim']) - 1, 10] = 1.0
    return x


def global_state(p, g):
    kind = KINDS.index(p['kind'])
    x = np.zeros(N_GLOBAL, dtype=np.float32)
    o = 0
    x[o + kind] = 1.0; o += 5
    x[o] = min(int(p['day']) / 5.0, 1.0); o += 1
    alive = set(int(s) for s in p['alive'])
    cand = set(int(c) for c in p['cand'])
    for s in range(1, 10):
        x[o + s - 1] = float(s in alive)
    o += 9
    for s in range(1, 10):
        x[o + s - 1] = float(s in cand)
    o += 9
    own = ROLE_ID[g['roles'][str(p['seat'])]]
    x[o + own] = 1.0; o += 5
    for s in p.get('mates', []):
        x[o + int(s) - 1] = 1.0
    o += 9
    for t, wolf in p.get('checks', []):
        x[o + int(t) - 1] = 1.0 if wolf else -1.0
    o += 9
    if p.get('saved'):
        x[o + int(p['saved']) - 1] = 1.0
    o += 9
    if p.get('victim'):
        x[o + int(p['victim']) - 1] = 1.0
    o += 9
    x[o] = len(cand) / 9.0
    x[o + 1] = len(alive) / 9.0
    return x


class DVMDecider(nn.Module):
    def __init__(self, global_dim=N_GLOBAL, hidden=64, emb=16, dropout=0.1, use_mlp=True):
        super().__init__()
        self.subj = nn.Embedding(10, emb)
        self.verb = nn.Embedding(8, emb)
        self.obj = nn.Embedding(10, emb)
        self.day = nn.Embedding(8, emb)
        self.gru = nn.GRU(4 * emb, hidden, batch_first=True)
        self.global_mlp = nn.Sequential(nn.Linear(global_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.seat_emb = nn.Embedding(9, 8)
        self.seat_mlp = nn.Sequential(nn.Linear(N_SEAT, 16), nn.ReLU())
        self.score = nn.Sequential(
            nn.Linear(2 * hidden + 5 + 1 + 8 + 16 + 1, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        # linear skip path: the paper's action decoder is a direct map from the
        # candidate encoding to logits; this keeps the strong public-vote signal.
        self.skip = nn.Linear(N_SEAT + 5 + 1 + 8, 1)
        self.use_mlp = use_mlp

    def forward(self, ev, ev_len, gstate, pfeat, seatfeat, target_mask):
        e = torch.cat([self.subj(ev[:, :, 0]), self.verb(ev[:, :, 1]),
                       self.obj(ev[:, :, 2]), self.day(ev[:, :, 3].clamp(0, 7))], dim=-1)
        packed = pack_padded_sequence(e, ev_len.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        h = torch.cat([h[-1], self.global_mlp(gstate)], dim=-1)
        tp = (pfeat * target_mask[:, None, :]).sum(-1, keepdim=True)
        wr = torch.ones(ev.shape[0], 9, 1, device=ev.device)
        seat = self.seat_emb.weight.unsqueeze(0).expand(ev.shape[0], -1, -1)
        sf = self.seat_mlp(seatfeat)
        x = torch.cat([h.unsqueeze(1).expand(-1, 9, -1), pfeat, tp, seat, sf, wr], dim=-1)
        cand_vec = torch.cat([seatfeat, pfeat, tp, seat], dim=-1)
        logits = self.skip(cand_vec)
        if self.use_mlp:
            logits = logits + self.score(x)
        return logits.squeeze(-1)


def collate(batch):
    maxlen = max(len(b['ev']) for b in batch)
    B = len(batch)
    ev = np.zeros((B, maxlen, 4), dtype=np.int64)
    lens = np.zeros(B, dtype=np.int64)
    for i, b in enumerate(batch):
        ev[i, :len(b['ev'])] = b['ev']
        lens[i] = len(b['ev'])
    return (torch.tensor(ev), torch.tensor(lens),
            torch.tensor(np.stack([b['gstate'] for b in batch])),
            torch.tensor(np.stack([b['pfeat'] for b in batch])),
            torch.tensor(np.stack([b['seatfeat'] for b in batch])),
            torch.tensor(np.stack([b['target_mask'] for b in batch])),
            torch.tensor(np.array([b['human'] for b in batch], dtype=np.int64)),
            torch.tensor(np.stack([b['role_target'] for b in batch])),
            torch.tensor(np.stack([b['cand'] for b in batch])))


def build_dataset(points, games, cache, predictor=True):
    rows = []
    for p in points:
        g = games[int(p['gi'])]
        labels = cache.get((int(p['gi']), int(p['cut'])), {}) if predictor else {}
        pfeat = labels_to_probs(labels, 0.75)
        role = {int(s): ROLE_ID[x] for s, x in g['roles'].items()}
        cand = [int(c) for c in p['cand']]
        cand_mask = np.zeros(9, dtype=bool)
        for c in cand:
            cand_mask[c - 1] = True
        role_target = np.zeros(9, dtype=bool)
        for c in cand:
            role_target[c - 1] = role[c] in TARGET[p['kind']]
        target_mask = np.zeros(5, dtype=np.float32)
        for r in TARGET[p['kind']]:
            target_mask[r] = 1.0
        rows.append({
            'ev': event_tokens(g, int(p['cut'])),
            'gstate': global_state(p, g),
            'seatfeat': seat_features(p, g),
            'pfeat': pfeat,
            'target_mask': target_mask,
            'human': cand.index(int(p['human'])) if int(p['human']) in cand else 0,
            'role_target': role_target,
            'cand': cand_mask,
            'kind': p['kind'],
            'gi': int(p['gi']),
        })
    return rows


def batch_loss(model, batch, objective, mix_lambda=0.5):
    ev, ev_len, gstate, pfeat, seatfeat, target_mask, human, role_target, cand = batch
    logits = model(ev, ev_len, gstate, pfeat, seatfeat, target_mask)
    logits = logits.masked_fill(~cand, -1e9)
    logp = torch.log_softmax(logits, dim=-1)
    loss_imp = -logp.gather(1, human[:, None]).squeeze(1).mean()
    pos = role_target.float()
    has_pos = pos.sum(1) > 0
    if has_pos.any():
        mass = (logp.exp() * pos).sum(1)
        loss_tgt = -(torch.log(mass[has_pos] + EPS)).mean()
    else:
        loss_tgt = torch.zeros((), device=logits.device)
    if objective == 'imitation':
        return loss_imp
    if objective == 'target':
        return loss_tgt
    return mix_lambda * loss_tgt + (1 - mix_lambda) * loss_imp


def train_model(cfg, train_rows, val_rows, seed=0, device='cpu', verbose=False):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = DVMDecider(hidden=cfg['hidden'], dropout=cfg['dropout'], use_mlp=cfg.get('use_mlp', True)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    best = (1e9, None, 0)
    bad = 0
    bs = cfg.get('batch_size', 128)
    for ep in range(cfg.get('epochs', 40)):
        model.train()
        idx = list(range(len(train_rows)))
        random.shuffle(idx)
        for b0 in range(0, len(idx), bs):
            part = [train_rows[i] for i in idx[b0:b0 + bs]]
            part.sort(key=lambda r: len(r['ev']), reverse=True)
            batch = tuple(t.to(device) if torch.is_tensor(t) else t for t in collate(part))
            opt.zero_grad()
            loss = batch_loss(model, batch, cfg['objective'], cfg.get('mix_lambda', 0.5))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = []
            for b0 in range(0, len(val_rows), 256):
                part = val_rows[b0:b0 + 256]
                part.sort(key=lambda r: len(r['ev']), reverse=True)
                batch = tuple(t.to(device) if torch.is_tensor(t) else t for t in collate(part))
                vl.append(float(batch_loss(model, batch, cfg['objective'], cfg.get('mix_lambda', 0.5))))
            val = float(np.mean(vl)) if vl else 0.0
        if cfg.get('select', 'last') == 'last':
            best = (val, None, ep)
        elif val < best[0] - 1e-5:
            best = (val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
        if verbose and ep % 5 == 0:
            print(f"  ep{ep} val {val:.4f} best {best[0]:.4f}", flush=True)
        if bad >= cfg.get('patience', 8):
            break
    if best[1] is not None:
        model.load_state_dict(best[1])
    return model, best[0], best[2]


@torch.no_grad()
def predict_rows(model, rows, device='cpu'):
    model.eval()
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['ev']), reverse=True)
    for b0 in range(0, len(order), 256):
        ids = order[b0:b0 + 256]
        batch = tuple(t.to(device) if torch.is_tensor(t) else t for t in collate([rows[i] for i in ids]))
        logits = model(*batch[:6])
        probs = torch.softmax(logits.masked_fill(~batch[8], -1e9), dim=-1).cpu().numpy()
        for j, i in enumerate(ids):
            cand = [c for c in range(1, 10) if rows[i]['cand'][c - 1]]
            out[i] = probs[j, [c - 1 for c in cand]].astype(float)
    return out


@torch.no_grad()
def predict_logits(model, rows, device='cpu'):
    """Return a list of (n_candidates,) logit arrays, aligned with cand order."""
    model.eval()
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['ev']), reverse=True)
    for b0 in range(0, len(order), 256):
        ids = order[b0:b0 + 256]
        batch = tuple(t.to(device) if torch.is_tensor(t) else t for t in collate([rows[i] for i in ids]))
        logits = model(*batch[:6]).masked_fill(~batch[8], -1e9).cpu().numpy()
        for j, i in enumerate(ids):
            cand = [c for c in range(1, 10) if rows[i]['cand'][c - 1]]
            out[i] = logits[j, [c - 1 for c in cand]].astype(float)
    return out


def load_cache(path):
    cache = {}
    if not path or not Path(path).exists():
        return cache
    for line in open(path, encoding='utf-8'):
        try:
            r = json.loads(line)
            cache[(int(r['gi']), int(r['cut']))] = {int(k): int(v) for k, v in r.get('labels', {}).items()}
        except Exception:
            continue
    return cache


def default_grid():
    """32 configs: objective x predictor x decoder type x regularisation."""
    grid = []
    for objective in ['target', 'mix', 'imitation']:
        for predictor in [True, False]:
            for use_mlp in [False, True]:
                for dropout in [0.0, 0.15] if use_mlp else [0.0]:
                    for lr in [3e-3, 1e-2]:
                        grid.append({'objective': objective, 'predictor': predictor,
                                     'hidden': 64, 'dropout': dropout, 'lr': lr,
                                     'wd': 1e-3, 'epochs': 30, 'patience': 99,
                                     'batch_size': 128, 'select': 'last',
                                     'use_mlp': use_mlp, 'mix_lambda': 0.5})
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-points', required=True)
    ap.add_argument('--gate-points', required=True)
    ap.add_argument('--eval-points', default=None)
    ap.add_argument('--pred-train', default=None)
    ap.add_argument('--pred-gate', default=None)
    ap.add_argument('--pred-eval', default=None)
    ap.add_argument('--train-split', default='dev')
    ap.add_argument('--conf-split', default='conf')
    ap.add_argument('--out-model', default=str(HERE / 'decider.pt'))
    ap.add_argument('--out-json', default=str(HERE / 'tuning.json'))
    ap.add_argument('--grid', default='default', choices=['default', 'quick', 'single'])
    ap.add_argument('--config', default=None, help='JSON config for single mode')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    from baselines.dvm.werewolf.dvm_common import load_games
    train_games = load_games(args.train_split)
    conf_games = load_games(args.conf_split)
    train_points = json.load(open(args.train_points, encoding='utf-8'))
    gate_points = json.load(open(args.gate_points, encoding='utf-8'))
    eval_points = json.load(open(args.eval_points, encoding='utf-8')) if args.eval_points else None
    caches = {'train': load_cache(args.pred_train), 'gate': load_cache(args.pred_gate), 'eval': load_cache(args.pred_eval)}

    max_gi = max(int(p['gi']) for p in train_points)
    cut_gi = max_gi - max(5, int(0.15 * (max_gi + 1)))
    tr_pts = [p for p in train_points if int(p['gi']) < cut_gi]
    va_pts = [p for p in train_points if int(p['gi']) >= cut_gi]
    print(f'train points {len(tr_pts)} / val {len(va_pts)}', flush=True)

    if args.grid == 'quick':
        grid = [{'objective': 'target', 'predictor': True, 'hidden': 64, 'dropout': 0.0,
                 'lr': 1e-3, 'wd': 1e-3, 'epochs': 6, 'patience': 2, 'batch_size': 128}]
    elif args.grid == 'single':
        grid = [json.loads(args.config)]
    else:
        grid = default_grid()

    # build feature rows once per predictor setting (36 configs reuse them)
    rows_by_pred = {}
    for pred in [True, False]:
        rows_by_pred[pred] = {
            'tr': build_dataset(tr_pts, train_games, caches['train'], pred),
            'va': build_dataset(va_pts, train_games, caches['train'], pred),
            'gate': build_dataset(gate_points, conf_games, caches['gate'], pred),
        }

    results = []
    best = None
    best_model = None
    for ci, cfg in enumerate(grid):
        tr_rows = rows_by_pred[cfg['predictor']]['tr']
        va_rows = rows_by_pred[cfg['predictor']]['va']
        gate_rows = rows_by_pred[cfg['predictor']]['gate']
        t0 = time.time()
        model, val, best_ep = train_model(cfg, tr_rows, va_rows, seed=args.seed, device=args.device)
        preds = predict_rows(model, gate_rows, device=args.device)
        m = evaluate(preds, gate_points, conf_games)
        rec = {'config': cfg, 'val_loss': val, 'best_epoch': best_ep, 'gate': m,
               'seconds': round(time.time() - t0, 1)}
        results.append(rec)
        print(f"[{ci + 1}/{len(grid)}] {cfg} -> gate hit {m['hit']:.4f} nll {m['target_nll']:.4f} "
              f"({rec['seconds']}s)", flush=True)
        if best is None or (m['hit'], -m['target_nll']) > (best['gate']['hit'], -best['gate']['target_nll']):
            best = rec
            best_model = model

    print('BEST', json.dumps(best, ensure_ascii=False), flush=True)
    torch.save({'state': best_model.state_dict(), 'config': best['config']}, args.out_model)
    out = {'best': best, 'grid': results}
    if eval_points is not None:
        eval_rows = build_dataset(eval_points, conf_games, caches['eval'], best['config']['predictor'])
        preds = predict_rows(best_model, eval_rows, device=args.device)
        out['eval'] = evaluate(preds, eval_points, conf_games)
        print('EVAL', json.dumps(out['eval'], ensure_ascii=False), flush=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
