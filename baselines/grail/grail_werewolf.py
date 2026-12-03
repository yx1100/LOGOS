"""GRAIL-style factor-graph belief model for the FanLang-9 streaming benchmark.

Adaptation of the GRAIL belief module (baselines/grail/official) to the offline
Werewolf benchmark:
  * each seat is a categorical role variable (5 classes),
  * one local factor per seat is a small MLP over public structural features and
    aggregated speech-act features,
  * the nine local factors are multiplied and normalized over the 10,080
    quota-legal worlds (the same factor-graph combination idea as GRAIL),
  * trained on dev+extra with early stopping; confidence 1,100 is held out.
This is a GRAIL-style adaptation, not a run of the original Avalon model.
"""
import json, pathlib, sys, numpy as np
import torch
from torch import nn
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'baselines'))
import baselines._shared.common as common; import method.features.struct_features as struct_features

DEV = 'cpu'
ACT_TYPES = ['accuse', 'defend', 'claim', 'vote', 'check', 'save']


def act_feature(g, acts, n_rel):
    # aggregate public act counts by actor at each release point
    out, cnt = [], np.zeros((9, len(ACT_TYPES)), np.float32)
    for i, e in enumerate(g['events']):
        if e['kind'] == 'speech' and e.get('seat'):
            s = int(e['seat']) - 1
            for a in acts.get((g['game_id'], i), []):
                if isinstance(a, list) and len(a) >= 2 and a[0] in ACT_TYPES:
                    cnt[s, ACT_TYPES.index(a[0])] += 1
        if e['release']:
            out.append(cnt.copy())
    return np.stack(out) if out else np.zeros((0, 9, len(ACT_TYPES)), np.float32)


def make(split, limit=None):
    games = [json.loads(l) for l in open(ROOT / 'data/games.jsonl', encoding='utf-8') if json.loads(l)['split'] == split]
    if limit: games = games[:limit]
    acts = common.load_acts(split)
    Xs, Ys = [], []
    for g in games:
        S = struct_features.game_features(g)          # (T,9,15)
        A = act_feature(g, acts, S.shape[0])
        X = np.concatenate([S, A], 2).astype(np.float32)
        T = X.shape[0]
        y = np.array([common.ROLE_ID[g['roles'][str(s)]] for s in range(1, 10)], np.int64)
        Xs.append(X); Ys.append(np.tile(y, (T, 1)))
    X = np.concatenate(Xs); Y = np.concatenate(Ys)
    return X, Y, games


class FactorNet(nn.Module):
    def __init__(self, d, hidden=64, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 5))

    def forward(self, x):  # (B,9,D)
        return self.net(x)  # (B,9,5)


def train_eval(train_splits, eval_split, hidden=64, epochs=40, lr=1e-3, wd=1e-3, seed=0, limit=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xtr, Ytr, _ = zip(*[make(s, limit) for s in train_splits])
    X = np.concatenate(Xtr); Y = np.concatenate(Ytr)
    mu = X.mean((0, 1), keepdims=True); sd = X.std((0, 1), keepdims=True) + 1e-6
    X = (X - mu) / sd
    # split by random points for early stopping (keep games independent enough)
    idx = rng.permutation(len(X)); k = max(1, int(.15 * len(X)))
    va, tr = idx[:k], idx[k:]
    net = FactorNet(X.shape[-1], hidden).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(X[tr], device=DEV); Yt = torch.tensor(Y[tr], device=DEV)
    Xv = torch.tensor(X[va], device=DEV); Yv = torch.tensor(Y[va], device=DEV)
    best = None; best_state = None; bad = 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt), device=DEV)
        for b in range(0, len(Xt), 256):
            j = perm[b:b + 256]
            opt.zero_grad(); out = net(Xt[j]); loss = lossf(out.reshape(-1, 5), Yt[j].reshape(-1)); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = lossf(net(Xv).reshape(-1, 5), Yv.reshape(-1)).item()
        if best is None or v < best: best, best_state, bad = v, {k: vv.detach().cpu() for k, vv in net.state_dict().items()}, 0
        else: bad += 1
        if ep % 5 == 0 or bad == 0: print('ep', ep, 'val', round(v, 4), flush=True)
        if bad >= 8: break
    net.load_state_dict(best_state)
    Xe, Ye, games = make(eval_split)
    Xe = (Xe - mu) / sd
    net.eval()
    with torch.no_grad():
        logits = net(torch.tensor(Xe, device=DEV)).cpu().numpy()  # (N,9,5)
    # product factor graph over legal worlds, in chunks to keep memory bounded
    scores = np.zeros((len(logits), len(common.WORLDS)), dtype=np.float32)
    for j0 in range(0, len(common.WORLDS), 500):
        w = common.WORLDS[j0:j0 + 500]                       # (chunk, 9)
        # (N,9,chunk) -> sum over seats
        chunk = logits[:, np.arange(9)[None, :, None], w.T[None, :, :]].sum(2)[:, 0, :]
        scores[:, j0:j0 + 500] = chunk
    m = common.eval_scores(scores, games)
    return scores, games, m, {'hidden': hidden, 'epochs': epochs, 'lr': lr, 'wd': wd, 'best_val': best}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); a = ap.parse_args()
    if a.quick:
        s, g, m, cfg = train_eval(['dev'], 'conf', hidden=32, epochs=3, limit=100)
    else:
        s, g, m, cfg = train_eval(['dev', 'extra'], 'conf', hidden=64, epochs=40)
    print(json.dumps({'config': cfg, **m}, ensure_ascii=False, indent=1))
    np.savez_compressed(ROOT / 'results/09_baselines/head_to_head/grail_werewolf_conf.npz', scores=s.astype('float32'), nll=common.nll_per_point(s, g)[0], game=common.nll_per_point(s, g)[1])
    json.dump({'config': cfg, **m}, open(ROOT / 'results/09_baselines/head_to_head/grail_werewolf_conf.json', 'w'), ensure_ascii=False, indent=1)
