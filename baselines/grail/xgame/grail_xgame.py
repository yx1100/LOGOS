"""GRAIL-style factor-graph belief adapter for the cross-game benchmark.

This is a *proxy reimplementation* of the belief module of GRAIL
(Bayesian Social Deduction with Graph-Informed Language Models,
arXiv:2506.17788), not the official Avalon agent and not an official checkpoint.

Model
-----
For every release point each player i has a categorical role variable r_i.
A small neural factor f_i(r_i) scores every legal role of player i from the
public history *centred on that player*; a pairwise factor g_ij(r_i, r_j)
scores every legal role pair from cumulative public interaction features.
The world score is

    score(w) = sum_i f_i(w_i) + sum_{i<j} g_ij(w_i, w_j)
               + w_rule * log(5) * rule_counts(w)

and the posterior is the softmax over all quota-legal worlds of that game.
`rule_counts` is the benchmark's public constraint factor (Avalon: a failed
quest must contain at least one evil player; Mafia: a night victim is a
bystander).  This mirrors GRAIL's "local factor per role variable + constraint
factor, multiply and normalise" structure; it is not GRAIL's original
ego-centric categorical action embedding nor its LLM chat prior.

Why this file exists
--------------------
`baselines/grail/grail_xgame.py` crashed on Mafia because it concatenated `d['U']`
arrays whose second dimension is the game's player count n.  Mafia games have
n = 5..12, so `np.concatenate` raised
``ValueError: all the input array dimensions except for the concatenation axis
must match exactly``.  Here seats are always flattened to `(-1, du)` (the
factor network is per-seat), and world scoring uses each game's own `W`/`Mu`
and `Mp`, so arbitrary n is supported.  A minimal patch for the original file
is provided in PATCH_baselines_grail_xgame.diff.

Protocol
--------
* Games are split into 5 folds by game index: `folds = [range(i, N, 5)]`.
  For AvalonLogs (2,277 games) this gives 456/456/455/455/455 test games.
* Inside each outer training fold a 15% game-level split (seeded) is used for
  early stopping and for calibrating temperature / rule weight / uniform
  shrinkage.  The test fold is never touched.
* Three seeds (0/1/2) are trained per fold; their world posteriors are averaged.
* Metrics are exactly `xgame.evaluate`: RIG = 1 - NLL_world / ln(W), round
  marginal/MAP accuracy at the last release point of each round, and final MAP.
"""
import argparse, json, math, pathlib, sys, time
import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import method.belief.xgame as xgame

torch.set_num_threads(8)
DEV = 'cpu'

DEFAULT_CONFIG = {
    # Fixed a priori. Mafia follows the repo's existing GRAIL-style default
    # (hidden=64 in grail_werewolf.py); AvalonLogs has ~50x the games, so the
    # capacity is doubled to keep the parameter/sample ratio in a similar range.
    # No per-fold test-set hyperparameter search is performed.
    'mafia': dict(hidden=64, ph=32, dropout=0.2, lr=1e-3, wd=1e-4, epochs=100, patience=15),
    'avalonlogs': dict(hidden=128, ph=64, dropout=0.2, lr=1e-3, wd=1e-4, epochs=100, patience=15),
}

TEMPS = tuple(np.exp(np.linspace(np.log(0.1), np.log(8.0), 25)))
RULE_SCALES = (0.5, 0.75, 1.0)
EPSILONS = (0.0, 0.02, 0.05, 0.1, 0.2)


def load(dataset):
    games = [json.loads(l) for l in open(ROOT / f'data/xgame_{dataset}.jsonl', encoding='utf-8')]
    use_acts = dataset in ('avalon', 'mafia')
    return games, xgame.prepare(games, dataset, use_acts=use_acts)


class GrailFactorNet(nn.Module):
    """Per-seat (unary) and per-pair (pairwise) neural factors of a factor graph."""

    def __init__(self, du, dp, R, hidden=64, ph=32, dropout=0.2, use_pair=True):
        super().__init__()
        self.u = nn.Sequential(
            nn.Linear(du, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, R))
        self.use_pair = bool(use_pair and dp > 0)
        if self.use_pair:
            self.p = nn.Sequential(
                nn.Linear(dp, ph), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(ph, ph), nn.ReLU(), nn.Linear(ph, R * R))
            nn.init.normal_(self.p[-1].weight, std=0.01)
            nn.init.zeros_(self.p[-1].bias)

    def forward(self, U, P):
        return self.u(U), (self.p(P) if self.use_pair else None)


def standardise(data):
    """Mean/std of seat and pair features, computed on training games only."""
    U = np.concatenate([d['U'].reshape(-1, d['U'].shape[-1]) for d in data])
    P = np.concatenate([d['P'].reshape(-1, d['P'].shape[-1]) for d in data])
    mu = U.mean(0)
    sd = np.where(U.std(0) > 1e-6, U.std(0) + 1e-6, np.inf)
    mp = P.mean(0)
    sp = np.where(P.std(0) > 1e-6, P.std(0) + 1e-6, np.inf)
    return tuple(x.astype(np.float32) for x in (mu, sd, mp, sp))


def groups_of(data):
    """Games sharing a quota have the same world matrix; batch them together."""
    groups = {}
    for d in data:
        groups.setdefault(d['key'], []).append(d)
    return list(groups.values())


def make_batches(data, st):
    mu, sd, mp, sp = st
    out = []
    for ds in groups_of(data):
        U = np.concatenate([d['U'] for d in ds])
        P = np.concatenate([d['P'] for d in ds])
        off = torch.cat([d['off'] for d in ds])
        targets = torch.tensor(
            np.concatenate([[d['t']] * len(d['U']) for d in ds]), dtype=torch.long)
        out.append((torch.tensor((U - mu) / sd, dtype=torch.float32),
                    torch.tensor((P - mp) / sp, dtype=torch.float32),
                    ds[0]['Mu'], ds[0]['Mp'], off, targets, len(U)))
    return out


def raw_scores(net, batch):
    X, Z, Mu, Mp, off, targets, T = batch
    lu, lp = net(X, Z)
    s = lu.reshape(T, -1) @ Mu
    if lp is not None:
        s = s + lp.reshape(T, -1) @ Mp
    return s + off, targets


def evaluate_nll(net, batches, temp=1.0, rule=1.0, eps=0.0):
    total = 0.0
    for batch in batches:
        with torch.no_grad():
            X, Z, Mu, Mp, off, targets, T = batch
            lu, lp = net(X, Z)
            s = lu.reshape(T, -1) @ Mu
            if lp is not None:
                s = s + lp.reshape(T, -1) @ Mp
            s = s / temp + rule * off
            p = torch.softmax(s, -1)
            if eps:
                p = p * (1 - eps) + eps / s.shape[1]
            total += float(-torch.log(p[torch.arange(T), targets].clamp_min(1e-12)).sum())
    return total


def fit_calibration(net, batches):
    """Choose temperature, rule-factor weight and uniform shrinkage on inner validation."""
    best = (float('inf'), 1.0, 1.0, 0.0)
    for rule in RULE_SCALES:
        for temp in TEMPS:
            for eps in EPSILONS:
                v = evaluate_nll(net, batches, float(temp), rule, eps)
                if v < best[0]:
                    best = (v, float(temp), float(rule), eps)
    return best[1], best[2], best[3]


def train_model(train, seed=0, cfg=None, use_pair=True):
    cfg = dict(DEFAULT_CONFIG['mafia'] if cfg is None else cfg)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(train))
    n_val = max(1, int(round(len(train) * 0.15)))
    val = [train[i] for i in idx[:n_val]]
    tr = [train[i] for i in idx[n_val:]]
    st = standardise(tr)
    R = len(train[0]['g']['role_set'])
    net = GrailFactorNet(len(st[0]), len(st[2]), R, cfg['hidden'], cfg['ph'],
                         cfg['dropout'], use_pair)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    lossf = nn.CrossEntropyLoss()
    tb = make_batches(tr, st)
    vb = make_batches(val, st)
    best, best_state, bad = float('inf'), None, 0
    epochs_run = 0
    for ep in range(cfg['epochs']):
        epochs_run = ep + 1
        net.train()
        opt.zero_grad()
        for batch in tb:
            s, targets = raw_scores(net, batch)
            loss = lossf(s, targets) * len(targets)
            loss.backward()
        opt.step()
        net.eval()
        vl = evaluate_nll(net, vb)
        if vl < best * 0.9995:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= cfg['patience']:
                break
    net.load_state_dict(best_state)
    net.st = tuple(torch.tensor(x) for x in st)
    temp, rule, eps = fit_calibration(net, vb)
    net.calibration = (temp, rule, eps)
    return net, {'val_nll': float(best), 'epochs_run': epochs_run,
                 'temp': temp, 'rule_scale': rule, 'eps': eps}


def model_posterior(model, d):
    mu, sd, mp, sp = [x.numpy() for x in model.st]
    U = torch.tensor((d['U'] - mu) / sd, dtype=torch.float32)
    P = torch.tensor((d['P'] - mp) / sp, dtype=torch.float32)
    temp, rule, eps = model.calibration
    with torch.no_grad():
        lu, lp = model(U, P)
        s = lu.reshape(len(U), -1) @ d['Mu'] / temp
        if lp is not None:
            s = s + lp.reshape(len(U), -1) @ d['Mp'] / temp
        s = s + rule * d['off']
        p = torch.softmax(s, -1)
        if eps:
            p = p * (1 - eps) + eps / s.shape[1]
    return p


def ensemble_posterior(models, d):
    return torch.stack([model_posterior(m, d) for m in models]).mean(0)


def run_dataset(dataset, folds_n=5, seeds=(0, 1, 2), use_pair=True, max_games=None, cfg=None):
    games, data = load(dataset)
    if max_games:
        data = data[:max_games]
        games = games[:max_games]
    cfg = dict(DEFAULT_CONFIG.get(dataset, DEFAULT_CONFIG['mafia']) if cfg is None else cfg)
    R = len(games[0]['role_set'])
    folds = [list(range(i, len(data), folds_n)) for i in range(folds_n)]
    results, baselines = [], {'uniform': [], 'csp_strict': []}
    t0 = time.time()
    for fi, fold in enumerate(folds):
        fset = set(fold)
        train = [d for i, d in enumerate(data) if i not in fset]
        test = [data[i] for i in fold]
        models, infos = [], []
        for seed in seeds:
            net, info = train_model(train, seed=seed, cfg=cfg, use_pair=use_pair)
            models.append(net)
            infos.append(info)
        ev = xgame.evaluate(lambda d: ensemble_posterior(models, d), test, R)
        ev.update({'fold': fi, 'seeds': list(seeds), 'model_infos': infos})
        results.append(ev)
        results_uniform = xgame.evaluate(
            lambda d: torch.full((len(d['U']), len(d['W'])), 1 / len(d['W'])), test, R)
        results_csp = xgame.evaluate(lambda d: xgame.csp_post(d, dataset, {}), test, R)
        baselines['uniform'].append(results_uniform)
        baselines['csp_strict'].append(results_csp)
        print(f"{dataset} fold {fi}: n_test={len(test)} RIG={ev['rig']:+.4f} "
              f"game_MAP={ev['game_map_acc']:.4f} final_MAP={ev['final_map_acc']:.4f} "
              f"[{time.time()-t0:.0f}s]", flush=True)
    metric_keys = [k for k in results[0] if k not in ('per_game', 'fold', 'seeds', 'model_infos')]
    mean = {k: float(np.mean([r[k] for r in results])) for k in metric_keys}
    std = {k: float(np.std([r[k] for r in results])) for k in metric_keys}
    base_mean = {}
    for name, evs in baselines.items():
        base_mean[name] = {k: float(np.mean([e[k] for e in evs]))
                           for k in metric_keys if k in evs[0]}
    # Pool per-game records across folds for paired bootstrap and paired deltas.
    def pooled(evs, key):
        return [x for e in evs for x in e['per_game'][key]]
    per_game = {'rig_sum_n': pooled(results, 'rig_sum_n'),
                'marg': pooled(results, 'marg'), 'map': pooled(results, 'map')}
    base_per_game = {name: {'rig_sum_n': pooled(evs, 'rig_sum_n'),
                            'marg': pooled(evs, 'marg'), 'map': pooled(evs, 'map')}
                     for name, evs in baselines.items()}
    diff = {}
    for name in baselines:
        try:
            diff[name] = xgame.boot(per_game, base_per_game[name])
        except Exception as exc:
            diff[name] = {'error': str(exc)}
    return {'dataset': dataset, 'n_games': len(games), 'n_folds': len(folds),
            'role_set': games[0]['role_set'], 'quota': games[0]['quota'],
            'test_sizes': [len(f) for f in folds],
            'release_points': int(sum(len(d['U']) for d in data)),
            'config': cfg, 'seeds': list(seeds), 'use_pair': bool(use_pair),
            'mean': mean, 'std': std, 'folds': results,
            'baselines': {'mean': base_mean, 'folds': baselines},
            'diff_vs_csp_strict': diff, 'per_game': per_game}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['mafia', 'avalonlogs', 'avalon'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--no-pair', action='store_true')
    ap.add_argument('--max-games', type=int, default=None)
    a = ap.parse_args()
    seeds = tuple(int(x) for x in a.seeds.split(','))
    res = run_dataset(a.dataset, folds_n=a.folds, seeds=seeds, use_pair=not a.no_pair,
                      max_games=a.max_games)
    out = pathlib.Path(a.out or (ROOT / f'baselines/grail/xgame/result_{a.dataset}.json'))
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float) + '\n', encoding='utf-8')
    print(json.dumps(res['mean'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
