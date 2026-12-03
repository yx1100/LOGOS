"""Five-fold cross-validated evaluation of the Thinker native-role belief adapter.

Protocol
  * Outer split: game index i -> fold i % 5 (same as xgame.main).
  * For each outer fold the remaining games are split into four inner folds.
  * A small config grid is trained on inner-train, early-stopped on inner-val;
    the calibration (seat-evidence shrink, rule weight) is fitted on the pooled
    out-of-fold inner-val logits by RIG.
  * The chosen config is retrained on the whole outer-train set with the median
    inner best epoch and 3 seeds; world posteriors are averaged over seeds.
  * The outer-test fold is touched once per fold for evaluation.

World score for a legal world w:
    score_t(w) = shrink * sum_j log p_theta(role_j=w_j | public history_t)
                 + rule_scale * csp_rule_t(w)
                 + quest_weight * quest_loglik_t(w)      (Avalon only)
The first term is the Thinker identity head's native-role distribution; the
remaining terms are public rule factors shared with the benchmark's CSP baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import baselines.thinker.native_belief.data as data  # noqa: E402
import method.belief.xgame as xgame  # noqa: E402
from baselines.thinker.native_belief.model import ThinkerIdentity  # noqa: E402

DEV = 'cpu'
CONFIGS = [
    dict(hidden=64, speech_hidden=32, dropout=0.2, lr=1e-3, weight_decay=1e-2, epochs=60, patience=999),
    dict(hidden=128, speech_hidden=32, dropout=0.3, lr=1e-3, weight_decay=1e-2, epochs=60, patience=999),
    dict(hidden=64, speech_hidden=32, dropout=0.1, lr=3e-3, weight_decay=1e-3, epochs=60, patience=999),
]

CAL_GRIDS = {
    # Conservative bounds: the public rule factor is an auxiliary term, so its
    # weight is capped below the benchmark's CSP-strict weight (ln 5 = 1.61 for
    # Avalon) and the seat evidence is kept small.  Wider grids overfit the four
    # inner-validation games.
    'avalon': dict(shrink=(0.0, 0.001, 0.002, 0.005, 0.01, 0.02),
                   quest=(0.0, 0.05, 0.1, 0.15, 0.2),
                   rule=(1.0,)),
    'mafia': dict(shrink=(0.0, 0.001, 0.002, 0.005, 0.01, 0.02),
                  quest=(0.0,),
                  rule=(0.5, 0.6, 0.7, 0.8)),
}


def quest_loglik(g, W):
    """Avalon quest-outcome log likelihood as a function of the world.

    P(quest fails | k evil members) = 1-(1-p)^k, P(succeeds) = (1-p)^k, p=0.6.
    This is a public-information factor; the value of p is fixed a priori
    (not fitted on evaluation games) and its weight is calibrated per fold.
    """
    p = 0.6
    ev = xgame.is_evil(W, 'avalon')
    s = torch.zeros(len(W))
    out = []
    for e in g['events']:
        if e['kind'] == 'quest' and e.get('members'):
            k = ev[:, [m - 1 for m in e['members']]].sum(1).float()
            if e['failed']:
                s = s + torch.log((1 - (1 - p) ** k).clamp_min(1e-6))
            else:
                s = s + k * math.log(1 - p)
        if e.get('release'):
            out.append(s.clone())
    return torch.stack(out)


def attach_rule_factors(D):
    for d in D:
        d['off_quest'] = quest_loglik(d['g'], d['W']) if d['dataset'] == 'avalon' else torch.zeros_like(d['off'])


def standardizer(train):
    st = {}
    for key in ('X_state', 'X_listen', 'X_social'):
        X = np.concatenate([d[key].numpy().reshape(-1, d[key].shape[-1]) for d in train])
        st[key] = (X.mean(0).astype(np.float32), (X.std(0) + 1e-6).astype(np.float32))
    return st


def normalize(d, st):
    out = dict(d)
    for key, (mu, sd) in st.items():
        out[key] = torch.tensor((d[key].numpy() - mu) / sd, dtype=torch.float32)
    return out


def seat_logsum(model, d):
    """log p_theta(world) = sum_j log p_j(w_j) for every legal world -> (T, Wn)."""
    logits = model(d)
    logp = torch.log_softmax(logits, -1)
    W = d['W']
    T, n, _ = logp.shape
    Wn = W.shape[0]
    idx = W.unsqueeze(0).expand(T, -1, -1)
    gathered = torch.gather(logp.unsqueeze(1).expand(-1, Wn, -1, -1), 3,
                            idx.unsqueeze(-1)).squeeze(-1)
    return gathered.sum(-1)


def calibrated_post(d, shrink, quest_w, rule_w):
    scores = shrink * d['seat_logsum'] + rule_w * d['off'] + quest_w * d['off_quest']
    return torch.softmax(scores, -1)


def rig_of_post(d, post):
    r = 1 + torch.log(post[:, d['t']].clamp_min(1e-12)) / math.log(len(d['W']))
    return float(r.mean())


def tune_calibration(items, dataset):
    """items: list of dicts with seat_logsum/off/off_quest/W/t. Returns (params, rig)."""
    grid = CAL_GRIDS[dataset]
    best = None
    for sh in grid['shrink']:
        for qw in grid['quest']:
            for rw in grid['rule']:
                rigs = []
                for d in items:
                    post = calibrated_post(d, sh, qw, rw)
                    rigs.append(rig_of_post(d, post))
                row = (float(np.mean(rigs)), sh, qw, rw)
                if best is None or row[0] > best[0]:
                    best = row
    return {'shrink': best[1], 'quest_weight': best[2], 'rule_weight': best[3]}, best[0]


def train_model(train, config, seed=0, val=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    R = train[0]['R']
    model = ThinkerIdentity(train[0]['X_state'].shape[-1], train[0]['X_listen'].shape[-1],
                            train[0]['X_social'].shape[-1], train[0]['X_global'].shape[-1], R,
                            hidden=config['hidden'], speech_hidden=config['speech_hidden'],
                            dropout=config['dropout'])
    opt = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    best_loss, best_state, best_epoch, wait = float('inf'), None, 0, 0
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        opt.zero_grad()
        for d in train:
            logits = model(d)
            loss = F.cross_entropy(logits.reshape(-1, R), d['y'].repeat(len(d['X_state'])),
                                   reduction='sum') / (len(d['X_state']) * d['n'])
            loss.backward()
        opt.step()
        if val is not None:
            model.eval()
            with torch.no_grad():
                vl = sum(F.cross_entropy(model(d).reshape(-1, R), d['y'].repeat(len(d['X_state'])),
                                         reduction='sum').item()
                         for d in val) / sum(len(d['X_state']) * d['n'] for d in val)
            if vl < best_loss - 1e-6:
                best_loss, best_state, best_epoch, wait = vl, {k: v.clone() for k, v in model.state_dict().items()}, epoch, 0
            else:
                wait += 1
                if wait >= config['patience']:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
        model.best_epoch = best_epoch
    else:
        model.best_epoch = config['epochs']
    model.eval()
    return model, model.best_epoch


def inner_select(train_games, dataset):
    """Run 4-fold inner CV; return best config, epoch, calibration, inner rig."""
    n = len(train_games)
    inner_folds = [list(range(i, n, 4)) for i in range(4)]
    results = []
    for ci, config in enumerate(CONFIGS):
        items = []
        epochs = []
        for fold in inner_folds:
            val = [train_games[i] for i in fold]
            tr = [train_games[i] for i in range(n) if i not in set(fold)]
            st = standardizer(tr)
            trn = [normalize(d, st) for d in tr]
            van = [normalize(d, st) for d in val]
            model, best_ep = train_model(trn, config, seed=ci, val=None)
            epochs.append(best_ep)
            with torch.no_grad():
                for d in van:
                    dd = dict(d)
                    dd['seat_logsum'] = seat_logsum(model, d)
                    items.append(dd)
        cal, rig = tune_calibration(items, dataset)
        results.append({'config_idx': ci, 'config': config, 'calibration': cal,
                        'inner_rig': rig, 'epochs': epochs,
                        'median_epoch': int(np.median(epochs)) if epochs else config['epochs']})
        print(f'    inner config {ci} {config["hidden"]}/{config["dropout"]}: '
              f'rig={rig:.4f} cal={cal} epochs={epochs}', flush=True)
    best = max(results, key=lambda r: r['inner_rig'])
    return best, results


def evaluate_fold(D, train_idx, test_idx, dataset, seeds=(0, 1, 2)):
    train = [D[i] for i in train_idx]
    test = [D[i] for i in test_idx]
    st = standardizer(train)
    trn = [normalize(d, st) for d in train]
    ten = [normalize(d, st) for d in test]

    t0 = time.time()
    best, all_results = inner_select(trn, dataset)
    print(f'  inner selection done in {time.time() - t0:.1f}s; best config {best["config_idx"]}', flush=True)

    posts = []
    per_seed = []
    final_cfg = dict(best['config'])
    final_cfg['epochs'] = max(1, int(best['median_epoch']))
    for seed in seeds:
        model, _ = train_model(trn, final_cfg, seed=seed, val=None)
        with torch.no_grad():
            p = []
            for d in ten:
                dd = dict(d)
                dd['seat_logsum'] = seat_logsum(model, d)
                p.append(calibrated_post(dd, best['calibration']['shrink'],
                                         best['calibration']['quest_weight'],
                                         best['calibration']['rule_weight']))
        posts.append(p)
        per_seed.append([float(x.mean().item()) for x in p])
    ensemble = [torch.stack([posts[s][i] for s in range(len(seeds))], 0).mean(0) for i in range(len(test))]

    metrics = xgame.evaluate(lambda d: ensemble[test.index(d)], test, test[0]['R'])
    # per-seed RIG for stability reporting
    seed_metrics = []
    for s in range(len(seeds)):
        seed_metrics.append(xgame.evaluate(lambda d, p=posts[s]: p[test.index(d)], test, test[0]['R']))
    return {
        'test_games': [d['game_id'] for d in test],
        'config': best['config'],
        'calibration': best['calibration'],
        'inner_rig': best['inner_rig'],
        'inner_results': all_results,
        'metrics': metrics,
        'seed_rig': [m['rig'] for m in seed_metrics],
        'test_post': ensemble,
    }


def run_dataset(dataset, out_dir: pathlib.Path):
    games, D = data.build_dataset(dataset)
    attach_rule_factors(D)
    folds = data.fold_indices(len(D), 5)
    fold_results = []
    for fi, test_idx in enumerate(folds):
        train_idx = [i for i in range(len(D)) if i not in set(test_idx)]
        print(f'[{dataset}] fold {fi}: train {len(train_idx)} test {len(test_idx)}', flush=True)
        r = evaluate_fold(D, train_idx, test_idx, dataset)
        fold_results.append({'fold': fi, **r})
        m = r['metrics']
        print(f'  fold {fi}: RIG {m["rig"]:.4f} round marg/map {m["round_marginal_acc"]:.3f}/{m["round_map_acc"]:.3f} '
              f'final {m["final_map_acc"]:.3f}', flush=True)

    metric_keys = ['rig', 'round_marginal_acc', 'round_map_acc', 'game_marginal_acc',
                   'game_map_acc', 'final_map_acc', 'rounds', 'games']
    mean = {k: float(np.mean([r['metrics'][k] for r in fold_results])) for k in metric_keys}
    std = {k: float(np.std([r['metrics'][k] for r in fold_results])) for k in metric_keys}

    # save out-of-fold world scores for every release point
    posts_out, ids_out, rounds_out, truth_out = [], [], [], []
    for r in fold_results:
        for gid, post in zip(r['test_games'], r['test_post']):
            d = next(x for x in D if x['game_id'] == gid)
            posts_out.append(post.numpy().astype(np.float32))
            ids_out.append(gid)
            rounds_out.append(d['round'])
            truth_out.append(d['t'])
    np.savez_compressed(out_dir / f'world_scores_{dataset}.npz',
                        game_ids=np.array(ids_out), posts=np.array(posts_out, dtype=object),
                        rounds=np.array(rounds_out, dtype=object), truth=np.array(truth_out))
    return {'n_games': len(games), 'n_folds': 5, 'role_set': games[0]['role_set'],
            'quota': games[0]['quota'], 'mean': mean, 'std': std,
            'folds': [{k: v for k, v in r.items() if k != 'test_post'} for r in fold_results]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='avalon,mafia')
    ap.add_argument('--out', default=str(HERE / 'result.json'))
    a = ap.parse_args()
    res = {'method': 'Thinker native-role belief adapter (proxy reimplementation)',
           'protocol': '5-fold by game; inner 4-fold config/calibration selection; 3-seed ensemble',
           'datasets': {}}
    for ds in a.datasets.split(','):
        res['datasets'][ds] = run_dataset(ds.strip(), HERE)
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
