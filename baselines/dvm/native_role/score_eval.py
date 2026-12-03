"""DVM native-role belief adapter: turn cached Qwen role predictions into world scores and run 5-fold CV.

Variants:
  product    : p(world) ∝ exp(Σ_j log p_j(world_j) / T)  (independent-seat DVM predictor belief)
  evil_hier  : Avalon only. p_evil(seat) from Predictor's Morgana+Assassin mass; evil roles split evenly;
               good roles uniform (Merlin/Percival/Servant) among the remaining seats, then legal-world normalized.
Optional benchmark rule prior: add w * log(5) * rule_counts (the same public rule factor used by xgame.csp_strict).
"""
import argparse, json, math, pathlib, sys
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import method.belief.xgame as xgame

ROLES = {'avalon': ['merlin', 'percival', 'servant', 'morgana', 'assassin'], 'mafia': ['mafia', 'bystander']}
HERE = pathlib.Path(__file__).resolve().parent


def load_games(dataset):
    return [json.loads(l) for l in open(ROOT / f'data/xgame_{dataset}.jsonl', encoding='utf-8')]


def load_cache(path, dataset):
    """(game_id, rel) -> n x R probability matrix."""
    out = {}
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        gid = r['game_id']
        if dataset == 'mafia':
            probs = r.get('mafia_prob', {})
            if not probs:
                continue
            n = max(int(s) for s in probs)
            mat = np.zeros((n, 2), dtype=np.float32)
            for s, p in probs.items():
                v = min(max(float(p), 1e-6), 1 - 1e-6)
                mat[int(s) - 1] = [v, 1 - v]
            out[(gid, r['rel'])] = mat
        else:
            dist = r.get('dist', {})
            if not dist:
                continue
            n = max(int(s) for s in dist)
            mat = np.zeros((n, len(ROLES[dataset])), dtype=np.float32)
            for s, p in dist.items():
                mat[int(s) - 1] = np.asarray(p, dtype=np.float32)
            out[(gid, r['rel'])] = mat
    return out


def seat_matrix(g, cache, rel, dataset):
    """Per-seat role probabilities at release index `rel`, using the newest cached cut <= rel."""
    n, R = g['n'], len(ROLES[dataset])
    keys = sorted([(r, m) for (gid, r), m in cache.items() if gid == g['game_id']])
    mat = np.full((n, R), 1.0 / R, dtype=np.float32)
    if keys:
        usable = [k for k in keys if k[0] <= rel]
        if usable:
            mat = usable[-1][1].copy()
            if mat.shape[0] != n:
                pad = np.full((n, R), 1.0 / R, dtype=np.float32)
                pad[:min(n, mat.shape[0])] = mat[:min(n, mat.shape[0])]
                mat = pad
    return mat


def seat_log_scores(mat, dataset, variant):
    """Return (n, R) log-potential table for each seat, indexed by role id in W."""
    if variant == 'evil_hier' and dataset == 'avalon':
        pe = np.clip(mat[:, 3] + mat[:, 4], 1e-4, 1 - 1e-4)
        out = np.zeros_like(mat)
        out[:, 3] = pe * 0.5
        out[:, 4] = pe * 0.5
        out[:, 0] = (1 - pe) * 0.25
        out[:, 1] = (1 - pe) * 0.25
        out[:, 2] = (1 - pe) * 0.5
        return np.log(np.clip(out, 1e-12, None)).astype(np.float32)
    p = np.clip(mat, 1e-3, None)
    p = p / p.sum(1, keepdims=True)
    return np.log(p).astype(np.float32)


def base_scores(games, dataset, cache, variant):
    """List of (T_i, Wn_i) tensors: per-seat log-potential sum for every release point (no temperature/rule)."""
    out = []
    for g in games:
        rel_indices = [i for i, e in enumerate(g['events']) if e['release']]
        W = torch.tensor(xgame.worlds_of(g), dtype=torch.long)
        Wn = W.shape[0]
        scores = []
        for rel in range(len(rel_indices)):
            mat = seat_matrix(g, cache, rel, dataset)
            logp = torch.tensor(seat_log_scores(mat, dataset, variant))
            s = torch.zeros(Wn)
            for j in range(g['n']):
                s += logp[j][W[:, j]]
            scores.append(s)
        out.append(torch.stack(scores))
    return out


def make_post(base, off, T, w):
    return torch.softmax(base / T + w * off, -1)


def evaluate_cv(games, dataset, cache, variant, t_grid, w_grid, save_posts=None):
    R = len(ROLES[dataset])
    data = xgame.prepare(games, dataset, use_acts=False)
    base = base_scores(games, dataset, cache, variant)
    folds = [list(range(i, len(data), 5)) for i in range(5)]
    chosen, fold_results, oof = [], [], {}
    for fi, test_idx in enumerate(folds):
        train_idx = [i for i in range(len(data)) if i not in set(test_idx)]
        best, best_rig = None, -1e9
        for T in t_grid:
            for w in w_grid:
                posts = [make_post(base[i], data[i]['off'], T, w) for i in range(len(data))]
                ev = xgame.evaluate(lambda d: posts[d['i']], [data[i] for i in train_idx], R)
                if ev['rig'] > best_rig:
                    best_rig, best = ev['rig'], (T, w)
        T, w = best
        posts = [make_post(base[i], data[i]['off'], T, w) for i in range(len(data))]
        for i in test_idx:
            oof[i] = posts[i]
        ev = xgame.evaluate(lambda d: posts[d['i']], [data[i] for i in test_idx], R)
        ev.update({'fold': fi, 'T': T, 'w_rule': w, 'train_rig': best_rig})
        fold_results.append(ev)
        chosen.append({'T': T, 'w_rule': w})
        print(f'fold {fi}: T={T} w={w} train_rig={best_rig:.4f} test_rig={ev["rig"]:.4f} '
              f'marg={ev["round_marginal_acc"]:.3f} map={ev["round_map_acc"]:.3f} final={ev["final_map_acc"]:.3f}', flush=True)
    overall = xgame.evaluate(lambda d: oof[d['i']], data, R)
    mean = {k: float(np.mean([e[k] for e in fold_results])) for k in fold_results[0] if k != 'per_game'}
    result = {'variant': variant, 'overall_oof': overall, 'fold_mean': mean, 'folds': fold_results,
              'chosen': chosen, 't_grid': list(t_grid), 'w_grid': list(w_grid),
              'n_games': len(games), 'n_release_points': int(sum(b.shape[0] for b in base))}
    if save_posts:
        np.savez_compressed(save_posts, *[p.numpy().astype(np.float32) for p in [oof[i] for i in range(len(data))]])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=['avalon', 'mafia'])
    ap.add_argument('--cache', required=True)
    ap.add_argument('--variant', default='product', choices=['product', 'evil_hier'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--t-grid', default='0.25,0.35,0.5,0.75,1,1.5,2,3,5,8,12,20')
    ap.add_argument('--w-grid', default='0,0.25,0.5,1,2,4')
    ap.add_argument('--save-posts', default=None)
    args = ap.parse_args()
    games = load_games(args.dataset)
    cache = load_cache(args.cache, args.dataset)
    res = evaluate_cv(games, args.dataset, cache, args.variant,
                      [float(x) for x in args.t_grid.split(',')], [float(x) for x in args.w_grid.split(',')],
                      args.save_posts)
    res['cache'] = str(args.cache)
    out = args.out or str(HERE / f'eval_{args.dataset}_{args.variant}.json')
    pathlib.Path(out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({'overall': {k: res['overall_oof'][k] for k in ('rig', 'round_marginal_acc', 'round_map_acc', 'final_map_acc')},
                      'fold_mean': {k: res['fold_mean'][k] for k in ('rig', 'round_marginal_acc', 'round_map_acc', 'final_map_acc')}}, indent=1))


if __name__ == '__main__':
    main()
