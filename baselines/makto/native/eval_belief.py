"""Convert MaKTO native-role belief-head outputs into world scores and evaluate.

The belief head produces per-seat probabilities that a seat is on the evil team
at a set of checkpoints.  For each release point we use the most recent
checkpoint (causal), turn the probabilities into independent Bernoulli log-odds,
and add the same public rule factors used by xgame.csp_post.

Weights are fitted on the training folds only; test folds are untouched.  Two
weights are used for the Qwen evidence (early rounds / late rounds), because the
state-reconstruction signal in Avalon is close to zero in rounds 1-2 and grows
substantially in rounds 3-5.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / "method/belief/xgame.py").exists()), None)
if ROOT is None:
    raise RuntimeError("method/belief/xgame.py not found above eval_belief.py")
sys.path.insert(0, str(ROOT))
import method.belief.xgame as xgame  # noqa: E402

xgame.DEV = "cpu"


def load_games(dataset):
    return [json.loads(l) for l in open(ROOT / f"data/xgame_{dataset}.jsonl", encoding="utf-8")]


def load_scores(path):
    z = np.load(path)
    p, gi, t, seat = z["p"], z["gi"], z["t"], z["seat"]
    out = {}
    for i in range(len(p)):
        out.setdefault((int(gi[i]), int(t[i])), {})[int(seat[i])] = float(p[i])
    return out


def checkpoint_series(scores, g, gi, T):
    cps = sorted(t for (gg, t) in scores if gg == gi)
    n = g["n"]
    series = []
    j = -1
    for t in range(T):
        while j + 1 < len(cps) and cps[j + 1] <= t:
            j += 1
        if j < 0:
            series.append(np.full(n, 0.5, dtype=np.float64))
        else:
            row = scores[(gi, cps[j])]
            series.append(np.array([row.get(s, 0.5) for s in range(1, n + 1)], dtype=np.float64))
    return np.stack(series)


def build_features(dataset, score_path):
    games = load_games(dataset)
    data = xgame.prepare(games, dataset, use_acts=False)
    scores = load_scores(score_path)
    R = len(games[0]["role_set"])
    evil_roles = set(xgame.EVIL["avalon" if dataset == "avalon" else "mafia"])
    for gi, d in enumerate(data):
        g = d["g"]
        T = len(d["U"])
        p = checkpoint_series(scores, g, gi, T)
        logit = np.log(np.clip(p, 1e-4, 1 - 1e-4) / np.clip(1 - p, 1e-4, 1 - 1e-4))
        W = d["W"].numpy()
        evil = np.isin(W, list(evil_roles)).astype(np.float64)  # (Wn, n)
        feat = torch.tensor(logit @ evil.T, dtype=torch.float32)  # (T, Wn)
        rounds = np.asarray(d["round"])
        cutoff = 2 if dataset == "avalon" else 1
        early = torch.tensor((rounds <= cutoff)[:, None], dtype=torch.float32)
        d["feat_early"] = feat * early
        d["feat_late"] = feat * (1 - early)
        d["T"] = T
    return data, R


def world_scores(d, params):
    a_e, a_l, gamma = params
    return a_e * d["feat_early"] + a_l * d["feat_late"] + gamma * d["off"]


def train_nll_params(train, params):
    nll = 0.0
    for d in train:
        s = world_scores(d, params)
        nll += float(torch.nn.functional.cross_entropy(
            s, torch.full((len(s),), d["t"], dtype=torch.long), reduction="sum"))
    return nll


def fit_params_grid(train):
    """Small deterministic grid search for the two-weight (global) variant."""
    best = (float("inf"), None)
    for alpha in (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5):
        for gamma in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            p = (alpha, alpha, gamma)
            nll = train_nll_params(train, p)
            if nll < best[0]:
                best = (nll, p)
    return best[1]


def fit_params_rounds_alpha(train):
    best = (float("inf"), None)
    for ae in (0.0, 0.02, 0.05, 0.1):
        for al in (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5):
            p = (ae, al, 1.0)
            nll = train_nll_params(train, p)
            if nll < best[0]:
                best = (nll, p)
    return best[1]


def fit_params_alpha(train):
    best = (float("inf"), None)
    for alpha in (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0):
        p = (alpha, alpha, 1.0)
        nll = train_nll_params(train, p)
        if nll < best[0]:
            best = (nll, p)
    return best[1]


def fit_params_qwen(train):
    best = (float("inf"), None)
    for alpha in (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0):
        p = (alpha, alpha, 0.0)
        nll = train_nll_params(train, p)
        if nll < best[0]:
            best = (nll, p)
    return best[1]


def fit_params_rule(train):
    best = (float("inf"), None)
    for gamma in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
        p = (0.0, 0.0, gamma)
        nll = train_nll_params(train, p)
        if nll < best[0]:
            best = (nll, p)
    return best[1]


def fit_params(train, n_restarts=3):
    """Fit three nonnegative weights by L-BFGS on training-game NLL."""
    best = (float("inf"), None)
    for seed in range(n_restarts):
        raw = torch.tensor([-2.0 + 0.5 * seed, -1.5 + 0.5 * seed, 0.5], requires_grad=True)
        opt = torch.optim.LBFGS([raw], max_iter=60, history_size=10, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            params = torch.nn.functional.softplus(raw)
            loss, n = 0.0, 0
            for d in train:
                s = world_scores(d, params)
                loss = loss + torch.nn.functional.cross_entropy(
                    s, torch.full((len(s),), d["t"], dtype=torch.long), reduction="sum")
                n += len(s)
            loss = loss / n
            loss.backward()
            return loss

        opt.step(closure)
        params = tuple(float(x) for x in torch.nn.functional.softplus(raw).detach())
        nll = 0.0
        for d in train:
            s = world_scores(d, params)
            nll += float(torch.nn.functional.cross_entropy(
                s, torch.full((len(s),), d["t"], dtype=torch.long), reduction="sum"))
        if nll < best[0]:
            best = (nll, params)
    return best[1]


def eval_post(data, params):
    return {d["i"]: torch.softmax(world_scores(d, params), -1).numpy() for d in data}


def metrics_for(data, posts, R):
    return xgame.evaluate(lambda d: torch.tensor(posts[d["i"]], dtype=torch.float32), data, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["avalon", "mafia"])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit", default="global", choices=["global", "rounds", "rule", "alpha", "rounds_alpha", "qwen"])
    args = ap.parse_args()

    data, R = build_features(args.dataset, args.scores)
    folds = [list(range(i, len(data), 5)) for i in range(5)]
    posts, params, fold_metrics = {}, [], []
    for fi, test in enumerate(folds):
        test_set = set(test)
        train = [data[i] for i in range(len(data)) if i not in test_set]
        p = (fit_params_grid(train) if args.fit == "global" else fit_params_rounds_alpha(train) if args.fit == "rounds_alpha" else fit_params_qwen(train) if args.fit == "qwen" else fit_params_alpha(train) if args.fit == "alpha" else fit_params_rule(train) if args.fit == "rule" else fit_params(train))
        params.append({"fold": fi, "alpha_early": p[0], "alpha_late": p[1], "gamma": p[2]})
        tr_nll = 0.0
        for d in train:
            s = world_scores(d, p)
            tr_nll += float(torch.nn.functional.cross_entropy(
                s, torch.full((len(s),), d["t"], dtype=torch.long), reduction="sum"))
        print(f"fold {fi}: alpha_early={p[0]:.3f} alpha_late={p[1]:.3f} gamma={p[2]:.3f} train_nll={tr_nll:.1f}", flush=True)
        for i in test:
            d = data[i]
            posts[i] = torch.softmax(world_scores(d, p), -1).numpy()
        fold_metrics.append(metrics_for([data[i] for i in test], posts, R))

    metrics = metrics_for(data, posts, R)
    uniform = xgame.evaluate(lambda d: torch.full((len(d["U"]), len(d["W"])), 1 / len(d["W"])), data, R)
    csp = xgame.evaluate(lambda d: xgame.csp_post(d, args.dataset, {}), data, R)
    res = {"dataset": args.dataset, "scores": Path(args.scores).name, "n_games": len(data),
           "params": params, "makto_belief": metrics, "uniform": uniform, "csp_strict": csp,
           "folds": fold_metrics,
           "fold_mean": {k: float(np.mean([f[k] for f in fold_metrics])) for k in fold_metrics[0] if k != "per_game"}}
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # Export every release-point world distribution for downstream use.
    payload, offsets = {}, [0]
    for d in data:
        pp = posts[d["i"]].astype(np.float32)
        payload[f"p_{d['i']}"] = pp
        offsets.append(offsets[-1] + len(pp))
    world_path = str(Path(args.out).with_suffix(".world.npz"))
    np.savez_compressed(world_path, offsets=np.asarray(offsets, np.int32),
                        round=np.concatenate([np.asarray(d["round"], np.int32) for d in data]),
                        **payload)
    res["world_scores_file"] = Path(world_path).name
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    keys = ("rig", "round_marginal_acc", "round_map_acc", "game_marginal_acc", "game_map_acc", "final_map_acc")
    print("MAKTO", {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float) and k in keys})
    print("CSP  ", {k: round(v, 4) for k, v in csp.items() if isinstance(v, float) and k in keys})
    print("FOLD", {k: round(v, 4) for k, v in res["fold_mean"].items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
