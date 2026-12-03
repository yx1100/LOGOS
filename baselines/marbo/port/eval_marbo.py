"""Calibrate MARBO state-reconstruction beliefs and evaluate with xgame.prepare/evaluate.

For every release point the latest causal checkpoint is used.  The checkpoint
label distribution is converted to a world feature

    role_logp_t(w) = mean_j log p_j(role of seat j in w)
    evil_logit_t(w) = mean_j 1[w_j in EVIL] * logit p_j(evil)

and the world score is

    S_t(w) = beta_role * role_logp_t(w) + beta_evil * evil_logit_t(w)
             + gamma * xgame.prepare(...)['off'][t, w]

where ``off = ln(5) * rule_counts`` is exactly the public rule factor used by
``xgame.csp_post`` / ``csp_strict``.  ``beta_*`` and ``gamma`` are fitted on the
four training folds only (grid search on NLL); the test fold is untouched.
"""
import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / "method/belief/xgame.py").exists()), None)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import method.belief.xgame as xgame  # noqa: E402
import baselines.marbo.port.marbo_port as MP  # noqa: E402

xgame.DEV = "cpu"

ROLE_BETAS = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
EVIL_BETAS = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]


def data_file(dataset):
    for base in (HERE / "data", ROOT / "data"):
        p = base / f"xgame_{dataset}.jsonl"
        if p.exists():
            return p
    raise FileNotFoundError(f"xgame_{dataset}.jsonl not found")


def load_games(dataset):
    return [json.loads(line) for line in open(data_file(dataset), encoding="utf-8")]


def load_state_jobs(path):
    metas = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        metas.append(r)
    return metas


def load_predictions(path, dataset):
    """Group sample raws per job, keeping the first occurrence of each sample id."""
    by_job = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        by_job[r["job_id"]].setdefault(int(r.get("sample", 0)), r["raw"])
    return {job: [raws[k] for k in sorted(raws)] for job, raws in by_job.items()}


def label_counts_from_preds(raws, dataset, n_roles, n_seats, alpha=0.5):
    counts = np.zeros((n_seats, n_roles), dtype=np.float64)
    for raw in raws:
        parsed = MP.parse_state_reconstruction(raw, dataset)
        for seat, role in parsed.items():
            if role is None:
                continue
            if 1 <= seat <= n_seats and role in MP.DATASETS[dataset]["roles"]:
                counts[seat - 1, MP.DATASETS[dataset]["roles"].index(role)] += 1
    valid = counts.sum(1, keepdims=True)
    p = (counts + alpha) / (valid + alpha * n_roles)
    for j in range(n_seats):
        if valid[j, 0] == 0:
            p[j] = 1.0 / n_roles
    return p, counts


def build_data(dataset, jobs_path, pred_path):
    games = load_games(dataset)
    data = xgame.prepare(games, dataset, use_acts=False)
    metas = load_state_jobs(jobs_path)
    preds = load_predictions(pred_path, dataset)
    R = len(games[0]["role_set"])
    cfg = MP.DATASETS[dataset]
    roles = cfg["roles"]
    evil_idx = [roles.index(r) for r in cfg["evil"]]

    cps_by_gi = defaultdict(list)
    for m in metas:
        gi = int(m["gi"])
        n = games[gi]["n"]
        p, counts = label_counts_from_preds(preds.get(m["job_id"], []), dataset, R, n)
        cps_by_gi[gi].append({"cut": int(m["cut"]), "round": int(m["round"]), "kind": m["kind"],
                              "p": p, "counts": counts, "n_samples": len(preds.get(m["job_id"], []))})

    diag = {"n_checkpoints": 0, "n_samples": 0, "unknown_rate": 0.0, "seat_acc": 0.0,
            "exact_world": 0.0, "evil_auc": 0.0, "evil_topk_recall": 0.0, "n_seat_labels": 0}
    seat_ok = 0
    exact_ok = 0
    n_cp = 0
    n_labels = 0
    n_unknown = 0
    auc_pairs = []
    topk_hit = 0
    topk_tot = 0
    round_stats = defaultdict(lambda: {"checkpoints": 0, "seats": 0, "unknown": 0, "correct": 0})

    for gi, d in enumerate(data):
        g = games[gi]
        W = d["W"].numpy()
        T = len(d["round"])
        role_logp = np.zeros((T, W.shape[0]), dtype=np.float32)
        evil_logit = np.zeros((T, W.shape[0]), dtype=np.float32)
        cps = sorted(cps_by_gi.get(gi, []), key=lambda c: c["cut"])
        truth = np.array([g["role_set"].index(g["roles"][str(s)]) for s in range(1, g["n"] + 1)])
        j = -1
        for ti, ei in enumerate([i for i, e in enumerate(g["events"]) if e["release"]]):
            while j + 1 < len(cps) and cps[j + 1]["cut"] <= ei:
                j += 1
            if j >= 0:
                cp = cps[j]
                p = cp["p"]
                logp = np.log(np.clip(p, 1e-9, 1.0))
                role_logp[ti] = logp[np.arange(g["n"])[None, :], W].sum(1) / g["n"]
                p_evil = p[:, evil_idx].sum(1)
                logit = np.log(np.clip(p_evil, 1e-6, 1 - 1e-6) / np.clip(1 - p_evil, 1e-6, 1 - 1e-6))
                evil_logit[ti] = ((np.isin(W, evil_idx).astype(np.float64) * logit[None, :]).sum(1)) / g["n"]
        d["role_logp"] = torch.tensor(role_logp, dtype=torch.float32)
        d["evil_logit"] = torch.tensor(evil_logit, dtype=torch.float32)
        d["key"] = tuple(g["quota"])

        # Diagnostics over checkpoints (not release points).
        for cp in cps:
            n_cp += 1
            p = cp["p"]
            pred = p.argmax(1)
            ok = pred == truth
            seat_ok += int(ok.sum())
            exact_ok += int(ok.all())
            n_labels += len(truth)
            # Unknown is inferred when the distribution is exactly uniform.
            unk_row = int(np.sum(np.abs(p - 1.0 / R).max(1) < 1e-9))
            n_unknown += unk_row
            rs = round_stats[int(cp["round"])]
            rs["checkpoints"] += 1
            rs["seats"] += len(truth)
            rs["unknown"] += unk_row
            rs["correct"] += int(ok.sum())
            p_evil = p[:, evil_idx].sum(1)
            true_evil = np.isin(truth, evil_idx).astype(int)
            for s in range(g["n"]):
                auc_pairs.append((float(p_evil[s]), int(true_evil[s])))
            k = int(true_evil.sum())
            if k:
                top = set(np.argsort(-p_evil)[:k].tolist())
                topk_hit += len(top & set(np.flatnonzero(true_evil).tolist()))
                topk_tot += k
    diag["n_checkpoints"] = n_cp
    diag["n_samples"] = int(sum(c["n_samples"] for cs in cps_by_gi.values() for c in cs))
    diag["n_seat_labels"] = n_labels
    diag["unknown_rate"] = float(n_unknown / max(n_labels, 1))
    diag["seat_acc"] = float(seat_ok / max(n_labels, 1))
    diag["exact_world"] = float(exact_ok / max(n_cp, 1))
    diag["evil_topk_recall"] = float(topk_hit / max(topk_tot, 1))
    # Rank-based AUC (Mann-Whitney).
    pos = [p for p, y in auc_pairs if y == 1]
    neg = [p for p, y in auc_pairs if y == 0]
    if pos and neg:
        wins = 0.0
        for p in pos:
            wins += sum(1.0 for q in neg if p > q) + 0.5 * sum(1.0 for q in neg if p == q)
        diag["evil_auc"] = float(wins / (len(pos) * len(neg)))
    else:
        diag["evil_auc"] = float("nan")
    diag["by_round"] = {
        int(rd): {
            "checkpoints": v["checkpoints"],
            "seats": v["seats"],
            "unknown_rate": float(v["unknown"] / max(v["seats"], 1)),
            "seat_acc": float(v["correct"] / max(v["seats"], 1)),
        }
        for rd, v in sorted(round_stats.items())
    }
    return data, R, diag


def group_stack(data_list):
    groups = defaultdict(list)
    for d in data_list:
        groups[d["key"]].append(d)
    out = []
    for key, ds in groups.items():
        out.append({
            "role_logp": torch.cat([d["role_logp"] for d in ds], 0),
            "evil_logit": torch.cat([d["evil_logit"] for d in ds], 0),
            "off": torch.cat([d["off"] for d in ds], 0),
            "t": torch.cat([torch.full((len(d["round"]),), int(d["t"]), dtype=torch.long) for d in ds], 0),
            "n": len(ds),
        })
    return out


def nll(groups, br=0.0, be=0.0, gamma=0.0):
    total = 0.0
    for g in groups:
        s = br * g["role_logp"] + be * g["evil_logit"] + gamma * g["off"]
        total += float(F.cross_entropy(s, g["t"], reduction="sum"))
    return total


def fit_grid(train, variant):
    groups = group_stack(train)
    fast = sum(len(d["round"]) for d in train) > 20000
    role_betas = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0] if fast else ROLE_BETAS
    evil_betas = [0.0, 0.05, 0.1, 0.2, 0.5] if fast else EVIL_BETAS
    gammas = [0.0, 0.5, 1.0, 2.0] if fast else GAMMAS
    best = (float("inf"), (0.0, 0.0, 0.0))
    if variant == "role":
        betas = role_betas
        for br in betas:
            for gamma in gammas:
                v = nll(groups, br, 0.0, gamma)
                if v < best[0]:
                    best = (v, (br, 0.0, gamma))
    elif variant == "evil":
        for be in evil_betas:
            for gamma in gammas:
                v = nll(groups, 0.0, be, gamma)
                if v < best[0]:
                    best = (v, (0.0, be, gamma))
    elif variant == "qwen_only":
        for br in role_betas:
            v = nll(groups, br, 0.0, 0.0)
            if v < best[0]:
                best = (v, (br, 0.0, 0.0))
    elif variant == "rule_only":
        for gamma in gammas:
            v = nll(groups, 0.0, 0.0, gamma)
            if v < best[0]:
                best = (v, (0.0, 0.0, gamma))
    elif variant == "role_g1":
        for br in role_betas:
            v = nll(groups, br, 0.0, 1.0)
            if v < best[0]:
                best = (v, (br, 0.0, 1.0))
    elif variant == "evil_g1":
        for be in evil_betas:
            v = nll(groups, 0.0, be, 1.0)
            if v < best[0]:
                best = (v, (0.0, be, 1.0))
    elif variant == "hybrid_g1":
        for br in ([0.0, 0.1, 0.2] if fast else [0.0, 0.05, 0.1, 0.2, 0.4]):
            for be in ([0.0, 0.05, 0.1] if fast else [0.0, 0.05, 0.1, 0.2]):
                v = nll(groups, br, be, 1.0)
                if v < best[0]:
                    best = (v, (br, be, 1.0))
    elif variant == "hybrid":
        for br in ([0.0, 0.1, 0.2] if fast else [0.0, 0.05, 0.1, 0.2, 0.4]):
            for be in ([0.0, 0.05, 0.1] if fast else [0.0, 0.05, 0.1, 0.2]):
                for gamma in ([0.0, 1.0] if fast else [0.0, 0.5, 1.0, 2.0]):
                    v = nll(groups, br, be, gamma)
                    if v < best[0]:
                        best = (v, (br, be, gamma))
    else:
        raise ValueError(variant)
    return best


def world_scores(d, params):
    br, be, gamma = params
    return br * d["role_logp"] + be * d["evil_logit"] + gamma * d["off"]


def eval_posts(data, params):
    return {d["i"]: torch.softmax(world_scores(d, params), -1) for d in data}


def metrics(data, posts, R):
    return xgame.evaluate(lambda d: posts[d["i"]], data, R)


def run_cv(data, R, variants):
    folds = [list(range(i, len(data), 5)) for i in range(5)]
    out = {}
    for variant in variants:
        all_posts = {}
        fold_metrics = []
        params = []
        for fi, test in enumerate(folds):
            test_set = set(test)
            train = [data[i] for i in range(len(data)) if i not in test_set]
            best_nll, best_params = fit_grid(train, variant)
            params.append({"fold": fi, "beta_role": best_params[0], "beta_evil": best_params[1],
                           "gamma": best_params[2], "train_nll": best_nll})
            posts = eval_posts([data[i] for i in test], best_params)
            all_posts.update(posts)
            fold_metrics.append(metrics([data[i] for i in test], posts, R))
        overall = metrics(data, all_posts, R)
        fold_mean = {k: float(np.mean([f[k] for f in fold_metrics])) for k in fold_metrics[0] if k != "per_game"}
        fold_std = {k: float(np.std([f[k] for f in fold_metrics])) for k in fold_metrics[0] if k != "per_game"}
        out[variant] = {"metrics": overall, "fold_mean": fold_mean, "fold_std": fold_std,
                        "folds": fold_metrics, "params_per_fold": params,
                        "world_posts": all_posts}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(MP.DATASETS))
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="role,evil,qwen_only,rule_only,hybrid")
    args = ap.parse_args()

    data, R, diag = build_data(args.dataset, args.jobs, args.preds)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    cv = run_cv(data, R, variants)

    uniform = xgame.evaluate(lambda d: torch.full((len(d["round"]), len(d["W"])), 1 / len(d["W"])), data, R)
    csp = xgame.evaluate(lambda d: xgame.csp_post(d, args.dataset, {}), data, R)
    csp_paper = xgame.evaluate(lambda d: xgame.csp_post(d, args.dataset, {}, paper=True), data, R)

    out = {"dataset": args.dataset, "n_games": len(data), "n_release_points": sum(len(d["round"]) for d in data),
           "diagnostics": diag, "uniform": uniform, "csp_strict": csp, "csp_paper_weights": csp_paper, "variants": {}}
    for variant, res in cv.items():
        res = dict(res)
        posts = res.pop("world_posts")
        res["diff_vs_csp_strict"] = xgame.boot(res["metrics"]["per_game"], csp["per_game"])
        res["diff_vs_uniform"] = xgame.boot(res["metrics"]["per_game"], uniform["per_game"])
        out["variants"][variant] = res
        # Export posteriors for downstream/audit use.
        payload = {}
        offsets = [0]
        for d in data:
            payload[f"p_{d['i']}"] = posts[d["i"]].numpy().astype(np.float32)
            offsets.append(offsets[-1] + len(d["round"]))
        npz_path = str(pathlib.Path(args.out).with_suffix(f".{variant}.world.npz"))
        np.savez_compressed(
            npz_path,
            offsets=np.asarray(offsets, np.int32),
            round=np.concatenate([np.asarray(d["round"], np.int32) for d in data]),
            **payload,
        )
        res["world_scores_file"] = pathlib.Path(npz_path).name
    pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    keys = ("rig", "round_marginal_acc", "round_map_acc", "game_marginal_acc", "game_map_acc", "final_map_acc")
    print(f"=== {args.dataset}: {len(data)} games, {out['n_release_points']} release points ===")
    for name, x in [("uniform", uniform), ("csp_strict", csp)] + [(v, cv[v]["metrics"]) for v in variants]:
        print(f"{name:10s} " + "  ".join(f"{k}={x[k]:.4f}" for k in keys if k in x))
    print("diag", {k: round(v, 4) if isinstance(v, float) else v for k, v in diag.items()})


if __name__ == "__main__":
    main()
