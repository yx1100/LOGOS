"""Tune temperature on gate points and evaluate MaKTO candidate distributions."""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(__import__("os").environ.get("SLB_ROOT", HERE.parents[2]))
sys.path.insert(0, str(ROOT / "baselines"))
import baselines._shared.decision_eval as decision_eval  # noqa: E402

KINDS = ["vote", "witch", "kill", "check", "hunter"]
GRID = [0.25, 0.33, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0]


def load_scores(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return d["lp"], d["mask"]


def probs(lp_row, cand, temperature, bias=None, kind=None):
    z = np.array([lp_row[cand.index(c)] for c in cand], dtype=np.float64)
    if bias is not None:
        z = z - np.array([bias[kind][str(c)] for c in cand], dtype=np.float64)
    z = z / temperature
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def target_nll(prob, point, games):
    roles = {int(s): decision_eval.ROLE_ID[x] for s, x in games[int(point["gi"])]["roles"].items()}
    tgt = decision_eval.TARGET[point["kind"]]
    mask = np.array([roles[int(c)] in tgt for c in point["cand"]], bool)
    if not mask.any():
        return None
    return float(-np.log(max(prob[mask].sum(), 1e-12)))


def estimate_mean_bias(gate_lp, gate_points):
    """Per-kind per-digit mean log-prob over gate points where the digit is a candidate.

    This removes the model's unconditional seat-token preference without using labels.
    """
    from collections import defaultdict
    vals = defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(gate_points):
        for k, c in enumerate(p["cand"]):
            vals[p["kind"]][int(c)].append(float(gate_lp[i, k]))
    out = {}
    for kind, d in vals.items():
        per = {str(c): (float(np.mean(v)) if v else 0.0) for c, v in d.items()}
        # any unseen digit on this kind: use the mean over seen digits
        seen_mean = float(np.mean([v for v in per.values()])) if per else 0.0
        out[kind] = {str(c): per.get(str(c), seen_mean) for c in range(1, 10)}
    return out


def tune(gate_lp, gate_points, games, bias=None):
    best = {}
    for kind in KINDS:
        idx = [i for i, p in enumerate(gate_points) if p["kind"] == kind]
        scores = []
        for T in GRID:
            nlls = []
            for i in idx:
                p = probs(gate_lp[i], gate_points[i]["cand"], T, bias, kind)
                v = target_nll(p, gate_points[i], games)
                if v is not None:
                    nlls.append(v)
            scores.append((float(np.mean(nlls)), T))
        nll, T = min(scores)
        best[kind] = {"temperature": T, "gate_target_nll": nll, "n": len(idx)}
        print(f"tune {kind}: T={T} gate NLL={nll:.4f}")
    return best


def per_point_metrics(preds, points, games):
    hit, nll = [], []
    for p, q in zip(points, preds):
        roles = {int(s): decision_eval.ROLE_ID[x] for s, x in games[int(p["gi"])]["roles"].items()}
        tgt = decision_eval.TARGET[p["kind"]]
        mask = np.array([roles[int(c)] in tgt for c in p["cand"]], bool)
        q = np.asarray(q, float)
        hit.append(float(mask[int(np.argmax(q))]))
        nll.append(float(-np.log(max(q[mask].sum(), 1e-12))) if mask.any() else 27.631)
    return np.array(hit), np.array(nll)


def bootstrap_ci(hit, nll, n_boot=1000, seed=20261030):
    rng = np.random.default_rng(seed)
    n = len(hit)
    rh, rn = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rh.append(hit[idx].mean())
        rn.append(nll[idx].mean())
    return ([float(np.percentile(rh, 2.5)), float(np.percentile(rh, 97.5))],
            [float(np.percentile(rn, 2.5)), float(np.percentile(rn, 97.5))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-scores", required=True)
    ap.add_argument("--eval-scores", required=True)
    ap.add_argument("--points", default=str(ROOT / "results/05_decision/dgi_points.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pred-out", default=None)
    ap.add_argument("--bias", default=None)
    ap.add_argument("--gate-keep", default=None)
    ap.add_argument("--method", default="MaKTO-Werewolf (v3 prompt, Qwen3-4B-Instruct-2507 + MaKTO LoRA)")
    ap.add_argument("--model", default="Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default="results/09_baselines/head_to_head/qwen4b_makto_lora_2ksteps.pt")
    args = ap.parse_args()

    games = decision_eval.games_conf()
    d = json.load(open(args.points, encoding="utf-8"))
    gate_points, eval_points = d["gate"], d["eval"]
    if args.gate_keep:
        keep = json.load(open(args.gate_keep, encoding="utf-8"))
        gate_points = [gate_points[i] for i in keep]
        print(f"gate subset: {len(gate_points)} points")
    gate_lp, _ = load_scores(args.gate_scores)
    eval_lp, _ = load_scores(args.eval_scores)

    bias = json.load(open(args.bias, encoding="utf-8")) if args.bias else None

    # Tune and score calibration modes on gate; pick the best gate target NLL.
    mean_bias = estimate_mean_bias(gate_lp, gate_points)
    modes = [("raw", None), ("mean_bias", mean_bias)]
    if bias is not None:
        modes.append(("digit_bias", bias))
    compare, tuned_by_mode, gate_res_by_mode = {}, {}, {}
    for name, b in modes:
        t = tune(gate_lp, gate_points, games, b)
        preds = [probs(gate_lp[i], p["cand"], t[p["kind"]]["temperature"], b, p["kind"])
                 for i, p in enumerate(gate_points)]
        r = decision_eval.evaluate(preds, gate_points, games)
        compare[name] = {"hit": r["hit"], "target_nll": r["target_nll"]}
        tuned_by_mode[name] = t
        gate_res_by_mode[name] = r

    mode = min(compare, key=lambda k: compare[k]["target_nll"])
    final_bias = dict(modes)[mode]
    tuned = tuned_by_mode[mode]
    gate_res = gate_res_by_mode[mode]
    eval_preds = [probs(eval_lp[i], p["cand"], tuned[p["kind"]]["temperature"], final_bias, p["kind"])
                  for i, p in enumerate(eval_points)]
    eval_res = decision_eval.evaluate(eval_preds, eval_points, games)

    # Content-free reference: uniform over candidates.
    ref_hit, ref_nll = [], []
    for p in eval_points:
        roles = {int(s): decision_eval.ROLE_ID[x] for s, x in games[int(p["gi"])]["roles"].items()}
        mask = np.array([roles[int(c)] in decision_eval.TARGET[p["kind"]] for c in p["cand"]], bool)
        ref_hit.append(float(mask.mean()))
        ref_nll.append(float(-np.log(max(mask.mean(), 1e-12))) if mask.any() else 27.631)

    hit_arr, nll_arr = per_point_metrics(eval_preds, eval_points, games)
    hit_ci, nll_ci = bootstrap_ci(hit_arr, nll_arr)

    result = {
        "method": args.method,
        "track": "B decision",
        "decision_only": True,
        "model": args.model,
        "adapter": args.adapter,
        "protocol": {
            "data": "FanLang-9 confirmation games 0-299",
            "eval_points": len(eval_points),
            "gate_points": len(gate_points),
            "gate_range": "confirmation games 300-599",
            "distribution": "softmax over candidate next-token log-probs after MaKTO v3 answer prefix; per-kind temperature tuned on gate",
            "target": decision_eval.TARGET,
        },
        "tuning": tuned,
        "calibration": {"mode": mode, "gate_compare": compare,
                        "mean_bias": mean_bias,
                        "tuned": {k: v for k, v in tuned.items()}},
        "gate": gate_res,
        "n": eval_res["n"],
        "hit": eval_res["hit"],
        "target_nll": eval_res["target_nll"],
        "by_kind": eval_res["by_kind"],
        "reference_uniform": {"expected_hit": float(np.mean(ref_hit)),
                              "target_nll": float(np.mean(ref_nll))},
        "hit_ci95": hit_ci,
        "target_nll_ci95": nll_ci,
        "marbo": {
            "status": "not_run",
            "reason": "MARBO official code requires sequential state-reconstruction / belief-memory calls per game; no trained MARBO checkpoint is available. A no-belief run would be MaKTO-English, not MARBO. See NOTES.md section 6.",
        },
    }
    pathlib.Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("n", "hit", "target_nll", "by_kind")},
                     ensure_ascii=False, indent=1))

    if args.pred_out:
        with open(args.pred_out, "w", encoding="utf-8") as f:
            for p, q in zip(eval_points, eval_preds):
                roles = {int(s): decision_eval.ROLE_ID[x] for s, x in games[int(p["gi"])]["roles"].items()}
                tgt = decision_eval.TARGET[p["kind"]]
                hit_mask = np.array([roles[int(c)] in tgt for c in p["cand"]], bool)
                f.write(json.dumps({
                    "kind": p["kind"], "gi": int(p["gi"]), "seat": int(p["seat"]), "day": int(p["day"]),
                    "cand": [int(c) for c in p["cand"]], "p": [float(x) for x in q],
                    "human": int(p["human"]), "hit": bool(hit_mask[int(np.argmax(q))]),
                }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
