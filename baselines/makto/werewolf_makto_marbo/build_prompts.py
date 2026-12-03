"""Build MaKTO-Werewolf prompts for the FanLang-9 decision benchmark.

Usage (local repo):
    python build_prompts.py --split eval --out prompts_eval.jsonl
    python build_prompts.py --split gate --out prompts_gate.jsonl

Rows are aligned with ``results/05_decision/dgi_points.json[split]`` order.
"""
import argparse
import json
import os
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from baselines.makto.werewolf_makto_marbo.makto_policy import format_prompt  # noqa: E402

ROOT = pathlib.Path(os.environ.get("SLB_ROOT", HERE.parents[2]))


def load_games():
    return [json.loads(line) for line in open(ROOT / "data/games.jsonl", encoding="utf-8")
            if '"split": "conf"' in line]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "gate"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-kind-limit", type=int, default=None)
    ap.add_argument("--keep-out", default=None)
    args = ap.parse_args()

    games = load_games()
    points_path = pathlib.Path(args.points) if args.points else ROOT / "results/05_decision/dgi_points.json"
    points = json.load(open(points_path, encoding="utf-8"))[args.split]
    if args.limit:
        points = points[:args.limit]
    keep = list(range(len(points)))
    if args.per_kind_limit:
        counts, kept = {}, []
        for i, p in enumerate(points):
            k = p["kind"]
            if counts.get(k, 0) < args.per_kind_limit:
                counts[k] = counts.get(k, 0) + 1
                kept.append(i)
        keep = kept
        points = [points[i] for i in keep]

    lengths = []
    with open(args.out, "w", encoding="utf-8") as f:
        for i, p in enumerate(points):
            g = games[int(p["gi"])]
            system, user, prefix, cand = format_prompt(g, p)
            row = {
                "idx": i,
                "kind": p["kind"],
                "gi": int(p["gi"]),
                "seat": int(p["seat"]),
                "day": int(p["day"]),
                "cand": cand,
                "system": system,
                "user": user,
                "prefix": prefix,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            lengths.append(len(system) + len(user))
    lengths.sort()
    if args.keep_out:
        json.dump(keep, open(args.keep_out, "w"))
    print(f"wrote {len(points)} prompts -> {args.out}")
    print("char length: min %d p50 %d p90 %d p99 %d max %d" % (
        lengths[0], lengths[len(lengths) // 2], lengths[int(len(lengths) * 0.9)],
        lengths[int(len(lengths) * 0.99)], lengths[-1]))


if __name__ == "__main__":
    main()
