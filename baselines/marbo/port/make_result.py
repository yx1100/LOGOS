"""Assemble baselines/marbo/port/result.json from per-dataset eval files."""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next((p for p in [HERE, *HERE.parents] if (p / "method/belief/xgame.py").exists()), None)
sys.path.insert(0, str(HERE))
import baselines.marbo.port.marbo_port as MP  # noqa: E402

METRIC_KEYS = ("rig", "round_marginal_acc", "round_map_acc", "game_marginal_acc",
               "game_map_acc", "final_map_acc", "rounds", "games")


def strip_per_game(m):
    return {k: v for k, v in m.items() if k in METRIC_KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "result.json"))
    ap.add_argument("--avalon", default=str(HERE / "result_avalon.json"))
    ap.add_argument("--mafia", default=str(HERE / "result_mafia.json"))
    ap.add_argument("--avalonlogs", default=str(HERE / "result_avalonlogs.json"))
    ap.add_argument("--primary", default="role_g1")
    args = ap.parse_args()

    datasets = {}
    for name, path in [("avalon", args.avalon), ("mafia", args.mafia), ("avalonlogs", args.avalonlogs)]:
        p = pathlib.Path(path)
        if not p.exists():
            continue
        d = json.load(open(p, encoding="utf-8"))
        primary = d["variants"][args.primary]
        entry = {
            "n_games": d["n_games"],
            "n_release_points": d["n_release_points"],
            "diagnostics": d["diagnostics"],
            "uniform": strip_per_game(d["uniform"]),
            "csp_strict": strip_per_game(d["csp_strict"]),
            "csp_paper_weights": strip_per_game(d["csp_paper_weights"]) if ("csp_paper_weights" in d and name != "mafia") else None,
            "primary": {
                "variant": args.primary,
                "metrics": strip_per_game(primary["metrics"]),
                "fold_mean": primary["fold_mean"],
                "fold_std": primary["fold_std"],
                "params_per_fold": primary["params_per_fold"],
                "diff_vs_csp_strict": primary["diff_vs_csp_strict"],
                "diff_vs_uniform": primary["diff_vs_uniform"],
                "world_scores_file": primary["world_scores_file"],
            },
            "other_variants": {
                v: {
                    "metrics": strip_per_game(x["metrics"]),
                    "fold_mean": x["fold_mean"],
                    "fold_std": x["fold_std"],
                    "params_per_fold": x["params_per_fold"],
                    "diff_vs_csp_strict": x["diff_vs_csp_strict"],
                }
                for v, x in d["variants"].items() if v != args.primary
            },
        }
        datasets[name] = entry

    result = {
        "method": "MARBO official state-reconstruction adapter (native roles)",
        "paper": "MARBO: Relational Belief Grounding for LLM Agents in Social Deduction Games (EMNLP 2026)",
        "official_method": "MARBO: Relational Belief Grounding for LLM Agents in Social Deduction Games",
        "official_code": MP.files_manifest(),
        "paper_proxy": True,
        "status": "proxy — official MARBO trained checkpoint unavailable; local Qwen3-4B-Instruct-2507 zero-shot is substituted",
        "track": "A (streaming world belief) on Avalon-NLU / AvalonLogs / Mafia",
        "date": "2026-10-30",
        "protocol": {
            "data": "data/xgame_avalon.jsonl (20 games), data/xgame_mafia.jsonl (44 games), data/xgame_avalonlogs.jsonl (2277 games)",
            "folds": "5-fold cross-fitting by game index, folds = [range(i, n_games, 5) for i in range(5)]",
            "metrics": "xgame.evaluate: RIG = 1 - NLL_world / ln(n_worlds); round marginal/MAP at each round's last release point; final MAP at the last release point",
            "calibration": "beta_role / beta_evil / gamma fitted by grid search on the four training folds only; test folds untouched",
            "world_score": "S_t(w) = beta_role * mean_j log p_j(w_j) + beta_evil * mean_j 1[w_j in EVIL] logit p_j(evil) + gamma * ln(5) * rule_counts_t(w)",
        },
        "model": {
            "name": "Qwen/Qwen3-4B-Instruct-2507",
            "path": os.environ.get("QWEN_PATH", "Qwen/Qwen3-4B-Instruct-2507"),
            "inference": "local transformers bf16, RTX 3090, enable_thinking=False, no paid API",
            "paid_api": False,
            "estimated_cost_cny": 0.0,
            "state_samples": {"avalon": "5 stochastic samples at T=0.8", "mafia": "5 stochastic samples at T=0.8",
                              "avalonlogs": "1 greedy sample"},
            "prompt_counts": {"avalon": {"note": 83, "state": 1060},
                              "mafia": {"note": 150, "state": 1825},
                              "avalonlogs": {"note": 0, "state": 9502}},
        },
        "datasets": datasets,
        "fanlang9_decision_reference": {
            "path": "baselines/marbo/notes/result.json",
            "status": "legacy proxy (MaKTO v3 candidate scoring + Qwen predictor); not produced by this cross-game adapter",
        },
        "proxy_notes": [
            "The official MARBO repo does not release a trained checkpoint. Its agent is a 9-player Werewolf policy (Qwen2.5-14B + SFT/KTO); we only port the prompt/state-reconstruction/memory logic and use zero-shot Qwen3-4B-Instruct-2507.",
            "The official agent reconstructs beliefs from a player's private perspective (own role + private night actions). The benchmark is public-information only, so the adapter queries an impartial observer. No ground-truth role or private action is put into any prompt.",
            "Native role labels replace Werewolf labels; the official parser is extended with native-role aliases but keeps its JSON/'Player N' contract.",
            "State reconstruction is discrete label generation. We aggregate K samples into a per-seat label distribution and fit a label-temperature beta on training folds; this is a proxy for MARBO's internal belief state, which is not probabilistic in the official code.",
            "AvalonLogs has no speech; its prompts contain only proposals, party votes and quest results, so it is a belief-only corpus.",
            "The policy/decision side of MARBO (speech/vote/skill) is not implemented here because the cross-game corpora provide belief targets only; FanLang-9 decision results are in baselines/marbo/notes and are not this adapter's numbers.",
        ],
        "gaps": [
            "No official MARBO checkpoint or SFT/KTO training data.",
            "No 9-player Werewolf state-reconstruction run here; this adapter targets the three cross-game corpora.",
            "Impartial-observer prompt instead of per-player private perspective.",
            "Discrete label readout with finite samples, not a trained belief head.",
        ],
    }
    pathlib.Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out)
    for name, d in datasets.items():
        p = d["primary"]
        print(f"{name}: RIG {p['metrics']['rig']:.4f}  round_marg {p['metrics']['round_marginal_acc']:.4f}  "
              f"round_map {p['metrics']['round_map_acc']:.4f}  final {p['metrics']['final_map_acc']:.4f}")


if __name__ == "__main__":
    main()
