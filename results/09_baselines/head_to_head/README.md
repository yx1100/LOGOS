# Head-to-head comparison experiments

This folder adds the missing external-method comparisons for the LOGOS / SLB paper.

## What is compared

Main benchmark: **FanLang-9**, 9-player Chinese Werewolf (3 werewolves / 1 seer / 1 witch / 1 hunter / 3 villagers), confirmation set 1,100 games (26,285 release points; first 300 games = 7,281 points). Primary metric: **RIG_joint = 1 − NLL_world / ln(10,080)**; secondary: Brier, MAP per-seat accuracy, villager vote hit.

### Strict / reproduction-based head-to-head

| Method | Official code | What was run |
|---|---|---|
| **CSP4SDG** (AAAI 2026) | https://github.com/Nortrom1213/CSP4SDG (commit 7662c5c) | Official `SDGModel` constraint framework, extended with a Werewolf role schema and our speech-act constraints; hyperparameters tuned on dev; evaluated on confirmation. |
| **GRAIL** (ACL 2026) | https://github.com/shahabrrad/Bayesian-Avalon (in `external/grail_code`) | Belief-module reproduction on AvalonLogs, same training pool / 455 test games / 3 seeds; camp-level comparison because GRAIL outputs faction only. |

### Component-level reproduction

| Method | Official code | What was run |
|---|---|---|
| **Auditing** (2607.10814) | paper-linked repository (2607.10814) | v1 public-belief rules transcribed and replayed offline on FanLang-9; private confirmations omitted because the main RIG is a public posterior. This is not the full closed-loop Auditing system. |

## Results

See `summary.md` for the formatted table; source files:

- `csp4sdg_werewolf_conf1100.json` / `.npz`: CSP4SDG-Werewolf, conf 1,100.
- `csp4sdg_werewolf_conf300.json` / `.npz`: CSP4SDG-Werewolf, first 300.
- `csp4sdg_werewolf_tune.json`: dev grid search (90 configs). Best `A_base=6, w_accuse=0.1, w_defend=0.5, w_vote=0.2`, dev RIG 0.1930.
- `csp4sdg_validation.json`: official `SDGModel` vs vectorized adapter max absolute marginal difference **6.8e-14** on 5 dev games.
- `auditing_werewolf_tune.json`: v1/v2 scale grid; best v1 scale 0.3, dev RIG 0.0771.
- `auditing_werewolf_conf_full.json` / `.npz`: Auditing public belief, conf 1,100.

Key numbers:

| Method | Split | RIG | Brier | MAP | Vote hit |
|---|---|---:|---:|---:|---:|
| SLB (LOGOS, full_e2e4) | conf 1,100 | **0.4146** | 0.5479 | 0.5159 | 0.5958 |
| SLB (LOGOS, full_e2e4) | conf first 300 | **0.4125** | 0.5504 | 0.5144 | 0.5834 |
| Per-prefix LLM audit (calibrated) | conf first 300 | 0.1787 | 0.6345 | 0.4476 | 0.4803 |
| Audit + same speech acts | conf first 300 | 0.2137 | — | — | — |
| CSP4SDG-Werewolf (tuned) | conf 1,100 | 0.1917 | 0.6674 | 0.4074 | 0.4626 |
| CSP4SDG-Werewolf (tuned) | conf first 300 | 0.1853 | 0.6719 | 0.4111 | 0.4515 |
| Auditing v1（官方 RuleBasedRealtimeBeliefUpdater） | conf 1,100 | 0.0573 | 0.711 | 0.389 | 0.441 |

Paired difference (positive = SLB better, 95% CI by game cluster bootstrap):
- SLB − CSP4SDG (conf 1,100): **+0.2229 [+0.2147, +0.2310] RIG**
- SLB − CSP4SDG (conf first 300): **+0.2272 [+0.2107, +0.2425]**
- SLB − calibrated audit (conf first 300): +0.2338 [+0.2155, +0.2518]

Cross-game AvalonLogs (455 test games):
- 360-world RIG: LOGOS **0.0890** vs CSP4SDG default-weights same-parse reimplementation 0.0484; Δ +0.0406 [+0.0310, +0.0502].
- Camp-level RIG (15 evil pairs): LOGOS **0.1628** vs GRAIL 0.0606 vs GRAIL tuned 0.0771; LOGOS − GRAIL tuned **+0.0857 [+0.0700, +0.1008]**.

## Reproduce

```bash
cd <repo_root>
python baselines/validate_csp_official.py
python baselines/csp4sdg_werewolf.py tune
python - <<'PY'
import sys; sys.path.insert(0,'baselines'); import csp4sdg_werewolf as c
c.evaluate('conf', (6.,0.1,0.5,0.2))
PY
python baselines/auditing_werewolf.py tune
python baselines/make_summary.py
```

## Methods not run

- **Thinker** (2402.02330): official repo is data/demo only; full reproduction needs ChatGLM-6B listener fine-tuning + Thinker BC/PPO.
- **DVM** (2501.06695): no official code found; ChatGLM3-6B SFT + PPO.
- **MaKTO-Werewolf / MARBO**: official repos are self-play training frameworks; require Qwen2.5-14B SFT + vLLM + multi-agent games.
- **Auditing full platform**: closed-loop LLM games require API calls.
- **BOND / BSE / ToMAP / LBS / OBL / BAD / DeepRole**: different task or different role schema; not directly comparable.

See `baselines/reports/method_selection.md` for the full method-selection and code-availability notes.

## Official CSP4SDG AvalonLogs sanity check

The official `Avalon_Logs` pipeline was run with pure-rule conversion (`batch_convert_structured.py`) and `batch_solve_structured.py` on the 2,277 selected 6-player logs. 1,192 games / 4,974 quests produced solve files; at quest ends, the `+HypM` setting gives marginal accuracy **0.2267** and MAP accuracy **0.2467** (close to `xgame.py`'s CSP4SDG-style strict baseline 0.2257 / 0.2246). This pipeline emits only per-quest posteriors, not every release point, so its round-end RIG is not comparable to the all-release-point RIG in the main cross-game table; it is reported as an official-code sanity check (`results/head_to_head/csp4sdg_avalologs_official.json`).

## Model substitution pilot

See `results/head_to_head/model_substitution.md` and `model_inventory.json`.

- Local 4B models found: `Qwen/Qwen3.5-4B-Base`.
- Instruction checkpoint downloaded for pilots: `Qwen/Qwen3-4B-Instruct-2507` (4B, bf16).
- MaKTO-Werewolf native environment was patched (`baselines/makto_qwen/`) to use an OpenAI-compatible local Qwen server; a 3-game pilot was run (2/3 Villager wins); see makto_qwen_pilot.json. This is a **backbone-substitution smoke test**, not a reproduction of MaKTO's trained 14B policy. Thinker/DVM remain blocked because their official repos lack the required Thinker module/training code or any code.

- GPU training pilot config: `results/head_to_head/train_config.json`; 300-step adapter: `results/head_to_head/qwen4b_makto_lora_pilot.pt`; 2,000-step adapter/log: `results/head_to_head/qwen4b_makto_lora_2ksteps.pt` / `results/head_to_head/train_2ksteps.log` (see `gpu_training.md`).

## 六方法头对头对比（最终）

- 总表与统一口径：`UNIFIED_TABLE.md` / `unified_table.csv`（生成脚本 `build_unified_table.py`）。
- 结果分析（占优与不占优的解释）：`RESULT_ANALYSIS_CN.md`。
- 状态与未完整复现项：`SIX_METHOD_FINAL_STATUS.md`。
- 协议：`baselines/BENCHMARK_PROTOCOL.md`。
- 之前的 `six_methods_table.csv`、`cross_dataset_table.csv`、`six_methods_status.md`、`CROSS_DATASET_FINAL.md` 已被统一表取代；其中的旧数值（Auditing 0.0732 / 0.0797、Thinker 0.4886 / 0.5689、DVM 零样本等）不再使用。
