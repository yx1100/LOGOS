# External-method adapters (six-method benchmark)

| Method | Code / result | Status |
|---|---|---|
| CSP4SDG | `baselines/csp4sdg/csp4sdg_werewolf.py`; `results/09_baselines/head_to_head/csp4sdg_werewolf_*` | Track A+B done |
| GRAIL | `baselines/grail/grail_werewolf.py`; `results/09_baselines/head_to_head/grail_werewolf_*` | Track A+B GRAIL-style adaptation |
| Auditing | `baselines/auditing/auditing_werewolf.py` (v1/v2 public); `results/09_baselines/head_to_head/auditing_*` | Track A+B public rules |
| Thinker | `baselines/thinker/werewolf/` | Track B BC-proxy; no official Thinker module |
| DVM | `baselines/dvm/werewolf/` | Predictor + Decider reimplemented; Track A (checkpoint belief) and Track B done |
| MaKTO / MARBO | `baselines/makto/werewolf_makto_marbo/` | MaKTO Track B Qwen v3 prompt done; full KTO/PPO missing; MARBO Track A state reconstruction done |

Common protocol: `baselines/_shared/BENCHMARK_PROTOCOL.md`. Decision metrics: `baselines/_shared/decision_eval.py`.
Do not interpret a proxy as the official method; each directory's `NOTES.md`/`result.json` records the gap.
