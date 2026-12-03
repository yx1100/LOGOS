# Head-to-head comparison experiments

Main benchmark: FanLang-9 9-player Werewolf, confirmation 1,100 games; C1 metrics are release-point RIG_joint = 1 - NLL_world / ln(10080).

| Method | Split | Points | RIG | Brier | MAP | Vote hit | Source |
|---|---|---:|---:|---:|---:|---:|---|
| SLB (LOGOS, full_e2e4) | conf 1,100 | 26285 | 0.4146 | 0.5479 | 0.5159 | 0.5958 | results/step2p64 + results/full_e2e4_acc.json |
| SLB (LOGOS, full_e2e4) | conf first 300 | 7281 | 0.4125 | 0.5504 | 0.5144 | 0.5834 | results/c1a_e2e4_v3.json + eval_300_e2e4_audit_v3.json |
| Per-prefix LLM audit (calibrated) | conf first 300 | 7281 | 0.1787 | 0.6345 | 0.4476 | 0.4803 | results/c1a_e2e4_v3.json |
| Audit + same speech acts | conf first 300 | 7281 | 0.2137 | — | — | — | results/c1a_e2e4_acts.json |
| CSP4SDG-Werewolf (official framework, tuned) | conf 1,100 | 26285 | 0.1917 | 0.6674 | 0.4074 | 0.4626 | results/head_to_head/csp4sdg_werewolf_conf1100.json |
| CSP4SDG-Werewolf (official framework, tuned) | conf first 300 | 7281 | 0.1853 | 0.6719 | 0.4111 | 0.4515 | results/head_to_head/csp4sdg_werewolf_conf300.json |
| Auditing v1 (official RuleBasedRealtimeBeliefUpdater) | conf 1,100 | 26285 | 0.0573 | 0.711 | 0.389 | 0.441 | results/09_baselines/head_to_head/auditing_v2_official_track_a.json |

Note: the Auditing row is a **component-level public-belief reproduction** (v1 rules, private confirmations omitted), not the full closed-loop Auditing system.

## Paired differences (positive = SLB better)

- SLB_minus_CSP4SDG_conf1100: +0.2229 [+0.2147, +0.2310]
- SLB_minus_CSP4SDG_conf300: +0.2272 [+0.2107, +0.2425]
- SLB_minus_audit_conf300: +0.2338 [+0.2155, +0.2518]
- SLB_minus_audit_acts_conf300: +0.1988 [+0.1822, +0.2152]

## Cross-game AvalonLogs (455 test games)

- RIG (360 legal worlds): LOGOS 0.0890 vs CSP4SDG default weights 0.0484
- Camp-level RIG (15 evil pairs): LOGOS 0.1628 vs GRAIL 0.0606 vs GRAIL tuned 0.0771; LOGOS − GRAIL tuned +0.0857 [+0.0700, +0.1008]

## Methods not run

- Thinker (2402.02330): no training code/model; 6B SFT + PPO
- DVM (2501.06695): no official code; ChatGLM3-6B SFT + PPO
- MaKTO-Werewolf: SFT of Qwen2.5-14B + vLLM self-play
- MARBO: MaKTO-based agent training/self-play
- Auditing full platform: LLM closed-loop games require API

### Not applicable to this benchmark

- BOND (CaSiNo negotiation)
- BSE (Tiger POMDP / red-team graph)
- ToMAP (debate persuasion)
- LBS/OBL/BAD (cooperative card games)

## Official-code sanity check

- Official CSP4SDG `Avalon_Logs` pipeline (pure-rule conversion + `batch_solve_structured.py`) on 2,277 selected logs: 1,192 games / 4,974 quests; at quest ends, `+HypM` marginal 0.2267 / MAP 0.2467 (round-end only; `csp4sdg_avalologs_official.json`).
