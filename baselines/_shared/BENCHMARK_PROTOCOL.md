# Common benchmark protocol for external methods

This file defines what "same dataset, benchmark and metric" means for the six external methods.

## Data

- Main corpus: FanLang-9 9-player Werewolf, 2,284 games: dev 600 + extra 584 (training/tuning), confirmation 1,100 (evaluation).
- Public events: `data/games.jsonl`, one JSON per game with `events` and `release` flags; `data/acts_raw_{split}.jsonl` contains the speech-act parse.
- 10,080 quota-legal roles per game (3 Werewolf, 1 Seer, 1 Witch, 1 Hunter, 3 Villager); release-point order is exactly `common.build_index()` (`26,285` points on conf; `7,281` on first 300).

## Track A: streaming belief

Every method must output, for every release point, a score over the 10,080 legal worlds (or an equivalent per-seat role distribution convertible to a world score).

Metrics (same as paper):
- `RIG_joint = 1 - NLL_world / ln(10080)` (primary)
- Brier, marginal accuracy, MAP RIA, MAP exact, wolf AUC, role identification, villager vote hit.

## Track B: decision points

`results/05_decision/dgi_points.json` gives 2,716 evaluation + 2,623 calibration points. Each has:
`kind ∈ {vote,witch,hunter,kill,check}`, game index `gi`, decision seat, candidates `cand`, human choice `human`, and `point` = release-point index before the decision.

For a method's candidate distribution `p(c)`:
- top-1 hit = the chosen candidate's true role is in the target role set (`vote/witch/hunter/check`: Werewolf; `kill`: Seer/Witch/Hunter).
- target NLL = `-log sum_{c in candidates with target role} p(c)`.
- Decision metrics are computed on the 2,716 evaluation points; calibration points 300–599 can be used for any temperature/weight tuning but must not be used for evaluation.

## Methods

| Method | Track A (belief) | Track B (decision) |
|---|---|---|
| CSP4SDG | yes (constraint posterior) | derive from posterior |
| GRAIL | yes (factor graph belief) | derive from posterior |
| Auditing | yes (v1/v2 rule belief, public or seat view) | derive from belief |
| Thinker | only if its Listener/Thinker exposes role beliefs; otherwise decision-only | native agent |
| DVM | Predictor role belief | Decider native agent |
| MaKTO / MARBO | only if state-reconstruction role prediction is available; otherwise decision-only | native agent |

Any method that cannot produce a world-level belief must still be run on Track B and declared decision-only; it cannot be silently compared on RIG.

## Tuning

All hyperparameters are tuned on dev 600 (and/or calibration points 300–599 where appropriate); confirmation 1,100 / eval 0–299 are held out. Report best dev config and final eval result.
