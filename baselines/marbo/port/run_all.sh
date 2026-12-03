#!/usr/bin/env bash
# Reproduce the MARBO native-role belief adapter on GPU server.
# Run from baselines/marbo/port on the GPU host; no paid API.
set -euo pipefail
PY=${PY:-${PYTHON:-python}}
cd "$(dirname "$0")"
mkdir -p cache logs

# 1) Vote-phase notes (official vote prompt; only the notes field is used).
$PY build_jobs.py --dataset avalon --stage note --out cache/jobs_avalon_note.jsonl
$PY build_jobs.py --dataset mafia  --stage note --out cache/jobs_mafia_note.jsonl

# 2) State-reconstruction jobs (AvalonLogs has no notes: no-speech corpus).
$PY build_jobs.py --dataset avalonlogs --stage state --exclude-kinds pre_speech,post_speech --out cache/jobs_avalonlogs_state.jsonl

# 3) Local Qwen3-4B inference.  Use two GPUs; see README/NOTES for device choice.
$PY run_qwen.py --jobs cache/jobs_avalon_note.jsonl --out cache/pred_avalon_note.jsonl --gpu 0 --batch 8 --samples 1 --temperature 0 --max-new 360
$PY run_qwen.py --jobs cache/jobs_mafia_note.jsonl  --out cache/pred_mafia_note.jsonl  --gpu 1 --batch 8 --samples 1 --temperature 0 --max-new 360

$PY build_jobs.py --dataset avalon --stage state --notes cache/pred_avalon_note.jsonl --out cache/jobs_avalon_state.jsonl
$PY build_jobs.py --dataset mafia  --stage state --notes cache/pred_mafia_note.jsonl  --out cache/jobs_mafia_state.jsonl

$PY run_qwen.py --jobs cache/jobs_avalon_state.jsonl --out cache/pred_avalon_state.jsonl --gpu 0 --batch 8  --samples 5 --temperature 0.8 --max-new 180
$PY run_qwen.py --jobs cache/jobs_mafia_state.jsonl  --out cache/pred_mafia_state.jsonl  --gpu 1 --batch 8 --samples 5 --temperature 0.8 --max-new 220
$PY run_qwen.py --jobs cache/jobs_avalonlogs_state.jsonl --out cache/pred_avalonlogs_state.jsonl --gpu 0 --batch 16 --samples 1 --temperature 0 --max-new 160

# 4) Evaluate with xgame.prepare / xgame.evaluate (CPU is enough).
$PY eval_marbo.py --dataset avalon     --jobs cache/jobs_avalon_state.jsonl     --preds cache/pred_avalon_state.jsonl     --out result_avalon.json
$PY eval_marbo.py --dataset mafia      --jobs cache/jobs_mafia_state.jsonl      --preds cache/pred_mafia_state.jsonl      --out result_mafia.json
$PY eval_marbo.py --dataset avalonlogs --jobs cache/jobs_avalonlogs_state.jsonl --preds cache/pred_avalonlogs_state.jsonl --out result_avalonlogs.json
$PY make_result.py
