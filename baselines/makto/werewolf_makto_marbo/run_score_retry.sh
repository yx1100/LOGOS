#!/bin/bash
# Retry wrapper: pick the GPU with the most free memory, wait/retry if OOM.
cd "$(dirname "$0")" || exit 1
MODEL=Qwen/Qwen3-4B-Instruct-2507
ADAPTER=checkpoints/qwen4b_makto_lora_2ksteps.pt

run_one() {
  prompts=$1; out=$2; log=$3
  for attempt in 1 2 3 4 5 6 7 8; do
    read -r GPU FREE <<< "$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | sort -t',' -k2 -nr | head -1 | tr ',' ' ')"
    echo "=== attempt $attempt gpu=$GPU free=${FREE}MiB $(date) ===" >> "$log"
    if [ "${FREE:-0}" -lt 11500 ]; then
      echo "not enough free memory; waiting" >> "$log"
      sleep 120
      continue
    fi
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${PYTHON:-python} score_qwen.py \
      --prompts "$prompts" --out "$out" --model "$MODEL" --adapter "$ADAPTER" \
      --device "cuda:$GPU" --batch-size 2 --max-len 6400 >> "$log" 2>&1 && return 0
    echo "attempt $attempt failed (rc=$?), sleeping" >> "$log"
    sleep 120
  done
  return 1
}

if [ "$1" = "eval" ]; then
  run_one prompts_eval.jsonl scores_eval.npz score_eval.log
elif [ "$1" = "gate" ]; then
  run_one prompts_gate_sub.jsonl scores_gate.npz score_gate.log
elif [ "$1" = "all" ]; then
  run_one prompts_eval.jsonl scores_eval.npz score_eval.log && run_one prompts_gate_sub.jsonl scores_gate.npz score_gate.log
fi
