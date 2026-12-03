#!/bin/bash
# Chunked, resumable scoring. Usage: run_chunks.sh prompts.jsonl outdir chunk_size
cd "$(dirname "$0")" || exit 1
PROMPTS=$1
OUTDIR=$2
CHUNK=${3:-250}
START=${4:-0}
END=${5:-0}
MODEL=Qwen/Qwen3-4B-Instruct-2507
ADAPTER=checkpoints/qwen4b_makto_lora_2ksteps.pt
mkdir -p "$OUTDIR"
N=$(wc -l < "$PROMPTS")
if [ "$END" -eq 0 ]; then END=$N; fi
while [ "$START" -lt "$END" ]; do
  PART=$(printf "%s/part_%05d.npz" "$OUTDIR" "$START")
  if [ -f "$PART" ] && [ -f "$PART.meta.json" ]; then
    START=$((START + CHUNK)); continue
  fi
  echo "=== chunk start=$START $(date) ===" >> "$OUTDIR/runner.log"
  OK=0
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    read -r GPU FREE <<< "$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | sort -t',' -k2 -nr | head -1 | tr ',' ' ')"
    echo "chunk $START attempt $attempt gpu=$GPU free=${FREE}MiB" >> "$OUTDIR/runner.log"
    if [ "${FREE:-0}" -lt 11000 ]; then sleep 90; continue; fi
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${PYTHON:-python} mm_score.py \
      --prompts "$PROMPTS" --out "$PART" --model "$MODEL" --adapter "$ADAPTER" \
      --device "cuda:$GPU" --batch-size 2 --max-len 6400 --offset "$START" --limit "$CHUNK" \
      >> "$OUTDIR/chunk_$(printf %05d "$START").log" 2>&1
    rc=$?
    if [ $rc -eq 0 ] && [ -f "$PART" ]; then OK=1; break; fi
    echo "chunk $START attempt $attempt failed rc=$rc" >> "$OUTDIR/runner.log"
    sleep 60
  done
  if [ "$OK" -ne 1 ]; then echo "chunk $START FAILED permanently" >> "$OUTDIR/runner.log"; exit 1; fi
  START=$((START + CHUNK))
done
${PYTHON:-python} merge_scores.py "$OUTDIR" "$PROMPTS" "$OUTDIR/merged.npz" >> "$OUTDIR/runner.log" 2>&1
echo "ALL DONE $(date)" >> "$OUTDIR/runner.log"
