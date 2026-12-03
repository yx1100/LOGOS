#!/bin/bash
# Resume-safe full pipeline: eval chunks then gate chunks.
cd "$(dirname "$0")" || exit 1
bash run_chunks.sh prompts_eval.jsonl parts_eval 250 &&
bash run_chunks.sh prompts_gate.jsonl parts_gate 250
