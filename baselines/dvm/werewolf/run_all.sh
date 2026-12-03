#!/usr/bin/env bash
# Reproduce the DVM adaptation end to end.
#
# Prerequisites:
#   * Qwen3-4B-Instruct-2507 at Qwen/Qwen3-4B-Instruct-2507
#   * baselines/_shared/qwen_openai_server.py serving on 127.0.0.1:8101
#   * this directory copied next to data/games.jsonl on the GPU host
#
# Step 1 (any host with the repo): build point files
#   python prepare_points.py --dev-games 300
#
# Step 2 (GPU server): cache Predictor outputs for gate/eval/train
#   python predict_qwen.py --points cache/points_gate.json --out cache/pred_gate.jsonl --split conf
#   python predict_qwen.py --points cache/points_eval.json --out cache/pred_eval.jsonl --split conf
#   python predict_qwen.py --points cache/points_train_dev300.json --out cache/pred_train_dev300.jsonl --split dev
#
# Step 3 (any host, CPU): tune the Decider on gate, evaluate on eval
#   python train_decider.py --train-points cache/points_train_dev300.json \
#       --gate-points cache/points_gate.json --eval-points cache/points_eval.json \
#       --pred-train cache/pred_train_dev300.jsonl --pred-gate cache/pred_gate.jsonl \
#       --pred-eval cache/pred_eval.jsonl --grid default
#
# Step 4: Discussor demo + assemble result.json
#   python discussor_demo.py --model decider.pt
#   python make_result.py
set -e
cd "$(dirname "$0")"
python prepare_points.py --dev-games 300
echo "prepare_points done; run the predict/train steps documented above on the GPU host."
