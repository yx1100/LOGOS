#!/bin/bash
# Commands used for the DVM Predictor DPO diagnosis, DPO v3 and GRPO runs (GPU server, .).
# Constants live in design.json (dvm_predictor_rl); adapters in adapters/, predictions in results/09_baselines/track_a/.
export PYTHONPATH=. TMPDIR=/tmp
PY=${PYTHON:-python}
T=results/09_baselines/track_a

# pairs
$PY -m baselines.dvm.werewolf.make_dpo_pairs_v3 --mode format_fixed --pairs $T/dpo_pairs_extra300.jsonl --out $T/dpo_pairs_v3a_extra300.jsonl
$PY -m baselines.dvm.werewolf.make_dpo_pairs_v3 --mode permuted --min-gap 4 --pairs $T/dpo_pairs_v3a_extra300.jsonl --out $T/dpo_pairs_v3b_extra300.jsonl
$PY -m baselines.dvm.werewolf.make_dpo_pairs_v3 --mode permuted_games --min-gap 4 --n 3000 --out $T/dpo_pairs_v3c.jsonl   # first 2000 used

# DPO (pref_train.py unchanged)
$PY -m baselines._shared.pref_train --loss dpo --data $T/dpo_pairs_v3a_extra300.jsonl --limit 1200 --lr 1e-5 --beta 0.1 --out adapters/dvm_dpo3a.pt
$PY -m baselines._shared.pref_train --loss dpo --data $T/dpo_pairs_v3b_extra300.jsonl --limit 1200 --lr 1e-5 --beta 0.1 --out adapters/dvm_dpo3b.pt
$PY -m baselines._shared.pref_train --loss dpo --data $T/dpo_pairs_v3c.jsonl --lr 1e-5 --beta 0.1 --out adapters/dvm_dpo3c.pt

# GRPO (defaults from design.json: 60 updates x 16 prompts x 8 samples, lr 2e-5, kl 0.02, reward = world log-likelihood gain)
$PY -m baselines._shared.grpo_train --reward world --out adapters/dvm_grpo_world.pt --dump-samples $T/grpo_world_samples.jsonl

# inference for every adapter, then Track A (dev calibration of smooth/gamma, conf 300 and 1100)
$PY -m baselines.dvm.werewolf.batch_predict --lora adapters/<adapter>.pt --points $T/points_dev300.json --split dev --out $T/<prefix>_pred_dev300_s0.jsonl
$PY -m baselines.dvm.werewolf.batch_predict --lora adapters/<adapter>.pt --points $T/points_conf300.json --split conf --out $T/<prefix>_pred_conf300_s0.jsonl
$PY -m baselines.dvm.werewolf.batch_predict --lora adapters/<adapter>.pt --points $T/points_conf_rest.json --split conf --out $T/<prefix>_pred_confrest_s{0,1}.jsonl --shard {0,1} --num-shards 2
python -m baselines.dvm.werewolf.track_a_rl --prefix <prefix> --tag <tag>          # local
python -m baselines.dvm.werewolf.soft_readout --split dev|conf --raw <jsonl> --lora adapters/<adapter>.pt --out $T/<name>_{dev,conf}.npz
python -m baselines.dvm.werewolf.track_a_rl --prefix x --soft <name> --tag <tag>   # token-probability readout
python -m baselines.dvm.werewolf.diagnose_dpo --out results/09_baselines/head_to_head/dvm_dpo_diagnosis.json --models "..."
