#!/bin/bash
# 交叉拟合结束后：合并特征，用 actsstruct_<tag> 训练 SLB（与主模型 full 同设置），3 种子
# 用法：bash method/encoder/xfit_slb.sh <交叉拟合输出前缀> <tag>，例如 results/04_encoder_e2e/e2e/xfit e2e
cd "$(dirname "$0")/../.."
PRE=${1:-results/04_encoder_e2e/e2e/xfit}; TAG=${2:-e2e}
while pgrep -u mk -f 'e2e_baseline.*train.*--fold' >/dev/null; do sleep 30; done
${PYTHON:-python} -m method.features.xfit_merge $PRE $TAG || exit 1
mkdir -p results/03_ablation_sensitivity/step2p64
run() {
  gpu=$1; sd=$2
  CUDA_VISIBLE_DEVICES=$gpu ${PYTHON:-python} -m method.belief.fit_probe data/men08v3_dev_600.npz data/men08v3_extra_584.npz \
    --acts data/actsstruct_${TAG}_dev_600.npz data/actsstruct_${TAG}_extra_584.npz --inter pair --pca 64 --seed $sd \
    --eval-feats data/men08v3_conf_1100.npz --eval-acts data/actsstruct_${TAG}_conf_1100.npz \
    --per-point results/03_ablation_sensitivity/step2p64/full_${TAG}_seed$sd.npz --save results/03_ablation_sensitivity/step2p64/full_${TAG}_seed$sd.pt 2>&1 | grep -E 'world-NLL|RIG|Error'
  echo "--- full_${TAG} seed $sd"
}
( run 0 0; run 0 1 ) &
run 1 2
wait
echo ALLDONE
