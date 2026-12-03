#!/bin/bash
# 新主模型（四折交叉拟合编码器得分 e2e4）上的消融，3 种子；对照为 full_e2e4
cd "$(dirname "$0")/../.."
for b in noacts noclaim nocheck nosave noaccdef novote; do
  ${PYTHON:-python} -m method.features.xfit_merge results/04_encoder_e2e/e2e/xfit4 e2e4 actsstruct_$b || exit 1
done
run() {   # $1 GPU  $2 名字  $3 发言行为文件前缀  其余为额外参数
  gpu=$1; n=$2; a=$3; shift 3
  for sd in 0 1 2; do
    r=$(CUDA_VISIBLE_DEVICES=$gpu ${PYTHON:-python} -m method.belief.fit_probe data/men08v3_dev_600.npz data/men08v3_extra_584.npz \
      --acts data/${a}_dev_600.npz data/${a}_extra_584.npz --inter pair --pca 64 --seed $sd \
      --eval-feats data/men08v3_conf_1100.npz --eval-acts data/${a}_conf_1100.npz \
      --per-point results/03_ablation_sensitivity/step2p64/${n}_seed$sd.npz --save results/03_ablation_sensitivity/step2p64/${n}_seed$sd.pt "$@" 2>&1 | grep -E 'world-NLL|Error')
    echo "--- $n seed $sd  $r"
  done
}
( run 0 e2e4_nomech actsstruct_e2e4 --no-mech; run 0 e2e4_none actsstruct_e2e4 --inter none
  run 0 e2e4_noacts actsstruct_noacts_e2e4; run 0 e2e4_noclaim actsstruct_noclaim_e2e4 ) &
( run 1 e2e4_nocheck actsstruct_nocheck_e2e4; run 1 e2e4_nosave actsstruct_nosave_e2e4
  run 1 e2e4_noaccdef actsstruct_noaccdef_e2e4; run 1 e2e4_novote actsstruct_novote_e2e4 ) &
wait
echo ALLDONE
