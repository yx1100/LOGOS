#!/bin/bash
# 用 MaKTO 官方抽取脚本，从自博弈对局日志生成 KTO 偏好数据。
# 用法: extract.sh <对局目录列表文件> <输出目录>
#   对局目录列表文件: 每行一个含 game_log.json 与 Player_*.jsonl 的目录
set -e
LIST=$1
OUT=$2
OFF=$(cd "$(dirname "$0")/../../.." && pwd)/baselines/makto/official/MaKTO_data_extraction
PY=${PYTHON:-python}
GT=9p_seer_witch_guard
IN=$OUT/$GT
rm -rf "$IN" "$OUT/sel"; mkdir -p "$IN/w-agent_vs_v-agent" "$OUT/sel"
i=0
while read -r d; do
  i=$((i+1)); ln -s "$d" "$IN/w-agent_vs_v-agent/game_$i"
done < "$LIST"
cd "$OFF"
for s in get_bad_speech get_good_speech get_bad_vote get_good_vote; do
  extra=""; [ "$s" = get_bad_vote ] && extra="--strict"
  if [ "$s" = get_good_speech ]; then
    $PY $s.py --game_dir "$IN" --game_type $GT --sft_model_regx agent --self_play --out "$OUT/sel/tmp_good_speech.json" || \
    $PY $s.py --game_dir "$IN" --game_type $GT --sft_model_regx agent --self_play --out_to "$OUT/sel/"
  else
    $PY $s.py --game_dir "$IN" --game_type $GT --sft_model_regx agent --self_play --out_to "$OUT/sel/" $extra
  fi
done
for s in get_bad_action get_good_action; do
  $PY $s.py --game_dir "$IN" --game_type $GT --sft_model_regx agent --self_play --out "$OUT/sel/" || \
  $PY $s.py --game_dir "$IN" --game_type $GT --sft_model_regx agent --self_play --out_to "$OUT/sel/"
done
ls -la "$OUT/sel"
