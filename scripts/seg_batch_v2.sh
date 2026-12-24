#!/bin/bash
# 分割 v2 批量: 12 张在线图全跑 (official00-10 + waymo031)
# 输入=原始 ply, 输出=<stem>seg2.ply + _seg2.npz (绝不覆盖 v1)
set -e
cd /mnt/disk_sdb/zxy/GS-Roam
PY=/mnt/disk_sdb/zxy/envs/street-gaussian/bin/python
export CUDA_VISIBLE_DEVICES=2
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MAPS="official00 official01 official02 official03 official04 official05 \
official06 official07 official08 official09 official10 waymo031"

for m in $MAPS; do
  if [ -d /tmp/opencode/segkitti_$m ]; then
    VIEWS=/tmp/opencode/segkitti_$m
  elif [ -d /tmp/opencode/seg${m#waymo} ]; then
    VIEWS=/tmp/opencode/seg${m#waymo}
  else
    echo "SKIP $m: 无视角缓存"; continue
  fi
  echo "=== $m (views: $VIEWS) $(date +%H:%M:%S) ==="
  $PY scripts/seg_vote.py \
    --ply outputs/gtmap/$m.ply \
    --views $VIEWS \
    --out outputs/gtmap/${m}seg2.ply \
    --device cuda:0 --v2
done
echo BATCH_V2_DONE
