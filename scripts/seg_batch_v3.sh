#!/bin/bash
# 分割 v3 (LiDAR 语义提升) 批量: 11 个 KITTI odometry 序列
# 输出=<stem>seg3.ply + _seg3.npz (不覆盖 v1/v2); waymo031 无本地 velodyne 跳过
# 3 路并发 (GPU2 显存充裕, 各 worker 独立 MinkUNet)
cd /mnt/disk_sdb/zxy/GS-Roam
PY=/mnt/disk_sdb/zxy/envs/street-gaussian/bin/python
export CUDA_VISIBLE_DEVICES=2

MAPS="official00 official01 official02 official03 official04 official05 \
official06 official07 official08 official09 official10"

run_one() {
  m=$1
  echo "=== $m start $(date +%H:%M:%S) ==="
  $PY scripts/seg_lidar.py --map $m --stride 3 \
    > /tmp/opencode/seg3_$m.log 2>&1
  if grep -q SEGLIDAR_OK /tmp/opencode/seg3_$m.log; then
    echo "=== $m OK $(date +%H:%M:%S) ==="
  else
    echo "=== $m FAIL (see /tmp/opencode/seg3_$m.log) ==="
  fi
}

i=0
for m in $MAPS; do
  run_one $m &
  i=$((i+1))
  if [ $((i % 3)) -eq 0 ]; then wait; fi
done
wait
echo BATCH_V3_DONE
