#!/bin/bash
# webroam 监督器: 崩溃自动拉起; 地图列表每次重启从 maps.txt 现读(加地图免重建会话)
cd /mnt/disk_sdb/zxy/GS-Roam
MAPS_FILE=outputs/gtmap/maps.txt
[ -f $MAPS_FILE ] || printf 'outputs/gtmap/official04.ply\noutputs/gtmap/official07.ply\n' > $MAPS_FILE
while true; do
  MAPS=$(tr '\n' ' ' < $MAPS_FILE)
  env CUDA_VISIBLE_DEVICES=1 \
      PYTHONPATH=/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono/submodules:/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono/scripts \
      /mnt/disk_sdb/zxy/envs/vings_vio/bin/python viewer/web_roam.py \
      --ply $MAPS \
      --label 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'DiskChunGS on KITTI' 'Street Gaussians on Waymo' \
      --width 1226 --height 370 \
      --fx 707.0913 --fy 707.0913 --cx 601.8877 --cy 183.1104 \
      --device cuda:0 --port 8770 >> outputs/gtmap/webroam.log 2>&1
  echo "[sup] webroam exited rc=$? at $(date), restarting in 5s" >> outputs/gtmap/webroam.log
  sleep 5
done
