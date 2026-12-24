#!/bin/bash
# KITTI odometry 序列解压+归位 (zip 内部路径为 dataset/sequences/<seq>)
cd /mnt/disk_sdb/zxy/datasets/kitti_odom
for s in 09 06 10 03 01 00 02 08; do
  unzip -n -q data_odometry_color.zip "dataset/sequences/$s/*" -d . \
    && mv dataset/sequences/$s kitti_odom_color/dataset/sequences/$s \
    && echo "[$(date +%T)] COLOR $s OK"
  unzip -n -q data_odometry_velodyne.zip "dataset/sequences/$s/velodyne/*" -d . \
    && mv dataset/sequences/$s kitti_odom_velodyne/dataset/sequences/$s \
    && echo "[$(date +%T)] VEL $s OK"
done
echo ALL_DONE
