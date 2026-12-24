#!/bin/bash
# 数据集迁移编排: 等解压ALL_DONE + 等05容器退出 -> mv到GS-Roam/data/kitti_odom -> 旧路径留软链 -> 重启queue
ROOT=/mnt/disk_sdb/zxy/GS-Roam
OLD=/mnt/disk_sdb/zxy/datasets/kitti_odom
NEW=$ROOT/data/kitti_odom
LOG=$ROOT/outputs/gtmap/migrate.log
{
  echo "[$(date +%T)] gate1: wait extraction ALL_DONE"
  for i in $(seq 1 720); do grep -q ALL_DONE $OLD/extract.log 2>/dev/null && break; sleep 5; done
  echo "[$(date +%T)] gate2: wait disk05 container exit"
  docker wait disk05 >/dev/null 2>&1
  sleep 3
  echo "[$(date +%T)] migrating $OLD -> $NEW"
  mv $OLD $NEW && ln -s $NEW $OLD \
    && echo "[$(date +%T)] mv + symlink OK" \
    || { echo "[$(date +%T)] MV FAILED"; exit 1; }
} >> $LOG 2>&1
tmux new-session -d -s queue "$ROOT/scripts/official_queue.sh" 2>>$LOG || echo "[$(date +%T)] queue session exists?" >> $LOG
echo "[$(date +%T)] queue relaunched" >> $LOG
