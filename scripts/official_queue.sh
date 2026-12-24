#!/bin/bash
# 官方序列排队链: 等05容器退出 -> 补05的eval/ply -> 依次训练新序列, 每条完成自动入地图列表
# 用法: official_queue.sh   (在 tmux 里跑)
set -u
ROOT=/mnt/disk_sdb/zxy/GS-Roam
DC=$ROOT/third_party/DiskChunGS
PY=/mnt/disk_sdb/zxy/envs/vings_vio/bin/python
GPU=1
MAPS=$ROOT/outputs/gtmap/maps.txt
QUEUE_LOG=$DC/queue.log

addmap() { # $1=seq
  local S=$1
  [ -f $ROOT/outputs/gtmap/official$S.ply ] || return 0
  if [ ! -d $ROOT/outputs/gtmap/official${S}_traj_c2w ]; then
    local TUM
    TUM=$(ls $DC/results/official_$S/t1/CameraTrajectory_TUM.txt 2>/dev/null || ls $DC/results/official_$S/t1/*_shutdown/CameraTrajectory_TUM.txt 2>/dev/null | head -1)
    [ -n "$TUM" ] && $PY $ROOT/scripts/tum_to_c2w_dir.py --tum $TUM --out $ROOT/outputs/gtmap/official${S}_traj_c2w >> $QUEUE_LOG 2>&1
  fi
  grep -q "official$S.ply" $MAPS 2>/dev/null || echo "outputs/gtmap/official$S.ply" >> $MAPS
  pkill -f "web_roa[m]"  # 监督器 5s 后拉起并载入新 maps.txt
  echo "[$(date +%T)] map$S added to webroam" >> $QUEUE_LOG
}

echo "[$(date +%T)] === QUEUE START (gpu$GPU) ===" >> $QUEUE_LOG

# 0) 等 05 训练容器退出
docker wait disk05 >/dev/null 2>&1
sleep 3
echo "[$(date +%T)] disk05 container exited, doing eval+ply for 05" >> $QUEUE_LOG

# 1) 05 eval (复用链脚本步骤)
DS=$DC/data_stage/kitti/data_odometry_color/dataset/sequences
mkdir -p $DS/poses
cp /mnt/disk_sdb/zxy/datasets/kitti_odom/dataset/poses/05.txt $DS/poses/
ln -sfn /data/kitti/dataset/sequences/05 $DS/05
cd $DC/docker
docker compose run --rm --name diskeval05 -e NVIDIA_VISIBLE_DEVICES=$GPU dev bash -c "
  mkdir -p /root/.cache/torch/hub/checkpoints
  cp -n /workspace/repo/models/alexnet-owt-7be5be79.pth /root/.cache/torch/hub/checkpoints/ 2>/dev/null
  mkdir -p /workspace/repo/results/official_eval/kitti_stereo_0
  ln -sfn /workspace/repo/results/official_05/t1 /workspace/repo/results/official_eval/kitti_stereo_0/05
  cd /workspace/repo/eval && export QT_QPA_PLATFORM=offscreen
  python3 eval.py -d /workspace/repo/data_stage -r /workspace/repo/results/official_eval
" > $DC/eval05.log 2>&1
grep -E "^05 " $DC/results/official_eval/log.txt 2>/dev/null | tail -1 >> $QUEUE_LOG

# 2) 05 ply + 上地图
CHUNK_DIR=$(ls -d $DC/results/official_05/t1/*_shutdown/data/chunks 2>/dev/null | head -1)
if [ -n "$CHUNK_DIR" ]; then
  $PY $ROOT/scripts/official_chunks_to_ply.py --chunks $CHUNK_DIR --out $ROOT/outputs/gtmap/official05.ply > $DC/ply05.log 2>&1
fi
addmap 05

# 3) 新序列队列 (等解压完成: times.txt 哨兵, 最多等 40 分钟)
for S in 09 06 10 03 01 00 02 08; do
  RAW=/mnt/disk_sdb/zxy/datasets/kitti_odom/kitti_odom_color/dataset/sequences/$S
  for i in $(seq 1 480); do [ -f $RAW/times.txt ] && break; sleep 5; done
  if [ ! -f $RAW/times.txt ]; then echo "[$(date +%T)] seq$S data missing, SKIP" >> $QUEUE_LOG; continue; fi
  echo "[$(date +%T)] --- chain seq$S start ---" >> $QUEUE_LOG
  bash $ROOT/scripts/official_seq_chain.sh $S $GPU >> $DC/chain$S.log 2>&1
  addmap $S
done
echo "[$(date +%T)] === QUEUE ALL DONE ===" >> $QUEUE_LOG
