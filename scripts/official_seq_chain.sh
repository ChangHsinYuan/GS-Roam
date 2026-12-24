#!/bin/bash
# 官方 DiskChunGS 单序列全链: 训练 -> eval -> 单ply
# 用法: official_seq_chain.sh <seq> <gpu>
set -u
SEQ=$1; GPU=$2
ROOT=/mnt/disk_sdb/zxy/GS-Roam
DC=$ROOT/third_party/DiskChunGS
PY=/mnt/disk_sdb/zxy/envs/vings_vio/bin/python

echo "[$(date +%T)] === CHAIN seq$SEQ gpu$GPU START ==="

# 1) 训练(路径哨兵 + 行缓冲)
cd $DC/docker
docker compose run --rm --name disk$SEQ -e NVIDIA_VISIBLE_DEVICES=$GPU dev bash -c "
  ulimit -n 65535  # 回环批加载上千分块并发开文件, 默认1024 fd 会 EMFILE 段错误
  test -f /data/kitti/dataset/sequences/$SEQ/times.txt || { echo FATAL_BAD_PATH; exit 1; }
  export QT_QPA_PLATFORM=offscreen
  stdbuf -oL -eL bin/kitti_stereo third_party/ORB-SLAM3/Vocabulary/ORBvoc.txt cfg/ORB_SLAM3/Stereo/KITTI/KITTI04-12.yaml cfg/gaussian_mapper/Stereo/KITTI/KITTI.yaml /data/kitti/dataset/sequences/$SEQ results/official_$SEQ/t1 no_viewer 5.0 true
" > $DC/official$SEQ.log 2>&1
RC=$?
if [ $RC -ne 0 ]; then echo "[$(date +%T)] TRAIN FAILED rc=$RC (see official$SEQ.log)"; exit 1; fi
if ! ls $DC/results/official_$SEQ/t1/*_shutdown/data/chunks/*.bin >/dev/null 2>&1; then
  echo "[$(date +%T)] TRAIN INCOMPLETE (no chunks)"; exit 1
fi
echo "[$(date +%T)] train done"

# 2) eval staging(host 侧 data_stage)
DS=$DC/data_stage/kitti/data_odometry_color/dataset/sequences
mkdir -p $DS/poses
cp /mnt/disk_sdb/zxy/datasets/kitti_odom/dataset/poses/$SEQ.txt $DS/poses/
ln -sfn /data/kitti/dataset/sequences/$SEQ $DS/$SEQ

# 3) eval(容器内 root 建 results 软链)
cd $DC/docker
docker compose run --rm --name diskeval$SEQ -e NVIDIA_VISIBLE_DEVICES=$GPU dev bash -c "
  mkdir -p /root/.cache/torch/hub/checkpoints
  cp -n /workspace/repo/models/alexnet-owt-7be5be79.pth /root/.cache/torch/hub/checkpoints/ 2>/dev/null
  mkdir -p /workspace/repo/results/official_eval/kitti_stereo_0
  ln -sfn /workspace/repo/results/official_$SEQ/t1 /workspace/repo/results/official_eval/kitti_stereo_0/$SEQ
  cd /workspace/repo/eval && export QT_QPA_PLATFORM=offscreen
  python3 eval.py -d /workspace/repo/data_stage -r /workspace/repo/results/official_eval
" > $DC/eval$SEQ.log 2>&1
echo "[$(date +%T)] eval done (log: eval$SEQ.log)"
grep -E "^$SEQ " $DC/results/official_eval/log.txt 2>/dev/null | tail -1

# 4) 分块 -> 单 ply
CHUNK_DIR=$(ls -d $DC/results/official_$SEQ/t1/*_shutdown/data/chunks 2>/dev/null | head -1)
if [ -n "$CHUNK_DIR" ]; then
  $PY $ROOT/scripts/official_chunks_to_ply.py --chunks $CHUNK_DIR --out $ROOT/outputs/gtmap/official$SEQ.ply > $DC/ply$SEQ.log 2>&1 \
    && echo "[$(date +%T)] ply -> outputs/gtmap/official$SEQ.ply" \
    || echo "[$(date +%T)] PLY FAILED (see ply$SEQ.log)"
fi
echo "[$(date +%T)] === CHAIN seq$SEQ DONE ==="
