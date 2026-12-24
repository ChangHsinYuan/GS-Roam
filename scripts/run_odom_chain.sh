#!/bin/bash
# Full r15-recipe chain for one KITTI odometry sequence:
#   stage A: base train (lidar init, no sky)
#   stage B: fit_sky_dome + seed_sky on base ply
#   stage C: final train warm-started with sky seed + sky band
# Usage: run_odom_chain.sh SEQ TRCAL_DAY GPU
set -e
S=$1            # 04 | 05 | 07
TRDAY=$2        # 2011_10_03 (04) | 2011_09_30 (05,07)
GPU=$3
ROOT=/mnt/disk_sdb/zxy/GS-Roam
PY=/mnt/disk_sdb/zxy/envs/vings_vio/bin/python
GT=$ROOT/../datasets/kitti_odom/gtmap_odom/seq$S
SEQ=/mnt/disk_sdb/zxy/datasets/kitti_odom/kitti_odom_color/dataset/sequences/$S
VLC=/mnt/disk_sdb/zxy/datasets/kitti_odom/kitti_odom_velodyne/dataset/sequences/$S/velodyne
CAL=$SEQ/calib.txt
IMG=$SEQ/image_2
case $S in
  04) NF=271 ;;
  05) NF=2761 ;;
  07) NF=1101 ;;
  *) echo "bad seq"; exit 1 ;;
esac
OUT=$ROOT/outputs/gtmap/odom$S
COMMON="--gt-dir $GT --seq-root $SEQ --calib $CAL --tr-calib $ROOT/data/kitti/calib_extract/$TRDAY --velo-dir $VLC --appearance"
cd $ROOT

echo "=== [$(date +%H:%M:%S)] seq$S stage A: base train (GPU$GPU) ==="
CUDA_VISIBLE_DEVICES=$GPU $PY train/train_kitti_gt.py $COMMON \
  --out-dir $OUT/base 2>&1 | tail -3

echo "=== [$(date +%H:%M:%S)] seq$S stage B: sky fit + seed ==="
CUDA_VISIBLE_DEVICES=$GPU $PY train/fit_sky_dome.py \
  --c2w-dir $GT/gt_c2w --ply $OUT/base/final_2dgs.ply --out $OUT/base/sky_band.npz \
  --n-frames $NF --img-dir $IMG --calib $CAL 2>&1 | tail -2
CUDA_VISIBLE_DEVICES=$GPU $PY train/seed_sky.py \
  --c2w-dir $GT/gt_c2w --ply $OUT/base/final_2dgs.ply --out $OUT/base/sky_seed.npz \
  --n-frames $NF --img-dir $IMG --calib $CAL 2>&1 | tail -2

echo "=== [$(date +%H:%M:%S)] seq$S stage C: final train with sky ==="
CUDA_VISIBLE_DEVICES=$GPU $PY train/train_kitti_gt.py $COMMON \
  --init-ply $OUT/base/final_2dgs.ply --sky-seed $OUT/base/sky_seed.npz \
  --sky-band $OUT/base/sky_band.npz --out-dir $OUT/final 2>&1 | tail -3

touch $OUT/.DONE
echo "=== [$(date +%H:%M:%S)] seq$S CHAIN DONE ==="
