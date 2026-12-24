#!/bin/bash
# KITTI 11 序列批量语义分割: 只读原ply, 输出 officialXXseg.ply (绝不覆盖原件)
cd /mnt/disk_sdb/zxy/GS-Roam
PYV=/mnt/disk_sdb/zxy/envs/vings_vio/bin/python
PYS=/mnt/disk_sdb/zxy/envs/street-gaussian/bin/python
export PYTHONPATH=/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono/submodules:/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono/scripts
export CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1
LOG=/tmp/opencode/segkitti.log

for i in 0 1 2 3 4 5 6 7 8 9 10; do
  MAP=official0${i}
  [ $i -eq 10 ] && MAP=official10
  PLY=outputs/gtmap/${MAP}.ply
  SEG=outputs/gtmap/${MAP}seg.ply
  VDIR=/tmp/opencode/segkitti_${MAP}
  echo "==== $MAP start $(date +%T) ====" >> $LOG
  [ -f "$SEG" ] && { echo "SKIP $SEG exists" >> $LOG; continue; }
  NPTS=$(ls outputs/gtmap/${MAP}_traj_c2w/*.txt | wc -l)
  EVERY=$(( NPTS / 120 )); [ $EVERY -lt 1 ] && EVERY=1
  echo "views: $NPTS pts, every $EVERY" >> $LOG
  $PYV scripts/seg_render_views.py --ply $PLY \
      --traj outputs/gtmap/${MAP}_traj_c2w --out $VDIR \
      --every $EVERY --device cuda:0 >> $LOG 2>&1 \
    || { echo "RENDER_FAIL $MAP" >> $LOG; continue; }
  $PYS scripts/seg_vote.py --ply $PLY --views $VDIR --out $SEG \
      --device cuda:0 --box-thr 0.24 >> $LOG 2>&1 \
    || { echo "VOTE_FAIL $MAP" >> $LOG; continue; }
  grep "最终标注" $LOG | tail -1 >> $LOG
  echo "OK $MAP $(date +%T)" >> $LOG
done
echo "ALL_DONE $(date)" >> $LOG
