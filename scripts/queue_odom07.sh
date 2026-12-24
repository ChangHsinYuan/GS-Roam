#!/bin/bash
# Queue: wait for seq05 chain (.DONE) then run seq07 chain on GPU3.
ROOT=/mnt/disk_sdb/zxy/GS-Roam
while [ ! -f $ROOT/outputs/gtmap/odom05/.DONE ]; do sleep 120; done
echo "=== [$(date +%H:%M:%S)] seq05 chain finished; starting seq07 ==="
bash $ROOT/scripts/run_odom_chain.sh 07 2011_09_30 3 2>&1 | tee $ROOT/outputs/gtmap/odom07_chain.log
