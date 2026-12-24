#!/bin/bash
# 轮询GPU空闲显存, 连续3次(90s)某卡空闲>=20GB则在 该卡启动round7训练
cd /mnt/disk_sdb/zxy/GS-Roam
PY=/mnt/disk_sdb/zxy/envs/vings_vio/bin/python
while true; do
    MAP=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '{print $1":"$2}')
    BEST=""
    for kv in $MAP; do
        idx=${kv%%:*}; free=${kv##*:}
        if [ "$free" -ge 20000 ]; then
            if [ -z "$BEST" ] || [ "$free" -gt "${BEST##*:}" ]; then BEST="$kv"; fi
        fi
    done
    if [ -n "$BEST" ]; then
        idx=${BEST%%:*}
        echo "[watch] $(date +%H:%M:%S) GPU$idx 空闲 ${BEST##*:}MB, 90s 稳定性确认..."
        ok=1
        for k in 1 2; do
            sleep 45
            f2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $idx)
            if [ "$f2" -lt 19000 ]; then ok=0; echo "[watch] GPU$idx 回落至 ${f2}MB, 放弃本轮"; break; fi
        done
        if [ "$ok" = "1" ]; then
            echo "[watch] $(date +%H:%M:%S) 在 GPU$idx 启动 round7"
            CUDA_VISIBLE_DEVICES=$idx PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 \
                PYTHONPATH=third_party/VINGS-Mono/submodules:third_party/VINGS-Mono/scripts \
                $PY train/train_kitti_gt.py --iters 40000 --densify-from 2000 \
                --densify-every 300 --max-gaussians 1450000 --voxel 0.16 \
                --max-scale 1.5 --depth-weight 0.25 > outputs/gtmap/train/train7.log 2>&1
            code=$?
            echo "[watch] $(date +%H:%M:%S) 训练退出 code=$code"
            if grep -q "saved final" outputs/gtmap/train/train7.log; then
                echo "[watch] 训练完成"; break
            fi
        fi
    fi
    sleep 30
done
