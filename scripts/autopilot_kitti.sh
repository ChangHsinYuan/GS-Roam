#!/usr/bin/env bash
# 自动驾驶: 等 环境装好 && KITTI seq01数据下完 -> prepare -> 自动开跑 KITTI 训练 (GPU2)
set -u
GSROOT="/mnt/disk_sdb/zxy/GS-Roam"
ENVLOG="$GSROOT/outputs/setup_env.log"
ZIP="$GSROOT/data/kitti/2011_10_03_drive_0042_sync.zip"
PY="/mnt/disk_sdb/zxy/envs/vings_vio/bin/python"

echo "[autopilot-kitti] 等待 环境完成 + 数据ZIP就绪 ..."
for i in $(seq 1 360); do   # 最多6小时
    ok_env=0; ok_data=0
    grep -q "环境安装v2结束" "$ENVLOG" 2>/dev/null && ok_env=1
    [[ -f "$ZIP" ]] && ok_data=1
    [[ $ok_env -eq 1 && $ok_data -eq 1 ]] && break
    sleep 60
done
[[ $ok_env -eq 1 && $ok_data -eq 1 ]] || { echo "[autopilot-kitti][E] 超时"; exit 1; }
echo "[autopilot-kitti] 两项均就绪"

echo "[autopilot-kitti] 解压+元数据+配置生成..."
python3 "$GSROOT/scripts/prepare_kitti.py" --seq 2011_10_03_drive_0042 || exit 1

echo "[autopilot-kitti] 冒烟导入..."
CUDA_VISIBLE_DEVICES=2 "$PY" -c "import torch, lietorch, diff_surfel_rasterization; print('imports ok')" || exit 1

echo "[autopilot-kitti] 启动 KITTI 训练 (GPU2)..."
CFG="$GSROOT/third_party/VINGS-Mono/configs/kitti/sync/kitti_2011_10_03_drive_0042_roam.yaml"
tmux has-session -t vings_train_kitti 2>/dev/null && tmux kill-session -t vings_train_kitti
tmux new-session -d -s vings_train_kitti \
  "cd '$GSROOT/third_party/VINGS-Mono' && CUDA_VISIBLE_DEVICES=2 PYTHONPATH='$GSROOT/third_party/VINGS-Mono/submodules' '$PY' scripts/run.py '$CFG' > '$GSROOT/outputs/train_kitti.log' 2>&1"
echo "[autopilot-kitti] KITTI 训练已启动, 监控: tmux attach -t vings_train_kitti"
