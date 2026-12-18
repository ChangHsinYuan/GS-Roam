#!/usr/bin/env bash
# 自动驾驶: 等环境装好 -> 冒烟测试 -> 自动开跑 Bonn 实验 (GPU3)
set -u
GSROOT="/mnt/disk_sdb/zxy/GS-Roam"
ENVLOG="$GSROOT/outputs/setup_env.log"
PY="/mnt/disk_sdb/zxy/envs/vings_vio/bin/python"

echo "[autopilot] 等待环境安装完成..."
for i in $(seq 1 240); do   # 最多等4小时
    grep -q "环境安装v2结束" "$ENVLOG" 2>/dev/null && break
    sleep 60
done
grep -q "环境安装v2结束" "$ENVLOG" || { echo "[autopilot][E] 环境超时未完成"; exit 1; }
echo "[autopilot] 环境安装脚本已结束, 检查FAIL标记..."
grep "\[FAIL\]" "$ENVLOG" && echo "[autopilot][W] 存在FAIL, 继续尝试导入测试" || true

echo "[autopilot] 冒烟测试关键导入..."
CUDA_VISIBLE_DEVICES=3 "$PY" - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA不可用"
print("torch", torch.__version__, "| cuda ok:", torch.cuda.get_device_name(0))
import lietorch; print("lietorch ok")
from torch_scatter import scatter; print("torch_scatter ok")
import pygame, plyfile, onnxruntime; print("pygame/plyfile/onnxruntime ok")
import diff_surfel_rasterization; print("diff-surfel-rasterization ok")
EOF
[ $? -ne 0 ] && { echo "[autopilot][E] 导入失败, 中止自动训练"; exit 1; }

echo "[autopilot] 数据自检 bonn_crowd2..."
python3 "$GSROOT/scripts/prepare_indoor.py" --seq bonn_crowd2 || { echo "[autopilot][E] 自检失败"; exit 1; }

echo "[autopilot] 启动 Bonn 训练 (GPU3)..."
GPU_ID=3 bash "$GSROOT/scripts/run_indoor.sh" \
    third_party/VINGS-Mono/configs/bonn/bonn_crowd2.yaml vings_train_bonn

echo "[autopilot] Bonn 训练已启动, 监控: tmux attach -t vings_train_bonn"
