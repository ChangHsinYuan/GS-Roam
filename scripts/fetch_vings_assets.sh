#!/usr/bin/env bash
# VINGS-Mono 资源拉取 v2: 大文件走并行分段下载器
set -x
VINGS=/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono
GSROOT=/mnt/disk_sdb/zxy/GS-Roam
PFETCH="bash $GSROOT/scripts/parallel_fetch.sh"
HF="https://hf-mirror.com"
mkdir -p /tmp/opencode

# ---------- 模型权重 (并行分段) ----------
CK="$VINGS/ckpts"; mkdir -p "$CK/lightglue"
$PFETCH "$HF/Promethe-us/VINGS-Mono-Checkpoints/resolve/main/droid.pth" "$CK/droid.pth" 8
$PFETCH "$HF/Promethe-us/VINGS-Mono-Checkpoints/resolve/main/metric_depth_vit_small_800k.pth" "$CK/metric_depth_vit_small_800k.pth" 8
$PFETCH "$HF/Promethe-us/VINGS-Mono-Checkpoints/resolve/main/superpoint.onnx" "$CK/lightglue/superpoint.onnx" 4
$PFETCH "$HF/Promethe-us/VINGS-Mono-Checkpoints/resolve/main/superpoint_lightglue.onnx" "$CK/lightglue/superpoint_lightglue.onnx" 8
$PFETCH "$HF/Promethe-us/VINGS-Mono-Checkpoints/resolve/main/FastSAM-x.pt" "$CK/FastSAM-x.pt" 8

# ---------- KITTI 元数据 (小文件, 直下) ----------
META="$GSROOT/data/kitti/KITTI_Sync.zip"
[[ -s "$META" ]] || curl -L -m 0 --retry 8 --retry-all-errors -C - \
    "$HF/datasets/Promethe-us/VINGS-Mono-Dataset/resolve/main/KITTI_Sync.zip" -o "$META"
mkdir -p "$GSROOT/data/kitti/meta_extract"
unzip -o -q "$META" -d "$GSROOT/data/kitti/meta_extract" && echo "[OK] 元数据解压完成"
find "$GSROOT/data/kitti/meta_extract" -maxdepth 3 -name "*0042*" | head
echo "=== 资源拉取v2结束 ==="
