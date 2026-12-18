#!/usr/bin/env bash
# VINGS-Mono conda 环境安装 v2 (国内镜像加速; torch 2.0.1 默认cu117构建)
set -x
ENV=/mnt/disk_sdb/zxy/envs/vings_vio
VINGS=/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono
PIP="$ENV/bin/pip"
ALI="https://mirrors.aliyun.com/pypi/simple/"

[[ -x "$PIP" ]] || /opt/miniconda3/bin/conda create -p "$ENV" python=3.9.19 -y || exit 1

# torch 2.0.1 (pypi 默认构建=cu117, 640MB, 驱动580兼容)
"$PIP" install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 -i "$ALI" || exit 1

"$PIP" install torch-scatter==2.0.2 -f https://data.pyg.org/whl/torch-2.0.1+cu117.html || exit 1

# mmcv 1.7.2 预编译 wheel (cu117/torch2.0)
"$PIP" install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html \
    -i "$ALI" || "$PIP" install mmcv==1.7.2 -i "$ALI"

# 其余依赖 (去掉 mmcv== 与 submodule 两行)
grep -vE "^(mmcv|submodules/|#)" "$VINGS/requirements.txt" > /tmp/opencode/reqs.txt
"$PIP" install -r /tmp/opencode/reqs.txt -i "$ALI" || exit 1

# 编译子模块 CUDA 扩展
"$PIP" install "$VINGS/submodules/diff-surfel-rasterization" || echo "[FAIL] diff-surfel-rasterization"
"$PIP" install "$VINGS/submodules/dbef/thirdparty/lietorch" || echo "[FAIL] lietorch"
"$PIP" install "$VINGS/submodules/dbaf" || echo "[FAIL] dbaf"
"$PIP" install "$VINGS/submodules/metric_modules" || echo "[FAIL] metric_modules"

echo "=== 环境安装v2结束 (检查上方 FAIL) ==="
