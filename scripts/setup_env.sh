#!/usr/bin/env bash
# VINGS-Mono conda 环境安装 (对应官方 set_env.sh, 适配本机: 无sudo, env放大盘)
set -x
ENV=/mnt/disk_sdb/zxy/envs/vings_vio
VINGS=/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono
PIP="$ENV/bin/pip"

/opt/miniconda3/bin/conda create -p "$ENV" python=3.9.19 -y || exit 1

# torch 2.0.1 + cu118 (官方指定)
"$PIP" install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118 || exit 1

"$PIP" install torch-scatter==2.0.2 -f https://data.pyg.org/whl/torch-2.0.2+cu118.html || exit 1

# mmcv 1.7.2: 用 openmmlab 预编译 wheel (避免30分钟源码编译)
"$PIP" install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html \
    || "$PIP" install mmcv==1.7.2

# 其余依赖 (去掉 mmcv== 与 submodule 两行)
grep -vE "^(mmcv==|submodules/|#)" "$VINGS/requirements.txt" > /tmp/opencode/reqs.txt
"$PIP" install -r /tmp/opencode/reqs.txt || exit 1

# 编译子模块 CUDA 扩展
"$PIP" install "$VINGS/submodules/diff-surfel-rasterization" || echo "[FAIL] diff-surfel-rasterization"
"$PIP" install "$VINGS/submodules/dbef/thirdparty/lietorch" || echo "[FAIL] lietorch"
"$PIP" install "$VINGS/submodules/dbaf" || echo "[FAIL] dbaf"
"$PIP" install "$VINGS/submodules/metric_modules" || echo "[FAIL] metric_modules"

echo "=== 环境安装脚本结束 (检查上方 FAIL) ==="
