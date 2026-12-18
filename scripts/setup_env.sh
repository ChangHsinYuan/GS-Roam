#!/usr/bin/env bash
# VINGS-Mono conda 环境安装 v2 (国内镜像加速; torch 2.0.1 默认cu117构建)
set -x
ENV=/mnt/disk_sdb/zxy/envs/vings_vio
VINGS=/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono
PIP="$ENV/bin/pip"
ALI="https://mirrors.aliyun.com/pypi/simple/"

[[ -x "$PIP" ]] || /opt/miniconda3/bin/conda create -p "$ENV" python=3.9.19 -y || exit 1

# torch 2.0.1 全家桶 (本地wheel离线安装, 绕开pip烂CDN节点)
"$PIP" install --no-index --find-links=/tmp/opencode/wheels \
    torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 || exit 1

# torch-scatter: data.pyg.org不可达, 源码编译 (nvcc11.8+gcc11.4, torch cu117大版本相同)
curl -sL --retry 3 -o /tmp/opencode/ts.tar.gz "https://mirrors.aliyun.com/pypi/packages/28/f7/fa4e61587169924203a32416f7835939fdd79994eaa429b4f8ef8f0e07e2/torch_scatter-2.0.2.tar.gz" || exit 1
mkdir -p /tmp/opencode/ts && tar -xzf /tmp/opencode/ts.tar.gz -C /tmp/opencode/ts
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=$CUDA_HOME/bin:$PATH FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.6" MAX_JOBS=16
"$PIP" install --no-build-isolation /tmp/opencode/ts/torch_scatter-2.0.2 || exit 1
unset FORCE_CUDA TORCH_CUDA_ARCH_LIST

# 预装(已在前台完成, 保留记录): 全部本地wheel离线装好规避慢速CDN
# 本地wheel池: /tmp/opencode/wheels (torch全家桶+open3d/opencv/scipy/ort等99个)
# 重新部署时: 先跑 /tmp/opencode/fetch*.sh 系列再执行下方注释掉的预装命令
if false; then
"$PIP" install --no-index --find-links=/tmp/opencode/wheels \
    numpy==1.24.4 torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 triton==2.0.0 \
    opencv-python scikit-image==0.21.0 matplotlib kornia onnxruntime-gpu==1.18.1 onnx \
    requests urllib3 charset-normalizer certifi idna filelock MarkupSafe jinja2 mpmath \
    networkx sympy typing-extensions cmake lit packaging six pyparsing python-dateutil \
    cycler fonttools kiwisolver contourpy scipy imageio tifffile lazy-loader \
    flatbuffers protobuf coloredlogs humanfriendly shapely psutil \
    dash plotly flask itsdangerous click blinker werkzeug retrying nest-asyncio tenacity \
    nbformat fastjsonschema jsonschema attrs referencing rpds-py jsonschema-specifications \
    jupyter-core platformdirs traitlets configargparse ipywidgets comm jupyterlab-widgets widgetsnbextension \
    open3d==0.18.0 \
    || echo "[W] 预装有不成功项, 继续后续步骤"
fi

# mmcv 1.7.2 预编译 wheel (cu117/torch2.0)
"$PIP" install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0/index.html \
    -i "$ALI" --find-links /tmp/opencode/wheels -c /tmp/opencode/wheels/constraints.txt \
    || "$PIP" install mmcv==1.7.2 -i "$ALI" --find-links /tmp/opencode/wheels -c /tmp/opencode/wheels/constraints.txt

# 其余依赖 (去掉 mmcv== 与 submodule 两行)
grep -vE "^(mmcv|submodules/|colored_glog|open3d|wandb|#)" "$VINGS/requirements.txt" > /tmp/opencode/reqs.txt
"$PIP" install -r /tmp/opencode/reqs.txt -i "$ALI" \
    --find-links /tmp/opencode/wheels -c /tmp/opencode/wheels/constraints.txt || exit 1

# 编译子模块 CUDA 扩展 (nvcc11.8 + gcc11.4 + torch cu117, 大版本相同; 关闭build隔离)
"$PIP" install --no-build-isolation "$VINGS/submodules/diff-surfel-rasterization" || echo "[FAIL] diff-surfel-rasterization"
"$PIP" install --no-build-isolation "$VINGS/submodules/dbef/thirdparty/lietorch" || echo "[FAIL] lietorch"
"$PIP" install --no-build-isolation "$VINGS/submodules/dbaf" || echo "[FAIL] dbaf"
"$PIP" install --no-build-isolation "$VINGS/submodules/metric_modules" || echo "[FAIL] metric_modules"

echo "=== 环境安装v2结束 (检查上方 FAIL) ==="
