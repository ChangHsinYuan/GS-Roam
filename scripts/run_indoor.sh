#!/usr/bin/env bash
# 用 tmux 启动 VINGS-Mono 室内 (Bonn/TUM) 训练.
# 用法: GPU_ID=3 bash scripts/run_indoor.sh <config路径> [tmux会话名, 默认 vings_train]
#   例: GPU_ID=3 bash scripts/run_indoor.sh third_party/VINGS-Mono/configs/bonn/bonn_crowd2.yaml
#
# 关键点: 必须以 VINGS-Mono 仓库根目录为 CWD 启动 (而不是 scripts/):
#   1) metric/metric_model.py:26 用 CWD 相对路径 'ckpts/metric_depth_vit_small_800k.pth';
#   2) metric_modules 在 submodules/ 下, 需加入 PYTHONPATH
#      (metric_model.py 里的 sys.path.append 指向作者机器路径, 对本机是死路径);
#   3) run.py 的其他 import (frontend/, datasets/ 等) 在 `python scripts/run.py` 时
#      由 sys.path[0]=scripts/ 自动解析, 不受 CWD 影响.
set -euo pipefail

GSROOT="/mnt/disk_sdb/zxy/GS-Roam"
VINGS="$GSROOT/third_party/VINGS-Mono"
PY="/mnt/disk_sdb/zxy/envs/vings_vio/bin/python"
GPU_ID="${GPU_ID:-3}"
NAME="$(basename "${1:-run}" .yaml)"
LOG="$GSROOT/outputs/train_${NAME}_$(date +%H%M%S).log"
SESSION="${2:-vings_train}"

CONFIG="${1:?用法: bash scripts/run_indoor.sh <config路径> [会话名]}"
case "$CONFIG" in
  /*) ;;                       # 绝对路径原样
  *)  CONFIG="$GSROOT/$CONFIG" ;;  # 相对路径按 GS-Roam 根目录解析
esac

[ -f "$CONFIG" ] || { echo "[E] config 不存在: $CONFIG"; exit 1; }
[ -x "$PY" ] || { echo "[E] python 不存在: $PY"; exit 1; }
[ -f "$VINGS/ckpts/droid.pth" ] || { echo "[E] 缺 $VINGS/ckpts/droid.pth"; exit 1; }
[ -f "$VINGS/ckpts/metric_depth_vit_small_800k.pth" ] || { echo "[E] 缺 $VINGS/ckpts/metric_depth_vit_small_800k.pth"; exit 1; }
[ -f "$VINGS/ckpts/lightglue/superpoint_lightglue.onnx" ] || { echo "[E] 缺 $VINGS/ckpts/lightglue/superpoint_lightglue.onnx"; exit 1; }

# droid_backends 扩展是否已编译 (set_env.sh: cd submodules/dbaf && python setup.py install)
if ! find "$VINGS/submodules" "$("$PY" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || echo /nonexistent)" \
     -maxdepth 6 -name "droid_backends*.so" 2>/dev/null | grep -q .; then
  echo "[W] 未找到 droid_backends*.so, 若 import 失败请先按 set_env.sh 编译 dbaf"
fi

mkdir -p "$GSROOT/outputs"
tmux has-session -t "$SESSION" 2>/dev/null && {
  echo "[W] 会话 $SESSION 已存在, 先销毁"
  tmux kill-session -t "$SESSION"
}

tmux new-session -d -s "$SESSION" \
  "cd '$VINGS' && CUDA_VISIBLE_DEVICES='$GPU_ID' PYTHONPATH='$VINGS/submodules' '$PY' scripts/run.py '$CONFIG' > '$LOG' 2>&1"

echo "[OK] 已在 tmux 会话 '$SESSION' 启动: $(basename "$CONFIG") (GPU $GPU_ID)"
echo "     日志: tail -f $LOG"
echo "     进入: tmux attach -t $SESSION"
