#!/usr/bin/env bash
# KITTI odometry 数据下载脚本（官方 AWS S3 直链，国内可直连，无需代理）
#
# 用法:
#   bash scripts/download_kitti.sh                      # 默认: seq01 raw (4.2GB) + poses + calib
#   bash scripts/download_kitti.sh --full               # 全量彩色 odometry (65GB, seq 00-21)
#   bash scripts/download_kitti.sh --out /path/to/dir   # 指定输出目录 (默认 data/kitti)
#
# 依赖: aria2c (推荐, 多线程断点续传) 或 wget
set -euo pipefail

S3_BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti"
OUT="data/kitti"
MODE="seq01"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --full) MODE="full"; shift ;;
        --seq)  MODE="$2"; shift 2 ;;
        --out)  OUT="$2"; shift 2 ;;
        -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

mkdir -p "$OUT"
cd "$OUT"

pick_dl() {
    if command -v aria2c >/dev/null 2>&1; then
        echo "aria2c -x 16 -s 16 -c"   # 16 连接断点续传
    else
        echo "wget -c"
    fi
}
DL=$(pick_dl)
echo "[i] 下载工具: $DL"

download() {
    local url="$1"
    echo "[i] 下载: $url"
    if [[ "$DL" == aria2c* ]]; then
        $DL "$url"
    else
        $DL "$url"
    fi
}

if [[ "$MODE" == "full" ]]; then
    # 全量 odometry 彩色图 (65GB, seq 00-21, 每序列 4GB~)
    download "$S3_BASE/data_odometry_color.zip"
fi

# 必需的小文件: 真值位姿 + 标定 (odometry seq 00-10 有真值)
download "$S3_BASE/data_odometry_poses.zip"
download "$S3_BASE/data_odometry_calib.zip"

if [[ "$MODE" == "seq01" ]]; then
    # 快速验证序列: odometry seq 01 = raw 2011_10_03_drive_0042 (2321 帧, 4.2GB)
    download "$S3_BASE/raw_data/2011_10_03_drive_0042/2011_10_03_drive_0042_sync.zip"
    download "$S3_BASE/raw_data/2011_10_03_calib.zip"
fi

echo "[OK] 全部完成, 文件位于: $(pwd)"
ls -lh *.zip
