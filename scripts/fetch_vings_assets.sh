#!/usr/bin/env bash
# VINGS-Mono 资源拉取: 子模块(6个) + 模型权重(HF镜像) + KITTI元数据
set -x
VINGS=/mnt/disk_sdb/zxy/GS-Roam/third_party/VINGS-Mono
GSROOT=/mnt/disk_sdb/zxy/GS-Roam
CL="https://codeload.github.com"
HF="https://hf-mirror.com"

# ---------- 1. 子模块 ----------
fetch_gh() {  # fetch_gh <owner/repo> <branch> <dest相对路径>
    local repo="$1" br="$2" dest="$VINGS/$3"
    [[ -d "$dest" && $(ls "$dest" | wc -l) -gt 0 ]] && { echo "[skip] $dest"; return 0; }
    mkdir -p "$dest"
    curl -sL -m 600 --retry 5 --retry-all-errors "$CL/$repo/tar.gz/refs/heads/$br" -o /tmp/opencode/_sub.tgz \
        && tar xzf /tmp/opencode/_sub.tgz -C "$dest" --strip-components=1 \
        && echo "[OK] $repo@$br" || echo "[FAIL] $repo@$br"
    rm -f /tmp/opencode/_sub.tgz
}

mkdir -p /tmp/opencode
fetch_gh Promethe-us/diff-surfel-rasterization main submodules/diff-surfel-rasterization
fetch_gh Promethe-us/dbaf            main submodules/dbaf
fetch_gh Promethe-us/metric_modules  main submodules/metric_modules
fetch_gh Promethe-us/gtsam           vio  submodules/gtsam
fetch_gh princeton-vl/lietorch       main submodules/dbef/thirdparty/lietorch

# eigen (gitlab)
DEST="$VINGS/submodules/dbef/thirdparty/eigen"
if [[ ! -d "$DEST/Eigen" ]]; then
    mkdir -p "$DEST"
    if curl -sL -m 600 --retry 3 "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz" -o /tmp/opencode/eigen.tgz \
       && tar xzf /tmp/opencode/eigen.tgz -C "$DEST" --strip-components=1; then
        echo "[OK] eigen via gitlab"
    elif [[ -d /usr/include/eigen3 ]]; then
        rm -rf "$DEST"; mkdir -p "$DEST"; cp -r /usr/include/eigen3/* "$DEST"/; echo "[OK] eigen from system"
    else
        echo "[FAIL] eigen"
    fi
    rm -f /tmp/opencode/eigen.tgz
fi

# ---------- 2. 模型权重 ----------
CK="$VINGS/ckpts"; mkdir -p "$CK/lightglue"
dl_hf() { # dl_hf <文件名> <目标目录>
    local f="$1" d="$2"
    [[ -s "$d/$f" ]] && { echo "[skip] $f"; return 0; }
    curl -L -m 0 --retry 8 --retry-all-errors -C - "$HF/Promethe-us/VINGS-Mono-Checkpoints/resolve/main/$f" -o "$d/$f" \
        && echo "[OK] ckpt $f" || echo "[FAIL] ckpt $f"
}
dl_hf droid.pth "$CK"
dl_hf metric_depth_vit_small_800k.pth "$CK"
dl_hf superpoint.onnx "$CK/lightglue"
dl_hf superpoint_lightglue.onnx "$CK/lightglue"
dl_hf FastSAM-x.pt "$CK"

# ---------- 3. KITTI 元数据 ----------
META="$GSROOT/data/kitti/KITTI_Sync.zip"
if [[ ! -s "$META" ]]; then
    curl -L -m 0 --retry 8 --retry-all-errors -C - \
        "$HF/datasets/Promethe-us/VINGS-Mono-Dataset/resolve/main/KITTI_Sync.zip" -o "$META" \
        && echo "[OK] KITTI_Sync.zip" || echo "[FAIL] KITTI_Sync.zip"
fi
mkdir -p "$GSROOT/data/kitti/meta_extract"
unzip -o -q "$META" -d "$GSROOT/data/kitti/meta_extract" && echo "[OK] 元数据解压" || echo "[FAIL] 元数据解压"
ls "$GSROOT/data/kitti/meta_extract" | head

echo "=== 资源拉取脚本结束 ==="
