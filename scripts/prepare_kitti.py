#!/usr/bin/env python3
"""KITTI raw sync 序列准备:
1. 解压 raw sync zip -> data/kitti/raw/<日期>/<序列>_sync/
2. 从官方元数据包(KITTI_Sync.zip)找到对应序列的 metadata(camstamp/imu/c2i) 放入
3. 生成本机 config yaml (修正 root/save_dir/权重路径)
4. 自检: 图像数量 vs camstamp 行数, imu 行数
用法: python scripts/prepare_kitti.py [--seq 2011_10_03_drive_0042]
"""
import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

GSROOT = Path(__file__).resolve().parent.parent
DATA = GSROOT / "data" / "kitti"
VINGS = GSROOT / "third_party" / "VINGS-Mono"


def unzip(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        z.extractall(dst)
    print(f"[OK] 解压 {src.name} -> {dst}")


def find_metadata(meta_root: Path, seq: str) -> Optional[Path]:
    """在解压出的元数据目录里找含 camstamp.txt 且属于目标序列的目录"""
    hits = [
        d for d in meta_root.rglob("camstamp.txt")
        if seq in str(d) or seq in d.parent.name
    ]
    if not hits:  # 序列名可能不在路径里, 看内容第一行文件名(raw 帧名含日期)
        for d in meta_root.rglob("camstamp.txt"):
            try:
                first = d.read_text().split("\n")[0]
                if first.strip().split()[-1].startswith(seq):
                    hits.append(d)
            except Exception:
                pass
    return hits[0].parent if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="2011_10_03_drive_0042")
    args = ap.parse_args()
    seq = args.seq
    day = seq[:10]

    raw_root = DATA / "raw" / day
    seq_dir = raw_root / f"{seq}_sync"

    # 1. 解压 raw sync zip
    raw_zip = DATA / f"{seq}_sync.zip"
    if not raw_zip.exists() and not seq_dir.exists():
        sys.exit(f"[E] 找不到 {raw_zip}, 先跑 download")
    if not seq_dir.exists():
        unzip(raw_zip, raw_root)
    assert (seq_dir / "image_02" / "data").is_dir(), f"[E] {seq_dir} 缺 image_02/data"

    # 2. 元数据
    meta_dst = seq_dir / "metadata"
    if not (meta_dst / "camstamp.txt").exists():
        meta_src = find_metadata(DATA / "meta_extract", seq)
        if meta_src is None:
            sys.exit("[E] 元数据包里找不到该序列, 检查 data/kitti/meta_extract")
        meta_dst.mkdir(parents=True, exist_ok=True)
        for f in ["camstamp.txt", "imu.txt", "c2i.txt"]:
            if (meta_src / f).exists():
                shutil.copy(meta_src / f, meta_dst / f)
                print(f"[OK] 元数据 {f}")
        for f in ["camstamp.txt", "imu.txt", "c2i.txt"]:
            if not (meta_dst / f).exists():
                print(f"[W] 缺 {f}")

    # 3. 生成本机 config
    src_cfg = VINGS / "configs" / "kitti" / "sync" / f"kitti_{seq}.yaml"
    assert src_cfg.exists(), f"[E] 官方无此序列配置 {src_cfg}"
    out_cfg = VINGS / "configs" / "kitti" / "sync" / f"kitti_{seq}_roam.yaml"
    text = src_cfg.read_text()
    text = text.replace(
        "root: /data/wuke/DATA/2024/RAW_KITTI/2011_10_03/2011_10_03_drive_0042_sync/",
        f"root: {seq_dir}/",
    ).replace(
        "save_dir: /data/wuke/workspace/VINGS-Mono/output/",
        f"save_dir: {GSROOT / 'outputs' / 'vings'}/",
    ).replace(
        "weight: /data/wuke/workspace/VINGS-Mono/ckpts/droid.pth",
        f"weight: {VINGS / 'ckpts' / 'droid.pth'}",
    ).replace(
        "lightglue_weight_dir: /data/wuke/workspace/LightGlue-ONNX/weights/",
        f"lightglue_weight_dir: {VINGS / 'ckpts' / 'lightglue'}/",
    ).replace("show_plot: True", "show_plot: False")
    out_cfg.write_text(text)
    print(f"[OK] 配置 -> {out_cfg}")

    # 4. 自检
    n_img = len(list((seq_dir / "image_02" / "data").glob("*.png")))
    n_stamp = len((meta_dst / "camstamp.txt").read_text().strip().split("\n"))
    n_imu = len((meta_dst / "imu.txt").read_text().strip().split("\n"))
    print(f"[i] 图像 {n_img} 张 | camstamp {n_stamp} 行 | imu {n_imu} 行")
    if n_img != n_stamp:
        print("[W] 图像数与 camstamp 不一致!")
    print("[DONE] 数据就绪, 训练命令:")
    print(f"  cd {VINGS}/scripts && {GSROOT / 'envs' / '..' / 'envs' / 'vings_vio'}")
    print(f"  python run.py {out_cfg}")


if __name__ == "__main__":
    main()
