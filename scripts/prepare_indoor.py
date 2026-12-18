#!/usr/bin/env python3
"""室内 RGB-D (Bonn/TUM) 序列准备与自检:
1. 从 third_party/VINGS-Mono/configs/{bonn,tum}/*.yaml 自动发现序列并校验绝对路径存在性
2. 自检: rgb/depth 图像数量、rgb.txt/depth.txt/groundtruth.txt 行数与格式
3. 自检: rgb<->depth、rgb<->groundtruth 时间戳最近邻对齐统计 (TUM associate 惯例 0.02s)
4. 自检: PNG 位深 (rgb 应为 8bit 彩色, depth 应为 16bit 灰度)
5. 打印建议的训练命令 (scripts/run_indoor.sh)
用法:
  python scripts/prepare_indoor.py                     # 检查全部已配置序列
  python scripts/prepare_indoor.py --seq bonn_crowd2   # 只查一个
  python scripts/prepare_indoor.py --seq tum_fr1_desk tum_fr3_sitting_static
仅用标准库, 无需装好环境即可运行。
"""
import argparse
import re
import struct
import sys
from pathlib import Path

GSROOT = Path(__file__).resolve().parent.parent
VINGS = GSROOT / "third_party" / "VINGS-Mono"
DATASETS = Path("/mnt/disk_sdb/zxy/MoonSplat/datasets")
OUTDIR = GSROOT / "outputs"
PYENV = Path("/mnt/disk_sdb/zxy/envs/vings_vio/bin/python")

DEPTH_ASSOC_THRESH = 0.02   # TUM associate.py 惯例
GT_ASSOC_THRESH = 0.05      # mocap/SLAM GT 通常远高于此频率


def read_ts_file(path: Path):
    """读 TUM/Bonn 格式 txt ( '#' 开头为注释 ), 返回 [(ts, rest)]; rest 为剩余列原文"""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        try:
            rows.append((float(parts[0]), " ".join(parts[1:])))
        except (ValueError, IndexError):
            continue
    return rows


def png_info(path: Path):
    """纯标准库解析 PNG IHDR: 返回 (w, h, bit_depth, color_type) 或 None"""
    try:
        with open(path, "rb") as f:
            head = f.read(26)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return w, h, head[24], head[25]
    except OSError:
        return None


def nearest_dts(src: list, dst: list):
    """两组升序时间戳的最近邻距离; 返回 (max_dt, median_dt, n_unpaired)"""
    if not src or not dst:
        return None
    import bisect
    dts = []
    for t in src:
        i = bisect.bisect_left(dst, t)
        cands = [dst[j] for j in (i - 1, i) if 0 <= j < len(dst)]
        dts.append(min(abs(t - c) for c in cands))
    dts.sort()
    return dts[-1], dts[len(dts) // 2], sum(1 for d in dts if d > 1e9)


def parse_cfg_paths(cfg: Path):
    """无 yaml 依赖, 正则抽取配置里的绝对路径键"""
    keys = ["root", "weight", "lightglue_weight_dir", "save_dir"]
    out = {}
    for line in cfg.read_text().splitlines():
        m = re.match(r"^\s*(\w+):\s+(\S+)\s*(?:#.*)?$", line)
        if m and m.group(1) in keys and m.group(2).startswith("/"):
            out[m.group(1)] = Path(m.group(2))
    return out


def check_seq(cfg: Path) -> bool:
    name = cfg.stem
    ok = True
    paths = parse_cfg_paths(cfg)
    root = paths.get("root")
    print(f"\n=== {name} ===  config: {cfg.relative_to(VINGS)}")
    if root is None or not root.is_dir():
        print(f"[E] 数据集目录不存在: {root}")
        return False

    # 1. rgb 目录与加载器兼容性 (tumrgbd.py 只 glob rgb/*.png)
    rgb_dir = root / "rgb"
    rgb_pngs = sorted((rgb_dir).glob("*.png")) if rgb_dir.is_dir() else []
    rgb_jpgs = sorted((rgb_dir).glob("*.jpg")) if rgb_dir.is_dir() else []
    if rgb_pngs:
        print(f"[OK] rgb/ {len(rgb_pngs)} 张 png" + (f" (另有 {len(rgb_jpgs)} 张 jpg 被忽略)" if rgb_jpgs else ""))
    else:
        print(f"[E] rgb/ 无 png (加载器 datasets.tumrgbd 只认 rgb/*.png), jpg={len(rgb_jpgs)}")
        ok = False

    # 2. rgb.txt
    rgb_txt = read_ts_file(root / "rgb.txt")
    if not rgb_txt:
        print("[W] 缺 rgb.txt 或为空 (加载器不读它, 仅影响自检/评测)")
    else:
        missing = [p for _, p in rgb_txt if not (root / p.split()[-1]).exists()]
        print(f"[i] rgb.txt {len(rgb_txt)} 行" + (f", [W] {len(missing)} 个文件缺失!" if missing else ", 全部存在"))
        if len(missing):
            ok = False
        if len(rgb_txt) != len(rgb_pngs):
            print(f"[W] rgb.txt 行数({len(rgb_txt)}) != rgb/*.png 数({len(rgb_pngs)})")

    # 3. depth
    depth_dir = root / "depth"
    n_depth = len(sorted(depth_dir.glob("*.png"))) if depth_dir.is_dir() else 0
    depth_rows = []
    if n_depth:
        depth_txt = read_ts_file(root / "depth.txt")
        # 只统计文件真实存在的行 (Bonn 个别序列 txt 行数 > 实际文件数)
        depth_rows = [(t, p) for t, p in depth_txt if (root / p.split()[-1]).exists()]
        miss_d = len(depth_txt) - len(depth_rows)
        print(f"[OK] depth/ {n_depth} 张 png, depth.txt {len(depth_txt)} 行"
              + (f"  [W] 其中 {miss_d} 行文件缺失, 对齐统计仅用存在的 {len(depth_rows)} 行" if miss_d else ""))
        if n_depth != len(depth_rows):
            print(f"[W] depth/*.png 数({n_depth}) != depth.txt 有效行({len(depth_rows)})")
    else:
        print("[W] 无 depth/ (VO 管线不受影响: 加载器只返回 rgb, 深度由 Metric3D 提供)")

    # 4. groundtruth.txt
    gt = read_ts_file(root / "groundtruth.txt")
    if gt:
        cols = len(gt[0][1].split())
        print(f"[i] groundtruth.txt {len(gt)} 行 (不含注释), 每行 {cols} 列"
              + ("" if cols == 7 else "  [W] TUM 格式应为 8 列 (ts tx ty tz qx qy qz qw)"))
        if cols != 7:
            ok = False
        print(f"[i] GT 时间范围: {gt[0][0]:.3f} ~ {gt[-1][0]:.3f}")
    else:
        print("[W] 缺 groundtruth.txt (不影响训练, 影响外部 ATE/RPE 评测)")
        ok = False

    # 5. 时间戳对齐
    rgb_ts = [t for t, _ in rgb_txt] or [float(p.stem) for p in rgb_pngs]
    d = nearest_dts(rgb_ts, [t for t, _ in depth_rows]) if depth_rows else None
    if d:
        flag = "[W]" if d[0] > DEPTH_ASSOC_THRESH else "[OK]"
        print(f"{flag} rgb<->depth 最近邻对齐: max={d[0]*1000:.1f}ms, median={d[1]*1000:.1f}ms (阈值 {DEPTH_ASSOC_THRESH*1000:.0f}ms)")
        if d[0] > DEPTH_ASSOC_THRESH:
            print("    -> 评测时建议用 associate.py 按 0.02s 重新配对; 训练管线本身不受影响")
    if gt:
        g = nearest_dts(rgb_ts, [t for t, _ in gt])
        flag = "[W]" if g[0] > GT_ASSOC_THRESH else "[OK]"
        print(f"{flag} rgb<->groundtruth 最近邻对齐: max={g[0]*1000:.1f}ms, median={g[1]*1000:.1f}ms (阈值 {GT_ASSOC_THRESH*1000:.0f}ms)")

    # 6. PNG 位深抽查
    if rgb_pngs:
        info = png_info(rgb_pngs[0])
        if info:
            w, h, bd, ct = info
            good = (w, h, bd) == (640, 480, 8)
            print(("[OK]" if good else "[W]") + f" rgb 首帧 {w}x{h} bit={bd} color_type={ct}" + (" (8bit 彩色)" if bd == 8 else ""))
    if n_depth:
        info = png_info(sorted(depth_dir.glob("*.png"))[0])
        if info:
            w, h, bd, ct = info
            good = bd == 16 and ct == 0
            print(("[OK]" if good else "[W]") + f" depth 首帧 {w}x{h} bit={bd} color_type={ct}" + (" (16bit 灰度, 常见尺度 /5000 米)" if good else ""))

    # 7. 配置内绝对路径
    for key in ("weight", "lightglue_weight_dir"):
        p = paths.get(key)
        if p and p.exists():
            print(f"[OK] {key} -> {p}")
        else:
            print(f"[E] {key} 路径不存在: {p}")
            ok = False
    sd = paths.get("save_dir")
    if sd and sd.parent.is_dir():
        print(f"[OK] save_dir 父目录存在: {sd}")
    else:
        print(f"[E] save_dir 父目录不存在: {sd}")
        ok = False
    metric_ckpt = VINGS / "ckpts" / "metric_depth_vit_small_800k.pth"
    print(("[OK]" if metric_ckpt.exists() else "[E]") + f" metric 深度权重 {metric_ckpt}"
          + ("" if metric_ckpt.exists() else "  (metric_model.py 以 CWD 相对路径 'ckpts/...' 读取, 须从 VINGS-Mono 根目录启动)"))
    if not metric_ckpt.exists():
        ok = False
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", nargs="*", default=None,
                    help="只查这些序列 (config 文件名去后缀, 如 bonn_crowd2 tum_fr1_desk)")
    args = ap.parse_args()

    cfgs = sorted((VINGS / "configs" / "bonn").glob("*.yaml")) + \
        sorted((VINGS / "configs" / "tum").glob("*.yaml"))
    if args.seq:
        cfgs = [c for c in cfgs if c.stem in args.seq]
        absent = set(args.seq) - {c.stem for c in cfgs}
        if absent:
            sys.exit(f"[E] 找不到对应配置: {sorted(absent)}")
    if not cfgs:
        sys.exit("[E] configs/bonn|tum 下没有任何 yaml")

    print(f"[i] 共 {len(cfgs)} 个序列配置; 数据根: {DATASETS}")

    # 环境提示 (不 import, 只查文件)
    if PYENV.exists():
        print(f"[OK] 训练 python: {PYENV}")
    else:
        print(f"[W] 训练 python 不存在: {PYENV} (环境未装好也能跑本自检)")
    import subprocess
    so = subprocess.run(["find", str(VINGS / "submodules"), str(PYENV.parent.parent if PYENV.exists() else "/tmp"),
                         "-name", "droid_backends*.so", "-maxdepth", "6"],
                        capture_output=True, text=True).stdout.strip()
    print(("[OK]" if so else "[W]") + " droid_backends 编译产物: " + (so.splitlines()[0] if so else
          "未找到 (需按 set_env.sh: cd submodules/dbaf && python setup.py install)"))
    print(f"[i] metric_modules 依赖 PYTHONPATH 含 {VINGS / 'submodules'} (metric_model.py 里的 sys.path.append 指向作者机器, 是死路径)")

    results = {cfg.stem: check_seq(cfg) for cfg in cfgs}

    print("\n========== 汇总 ==========")
    for name, good in results.items():
        print(f"{'[OK]' if good else '[W]'} {name}")
    bad = [n for n, g in results.items() if not g]
    print("[DONE] 自检完成" + (f", 有问题的序列: {bad}" if bad else ", 全部通过"))
    if not bad:
        ex = cfgs[0].relative_to(GSROOT)
        print("建议训练命令 (tmux 后台, 日志 outputs/train_indoor.log):")
        print(f"  bash scripts/run_indoor.sh {ex}")
        print("或前台直跑:")
        print(f"  cd {VINGS} && PYTHONPATH={VINGS / 'submodules'} {PYENV} scripts/run.py {GSROOT / ex}")
        print("评测提示: 管线输出 c2w 在 outputs/vings/<run>/droid_c2w; 用 TUM evo/ate 工具时")
        print("需先按 groundtruth.txt 时间戳对齐 (加载器时间戳为 0..N 伪时间, 与 GT 不直连).")


if __name__ == "__main__":
    main()
