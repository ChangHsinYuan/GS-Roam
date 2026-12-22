#!/usr/bin/env python3
"""随机抽稀 3DGS/2DGS PLY（做小体积示例地图用）。

用法: decimate_ply.py --in map.ply --out demo.ply --keep 100000 [--seed 0]
"""
import argparse

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, required=True, help="保留的高斯数")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ply = PlyData.read(args.inp)
    v = ply["vertex"]
    n = v.count
    k = min(args.keep, n)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(n, size=k, replace=False))

    data = v.data[idx]
    ply2 = PlyData([PlyElement.describe(data, "vertex")], ply.text, ply.byte_order)
    ply2.comments = ply.comments
    ply2.write(args.out)
    print(f"{args.inp}: {n} -> {k} gaussians -> {args.out}")


if __name__ == "__main__":
    main()
