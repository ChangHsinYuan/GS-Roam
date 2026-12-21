#!/usr/bin/env python3
"""TUM trajectory txt (ts tx ty tz qx qy qz qw) -> per-frame 4x4 c2w txt dir.

ORB-SLAM3 的 CameraTrajectory_TUM.txt 存的是 Twc(相机在世界的位姿),
即 c2w: R(q)@[I|t]。输出文件名 %06d.txt 供 roam.load_trajectory 使用.
"""
import argparse
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation


def quat_to_mat(qx, qy, qz, qw):
    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tum", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = np.loadtxt(args.tum).reshape(-1, 8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        c2w = np.eye(4)
        c2w[:3, :3] = quat_to_mat(r[4], r[5], r[6], r[7])
        c2w[:3, 3] = r[1:4]
        np.savetxt(out / f"{i:06d}.txt", c2w, fmt="%.9f")
    seg = np.linalg.norm(np.diff(rows[:, 1:4], axis=0), axis=1)
    print(f"{len(rows)} poses -> {out}  (path length {seg.sum():.1f} m)")


if __name__ == "__main__":
    main()
