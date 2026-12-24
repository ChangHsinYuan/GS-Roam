"""KITTI odometry GT poses + LiDAR sparse depth (offline trainer input).

poses.txt lines are T_w_cam0 (left gray cam, rectified, R0=I). We use them
directly as cam2 (left color) poses: the physical cam0->cam2 offset is <=0.25m,
negligible at KITTI scale (same simplification most 3DGS-on-KITTI papers make).

Outputs (same formats as scripts/kitti_gt_map.py):
  OUT/gt_c2w/%010d.txt    4x4 T_w_cam2
  OUT/lidar_depth/%010d.npz  u,v,z (int32,float32) of velo points in cam2 image
"""
import argparse, glob, os
import numpy as np
from PIL import Image


def read_calib_odom(path, tr_fallback=None):
    d = {}
    for line in open(path):
        k, _, val = line.partition(":")
        d[k.strip()] = np.array([float(x) for x in val.split()])
    P2 = d["P2"].reshape(3, 4)
    fu, fv, cu, cv = P2[0, 0], P2[1, 1], P2[0, 2], P2[1, 2]
    if "Tr" in d:  # seqs 00-02: Tr is velo->cam0(rect) directly
        Tr = d["Tr"].reshape(3, 4)
        T_velo_cam0 = np.vstack([np.hstack([Tr[:, :3], Tr[:, 3:4]]), [0, 0, 0, 1]])
    else:
        # seqs 04-12: no Tr in odometry calib; use raw day calib
        # (odometry seqs 04/05/07 = raw drives 2011_10_03_0047 / 2011_09_30_0018 / 2011_09_30_0027;
        #  raw calib is per-day). velo->cam0rect = R0_rect_00 @ T_velo_cam0(unrect)
        assert tr_fallback is not None, f"no Tr in {path}; pass --tr-calib"
        ck = tr_fallback

        def read_key(p, key):
            for line in open(p):
                if line.startswith(key + ":"):
                    return np.array([float(x) for x in line.split(":")[1].split()])
            raise KeyError(key)

        R = read_key(f"{ck}/calib_velo_to_cam.txt", "R").reshape(3, 3)
        t = read_key(f"{ck}/calib_velo_to_cam.txt", "T").reshape(3, 1)
        T_velo_cam0 = np.vstack([np.hstack([R, t]), [0, 0, 0, 1]])
        R0 = np.eye(4)
        R0[:3, :3] = read_key(f"{ck}/calib_cam_to_cam.txt", "R_rect_00").reshape(3, 3)
        T_velo_cam0 = R0 @ T_velo_cam0
    return T_velo_cam0, fu, fv, cu, cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="e.g. /path/sequences/04")
    ap.add_argument("--poses", required=True, help="poses.txt for this sequence")
    ap.add_argument("--out", required=True, help="output dir (gt_c2w, lidar_depth)")
    ap.add_argument("--max-frames", type=int, default=-1)
    ap.add_argument("--tr-calib", default=None,
                    help="raw day calib dir (calib_velo_to_cam.txt etc.) for seqs 04-12 without Tr")
    ap.add_argument("--velo-dir", default=None,
                    help="dir with *.bin velodyne frames (default {seq}/velodyne_points/data)")
    args = ap.parse_args()

    T_velo_cam0, fu, fv, cu, cv = read_calib_odom(f"{args.seq}/calib.txt", args.tr_calib)
    img0 = np.asarray(Image.open(sorted(glob.glob(f"{args.seq}/image_2/*.png"))[0]))
    H, W = img0.shape[:2]
    print(f"calib: fu={fu:.3f} cu={cu:.3f} cv={cv:.3f} size={W}x{H}")

    poses = [np.vstack([np.fromstring(l, sep=" ").reshape(3, 4), [0, 0, 0, 1]])
             for l in open(args.poses) if l.strip()]
    velo_dir = args.velo_dir or f"{args.seq}/velodyne_points/data"
    velo_files = sorted(glob.glob(f"{velo_dir}/*.bin"))
    n = min(len(poses), len(velo_files)) if args.max_frames < 0 else \
        min(len(poses), len(velo_files), args.max_frames)
    print(f"{n} frames (poses {len(poses)}, velo {len(velo_files)})")

    os.makedirs(f"{args.out}/gt_c2w", exist_ok=True)
    os.makedirs(f"{args.out}/lidar_depth", exist_ok=True)

    for i in range(n):
        T_w_cam = poses[i]
        np.savetxt(f"{args.out}/gt_c2w/{i:010d}.txt", T_w_cam)

        pts = np.fromfile(velo_files[i], dtype=np.float32).reshape(-1, 4)[:, :3]
        ph = np.hstack([pts, np.ones((len(pts), 1))])
        pc = (T_velo_cam0 @ ph.T).T[:, :3]  # (right, down, forward)
        z = pc[:, 2]
        u = fu * (pc[:, 0] / z) + cu
        v = fv * (pc[:, 1] / z) + cv
        ok = (z > 0.5) & (z < 90) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        np.savez(f"{args.out}/lidar_depth/{i:010d}.npz",
                 u=u[ok].astype(np.int32), v=v[ok].astype(np.int32),
                 z=z[ok].astype(np.float32))
    print("done ->", args.out)


if __name__ == "__main__":
    main()
