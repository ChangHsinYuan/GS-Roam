"""Route 3: LiDAR semantic labeling lifted onto gaussians.

Per-frame MinkUNet34 (SemanticKITTI) inference on velodyne scans -> world-frame
accumulation via the map's own traj c2w (pipeline poses, NOT GT) -> prob-weighted
votes onto nearest gaussian -> kNN propagation + v2-style scrub -> {map}seg3.ply.

Usage: python seg_lidar.py --map official00 [--stride 3] [--frames N]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
from plyfile import PlyData, PlyElement

GTMAP = "/mnt/disk_sdb/zxy/GS-Roam/outputs/gtmap"
VELO_ROOT = "/mnt/disk_sdb/zxy/datasets/kitti_odom/kitti_odom_velodyne/dataset/sequences"
CALIB_ROOT = "/mnt/disk_sdb/zxy/GS-Roam/data/kitti/odomcalib/sequences"
WEIGHTS = "/mnt/disk_sdb/zxy/GS-Roam/third_party/minkunet34_w32_spconv.safetensors"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minkunet_spconv import SEMKITTI19, build_model, infer_frame  # noqa: E402

PALETTE_NP = ["car", "truck", "bus", "van", "pedestrian", "person", "rider",
              "bicycle", "motorcycle", "building", "house", "fence", "pole",
              "traffic sign", "traffic light", "road", "sidewalk",
              "vegetation", "tree", "sky"]
PALETTE = np.array([
    [230, 60, 60], [255, 140, 40], [255, 220, 60], [255, 180, 200],
    [200, 60, 200], [200, 60, 200], [200, 60, 200], [120, 120, 255],
    [120, 120, 255], [70, 70, 230], [70, 70, 230], [160, 160, 160],
    [140, 90, 40], [255, 90, 40], [255, 200, 40], [60, 200, 130],
    [40, 230, 230], [40, 170, 60], [40, 170, 60], [180, 160, 255],
], dtype=np.float32)

# SemanticKITTI19 index -> PALETTE index (-1 = drop)
SEM2PAL = {
    "car": "car", "bicycle": "bicycle", "motorcycle": "motorcycle",
    "truck": "truck", "other-vehicle": "truck", "person": "pedestrian",
    "bicyclist": "rider", "motorcyclist": "rider", "road": "road",
    "parking": "road", "sidewalk": "sidewalk", "other-ground": "sidewalk",
    "building": "building", "fence": "fence", "vegetation": "vegetation",
    "trunk": "tree", "terrain": "vegetation", "pole": "pole",
    "traffic-sign": "traffic sign",
}
SEM2PAL_ARR = np.array([PALETTE_NP.index(SEM2PAL[c]) for c in SEMKITTI19], dtype=np.int64)


def load_tr(seq):
    for line in open(f"{CALIB_ROOT}/{seq}/calib.txt"):
        if line.startswith("Tr:"):
            v = np.array([float(x) for x in line.split(":")[1].split()])
            return np.vstack([v.reshape(3, 4), [0, 0, 0, 1]])
    raise FileNotFoundError(f"no Tr in {seq} calib")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--min-votes", type=float, default=0.4)
    ap.add_argument("--blend", type=float, default=0.55)
    ap.add_argument("--frames", type=int, default=-1)
    ap.add_argument("--no-scrub", action="store_true")
    args = ap.parse_args()

    m = re.search(r"(\d+)$", args.map)
    if not m or "waymo" in args.map:
        print("v3 仅支持 KITTI odometry 序列 (waymo 无本地 velodyne)")
        sys.exit(1)
    seq = m.group(1).zfill(2)

    base_ply = f"{GTMAP}/{args.map}.ply"
    out_ply = f"{GTMAP}/{args.map}seg3.ply"
    traj_dir = f"{GTMAP}/{args.map}_traj_c2w"
    velo_dir = f"{VELO_ROOT}/{seq}/velodyne"

    ply = PlyData.read(base_ply)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1)
    base_rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    base_rgb = (base_rgb * 0.282095 + 0.5) * 255.0
    N = len(xyz)
    print(f"[v3] {args.map}: {N} 高斯", flush=True)

    Tr = load_tr(seq)
    print("[v3] Tr (velo->cam0rect):\n", np.round(Tr, 4), flush=True)

    from scipy.spatial import cKDTree
    tree = cKDTree(xyz.astype(np.float32))

    device = "cuda:0"
    model = build_model(WEIGHTS, device=device)

    traj_files = sorted(glob.glob(f"{traj_dir}/*.txt"))
    velo_files = sorted(glob.glob(f"{velo_dir}/*.bin"))
    n_frames = min(len(traj_files), len(velo_files))
    if args.frames > 0:
        n_frames = min(n_frames, args.frames)
    print(f"[v3] {n_frames} 帧 (stride {args.stride})", flush=True)

    votes = np.zeros((N, len(PALETTE_NP)), dtype=np.float32)
    cnt = np.zeros(N, dtype=np.int32)
    eye = np.eye(len(PALETTE_NP), dtype=np.float32)
    dist_log = []

    for fi in range(0, n_frames, args.stride):
        pts = np.fromfile(velo_files[fi], dtype=np.float32).reshape(-1, 4)
        traj = np.loadtxt(traj_files[fi]).reshape(4, 4)
        T = (traj @ Tr).astype(np.float32)
        pw = pts[:, :3] @ T[:3, :3].T + T[:3, 3]

        labels, prob = infer_frame(model, pts, device)
        pal = SEM2PAL_ARR[labels]

        # 5cm 体素去重, 每体素取概率最高点作代表
        key = np.round(pw / args.voxel).astype(np.int64)
        key -= key.min(0, keepdims=True)
        xmax = key.max(0) + 1
        h = (key[:, 0] * xmax[1] + key[:, 1]) * xmax[2] + key[:, 2]
        order = np.argsort(-prob, kind="stable")
        _, first = np.unique(h[order], return_index=True)
        sel = order[first]

        d, idx = tree.query(pw[sel].astype(np.float32), k=1,
                            distance_upper_bound=args.radius)
        ok = np.isfinite(d)
        dist_log.append(np.median(d[ok]) if ok.any() else -1)
        gidx = idx[ok]
        lab = pal[sel][ok]
        prb = prob[sel][ok]
        np.add.at(votes, (gidx, lab), prb)
        np.add.at(cnt, gidx, 1)

        if (fi // args.stride) % 200 == 0:
            print(f"  frame {fi}/{n_frames}  覆盖高斯 {np.mean(cnt > 0):.1%}  "
                  f"NN中位 {dist_log[-1]:.3f}m", flush=True)

    vsum = votes.sum(1)
    conf = np.where(vsum > 0, votes.max(1) / np.maximum(vsum, 1e-9), 0)
    cls_id = votes.argmax(1).astype(np.int64)
    labeled = vsum >= args.min_votes
    print(f"[v3] lidar 直接标注 {labeled.mean():.1%} 高斯, NN 中位 "
          f"{np.median([x for x in dist_log if x > 0]):.3f}m", flush=True)
    for k in range(len(PALETTE_NP)):
        c = (cls_id == k) & labeled
        if c.sum():
            print(f"  {PALETTE_NP[k]:14s} {c.sum():7d} ({c.mean():.1%})", flush=True)

    # kNN 邻域传播: 未标注高斯采纳近邻多数类 (与 v2 相同)
    SKY = PALETTE_NP.index("sky")
    xyz32 = xyz.astype(np.float32)
    good = labeled & (cls_id != SKY)
    for rnd in range(3):
        todo = ~labeled | (cls_id == SKY)
        if not todo.any() or not good.any():
            break
        t2 = cKDTree(xyz32[good])
        d, idx = t2.query(xyz32[todo], k=8, distance_upper_bound=3.0)
        ok = np.isfinite(d[:, 0])
        tidx = np.where(todo)[0]
        gidx = np.where(good)[0]
        for j in np.where(ok)[0]:
            nb = idx[j][np.isfinite(d[j])]
            cand = cls_id[gidx[nb]]
            cand = cand[cand != SKY]
            if len(cand):
                cls_id[tidx[j]] = np.bincount(cand).argmax()
                labeled[tidx[j]] = True
                conf[tidx[j]] = 0.0
        good = labeled & (cls_id != SKY)
        print(f"  传播轮{rnd + 1}: 标注 {labeled.mean():.1%}", flush=True)

    # v2 邻域除斑: 物体类孤点 -> 采纳 >=60% 邻域多数或除标
    if not args.no_scrub:
        OBJ = [PALETTE_NP.index(c) for c in (
            "car", "truck", "bus", "van", "pedestrian", "person", "rider",
            "bicycle", "motorcycle", "traffic sign", "traffic light")]
        obj_pts = np.where(labeled & np.isin(cls_id, OBJ))[0]
        if len(obj_pts):
            t3 = cKDTree(xyz32)
            d, idx = t3.query(xyz32[obj_pts], k=17, distance_upper_bound=1.2)
            nb = idx[:, 1:]
            vnb = np.isfinite(d[:, 1:]) & labeled[np.where(nb < N, nb, 0)]
            nb_c = cls_id[np.where(vnb, nb, 0)]
            same = (nb_c == cls_id[obj_pts][:, None]) & vnb
            frac = same.sum(1) / np.maximum(vnb.sum(1), 1)
            n_adopt = n_drop = 0
            for j in np.where(frac < 0.25)[0]:
                cand = nb_c[j][vnb[j]]
                if len(cand):
                    cc = np.bincount(cand, minlength=len(PALETTE_NP))
                    top = cc.argmax()
                    if cc[top] >= 0.6 * len(cand):
                        cls_id[obj_pts[j]] = top
                        n_adopt += 1
                        continue
                labeled[obj_pts[j]] = False
                n_drop += 1
            print(f"[v3] 邻域除斑: 检查 {len(obj_pts)}, 采纳 {n_adopt}, 除标 {n_drop}",
                  flush=True)

    print(f"最终标注: {labeled.mean():.1%}  类别分布:", flush=True)
    for k in range(len(PALETTE_NP)):
        c = (cls_id == k) & labeled
        if c.sum():
            print(f"  {PALETTE_NP[k]:14s} {c.sum():7d} ({c.mean():.1%})", flush=True)

    out = base_rgb.copy()
    for k in range(len(PALETTE_NP)):
        if k == SKY:
            continue
        sel = (cls_id == k) & labeled
        if sel.any():
            out[sel] = (args.blend * PALETTE[k] + (1 - args.blend) * out[sel])

    dc_out = (out / 255.0 - 0.5) / 0.282095
    v_out = v.copy()
    v_out["f_dc_0"] = dc_out[:, 0].astype(np.float32)
    v_out["f_dc_1"] = dc_out[:, 1].astype(np.float32)
    v_out["f_dc_2"] = dc_out[:, 2].astype(np.float32)
    PlyData([PlyElement.describe(v_out, "vertex")]).write(out_ply)
    np.savez(out_ply.replace(".ply", "_seg.npz"), cls=cls_id,
             conf=conf.astype(np.float32), labeled=labeled)
    print(f"SEGLIDAR_OK -> {out_ply}", flush=True)


if __name__ == "__main__":
    main()
