"""分割 npz 质量评估: v1 vs v2 对比.

指标:
  覆盖        labeled 比例
  <类>同邻    该类点中"近邻同类占比"均值 (3D 纯度, 越高越干净)
  路高MAD     路面点相对拟合平面的高度 MAD (越低越平整)
  贴地建筑%   building 标签点中落在路面带 ±0.45m 的比例 (越低越好)

用法 (任意有 numpy/scipy/plyfile 的 env):
  python scripts/eval_seg.py --ply outputs/gtmap/official00.ply \
      outputs/gtmap/official00seg_seg.npz outputs/gtmap/official00seg2_seg.npz
"""
import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

CLS = ["car", "truck", "bus", "van", "pedestrian", "person", "rider",
       "bicycle", "motorcycle", "building", "house", "fence", "pole",
       "traffic sign", "traffic light", "road", "sidewalk",
       "vegetation", "tree", "sky"]
CHECK = ("car", "building", "vegetation", "road", "traffic sign")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--ply", required=True)
    a = ap.parse_args()

    ply = PlyData.read(a.ply)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    N = len(xyz)
    print(f"ply: {N} gaussians")
    tree = cKDTree(xyz)

    def metrics(path):
        d = np.load(path)
        cls, labeled = d["cls"], d["labeled"]
        out = {"覆盖": labeled.mean()}
        for name in CHECK:
            k = CLS.index(name)
            pts = np.where(labeled & (cls == k))[0]
            if len(pts) < 50:
                out[f"{name}/同邻"] = np.nan
                out[f"{name}/n"] = 0
                continue
            dd, idx = tree.query(xyz[pts], k=17, distance_upper_bound=1.2)
            nb = idx[:, 1:]
            vnb = np.isfinite(dd[:, 1:]) & labeled[np.where(nb < N, nb, 0)]
            nb_c = cls[np.where(vnb, nb, 0)]
            frac = ((nb_c == k) & vnb).sum(1) / np.maximum(vnb.sum(1), 1)
            out[f"{name}/同邻"] = frac.mean()
            out[f"{name}/n"] = len(pts)
        rk = CLS.index("road")
        rp = np.where(labeled & (cls == rk))[0]
        if len(rp) > 1000:
            P = xyz[rp].astype(np.float64)
            c0 = P.mean(0)
            n = None
            for _ in range(2):
                _, _, vt = np.linalg.svd(P - c0, full_matrices=False)
                n = vt[2]
                e = (P - c0) @ n
                keep = np.abs(e - np.median(e)) < 1.0
                P, c0 = P[keep], P[keep].mean(0)
            e_all = (xyz - c0) @ n
            med_e = float(np.median(e_all[rp]))
            out["路高MAD"] = float(np.median(np.abs(e_all[rp] - med_e)))
            bp = np.where(labeled & (cls == CLS.index("building")))[0]
            if len(bp):
                out["贴地建筑%"] = float((np.abs(e_all[bp] - med_e) < 0.45).mean())
        return out

    rows = [(Path(p).stem, metrics(p)) for p in a.npz]
    keys = []
    for _, r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    head = f"{'指标':10s}" + "".join(f"{name:>16s}" for name, _ in rows)
    print(head)
    for k in keys:
        line = f"{k:10s}"
        for _, r in rows:
            val = r.get(k, np.nan)
            line += f"{val:>16.4f}" if isinstance(val, (float, np.floating)) \
                else f"{int(val):>16d}"
        print(line)


if __name__ == "__main__":
    main()
