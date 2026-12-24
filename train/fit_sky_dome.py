"""Fit per-frame sky band model: color(row, col) polynomial per frame.

Sky pixels = r14 render alpha<0.5 in upper rows AND locally smooth (kills tree
tops / poles). Per frame: per-channel poly [1, r, r^2, r^3, c, r*c] fitted with
2-pass outlier clipping; skyline[col] = lowest sky row per column (smoothed).
Roam interpolates coefs/skyline along the trajectory.
"""
import os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_eval_3dgs import load_3dgs_ply, render_frame, FU, CU, CV, W, H, KITTI_ROOT

C2W_DIR = "outputs/gtmap/gt_c2w"
PLY = "outputs/gtmap/train_r14/final_2dgs.ply"
OUT = "outputs/gtmap/train_r15/sky_band.npz"
N_FRAMES = 1170
IMG_DIR = None  # odometry: dir with {fi:06d}.png; None = raw 10-digit layout
ROW_LIMIT = 235
FEATS = 6


def band_feats(rows, cols):
    r = rows / H
    c = cols / W
    return np.stack([np.ones_like(r), r, r * r, r ** 3, c, r * c], 1)


def img_path(fi):
    if IMG_DIR:
        return f"{IMG_DIR}/{fi:06d}.png"
    return f"{KITTI_ROOT}/image_02/data/{fi:010d}.png"


def main():
    global C2W_DIR, PLY, OUT, N_FRAMES, IMG_DIR
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2w-dir", default=C2W_DIR)
    ap.add_argument("--ply", default=PLY)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n-frames", type=int, default=N_FRAMES)
    ap.add_argument("--img-dir", default=None)
    ap.add_argument("--calib", default=None, help="odometry calib.txt (P0..P3)")
    a = ap.parse_args()
    C2W_DIR, PLY, OUT, N_FRAMES, IMG_DIR = a.c2w_dir, a.ply, a.out, a.n_frames, a.img_dir
    if a.calib:
        d = {}
        for line in open(a.calib):
            k, _, val = line.partition(":")
            d[k.strip()] = np.array([float(x) for x in val.split()])
        P2 = d["P2"].reshape(3, 4)
        globals()["FU"] = float(P2[0, 0]); globals()["CU"] = float(P2[0, 2]); globals()["CV"] = float(P2[1, 2])
        im0 = np.asarray(Image.open(sorted(__import__("glob").glob(f"{IMG_DIR}/*.png"))[0]))
        globals()["W"], globals()["H"] = im0.shape[1], im0.shape[0]
        print(f"fit_sky odom calib: fu={FU:.3f} cu={CU:.3f} cv={CV:.3f} size={W}x{H}", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    xyz, rgb, opa, scale, rot = load_3dgs_ply(PLY)
    print(f"loaded {len(xyz)} gaussians", flush=True)
    xyz_t = torch.tensor(xyz, dtype=torch.float32, device="cuda")
    rgb_t = torch.tensor(rgb, dtype=torch.float32, device="cuda")
    opa_t = torch.tensor(opa, dtype=torch.float32, device="cuda")
    sc_t = torch.tensor(scale, dtype=torch.float32, device="cuda")
    rt_t = torch.tensor(rot, dtype=torch.float32, device="cuda")

    coefs = np.zeros((N_FRAMES, 3, FEATS), dtype=np.float32)
    skylines = np.full((N_FRAMES, W), 0, dtype=np.int16)
    stats = []
    for fi in range(N_FRAMES):
        c2w = np.loadtxt(f"{C2W_DIR}/{fi:010d}.txt")
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")
        with torch.no_grad():
            _, alpha, _ = render_frame(xyz_t, rgb_t, opa_t, sc_t, rt_t, w2c,
                                       torch.zeros(3, device="cuda"))
        a = alpha[0].cpu().numpy()
        img = np.asarray(Image.open(img_path(fi)))
        g = img.astype(np.float32) / 255.0
        # smoothness mask: sky is locally flat
        gx = np.abs(g[:, 8:] - g[:, :-8]).max(2)
        gy = np.abs(g[8:, :] - g[:-8, :]).max(2)
        smooth = np.zeros((H, W), bool)
        smooth[:, 8:] = gx < 0.05
        smooth[:H - 8] &= gy < 0.05
        mask = (a < 0.5) & (np.arange(H)[:, None] < ROW_LIMIT) & smooth
        ys, xs = np.where(mask)
        if len(ys) < 200:
            stats.append((fi, np.nan, 0))
            continue
        F = band_feats(ys.astype(np.float64), xs.astype(np.float64))
        Y = g[ys, xs]  # (n,3)
        for ch in range(3):
            y = Y[:, ch]
            w = np.ones(len(y), bool)
            for _ in range(2):
                sol = np.linalg.lstsq(F[w], y[w], rcond=None)[0]
                r = np.abs(F @ sol - y)
                thr = 2.5 * max(r[w].std(), 1e-3)
                w = r < thr
            coefs[fi, ch] = sol
        # skyline: lowest sky-ish row per column (95th pct of masked ys per column bin)
        sky = np.zeros((H, W), bool)
        sky[ys, xs] = True
        sl = np.zeros(W, np.float32)
        for cx in range(W):
            rr = np.where(sky[:, cx])[0]
            sl[cx] = rr[-1] if len(rr) else 0
        # smooth skyline with box filter, keep monotone-ish
        k = 41
        pad = np.pad(sl, (k // 2, k // 2), mode="edge")
        sl = np.convolve(pad, np.ones(k) / k, mode="valid")
        skylines[fi] = np.clip(sl, 0, H - 1).astype(np.int16)
        pred = F @ coefs[fi].T
        stats.append((fi, float(np.abs(pred - Y).mean()), len(ys)))
        if fi % 200 == 0:
            print(f"frame {fi}: sky px {len(ys)} L1={stats[-1][1]:.4f}", flush=True)

    l1s = np.array([s[1] for s in stats])
    print(f"per-frame sky L1: mean={np.nanmean(l1s):.4f} p90={np.nanpercentile(l1s,90):.4f} max={np.nanmax(l1s):.4f}", flush=True)
    np.savez(OUT, coefs=coefs, skylines=skylines, fu=FU, cu=CU, cv=CV, w=W, h=H)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
