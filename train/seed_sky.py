"""Seed big soft sky gaussians on a sphere shell around each camera.

For every Nth frame: render r14 coverage, take uncovered+smooth+upper pixels,
subsample on a coarse grid, unproject to world dir (GT pose, Z-up), place a
gaussian at cam_pos + dir*R with big isotropic scale and the pixel color.
"""
import os, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_eval_3dgs import load_3dgs_ply, render_frame, FU, CU, CV, W, H, KITTI_ROOT

C2W_DIR = "outputs/gtmap/gt_c2w"
PLY = "outputs/gtmap/train_r14/final_2dgs.ply"
OUT = "outputs/gtmap/train_r15/sky_seed.npz"
N_FRAMES = 1170
IMG_DIR = None  # odometry: dir with {fi:06d}.png; None = raw 10-digit layout
FRAME_STEP = 8
ROW_LIMIT = 235
R = 100.0
GRID = 22          # one seed per ~22x22 px block
SCALE = 6.0        # meters, isotropic (must stay under dist-gated cap ~8m at R=100)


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
        print(f"seed_sky odom calib: fu={FU:.3f} cu={CU:.3f} cv={CV:.3f} size={W}x{H}", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    xyz, rgb, opa, scale, rot = load_3dgs_ply(PLY)
    xyz_t = torch.tensor(xyz, dtype=torch.float32, device="cuda")
    rgb_t = torch.tensor(rgb, dtype=torch.float32, device="cuda")
    opa_t = torch.tensor(opa, dtype=torch.float32, device="cuda")
    sc_t = torch.tensor(scale, dtype=torch.float32, device="cuda")
    rt_t = torch.tensor(rot, dtype=torch.float32, device="cuda")

    all_xyz, all_rgb = [], []
    for fi in range(0, N_FRAMES, FRAME_STEP):
        c2w = np.loadtxt(f"{C2W_DIR}/{fi:010d}.txt")
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")
        with torch.no_grad():
            _, alpha, _ = render_frame(xyz_t, rgb_t, opa_t, sc_t, rt_t, w2c,
                                       torch.zeros(3, device="cuda"))
        a = alpha[0].cpu().numpy()
        img = np.asarray(Image.open(img_path(fi)))
        g = img.astype(np.float32) / 255.0
        gx = np.abs(g[:, 8:] - g[:, :-8]).max(2)
        gy = np.abs(g[8:, :] - g[:-8, :]).max(2)
        smooth = np.zeros((H, W), bool)
        smooth[:, 8:] = gx < 0.05
        smooth[:H - 8] &= gy < 0.05
        mask = (a < 0.5) & (np.arange(H)[:, None] < ROW_LIMIT) & smooth
        mask[:, ::2] = False  # coarse grid
        mask[::2, :] = False
        ys, xs = np.where(mask)
        if len(ys) < 50:
            continue
        ys = ys[::GRID * 5]; xs = xs[::GRID * 5]
        d_cam = np.stack([(xs - CU) / FU, (ys - CV) / FU, np.ones_like(xs, dtype=np.float32)], 1)
        d_w = d_cam @ c2w[:3, :3].T
        d_w = d_w / np.linalg.norm(d_w, axis=1, keepdims=True)
        cam_pos = c2w[:3, 3]
        pts = cam_pos[None, :] + d_w * R
        cols = g[ys, xs]
        all_xyz.append(pts); all_rgb.append(cols)
    X = np.concatenate(all_xyz); C = np.concatenate(all_rgb)
    print(f"sky seeds: {len(X)}", flush=True)
    np.savez(OUT, xyz=X.astype(np.float32), rgb=C.astype(np.float32),
             scale=SCALE, radius=R)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
