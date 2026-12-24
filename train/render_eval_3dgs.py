"""Render eval frames from a trained 3DGS ply with GT poses (5-channel rasterizer)."""
import argparse, os, sys, glob
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "third_party/VINGS-Mono/submodules")
sys.path.insert(0, "third_party/VINGS-Mono/scripts")
from gaussian.loss_utils import l1_loss, ssim_loss

FU = 718.856; CU = 607.1928; CV = 185.2157
W, H = 1241, 376
SH_C0 = 0.28209479177387814
KITTI_ROOT = "data/kitti/raw/2011_10_03/2011_10_03_drive_0042_sync"


def load_3dgs_ply(path):
    from plyfile import PlyData
    data = PlyData.read(path)["vertex"].data
    props = {name: np.asarray(data[name]) for name in data.dtype.names}
    xyz = np.stack([props["x"], props["y"], props["z"]], 1)
    f_dc = np.stack([props[f"f_dc_{i}"] for i in range(3)], 1)
    rgb = np.clip(f_dc * SH_C0 + 0.5, 0.001, 0.999)
    opa = 1.0 / (1.0 + np.exp(-np.clip(props["opacity"], -10, 10)))[:, None]
    sd = sum(f"scale_{i}" in props for i in range(4))
    scale = np.exp(np.stack([props[f"scale_{i}"] for i in range(sd)], 1))
    rot = np.stack([props[f"rot_{i}"] for i in range(4)], 1)
    rot = rot / np.linalg.norm(rot, axis=1, keepdims=True).clip(1e-9)
    return xyz.astype(np.float32), rgb.astype(np.float32), opa.astype(np.float32), scale.astype(np.float32), rot.astype(np.float32)


def render_frame(xyz, rgb, opacity, scaling, rotation, w2c, bg):
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings as GS3DSettings,
        GaussianRasterizer as GS3DRasterizer,
    )
    from gaussian.cameras import get_camera
    pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    zc = pc[:, 2].clamp(min=1e-6)
    uc = FU * (pc[:, 0] / zc) + CU
    vc = FU * (pc[:, 1] / zc) + CV
    mx, my = int(W * 0.25), int(H * 0.25)
    vis = ((zc > 0.3) & (zc < 120.0) & (uc > -mx) & (uc < W + mx)
           & (vc > -my) & (vc < H + my))
    vis_idx = vis.nonzero(as_tuple=True)[0]
    if vis_idx.numel() == 0:
        return None, None, None
    xyz_s = xyz[vis_idx]
    cam = get_camera(w2c, {"W": W, "H": H, "fu": FU, "fv": FU})
    z_s = pc[vis_idx, 2]
    colors_in = torch.cat([rgb[vis_idx], z_s.unsqueeze(1),
                           torch.ones_like(z_s).unsqueeze(1)], 1)
    bg5 = torch.cat([bg, torch.zeros(2, device="cuda")])
    rs = GS3DSettings(
        image_height=H, image_width=W,
        tanfovx=cam.tanfovx, tanfovy=cam.tanfovy,
        bg=bg5, scale_modifier=1.0,
        viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform,
        sh_degree=0, campos=cam.camera_center,
        prefiltered=False, debug=False)
    r = GS3DRasterizer(raster_settings=rs)
    out, radii = r(means3D=xyz_s, means2D=torch.zeros_like(xyz_s), shs=None,
                   colors_precomp=colors_in, opacities=opacity[vis_idx],
                   scales=scaling[vis_idx], rotations=rotation[vis_idx],
                   cov3D_precomp=None)
    cov = out[4:5]
    depth = torch.nan_to_num(out[3:4] / cov.clamp(min=1e-6), 0, 0)
    return out[:3], cov, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", default="outputs/gtmap/train_r11/final_2dgs.ply")
    ap.add_argument("--c2w-dir", default="outputs/gtmap/gt_c2w")
    ap.add_argument("--out", default="outputs/gtmap/eval_r11")
    ap.add_argument("--frames", default="0,200,400,600,800,1000,1160")
    ap.add_argument("--sky-band", default=None)
    ap.add_argument("--img-dir", default=None,
                    help="dir with GT pngs; raw default: data/kitti/raw/.../image_02/data")
    ap.add_argument("--calib", default=None,
                    help="odometry calib.txt (P0..P3); overrides intrinsics")
    args = ap.parse_args()
    if args.calib:
        d = {}
        for line in open(args.calib):
            k, _, val = line.partition(":")
            d[k.strip()] = np.array([float(x) for x in val.split()])
        P2 = d["P2"].reshape(3, 4)
        globals()["FU"] = float(P2[0, 0]); globals()["CU"] = float(P2[0, 2]); globals()["CV"] = float(P2[1, 2])
        img0 = np.asarray(Image.open(sorted(glob.glob(f"{args.img_dir}/*.png"))[0]))
        globals()["W"], globals()["H"] = img0.shape[1], img0.shape[0]
        print(f"odom eval calib: fu={FU:.3f} cu={CU:.3f} cv={CV:.3f} size={W}x{H}")

    xyz, rgb, opa, scale, rot = load_3dgs_ply(args.ply)
    xyz_t = torch.tensor(xyz, dtype=torch.float32, device="cuda")
    rgb_t = torch.tensor(rgb, dtype=torch.float32, device="cuda")
    opa_t = torch.tensor(opa, dtype=torch.float32, device="cuda")
    sc_t = torch.tensor(scale, dtype=torch.float32, device="cuda")
    rt_t = torch.tensor(rot, dtype=torch.float32, device="cuda")
    print(f"loaded {len(xyz)} gaussians (scale_dim={scale.shape[1]})")

    os.makedirs(args.out, exist_ok=True)
    sky_bg = np.load("outputs/gtmap/train/sky_bg.npy")
    band = None
    if args.sky_band and os.path.exists(args.sky_band):
        zb = np.load(args.sky_band)
        band = (zb["coefs"].astype(np.float32), zb["skylines"])

    def get_bg_img(i):
        if band is None:
            return torch.tensor(sky_bg[min(i, len(sky_bg) - 1)], dtype=torch.float32,
                                device="cuda").view(3, 1, 1).expand(3, H, W)
        coefs, skylines = band
        rr = torch.arange(H, device="cuda", dtype=torch.float32) / H
        cc = torch.arange(W, device="cuda", dtype=torch.float32) / W
        r = rr.view(H, 1).expand(H, W)
        c = cc.view(1, W).expand(H, W)
        F = torch.stack([torch.ones_like(r), r, r * r, r ** 3, c, r * c], -1)
        img = torch.einsum("hwf,cf->chw", F, torch.tensor(coefs[fi], device="cuda"))
        sl = torch.tensor(skylines[i], device="cuda")
        horizon = img[:, int(skylines[i].max()), :]
        below = (torch.arange(H, device="cuda").view(H, 1) > sl.view(1, W))
        img = torch.where(below.unsqueeze(0), horizon.view(3, 1, W).expand(3, H, W), img)
        return img.clamp(0.01, 0.99)
    app = None
    app_path = os.path.join(os.path.dirname(args.ply), "appearance.npz")
    if os.path.exists(app_path):
        z = np.load(app_path)
        app = (1.0 + 0.3 * np.tanh(z["log_a"]), 0.2 * np.tanh(z["b"]))
        print("appearance.npz loaded")
    for fi in [int(x) for x in args.frames.split(",")]:
        c2w = np.loadtxt(f"{args.c2w_dir}/{fi:010d}.txt")
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")
        with torch.no_grad():
            img, alpha, depth = render_frame(xyz_t, rgb_t, opa_t, sc_t, rt_t, w2c,
                                             torch.zeros(3, device="cuda"))
        if img is None:
            print(f"frame {fi}: empty frustum"); continue
        bg_img = get_bg_img(fi)
        img = img + (1.0 - alpha) * bg_img
        if app is not None:
            a = app[0][min(fi, len(app[0]) - 1)][:, None, None]
            b = app[1][min(fi, len(app[1]) - 1)][:, None, None]
            sky_part = (1.0 - alpha) * bg_img
            img = img * torch.tensor(a, dtype=torch.float32, device="cuda") \
                + torch.tensor(b, dtype=torch.float32, device="cuda") * alpha \
                - torch.tensor(a, dtype=torch.float32, device="cuda") * sky_part + sky_part
        img_np = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        if args.img_dir:
            gt = np.asarray(Image.open(f"{args.img_dir}/{fi:06d}.png"))
        else:
            gt = np.asarray(Image.open(f"{KITTI_ROOT}/image_02/data/{fi:010d}.png"))
        d_np = depth[0].cpu().numpy()
        dn = np.clip((d_np - 0.5) / 59.5, 0, 1)
        dcol = (np.stack([dn, 1 - dn, np.zeros_like(dn)], -1) * 255).astype(np.uint8)
        dcol[alpha[0].cpu().numpy() < 0.5] = 0
        stack = np.concatenate([gt, img_np, dcol], axis=0)
        Image.fromarray(stack).save(f"{args.out}/eval_{fi:010d}.png")
        gt_t = torch.tensor(gt, dtype=torch.float32, device="cuda").permute(2, 0, 1) / 255.0
        m = (alpha[0] > 0.5).unsqueeze(0).expand(3, -1, -1)
        l1 = l1_loss(img * m, gt_t * m).item()
        mse = torch.mean((img.clamp(0, 1) - gt_t) ** 2).item()
        l1_full = torch.mean(torch.abs(img.clamp(0, 1) - gt_t)).item()
        Image.fromarray(img_np).save(f"{args.out}/pred_{fi:010d}.png")
        print(f"frame {fi}: L1(covered)={l1:.4f}, L1(full)={l1_full:.4f}, PSNR(full)={-10*np.log10(max(mse,1e-12)):.2f}, coverage={float(alpha.mean()):.3f}", flush=True)


if __name__ == "__main__":
    main()
