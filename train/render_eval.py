"""Render eval frames from a trained 2DGS ply with GT poses."""
import argparse, glob, sys
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "third_party/VINGS-Mono/submodules")
sys.path.insert(0, "third_party/VINGS-Mono/scripts")
from gaussian.loss_utils import l1_loss, ssim_loss

sys.path.insert(0, "viewer")
from gs_scene import read_ply_vertices, build_arrays

FU = 718.856; CU = 607.1928; CV = 185.2157
W, H = 1241, 376
SH_C0 = 0.28209479177387814
KITTI_ROOT = "data/kitti/raw/2011_10_03/2011_10_03_drive_0042_sync"


def render_frame(xyz, rgb, opacity, scaling, rotation, w2c, bg):
    from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    from gaussian.cameras import get_camera
    screenspace = torch.zeros_like(xyz) + 0
    cam = get_camera(w2c, {"W": W, "H": H, "fu": FU, "fv": FU})
    rs = GaussianRasterizationSettings(
        image_height=H, image_width=W, tanfovx=cam.tanfovx, tanfovy=cam.tanfovy,
        bg=bg, scale_modifier=1.0,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
        sh_degree=0, campos=cam.camera_center, prefiltered=False, debug=False,
        pixel_mask=torch.ones(H * W, dtype=torch.bool, device="cuda"))
    r = GaussianRasterizer(raster_settings=rs)
    img, radii, allmap = r(means3D=xyz, means2D=screenspace, shs=None,
                           colors_precomp=rgb, opacities=opacity,
                           scales=scaling, rotations=rotation,
                           scores=torch.zeros_like(xyz[:, :2]), cov3D_precomp=None)
    alpha = allmap[1:2]
    depth = torch.nan_to_num(allmap[0:1] / alpha.clamp(min=1e-6), 0, 0)
    return img, alpha, depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", default="outputs/gtmap/train/final_2dgs.ply")
    ap.add_argument("--c2w-dir", default="outputs/gtmap/gt_c2w")
    ap.add_argument("--out", default="outputs/gtmap/eval")
    ap.add_argument("--frames", default="0,200,400,600,800,1000,1160")
    args = ap.parse_args()

    props = read_ply_vertices(args.ply)
    xyz, rgb, opa, scale, rot = build_arrays(props)
    # back to trainer raw space
    xyz_t = torch.tensor(xyz, dtype=torch.float32, device="cuda")
    rgb_t = torch.tensor(rgb, dtype=torch.float32, device="cuda").clamp(0.001, 0.999)
    opa_t = torch.tensor(np.log(opa / (1 - opa)).clip(-10, 10), dtype=torch.float32, device="cuda")
    sc_t = torch.tensor(np.log(np.clip(scale, 1e-6, 1e4)), dtype=torch.float32, device="cuda")
    rt_t = torch.tensor(rot, dtype=torch.float32, device="cuda")
    print(f"loaded {len(xyz)} gaussians")

    import os
    os.makedirs(args.out, exist_ok=True)
    sky_bg = np.load("outputs/gtmap/train/sky_bg.npy")
    for fi in [int(x) for x in args.frames.split(",")]:
        c2w = np.loadtxt(f"{args.c2w_dir}/{fi:010d}.txt")
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device="cuda")
        bg = torch.tensor(sky_bg[min(fi, len(sky_bg) - 1)], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            img, alpha, depth = render_frame(xyz_t, rgb_t, torch.sigmoid(opa_t), torch.exp(sc_t), rt_t, w2c, bg)
        img_np = (img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        gt = np.asarray(Image.open(f"{KITTI_ROOT}/image_02/data/{fi:010d}.png"))
        d_np = depth[0].cpu().numpy()
        dmin, dmax = 0.5, 60
        dn = np.clip((d_np - dmin) / (dmax - dmin), 0, 1)
        dcol = (np.stack([dn, 1 - dn, np.zeros_like(dn)], -1) * 255).astype(np.uint8)
        dcol[alpha[0].cpu().numpy() < 0.5] = 0
        stack = np.concatenate([gt, img_np, dcol], axis=0)
        Image.fromarray(stack).save(f"{args.out}/eval_{fi:010d}.png")
        # metrics (skip pixels with alpha<0.5 to exclude sky/black)
        gt_t = torch.tensor(gt, dtype=torch.float32, device="cuda").permute(2, 0, 1) / 255.0
        m = (alpha[0] > 0.5).unsqueeze(0).expand(3, -1, -1)
        l1 = l1_loss(img * m, gt_t * m).item()
        Image.fromarray(img_np).save(f"{args.out}/pred_{fi:010d}.png")
        print(f"frame {fi}: L1(covered)={l1:.4f}, coverage={float(alpha.mean()):.3f}")


if __name__ == "__main__":
    main()
