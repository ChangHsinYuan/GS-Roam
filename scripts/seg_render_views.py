"""离屏渲染 PLY 多视角 RGB+深度, 供 seg_vote.py 分割投票用.

用法 (vings_vio env):
  python scripts/seg_render_views.py --ply outputs/gtmap/waymo031.ply \
      --traj outputs/gtmap/waymo031_traj_c2w --out /tmp/opencode/seg031 \
      --every 2 --device cuda:2
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "viewer"))

import renderer  # noqa: E402
import gs_scene  # noqa: E402


def load_trajectory(tdir):
    files = sorted(Path(tdir).glob("*.txt"))
    return [np.loadtxt(f) for f in files]


def render_color_depth(rend, scene, c2w, intr):
    """3DGS ply 渲染, 返回 (H,W,3) uint8 与 (H,W) float 深度(米, 0=无)."""
    torch = rend.torch
    c2w = renderer.validate_c2w(c2w)
    H, W = int(intr.H), int(intr.W)
    w2c = renderer.get_world2view(c2w)
    proj = renderer.get_projection_matrix(intr.fx, intr.fy, intr.cx, intr.cy,
                                          W, H, rend.znear, rend.zfar)
    full = renderer.build_full_proj(w2c, proj)
    view_t = torch.from_numpy(np.ascontiguousarray(w2c.T)).float().to(rend.device)
    proj_t = torch.from_numpy(np.ascontiguousarray(full.T)).float().to(rend.device)
    campos_t = torch.from_numpy(renderer.campos_from_c2w(c2w)).float().to(rend.device)
    bg3 = torch.zeros(3, device=rend.device)
    xyz = scene.xyz
    pc = xyz @ torch.as_tensor(w2c[:3, :3], dtype=torch.float32,
                               device=rend.device).T \
        + torch.as_tensor(np.ascontiguousarray(w2c[:3, 3]), dtype=torch.float32,
                          device=rend.device)
    z_s = pc[:, 2].contiguous()
    colors5 = torch.cat([scene.rgb, z_s.unsqueeze(1),
                         torch.ones_like(z_s).unsqueeze(1)], 1).contiguous()
    bg5 = torch.cat([bg3, torch.zeros(2, device=rend.device)])
    settings = rend._gs3d_settings_cls(
        image_height=H, image_width=W,
        tanfovx=W / (2.0 * intr.fx), tanfovy=H / (2.0 * intr.fy),
        bg=bg5, scale_modifier=1.0, viewmatrix=view_t, projmatrix=proj_t,
        sh_degree=0, campos=campos_t, prefiltered=False, debug=False)
    rasterizer = rend._gs3d_rasterize(raster_settings=settings)
    with torch.no_grad():
        out, _ = rasterizer(
            means3D=xyz, means2D=torch.zeros_like(xyz), shs=None,
            colors_precomp=colors5, opacities=scene.opacity,
            scales=scene.scaling, rotations=scene.rotation,
            cov3D_precomp=None)
        img = out[:3].clamp(0, 1).mul_(255).round_().to(torch.uint8)
        img = img.permute(1, 2, 0).contiguous().cpu().numpy()
        dep = out[3].clamp(min=0).cpu().numpy()  # (H,W) 米
        return img, dep.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--width", type=int, default=1226)
    ap.add_argument("--height", type=int, default=370)
    ap.add_argument("--fx", type=float, default=707.0913)
    ap.add_argument("--fy", type=float, default=707.0913)
    ap.add_argument("--cx", type=float, default=601.8877)
    ap.add_argument("--cy", type=float, default=183.1104)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = gs_scene.load_2dgs_ply(a.ply, device=a.device)
    rend = renderer.GaussianRenderer(device=a.device)
    intr = renderer.Intrinsics(fx=a.fx, fy=a.fy, cx=a.cx, cy=a.cy,
                               W=a.width, H=a.height)
    poses = load_trajectory(a.traj)[::a.every]
    c2ws = []
    import cv2
    for i, c2w in enumerate(poses):
        img, dep = render_color_depth(rend, scene, c2w, intr)
        cv2.imwrite(str(out / f"img_{i:04d}.png"), img[:, :, ::-1])
        np.save(out / f"dep_{i:04d}.npy", dep)
        c2ws.append(c2w)
        if i % 10 == 0:
            print(f"[{i+1}/{len(poses)}]", flush=True)
    np.savez(out / "meta.npz", c2ws=np.array(c2ws, dtype=np.float64),
             K=np.array([a.fx, a.fy, a.cx, a.cy]), W=a.width, H=a.height)
    print(f"DONE {len(poses)} views -> {out}")


if __name__ == "__main__":
    main()
