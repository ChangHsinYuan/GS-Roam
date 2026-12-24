"""Offline 2DGS training on KITTI raw with oxts GT poses + LiDAR depth supervision.

Run:
  CUDA_VISIBLE_DEVICES=2 PYTHONPATH=third_party/VINGS-Mono/submodules:third_party/VINGS-Mono/scripts \
    /mnt/disk_sdb/zxy/envs/vings_vio/bin/python train/train_kitti_gt.py --iters 30000
"""
import argparse, glob, os, sys, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "third_party/VINGS-Mono/submodules")
sys.path.insert(0, "third_party/VINGS-Mono/scripts")

from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings as GS3DSettings,
    GaussianRasterizer as GS3DRasterizer)
from gaussian.cameras import get_camera
from gaussian.loss_utils import l1_loss, ssim_loss

KITTI_ROOT = "data/kitti/raw/2011_10_03/2011_10_03_drive_0042_sync"
GT_DIR = "outputs/gtmap"
IMG_TMPL = f"{KITTI_ROOT}/image_02/data/{{:010d}}.png"  # raw layout; main() rewrites for odometry
VELO_TMPL = f"{KITTI_ROOT}/velodyne_points/data/{{:010d}}.bin"  # raw layout; main() rewrites


def img_path(i):
    return IMG_TMPL.format(i)


FU = 718.856; CU = 607.1928; CV = 185.2157
OUT_DIR = "outputs/gtmap/train"

W, H = 1241, 376
SH_C0 = 0.28209479177387814
T_CAM2RECT_VELO = None  # set in main


def load_calib_velo_cam():
    """velo -> cam2rect (from scripts/kitti_gt_map.py logic)."""
    CALIB = "data/kitti/calib_extract/2011_10_03"

    def read_key(path, key):
        for line in open(path):
            if line.startswith(key + ":"):
                return np.array([float(x) for x in line.split(":")[1].split()])
        raise KeyError(key)

    R = read_key(f"{CALIB}/calib_velo_to_cam.txt", "R").reshape(3, 3)
    t = read_key(f"{CALIB}/calib_velo_to_cam.txt", "T").reshape(3, 1)
    T_velo_cam0 = np.vstack([np.hstack([R, t]), [0, 0, 0, 1]])
    R0 = np.eye(4); R0[:3, :3] = read_key(f"{CALIB}/calib_cam_to_cam.txt", "R_rect_00").reshape(3, 3)
    r02 = read_key(f"{CALIB}/calib_cam_to_cam.txt", "R_02").reshape(3, 3)
    t02 = read_key(f"{CALIB}/calib_cam_to_cam.txt", "T_02").reshape(3, 1)
    T_cam0_cam2 = np.vstack([np.hstack([r02, t02]), [0, 0, 0, 1]])
    return np.linalg.inv(T_cam0_cam2) @ R0 @ T_velo_cam0  # velo -> cam2rect


class GaussianModel:
    """Minimal 2DGS with direct RGB (export converts to f_dc)."""

    def __init__(self, xyz, rgb, scale_m, opacity, quat):
        self._xyz = xyz
        self._rgb = rgb
        self._scaling = torch.log(scale_m)          # raw
        self.scale_dim = self._scaling.shape[1]     # 2 = 2DGS surfel, 3 = 3DGS
        self._rotation = quat
        self._opacity = opacity                     # raw logit
        self.optimizer = None
        self.spatial_lr_scale = 1.0
        self.cap = None                             # per-gaussian max-scale (m)
        self._cam_centers = None

    def set_cam_centers(self, cam_centers):
        self._cam_centers = cam_centers

    def _dmin_cap(self, new_xyz, override=None):
        """Scale cap for new gaussians: 0.8 + 0.12*max(dmin-40, 0) clamp 25,
        or `override` broadcast (e.g. 25 for sky seeds)."""
        n = new_xyz.shape[0]
        if override is not None:
            return torch.full((n,), float(override), device=new_xyz.device)
        if self._cam_centers is None:
            return torch.full((n,), 4.0, device=new_xyz.device)
        caps = []
        for Xc in new_xyz.split(300_000):
            dmin = torch.cdist(Xc, self._cam_centers).min(dim=1).values
            caps.append(0.8 + 0.12 * (dmin - 40.0).clamp(min=0))
        return torch.cat(caps).clamp(max=25.0)

    @property
    def n(self):
        return self._xyz.shape[0]

    def get_scaling(self):
        return torch.exp(self._scaling)

    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    def get_rotation(self):
        return torch.nn.functional.normalize(self._rotation)

    def setup_optimizer(self, extra=None):
        if extra is not None:
            self._extra = extra
        l = [
            {"params": [self._xyz], "lr": 1.6e-4 * 10, "name": "_xyz"},
            {"params": [self._rgb], "lr": 2.5e-3, "name": "_rgb"},
            {"params": [self._opacity], "lr": 5e-2, "name": "_opacity"},
            {"params": [self._scaling], "lr": 5e-3, "name": "_scaling"},
            {"params": [self._rotation], "lr": 1e-3, "name": "_rotation"},
        ]
        if getattr(self, "_extra", None):
            l += self._extra
        self.optimizer = torch.optim.Adam(l, eps=1e-15)
        self.xyz_scheduler = lambda step: 1.0  # constant; simple

    def update_lr(self, step):
        for g in self.optimizer.param_groups:
            if g["name"] == "_xyz":
                g["lr"] = 1.6e-3 * (0.9998 ** step)

    def render(self, w2c, bg=None):
        # DiskChunGS-style chunking (online variant): frustum-cull before rasterize,
        # so VRAM scales with visible gaussians, not total map size.
        with torch.no_grad():
            pc = self._xyz @ w2c[:3, :3].T + w2c[:3, 3]
            zc = pc[:, 2].clamp(min=1e-6)
            uc = FU * (pc[:, 0] / zc) + CU
            vc = FU * (pc[:, 1] / zc) + CV
            mx, my = int(W * 0.25), int(H * 0.25)
            vis = ((zc > 0.3) & (zc < 120.0) & (uc > -mx) & (uc < W + mx)
                   & (vc > -my) & (vc < H + my))
            vis_idx = vis.nonzero(as_tuple=True)[0]
        if vis_idx.numel() == 0:
            return None
        xyz_s = self._xyz[vis_idx]
        screenspace = torch.zeros_like(xyz_s, requires_grad=torch.is_grad_enabled()) + 0
        if screenspace.requires_grad:
            screenspace.retain_grad()
        intr = {"W": W, "H": H, "fu": FU, "fv": FU}
        cam = get_camera(w2c, intr)
        if self.scale_dim == 3:
            # standard 3DGS rasterizer; render [rgb(3), depth(1), coverage(1)] in one call
            z_s = pc[vis_idx, 2]
            colors_in = torch.cat([self._rgb[vis_idx], z_s.unsqueeze(1),
                                   torch.ones_like(z_s).unsqueeze(1)], 1)
            bg5 = torch.cat([bg if bg is not None else torch.zeros(3, device="cuda"),
                             torch.zeros(2, device="cuda")])
            raster_settings = GS3DSettings(
                image_height=H, image_width=W,
                tanfovx=cam.tanfovx, tanfovy=cam.tanfovy,
                bg=bg5, scale_modifier=1.0,
                viewmatrix=cam.world_view_transform,
                projmatrix=cam.full_proj_transform,
                sh_degree=0, campos=cam.camera_center,
                prefiltered=False, debug=False)
            rasterizer = GS3DRasterizer(raster_settings=raster_settings)
            out, radii = rasterizer(
                means3D=xyz_s, means2D=screenspace, shs=None,
                colors_precomp=colors_in, opacities=self.get_opacity()[vis_idx],
                scales=self.get_scaling()[vis_idx], rotations=self.get_rotation()[vis_idx],
                cov3D_precomp=None)
            cov = out[4:5]
            depth = torch.nan_to_num(out[3:4] / cov.clamp(min=1e-6), 0, 0)
            return {"rgb": out[:3], "depth": depth, "alpha": cov,
                    "means2D": screenspace, "radii": radii, "vis_idx": vis_idx}
        raster_settings = GaussianRasterizationSettings(
            image_height=H, image_width=W,
            tanfovx=cam.tanfovx, tanfovy=cam.tanfovy,
            bg=bg if bg is not None else torch.zeros(3, device="cuda"),
            scale_modifier=1.0,
            viewmatrix=cam.world_view_transform,
            projmatrix=cam.full_proj_transform,
            sh_degree=0,
            campos=cam.camera_center,
            prefiltered=False, debug=False,
            pixel_mask=torch.ones(H * W, dtype=torch.bool, device="cuda"),
        )
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        means3D = xyz_s
        rgb, radii, allmap = rasterizer(
            means3D=means3D, means2D=screenspace, shs=None,
            colors_precomp=self._rgb[vis_idx], opacities=self.get_opacity()[vis_idx],
            scales=self.get_scaling()[vis_idx], rotations=self.get_rotation()[vis_idx],
            scores=torch.zeros_like(means3D[:, :2]), cov3D_precomp=None)
        alpha = allmap[1:2]
        depth = torch.nan_to_num(allmap[0:1] / alpha.clamp(min=1e-6), 0, 0)
        return {"rgb": rgb, "depth": depth, "alpha": alpha,
                "means2D": screenspace, "radii": radii, "vis_idx": vis_idx}

    def densify_and_prune(self, max_grad=0.0002, max_scale=4.0, prune_opa=0.03, growth_cap=0.05,
                          cam_centers=None):
        """Prune by opacity and per-gaussian scale cap (self.cap: content =
        0.8 + 0.12*max(dmin-40,0) clamp 25; sky seeds pinned at 25). The cap
        tensor is threaded through _split/_clone/_apply_mask/add_gaussians."""
        with torch.no_grad():
            if self.cap is None or self.cap.shape[0] != self.n:
                self.cap = self._dmin_cap(self._xyz.detach())
            scale = self.get_scaling().max(dim=1).values
            grads = getattr(self, "_last_grad2d", None)
            if grads is not None and len(grads) == self.n:
                hi = (grads >= max_grad).nonzero(as_tuple=True)[0]
                if hi.numel() > 0:
                    cap = max(1000, int(growth_cap * self.n))
                    if hi.numel() > cap:
                        perm = torch.randperm(hi.numel(), device="cuda")[:cap]
                        hi = hi[perm]
                    sel = torch.zeros(self.n, dtype=torch.bool, device="cuda")
                    sel[hi] = True
                    med = scale.median()
                    n0 = self.n
                    sel_split = sel & (scale > med) & (scale <= self.cap)
                    sel_clone = sel & (scale <= med)
                    self._split(sel_split)
                    pad = torch.zeros(self.n - n0, dtype=torch.bool, device="cuda")
                    self._clone(torch.cat([sel_clone, pad], 0))
            opa = self.get_opacity().squeeze(1)
            prune = (opa < prune_opa) | (self.get_scaling().max(dim=1).values > self.cap)
            self._apply_mask(~prune)
            self._last_grad2d = None

    def _clone(self, sel):
        n_new = int(sel.sum())
        if n_new == 0:
            return
        for name in ["_xyz", "_rgb", "_opacity", "_scaling", "_rotation"]:
            t = getattr(self, name).detach()
            setattr(self, name, torch.nn.Parameter(torch.cat([t, t[sel]], 0)))
        if self.cap is not None:
            self.cap = torch.cat([self.cap, self.cap[sel]], 0)
        self.setup_optimizer()

    def _split(self, sel):
        n_new = int(sel.sum())
        if n_new == 0:
            return
        xyz = self._xyz.detach()[sel]
        scale = self.get_scaling().detach()[sel] * 0.8
        rgb = self._rgb.detach()[sel]
        opa = self._opacity.detach()[sel]
        quat = self._rotation.detach()[sel]
        noise = torch.randn(n_new, 3, device="cuda") * scale.mean(dim=1, keepdim=True) * 0.5
        new_xyz = torch.cat([xyz + noise, xyz - noise], 0)
        self._xyz = torch.nn.Parameter(torch.cat([self._xyz.detach(), new_xyz], 0))
        self._rgb = torch.nn.Parameter(torch.cat([self._rgb.detach(), rgb.repeat(2, 1)], 0))
        self._opacity = torch.nn.Parameter(torch.cat([self._opacity.detach(), opa.repeat(2, 1)], 0))
        self._scaling = torch.nn.Parameter(torch.cat([self._scaling.detach(), torch.log(scale).repeat(2, 1)], 0))
        self._rotation = torch.nn.Parameter(torch.cat([self._rotation.detach(), quat.repeat(2, 1)], 0))
        # halve original scales
        n_old = self._xyz.shape[0] - 2 * n_new
        self._scaling.data[:n_old][sel] -= torch.log(torch.tensor(2.0, device="cuda"))
        if self.cap is not None:
            self.cap = torch.cat([self.cap, self.cap[sel].repeat(2)], 0)
        self.setup_optimizer()
        self._last_grad2d = None

    def _apply_mask(self, keep):
        self._xyz = torch.nn.Parameter(self._xyz.detach()[keep])
        self._rgb = torch.nn.Parameter(self._rgb.detach()[keep])
        self._opacity = torch.nn.Parameter(self._opacity.detach()[keep])
        self._scaling = torch.nn.Parameter(self._scaling.detach()[keep])
        self._rotation = torch.nn.Parameter(self._rotation.detach()[keep])
        if self.cap is not None:
            self.cap = self.cap[keep]
        self.setup_optimizer()

    def add_gaussians(self, new_xyz, new_rgb, new_scale_m, new_opa_raw=2.5, cap_override=None):
        n_new = len(new_xyz)
        if n_new == 0:
            return
        dev = self._xyz.device
        if self.cap is None:
            self.cap = self._dmin_cap(self._xyz.detach())
        self._xyz = torch.nn.Parameter(torch.cat([self._xyz.detach(),
                                                  torch.tensor(new_xyz, dtype=torch.float32, device=dev)], 0))
        self._rgb = torch.nn.Parameter(torch.cat([self._rgb.detach(),
                                                  torch.tensor(new_rgb, dtype=torch.float32, device=dev).clamp(0.01, 0.99)], 0))
        self._opacity = torch.nn.Parameter(torch.cat([self._opacity.detach(),
                                                      torch.full((n_new, 1), new_opa_raw, device=dev)], 0))
        s = torch.tensor(new_scale_m, dtype=torch.float32, device=dev).reshape(-1, 1).clamp(0.03, 30.0)
        self._scaling = torch.nn.Parameter(torch.cat([self._scaling.detach(),
                                                      torch.log(s.repeat(1, self.scale_dim))], 0))
        quat = torch.zeros(n_new, 4, device=dev); quat[:, 0] = 1.0
        self._rotation = torch.nn.Parameter(torch.cat([self._rotation.detach(), quat], 0))
        self.cap = torch.cat([self.cap, self._dmin_cap(self._xyz.detach()[-n_new:], override=cap_override)], 0)
        self.setup_optimizer()
        self._last_grad2d = None

    def save_ply(self, path):
        from plyfile import PlyData, PlyElement
        xyz = self._xyz.detach().cpu().numpy()
        rgb = self._rgb.detach().cpu().numpy()
        f_dc = (rgb - 0.5) / SH_C0
        opacity = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rot = self.get_rotation().detach().cpu().numpy()
        n = len(xyz)
        normals = np.zeros((n, 3), dtype=np.float32)
        f_rest = np.zeros((n, 45), dtype=np.float32)
        dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"),
                 ("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
        for i in range(3):
            dtype.append((f"f_dc_{i}", "f4"))
        for i in range(45):
            dtype.append((f"f_rest_{i}", "f4"))
        dtype.append(("opacity", "f4"))
        sd = self.scale_dim
        for i in range(sd):
            dtype.append((f"scale_{i}", "f4"))
        for i in range(4):
            dtype.append((f"rot_{i}", "f4"))
        arr = np.empty(n, dtype=dtype)
        arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        arr["nx"], arr["ny"], arr["nz"] = normals.T
        for i in range(3):
            arr[f"f_dc_{i}"] = f_dc[:, i]
        for i in range(45):
            arr[f"f_rest_{i}"] = f_rest[:, i]
        arr["opacity"] = opacity[:, 0]
        for i in range(sd):
            arr[f"scale_{i}"] = scale[:, i]
        for i in range(4):
            arr[f"rot_{i}"] = rot[:, i]
        el = PlyElement.describe(np.ascontiguousarray(arr), "vertex")
        PlyData([el], text=False).write(path)


def build_init_cloud(stride=8, voxel=0.10):
    """Fuse LiDAR scans (world frame) + color from source images."""
    c2ws = sorted(glob.glob(f"{GT_DIR}/gt_c2w/*.txt"))
    n_frames = len(c2ws)
    all_pts, all_col = [], []
    for i in range(0, n_frames, stride):
        T_w_cam = np.loadtxt(c2ws[i])
        T_w_velo = T_w_cam @ T_CAM2RECT_VELO  # c2w = T_w_velo @ inv(T_c2v), so velo->world = c2w @ T_c2v
        pts = np.fromfile(VELO_TMPL.format(i), dtype=np.float32).reshape(-1, 4)[:, :3]
        ph = np.hstack([pts, np.ones((len(pts), 1))])
        pc = (T_CAM2RECT_VELO @ ph.T).T[:, :3]  # (right, down, forward)
        z = pc[:, 2]
        u = FU * (pc[:, 0] / z) + CU
        v = FU * (pc[:, 1] / z) + CV
        ok = (z > 1.5) & (z < 80) & (u >= 1) & (u < W - 2) & (v >= 1) & (v < H - 2)
        ui, vi = u[ok].astype(int), v[ok].astype(int)
        img = np.asarray(Image.open(img_path(i)), dtype=np.float32) / 255.0
        col = img[vi, ui]
        pw = (T_w_velo @ ph[ok].T).T[:, :3]
        all_pts.append(pw)
        all_col.append(col)
    pts = np.concatenate(all_pts, 0)
    col = np.concatenate(all_col, 0)
    print(f"init: fused {len(pts)} pts")
    # voxel downsample
    key = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    pts, col = pts[idx], col[idx]
    print(f"init: voxel -> {len(pts)} pts")
    return pts, col


def main():
    global T_CAM2RECT_VELO
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--depth-weight", type=float, default=0.15)
    ap.add_argument("--densify-from", type=int, default=3000)
    ap.add_argument("--densify-every", type=int, default=200)
    ap.add_argument("--prune-opa", type=float, default=0.01)
    ap.add_argument("--prune-opa-late", type=float, default=0.02)
    ap.add_argument("--prune-from", type=int, default=15000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--max-gaussians", type=int, default=1_000_000)
    ap.add_argument("--voxel", type=float, default=0.10)
    ap.add_argument("--init-stride", type=int, default=8)
    ap.add_argument("--reseed-every", type=int, default=1500)
    ap.add_argument("--max-scale", type=float, default=4.0)
    ap.add_argument("--no-reseed", action="store_true")
    ap.add_argument("--appearance", action="store_true")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--backend", choices=["2dgs", "3dgs"], default="3dgs")
    ap.add_argument("--init-ply", default=None,
                    help="warm-start from a saved 3dgs ply instead of lidar cloud")
    ap.add_argument("--sky-seed", default=None, help="sky_seed.npz to inject")
    ap.add_argument("--sky-band", default=None, help="sky_band.npz per-frame sky bg")
    ap.add_argument("--seq-root", default=None,
                    help="KITTI sequence root override (odometry layout: contains velodyne_points)")
    ap.add_argument("--gt-dir", default=None,
                    help="dir with gt_c2w/ and lidar_depth/ (default: outputs/gtmap)")
    ap.add_argument("--calib", default=None,
                    help="odometry calib.txt (P0..P3, Tr); sets intrinsics + velo->cam")
    ap.add_argument("--tr-calib", default=None,
                    help="raw day calib dir for seqs 04-12 whose calib.txt lacks Tr")
    ap.add_argument("--velo-dir", default=None,
                    help="dir with *.bin velodyne frames (odometry layout; default raw velodyne_points/data)")
    args = ap.parse_args()
    globals()["OUT_DIR"] = args.out_dir
    if args.gt_dir:
        globals()["GT_DIR"] = args.gt_dir
    if args.seq_root:
        globals()["KITTI_ROOT"] = args.seq_root
    globals()["IMG_TMPL"] = f"{KITTI_ROOT}/image_02/data/{{:010d}}.png"
    globals()["VELO_TMPL"] = f"{KITTI_ROOT}/velodyne_points/data/{{:010d}}.bin"
    if args.velo_dir:
        globals()["VELO_TMPL"] = f"{args.velo_dir}/{{:06d}}.bin"
    if args.calib:
        # odometry calib: Tr = velo->cam0(rect), R0 = I; intrinsics from P2
        d = {}
        for line in open(args.calib):
            k, _, val = line.partition(":")
            d[k.strip()] = np.array([float(x) for x in val.split()])
        P2 = d["P2"].reshape(3, 4)
        globals()["FU"] = float(P2[0, 0]); globals()["CU"] = float(P2[0, 2]); globals()["CV"] = float(P2[1, 2])
        T = np.eye(4)
        if "Tr" in d:
            Tr = d["Tr"].reshape(3, 4)
            T[:3, :3] = Tr[:, :3]; T[:3, 3] = Tr[:, 3]
        else:
            ck = args.tr_calib
            assert ck, "calib.txt has no Tr; pass --tr-calib"

            def read_key(p, key):
                for line in open(p):
                    if line.startswith(key + ":"):
                        return np.array([float(x) for x in line.split(":")[1].split()])
                raise KeyError(key)

            R = read_key(f"{ck}/calib_velo_to_cam.txt", "R").reshape(3, 3)
            t = read_key(f"{ck}/calib_velo_to_cam.txt", "T").reshape(3)
            T[:3, :3] = R; T[:3, 3] = t
            R0 = np.eye(4)
            R0[:3, :3] = read_key(f"{ck}/calib_cam_to_cam.txt", "R_rect_00").reshape(3, 3)
            T = R0 @ T
        globals()["T_CAM2RECT_VELO"] = T
        img0 = np.asarray(Image.open(sorted(glob.glob(f"{KITTI_ROOT}/image_2/*.png"))[0]))
        globals()["IMG_TMPL"] = f"{KITTI_ROOT}/image_2/{{:06d}}.png"
        globals()["W"], globals()["H"] = img0.shape[1], img0.shape[0]
        print(f"odom calib: fu={FU:.3f} cu={CU:.3f} cv={CV:.3f} size={W}x{H}")
    else:
        globals()["T_CAM2RECT_VELO"] = load_calib_velo_cam()
    print(f"img tmpl: {IMG_TMPL}")
    os.makedirs(f"{OUT_DIR}/ply", exist_ok=True)

    # data
    c2ws = sorted(glob.glob(f"{GT_DIR}/gt_c2w/*.txt"))
    frames = [np.loadtxt(p) for p in c2ws]
    n_frames = len(frames)
    print(f"{n_frames} GT frames")
    lidar_files = sorted(glob.glob(f"{GT_DIR}/lidar_depth/*.npz"))

    if args.init_ply:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from render_eval_3dgs import load_3dgs_ply
        px, pr, po, ps, prr = load_3dgs_ply(args.init_ply)
        xyz = torch.tensor(px, dtype=torch.float32, device="cuda")
        rgb = torch.tensor(pr, dtype=torch.float32, device="cuda").clamp(0.01, 0.99)
        scale = torch.tensor(ps, dtype=torch.float32, device="cuda")
        quat = torch.tensor(prr, dtype=torch.float32, device="cuda")
        opa = torch.tensor(np.log(po.clip(1e-4, 1 - 1e-4) / (1 - po.clip(1e-4, 1 - 1e-4))),
                           dtype=torch.float32, device="cuda")
        print(f"init from ply: {len(px)} gaussians")
    else:
        pts_np, col_np = build_init_cloud(voxel=args.voxel, stride=args.init_stride)
        xyz = torch.tensor(pts_np, dtype=torch.float32, device="cuda")
        rgb = torch.tensor(col_np, dtype=torch.float32, device="cuda").clamp(0.01, 0.99)
        # grid-occupancy-based scale init
        voxel = 0.3
        key = np.floor(pts_np / voxel).astype(np.int64)
        occ = set(map(tuple, key))
        nb = np.array([[ox, oy, oz] for ox in (-1, 0, 1) for oy in (-1, 0, 1) for oz in (-1, 0, 1)])
        scale_np = np.full(len(pts_np), 0.3, dtype=np.float32)
        rng = np.random.default_rng(0)
        sample = rng.choice(len(pts_np), size=min(200_000, len(pts_np)), replace=False)
        for j in sample:
            k0 = key[j]
            cnt = sum(tuple(k0 + o) in occ for o in nb)
            scale_np[j] = voxel * (cnt / 27.0) * 3.0
        scale_np = np.clip(scale_np, 0.03, 2.0)
        scale = torch.tensor(scale_np, dtype=torch.float32, device="cuda").unsqueeze(1) \
            .repeat(1, 3 if args.backend == "3dgs" else 2)
        quat = torch.tensor([1.0, 0, 0, 0], device="cuda").repeat(len(xyz), 1)
        opa = torch.full((len(xyz), 1), 2.5, device="cuda")  # sigmoid->0.92

    if args.sky_seed:
        sd = np.load(args.sky_seed)
        n_sky = len(sd["xyz"])
        xyz = torch.cat([xyz, torch.tensor(sd["xyz"], dtype=torch.float32, device="cuda")], 0)
        rgb = torch.cat([rgb, torch.tensor(sd["rgb"], dtype=torch.float32, device="cuda").clamp(0.01, 0.99)], 0)
        s_sky = torch.full((n_sky, scale.shape[1]), float(sd["scale"]), device="cuda")
        scale = torch.cat([scale, s_sky], 0)
        quat = torch.cat([quat, torch.tensor([1.0, 0, 0, 0], device="cuda").repeat(n_sky, 1)], 0)
        opa = torch.cat([opa, torch.full((n_sky, 1), 2.5, device="cuda")], 0)
        print(f"injected {n_sky} sky gaussians")

    model = GaussianModel(xyz, rgb, scale, opa, quat)
    n_content = model.n - (n_sky if args.sky_seed else 0)
    model.set_cam_centers(torch.tensor(np.stack([f[:3, 3] for f in frames]),
                                       dtype=torch.float32, device="cuda"))
    # per-gaussian scale cap: content from cam distance, sky pinned at 25 m
    model.cap = model._dmin_cap(model._xyz.detach())
    if args.sky_seed:
        model.cap[n_content:] = 25.0
    model.setup_optimizer()
    print(f"model: {model.n} gaussians")

    # per-frame appearance (exposure) compensation: pred = rgb * exp(log_a) + b
    app_loga = torch.zeros(n_frames, 3, device="cuda", requires_grad=True)
    app_b = torch.zeros(n_frames, 3, device="cuda", requires_grad=True)
    extra = ([{"params": [app_loga], "lr": 1e-2, "name": "app_loga"},
              {"params": [app_b], "lr": 1e-2, "name": "app_b"}]
             if args.appearance else None)
    model.setup_optimizer(extra=extra)
    app_a_all = None

    # preload lidar depth (u,v,z per frame) as torch
    lidar = {}
    for f in lidar_files:
        d = np.load(f)
        lidar[int(os.path.basename(f)[:10])] = (d["u"], d["v"], d["z"])

    # per-frame sky background: flat color fallback; band poly if --sky-band
    sky_bg = np.zeros((n_frames, 3), dtype=np.float32)
    for i in range(n_frames):
        img = np.asarray(Image.open(img_path(i)), dtype=np.float32) / 255.0
        sky_bg[i] = np.median(img[:25].reshape(-1, 3), axis=0)
    np.save(f"{OUT_DIR}/sky_bg.npy", sky_bg)
    band = None
    if args.sky_band:
        zb = np.load(args.sky_band)
        band = (zb["coefs"].astype(np.float32), zb["skylines"])

    def get_bg_img(i):
        """(3,H,W) sky background for frame i from the band model."""
        if band is None:
            return torch.tensor(sky_bg[i], device="cuda").view(3, 1, 1).expand(3, H, W)
        coefs, skylines = band
        rr = torch.arange(H, device="cuda", dtype=torch.float32) / H
        cc = torch.arange(W, device="cuda", dtype=torch.float32) / W
        r = rr.view(H, 1).expand(H, W)
        c = cc.view(1, W).expand(H, W)
        F = torch.stack([torch.ones_like(r), r, r * r, r ** 3, c, r * c], -1)  # (H,W,6)
        Cf = torch.tensor(coefs[i], device="cuda")  # (3,6)
        img = torch.einsum("hwf,cf->chw", F, Cf)
        sl = torch.tensor(skylines[i], device="cuda")  # (W,)
        horizon = img[:, int(skylines[i].max()), :]  # (3,W) color at lowest skyline
        below = (torch.arange(H, device="cuda").view(H, 1) > sl.view(1, W))
        img = torch.where(below.unsqueeze(0), horizon.view(3, 1, W).expand(3, H, W), img)
        return img.clamp(0.01, 0.99)

    def _log_map(x, sigma=1.0):
        """Laplacian of Gaussian magnitude map, x: (1,1,H,W) cuda tensor."""
        k = int(sigma * 3) | 1
        r = k // 2
        ax = torch.arange(k, device=x.device, dtype=torch.float32) - r
        g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        b = torch.nn.functional.conv2d(x, g.view(1, 1, 1, k), padding=(0, r))
        b = torch.nn.functional.conv2d(b, g.view(1, 1, k, 1), padding=(r, 0))
        lap_k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                             device=x.device).view(1, 1, 3, 3)
        return torch.nn.functional.conv2d(b, lap_k, padding=1)[0, 0]

    def content_reseed(max_add=80000):
        """DiskChunGS Eq.1: sample new gaussians where image detail (LoG) exceeds
        rendered detail, plus classic alpha-hole reseed. Depth from real LiDAR."""
        rng = np.random.default_rng(123)
        cand_frames = rng.choice(n_frames, size=24, replace=False)
        add_xyz, add_rgb, add_scale = [], [], []
        for i in cand_frames:
            if i not in lidar:
                continue
            u, v, z = lidar[i]
            w2c = torch.tensor(np.linalg.inv(frames[i]), dtype=torch.float32, device="cuda")
            with torch.no_grad():
                ret = model.render(w2c, bg=torch.tensor(sky_bg[i], device="cuda"))
            if ret is None:
                continue
            with torch.no_grad():
                a = ret["alpha"][0]
                gray_r = ret["rgb"].mean(0, keepdim=True).unsqueeze(0)  # (1,1,H,W)
                img_gt = np.asarray(Image.open(img_path(i)),
                                    dtype=np.float32) / 255.0
                gray_gt = torch.tensor(img_gt.mean(2), dtype=torch.float32,
                                       device="cuda").unsqueeze(0).unsqueeze(0)
                det = (_log_map(gray_gt).abs() - _log_map(gray_r).abs()).clamp(min=0)
                det_score = det[v, u].cpu().numpy()
            del ret, gray_r, gray_gt, det
            torch.cuda.empty_cache()
            m_hole = (a[v, u] < 0.4).cpu().numpy()
            thr = max(float(np.quantile(det_score, 0.97)), 0.02)
            m_log = det_score > thr
            m = m_hole | m_log
            if m.sum() == 0:
                continue
            uu, vv, zz = u[m], v[m], z[m]
            w_pick = 3.0 * m_hole[m].astype(np.float64) + det_score[m] / (thr + 1e-6)
            w_pick = w_pick / w_pick.sum()
            # unproject to world (OpenCV cam frame: x right, y down, z forward)
            x_c = (uu - CU) / FU * zz
            y_c = (vv - CV) / FU * zz
            z_c = zz
            pc = np.stack([x_c, y_c, z_c, np.ones_like(x_c)], 1)
            pw = (frames[i] @ pc.T).T[:, :3]
            img = img_gt[vv, uu]
            k = min(len(pw), max_add // 24 + 100)
            sel = rng.choice(len(pw), size=k, replace=False, p=w_pick)
            add_xyz.append(pw[sel]); add_rgb.append(img[sel])
            add_scale.append(np.full(k, 0.15, dtype=np.float32))
        if add_xyz:
            model.add_gaussians(np.concatenate(add_xyz), np.concatenate(add_rgb),
                                np.concatenate(add_scale))
            print(f"  [reseed] +{model.n} total after add", flush=True)

    t0 = time.time()
    zero3 = torch.zeros(3, device="cuda")
    for step in range(1, args.iters + 1):
        i = int(torch.randint(0, n_frames, (1,)).item())
        w2c = torch.tensor(np.linalg.inv(frames[i]), dtype=torch.float32, device="cuda")
        ret = model.render(w2c, bg=zero3)
        if ret is None or float(ret["alpha"].sum()) < 1.0:
            continue  # empty frustum (no gaussian in view): rasterizer bwd would crash
        img_np = np.asarray(Image.open(img_path(i)),
                            dtype=np.float32) / 255.0
        gt_rgb = torch.tensor(img_np, device="cuda").permute(2, 0, 1)

        pred_rgb = ret["rgb"] + (1.0 - ret["alpha"]) * get_bg_img(i)
        if args.appearance:
            sky_part = (1.0 - ret["alpha"].detach()) * get_bg_img(i)
            a = 1.0 + 0.3 * torch.tanh(app_loga[i])
            pred_rgb = pred_rgb * a.view(3, 1, 1) \
                + (0.2 * torch.tanh(app_b[i])).view(3, 1, 1) * ret["alpha"] \
                - a.view(3, 1, 1) * sky_part + sky_part
        rgb_loss = 0.8 * l1_loss(pred_rgb, gt_rgb) + 0.2 * (1.0 - ssim_loss(pred_rgb, gt_rgb, None))

        if i in lidar:
            u, v, z = lidar[i]
            tz = torch.tensor(z, dtype=torch.float32, device="cuda")
            pred_z = ret["depth"][0][v, u]
            alpha_at = ret["alpha"][0][v, u]
            # alpha-weighted: low-coverage gaussians still get pulled to surface
            w = alpha_at.detach()
            depth_loss = args.depth_weight * (w * (pred_z - tz).abs()).mean() * (1.0 / w.mean().clamp(min=0.1))
        else:
            depth_loss = torch.tensor(0.0, device="cuda")

        loss = rgb_loss + depth_loss
        loss.backward()

        with torch.no_grad():
            if ret["means2D"].grad is not None:
                g2d = torch.zeros(model.n, 3, device="cuda")
                g2d[ret["vis_idx"]] = ret["means2D"].grad
                model._last_grad2d = g2d.norm(dim=1)
            else:
                model._last_grad2d = None
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            model.update_lr(step)
            if (step >= args.densify_from and step % args.densify_every == 0
                    and model.n < args.max_gaussians):
                po = args.prune_opa_late if step >= args.prune_from else args.prune_opa
                model.densify_and_prune(max_scale=args.max_scale, prune_opa=po)
            if (not args.no_reseed and step % args.reseed_every == 0
                    and step < args.iters - 2000 and model.n < args.max_gaussians):
                content_reseed()
            if step % 1000 == 0:
                print(f"[{step}/{args.iters}] loss={loss.item():.4f} rgb={rgb_loss.item():.4f} "
                      f"d={depth_loss.item():.4f} n={model.n} {time.time()-t0:.0f}s", flush=True)
            if step % args.save_every == 0 or step == args.iters:
                model.save_ply(f"{OUT_DIR}/ply/ckpt_{step:06d}.ply")

    model.save_ply(f"{OUT_DIR}/final_2dgs.ply")
    print("saved final ->", f"{OUT_DIR}/final_2dgs.ply")
    if args.appearance:
        np.savez(f"{OUT_DIR}/appearance.npz",
                 log_a=app_loga.detach().cpu().numpy(),
                 b=app_b.detach().cpu().numpy())
        print("saved appearance.npz", flush=True)


if __name__ == "__main__":
    main()
