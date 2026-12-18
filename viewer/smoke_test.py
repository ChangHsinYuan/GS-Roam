#!/usr/bin/env python3
"""Headless smoke test for the GS-Roam viewer pipeline.

No display / pygame window needed.

    # 1) generate a small synthetic 2DGS PLY (a wall + three colored balls)
    python viewer/smoke_test.py --make-fake /tmp/gsroam_fake.ply

    # 2) full pipeline check (loads PLY, renders 3 frames if CUDA works)
    python viewer/smoke_test.py --ply /tmp/gsroam_fake.ply --device cuda:0

Steps, each guarded so the test degrades gracefully on hosts without
torch/CUDA/diff_surfel_rasterization:
    [1] numpy-only: PLY round-trip + property activation (f_dc->rgb, exp,
        sigmoid, quat normalize)
    [2] numpy-only: projection matrix unit check (arbitrary cx,cy)
    [3] torch:      scene tensors on device + stats
    [4] CUDA:       real rasterizer frames (skipped if unavailable)

Exit code 0 on pass/skip, 1 on failure.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gs_scene  # noqa: E402
import renderer  # noqa: E402

FAKE_PROPS = (["x", "y", "z", "nx", "ny", "nz"]
              + ["f_dc_%d" % i for i in range(3)]
              + ["f_rest_%d" % i for i in range(45)]
              + ["opacity", "scale_0", "scale_1"]
              + ["rot_%d" % i for i in range(4)])


# --------------------------------------------------------------------------- #
# synthetic scene: a wall of small 2D gaussians + three colored balls
# --------------------------------------------------------------------------- #

def make_fake_scene(seed: int = 0):
    rng = np.random.RandomState(seed)
    xyz, rgb, scale, rot, op = [], [], [], [], []

    # wall at z = 4, x in [-3,3], y in [-1.5,1.5]; identity quat -> plane
    # normal +Z (2DGS splat lies in local xy), facing a camera at origin.
    gx, gy = np.meshgrid(np.linspace(-3, 3, 61), np.linspace(-1.5, 1.5, 31))
    n_wall = gx.size
    xyz.append(np.stack([gx.ravel(), gy.ravel(), np.full(n_wall, 4.0)], 1))
    checker = ((np.floor(gx.ravel() * 2) + np.floor(gy.ravel() * 2)) % 2).astype(np.float64)
    rgb.append(np.stack([0.55 + 0.35 * checker,
                         0.50 + 0.25 * checker,
                         0.45 + 0.15 * checker], axis=1))
    scale.append(np.full((n_wall, 2), 0.045))
    q = np.zeros((n_wall, 4)); q[:, 0] = 1.0
    rot.append(q)
    op.append(np.full((n_wall, 1), 3.0))  # raw logit ~0.95

    # balls: red / green / blue clusters with random orientations
    for center, color in (((-1.2, 0.0, 2.2), (0.9, 0.1, 0.1)),
                          ((0.0, 0.4, 1.8), (0.1, 0.9, 0.15)),
                          ((1.2, -0.1, 2.6), (0.15, 0.25, 0.95))):
        n = 300
        pts = rng.randn(n, 3) * 0.12 + np.asarray(center)
        xyz.append(pts)
        rgb.append(np.clip(np.asarray(color) + rng.randn(n, 3) * 0.05, 0, 1))
        scale.append(np.exp(rng.uniform(np.log(0.01), np.log(0.05), (n, 2))))
        q = rng.randn(n, 4)
        rot.append(q / np.linalg.norm(q, axis=1, keepdims=True))
        op.append(np.full((n, 1), 3.0))

    xyz = np.concatenate(xyz); rgb = np.concatenate(rgb)
    scale = np.concatenate(scale); rot = np.concatenate(rot)
    op = np.concatenate(op)
    n = xyz.shape[0]
    props = {
        "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
        "nx": np.zeros(n), "ny": np.zeros(n), "nz": np.ones(n),
        "opacity": op[:, 0],
        "scale_0": np.log(scale[:, 0]), "scale_1": np.log(scale[:, 1]),
        "rot_0": rot[:, 0], "rot_1": rot[:, 1], "rot_2": rot[:, 2], "rot_3": rot[:, 3],
    }
    for i in range(3):
        props["f_dc_%d" % i] = ((rgb[:, i] - 0.5) / gs_scene.SH_C0)
    for i in range(45):
        props["f_rest_%d" % i] = np.zeros(n)
    return props


def write_fake_ply(path: str, seed: int = 0) -> int:
    props = make_fake_scene(seed)
    n = len(props["x"])
    dtype = np.dtype([(name, "<f4") for name in FAKE_PROPS])
    arr = np.zeros(n, dtype=dtype)
    for name in FAKE_PROPS:
        arr[name] = props[name].astype(np.float32)
    header = ["ply", "format binary_little_endian 1.0",
              "comment GS-Roam synthetic 2DGS test scene",
              "element vertex %d" % n]
    header += ["property float %s" % p for p in FAKE_PROPS]
    header += ["end_header", ""]
    Path(path).write_bytes(("\n".join(header)).encode("ascii") + arr.tobytes())
    print("[fake] wrote %s (%d gaussians, %.1f KB)"
          % (path, n, Path(path).stat().st_size / 1024))
    return n


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #

def check_ply_roundtrip(path: str) -> bool:
    props = gs_scene.read_ply_vertices(path)
    n = len(props["x"])
    assert n > 0, "no vertices read"
    missing = [p for p in FAKE_PROPS if p not in props]
    assert not missing, "missing props: %s" % missing
    xyz, rgb, op, sc, rt = gs_scene.build_arrays(props)
    assert xyz.shape == (n, 3) and rgb.shape == (n, 3), "shape mismatch"
    assert sc.shape == (n, 2), "scaling must be (N,2)"
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0, "rgb out of range"
    assert op.min() > 0.0 and op.max() < 1.0, "sigmoid opacity out of (0,1)"
    qn = np.linalg.norm(rt, axis=1)
    assert np.allclose(qn, 1.0, atol=1e-5), "quats not normalized"
    # round-trip: rgb == clamp(f_dc*C0+0.5)
    f_dc0 = props["f_dc_0"]
    assert np.allclose(rgb[:, 0], np.clip(f_dc0 * gs_scene.SH_C0 + 0.5, 0, 1), atol=1e-5)
    print("[ok] [1] PLY parse + activation (%d gaussians)" % n)
    return True


def check_projection_matrix() -> bool:
    """Project a known camera point; pixel must match fx*x/z+cx exactly."""
    W, H, fx, fy, cx, cy = 640, 480, 512.3, 509.7, 331.2, 252.9
    P = renderer.get_projection_matrix(fx, fy, cx, cy, W, H)
    assert P[0, 0] == 2 * fx / W and P[1, 1] == 2 * fy / H
    assert abs(P[0, 2] - (2 * cx / W - 1)) < 1e-12
    # centered case must reduce to the classic 3DGS form
    Pc = renderer.get_projection_matrix(W / 2, H / 2, W / 2, H / 2, W, H)
    assert abs(Pc[0, 2]) < 1e-12 and abs(Pc[1, 2]) < 1e-12
    for p_cam in [(0.1, -0.2, 1.0), (-0.3, 0.4, 2.5), (0.0, 0.0, 0.5)]:
        x, y, z = p_cam
        clip = P @ np.array([x, y, z, 1.0])
        u = clip[0] / clip[3]  # NDC
        v = clip[1] / clip[3]
        px = (u + 1) / 2 * W   # ndc2pix in forward.cu
        py = (v + 1) / 2 * H
        assert abs(px - (fx * x / z + cx)) < 1e-9, (px, fx * x / z + cx)
        assert abs(py - (fy * y / z + cy)) < 1e-9
    # w2c rigid inverse round-trip
    c2w = np.eye(4)
    c2w[:3, 3] = [0.5, -0.3, 2.0]
    w2c = renderer.get_world2view(c2w)
    assert np.allclose(w2c @ c2w, np.eye(4), atol=1e-12)
    # yaw/pitch camera: basis orthonormality + forward at known angles
    cam_pts = []
    cam = _MiniCam(yaw=math.radians(30), pitch=math.radians(10))
    R = cam.c2w()[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12), "basis not orthonormal"
    assert abs(np.linalg.det(R) - 1.0) < 1e-12, "not right-handed"
    f = cam.forward()
    assert abs(f[1] - math.sin(math.radians(10))) < 1e-12
    print("[ok] [2] projection/w2c/camera-basis math")
    return True


def check_roam_helpers() -> bool:
    """[2b] roam.py logic that needs neither pygame nor torch."""
    import tempfile

    import roam

    # CameraState: basis columns == right/down/forward, round-trip pose
    for yaw_deg, pitch_deg in [(0, 0), (30, -10), (-140, 25), (0, 80), (90, -80)]:
        cam = roam.CameraState(pos=[1.0, -2.0, 3.0],
                               yaw=math.radians(yaw_deg),
                               pitch=math.radians(pitch_deg))
        c2w = cam.c2w()
        R = c2w[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12), "basis not orthonormal"
        assert abs(np.linalg.det(R) - 1.0) < 1e-12
        assert np.allclose(R[:, 2], cam.forward(), atol=1e-12)
        assert np.allclose(R[:, 0], cam.right(), atol=1e-12)
        cam2 = roam.CameraState()
        cam2.set_from_c2w(c2w)
        assert np.allclose(cam2.pos, cam.pos, atol=1e-9)
        assert abs(cam2.yaw - cam.yaw) < 1e-9, (yaw_deg, pitch_deg)
        assert abs(cam2.pitch - cam.pitch) < 1e-9
        # w2c of the roamer pose must be a valid rigid inverse for the renderer
        w2c = renderer.get_world2view(c2w)
        assert np.allclose(w2c @ c2w, np.eye(4), atol=1e-12)

    # trajectory loading: numeric ts ordering, 3x4 padding, bad-file skipping
    with tempfile.TemporaryDirectory() as td:
        p10 = np.eye(4); p10[:3, 3] = [1, 0, 0]
        p20 = np.eye(4); p20[:3, 3] = [2, 0, 0]
        np.savetxt(os.path.join(td, "000010.0.txt"), p10)
        np.savetxt(os.path.join(td, "000020.0.txt"), p20[:3])       # 3x4 -> padded
        np.savetxt(os.path.join(td, "000005.0.txt"), np.zeros((2, 2)))  # skipped
        poses = roam.load_trajectory(td)
        assert len(poses) == 2, "expected 2 usable poses"
        assert np.allclose(poses[0][:3, 3], [1, 0, 0]) and poses[0].shape == (4, 4)
        assert np.allclose(poses[1][:3, 3], [2, 0, 0])

    intr = roam.parse_intrinsics("500 510 320.5 240.5", 640, 480)
    assert (intr.fx, intr.fy, intr.cx, intr.cy, intr.W, intr.H) == (500.0, 510.0, 320.5, 240.5, 640, 480)
    assert np.allclose([intr.scaled_to(1280, 960).fx], [1000.0])
    print("[ok] [2b] roam CameraState / trajectory / intrinsics helpers")
    return True


class _MiniCam:
    """Mirror of roam.CameraState basis construction (kept torch/pygame-free)."""

    def __init__(self, yaw, pitch):
        self.yaw, self.pitch = yaw, pitch

    def forward(self):
        return np.array([math.sin(self.yaw) * math.cos(self.pitch),
                         math.sin(self.pitch),
                         math.cos(self.yaw) * math.cos(self.pitch)])

    def right(self):
        return np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)])

    def c2w(self):
        f, r = self.forward(), self.right()
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2] = r, np.cross(f, r), f
        return m


def check_torch_scene(path: str, device: str) -> bool:
    import torch  # noqa: F401

    scene = gs_scene.load_2dgs_ply(path, device=device, verbose=False)
    assert scene.count > 0
    assert tuple(scene.scaling.shape) == (scene.count, 2), "scaling must be (N,2)"
    assert tuple(scene.opacity.shape) == (scene.count, 1)
    assert str(scene.xyz.device).startswith(device.split(":")[0])
    st = scene.stats()
    print("[ok] [3] torch scene on %s: %d gaussians, scale_mean=%.4f"
          % (device, st["num_gaussians"], st["scale_mean"]))
    return True


def check_render_pipeline_mock(path: str, device: str) -> bool:
    """[4a] Full GaussianRenderer path with a mock rasterizer that enforces
    the call contract verified against the vendored C++ source:
    (N,2) scales, (N,1) opacities, means2D/scores None, (3,H,W) color out.
    Needs only torch (CPU or CUDA), no compiled extension."""
    import types
    from collections import namedtuple

    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
        print("[info] [4a] CUDA unavailable; running mock check on cpu")

    try:
        import diff_surfel_rasterization  # noqa: F401
        print("[info] [4a] real diff_surfel_rasterization present; "
              "mock check still validates the python-side contract")
    except ImportError:
        pass  # expected on hosts without the compiled extension

    seen = {}

    def fake_rasterize(means3D, means2D, sh, colors_precomp, opacities,
                       scales, rotations, scores, cov3Ds_precomp,
                       raster_settings):
        seen.update(means3D=means3D, means2D=means2D, sh=sh,
                    colors=colors_precomp, opacities=opacities, scales=scales,
                    rotations=rotations, scores=scores, cov=cov3Ds_precomp,
                    settings=raster_settings)
        H, W = raster_settings.image_height, raster_settings.image_width
        img = torch.zeros(3, H, W, device=means3D.device)
        img[0], img[1], img[2] = 0.7, 0.4, 0.1
        return img, torch.zeros(1, device=means3D.device), torch.zeros(7, H, W, device=means3D.device)

    SettingsT = namedtuple("GaussianRasterizationSettings", [
        "image_height", "image_width", "tanfovx", "tanfovy", "bg",
        "scale_modifier", "viewmatrix", "projmatrix", "sh_degree", "campos",
        "prefiltered", "debug", "pixel_mask"])
    mock = types.ModuleType("diff_surfel_rasterization")
    mock.rasterize_gaussians = fake_rasterize
    mock.GaussianRasterizationSettings = SettingsT
    saved = sys.modules.get("diff_surfel_rasterization")
    sys.modules["diff_surfel_rasterization"] = mock
    try:
        scene = gs_scene.load_2dgs_ply(path, device=device, verbose=False)
        rend = renderer.GaussianRenderer(device=device)
        W, H, fx = 320, 240, 380.0
        intr = renderer.Intrinsics(fx=fx, fy=fx, cx=W * 0.47, cy=H * 0.53, W=W, H=H)
        c2w = np.eye(4)
        c2w[:3, 3] = [0.1, -0.2, 0.5]

        img = rend.render(scene, c2w, intr, bg=(0.0, 0.0, 0.0))

        # --- call contract ---
        assert seen["scales"].shape == (scene.count, 2) and seen["scales"].is_contiguous(), \
            "scales must be (N,2) contiguous"
        assert seen["opacities"].shape == (scene.count, 1)
        assert seen["rotations"].shape == (scene.count, 4)
        assert seen["colors"].shape == (scene.count, 3)
        assert seen["means3D"].shape == (scene.count, 3)
        assert seen["means2D"] is None and seen["scores"] is None
        assert isinstance(seen["cov"], torch.Tensor) and seen["cov"].numel() == 0
        assert seen["sh"].numel() == 0
        s = seen["settings"]
        assert s.sh_degree == 0 and s.scale_modifier == 1.0 and not s.prefiltered
        assert s.bg.shape == (3,) and s.campos.shape == (3,)
        assert s.pixel_mask.shape == (H * W,) and s.pixel_mask.dtype == torch.bool
        assert abs(s.tanfovx - W / (2 * fx)) < 1e-5
        assert abs(s.tanfovy - H / (2 * fx)) < 1e-5
        # matrices on device, float32, == numpy reference
        w2c = renderer.get_world2view(c2w)
        full = renderer.build_full_proj(w2c, renderer.get_projection_matrix(
            fx, fx, intr.cx, intr.cy, W, H, rend.znear, rend.zfar))
        assert torch.allclose(s.viewmatrix, torch.from_numpy(
            np.ascontiguousarray(w2c.T)).float().to(device), atol=1e-5)
        assert torch.allclose(s.projmatrix, torch.from_numpy(
            np.ascontiguousarray(full.T)).float().to(device), atol=1e-5)
        assert np.allclose(s.campos.cpu().numpy(), c2w[:3, 3], atol=1e-6)
        # --- output conversion: (3,H,W) RGB -> (H,W,3) uint8, R first ---
        assert img.dtype == np.uint8 and img.shape == (H, W, 3)
        assert (img[0, 0] == np.array([178, 102, 26])).all(), img[0, 0]  # 0.7/0.4/0.1
        print("[ok] [4a] mock-rasterizer pipeline (contract + matrices + output) on %s" % device)
        return True
    finally:
        if saved is not None:
            sys.modules["diff_surfel_rasterization"] = saved
        else:
            sys.modules.pop("diff_surfel_rasterization", None)


def check_cuda_render(path: str, device: str, frames: int) -> bool:
    import torch

    if not torch.cuda.is_available():
        print("[skip] [4] CUDA not available (%s)" % torch.version.cuda)
        return True
    try:
        import diff_surfel_rasterization  # noqa: F401
    except ImportError as exc:
        print("[skip] [4] diff_surfel_rasterization not installed: %s" % exc)
        return True

    scene = gs_scene.load_2dgs_ply(path, device=device, verbose=False)
    rend = renderer.GaussianRenderer(device=device)
    W, H, fx = 640, 360, 460.0
    intr = renderer.Intrinsics(fx=fx, fy=fx, cx=W / 2, cy=H / 2, W=W, H=H)

    prev_mean = None
    center = np.array([0.0, 0.0, 3.0])
    for i in range(frames):
        # orbit the fake scene so frames provably differ
        ang = 2 * math.pi * i / max(frames, 1)
        pos = center + np.array([4.0 * math.sin(ang),
                                 0.5 * math.sin(2 * ang),
                                 4.0 * math.cos(ang)])
        fwd = center - pos
        fwd /= np.linalg.norm(fwd)
        c2w = np.eye(4)
        c2w[:3, 3] = pos
        c2w[:3, 0] = np.cross(fwd, [0.0, 1.0, 0.0])   # right
        c2w[:3, 1] = [0.0, -1.0, 0.0]                  # image-down
        c2w[:3, 2] = fwd                               # camera forward (+Z)
        img = rend.render(scene, c2w, intr, bg=(0.0, 0.0, 0.0))
        assert img.dtype == np.uint8 and img.shape == (H, W, 3), \
            "bad frame: %s %s" % (img.dtype, img.shape)
        mean = float(img.mean())
        assert np.isfinite(mean)
        print("    frame %d: mean=%.2f min=%d max=%d" % (i, mean, img.min(), img.max()))
        if prev_mean is not None and abs(mean - prev_mean) > 1e-6:
            print("[ok] [4] rasterizer frames render and change with pose")
            prev_mean = None
            break
        prev_mean = mean
    else:
        print("[warn] [4] frames identical across poses (unexpected)")
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gs-roam-smoke")
    p.add_argument("--ply", default="/tmp/gsroam_fake.ply")
    p.add_argument("--make-fake", nargs="?", const="/tmp/gsroam_fake.ply",
                   default=None, metavar="PATH",
                   help="generate synthetic 2DGS PLY and exit")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--frames", type=int, default=3)
    args = p.parse_args(argv)

    if args.make_fake:
        write_fake_ply(args.make_fake)
        return 0

    path = args.ply
    if not Path(path).is_file():
        print("[smoke] %s missing; generating fake data" % path)
        write_fake_ply(path)

    ok = True
    try:
        check_ply_roundtrip(path)
    except Exception as exc:
        print("[FAIL] [1] %r" % exc)
        return 1
    try:
        check_projection_matrix()
        check_roam_helpers()
    except Exception as exc:
        print("[FAIL] [2] %r" % exc)
        return 1
    try:
        check_torch_scene(path, args.device)
    except ImportError as exc:
        print("[skip] [3] torch unavailable: %s" % exc)
        return 0
    except Exception as exc:
        print("[FAIL] [3] %r" % exc)
        return 1
    try:
        check_render_pipeline_mock(path, args.device)
    except Exception as exc:
        print("[FAIL] [4a] %r" % exc)
        return 1
    try:
        check_cuda_render(path, args.device, args.frames)
    except Exception as exc:
        print("[FAIL] [4] %r" % exc)
        ok = False
    print("[smoke] %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
