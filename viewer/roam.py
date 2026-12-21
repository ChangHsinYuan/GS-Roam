#!/usr/bin/env python3
"""GS-Roam: WASD real-time roamer for 2DGS SLAM maps (VINGS-Mono full_map.ply).

Free-flight controls (all movement in m/s):
    W/S/A/D        forward/back/strafe (camera frame)
    Space / Ctrl   world-vertical up/down (also E/Q)
    Shift          x5 speed boost
    mouse drag     look (world-Y yaw + camera-X pitch, no roll)
    wheel          move speed 0.2..20 m/s
    R              reset to start pose (trajectory frame 0 if --traj)
    Esc            quit

The rasterizer runs offscreen on CUDA; pygame only blits the finished RGB
frame (no OpenGL interop). Works headless via SDL_VIDEODRIVER=dummy with
--headless.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

try:  # allow both `python viewer/roam.py` and `python -m viewer.roam`
    from viewer.gs_scene import load_2dgs_ply
    from viewer.renderer import GaussianRenderer, Intrinsics
except ImportError:  # running as a plain script from viewer/
    from gs_scene import load_2dgs_ply
    from renderer import GaussianRenderer, Intrinsics


# --------------------------------------------------------------------------- #
# Camera state: yaw (world Y) + pitch (camera X), no roll
# --------------------------------------------------------------------------- #

class CameraState:
    """Viewer convention: camera +Z forward, +X right, +Y down (OpenCV-like).

    内部持有正交旋转基 basis(列 = right, down, forward) + pos, 不用 yaw/pitch
    参数化表达姿态 —— SLAM 轨迹的 R 常非正交(列间可达 6°), 参数化重建会引入
    镜像/投影错位. 增量旋转直接作用于 basis: look 绕世界 up 与相机 right,
    rotate_axis 绕任意世界轴(支持 roll). set_from_c2w 时 SVD 正交化.
    """

    def __init__(self, pos=None, yaw=0.0, pitch=0.0):
        self.pos = np.zeros(3) if pos is None else \
            np.asarray(pos, dtype=np.float64).reshape(3).copy()
        self.basis = np.eye(3)  # 列: right(0), down(1), forward(2)
        self.up_world = np.array([0.0, 1.0, 0.0])  # 默认 Y-up (旧行为)

    def _rot(self, k: np.ndarray, a: float) -> np.ndarray:
        """Rodrigues 轴角旋转矩阵."""
        k = k / max(np.linalg.norm(k), 1e-12)
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)

    # ---- basis vectors ----
    def forward(self) -> np.ndarray:
        return self.basis[:, 2].copy()

    def right(self) -> np.ndarray:
        return self.basis[:, 0].copy()

    # ---- pose ----
    def c2w(self) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.basis
        m[:3, 3] = self.pos
        return m

    def look(self, dyaw: float, dpitch: float) -> None:
        """鼠标增量: dyaw 绕世界 up 水平转, dpitch 绕当前 right 俯仰."""
        if dyaw:
            self.basis = self._rot(self.up_world, dyaw) @ self.basis
        if dpitch:
            self.basis = self._rot(self.basis[:, 0], dpitch) @ self.basis

    def rotate_axis(self, axis_idx: int, angle: float) -> None:
        """绕世界坐标轴 axis_idx (0=x,1=y,2=z) 旋转整个相机姿态(保留 roll)."""
        axis = np.zeros(3)
        axis[axis_idx] = 1.0
        self.basis = self._rot(axis, angle) @ self.basis

    def set_from_c2w(self, c2w: np.ndarray) -> None:
        """Snap to a SLAM pose: SVD 正交化 R 后整基采用; 世界 up 从相机
        up(=-col1, OpenCV) 的主导坐标轴推断 (TUM→±Y, KITTI droid→±X)."""
        c2w = np.asarray(c2w, dtype=np.float64)
        self.pos = c2w[:3, 3].astype(np.float64).copy()
        U, _, Vt = np.linalg.svd(c2w[:3, :3])
        Ro = U @ Vt
        if np.linalg.det(Ro) < 0:  # 反射阵纠正
            U[:, -1] *= -1.0
            Ro = U @ Vt
        self.basis = Ro
        up_cam = -Ro[:3, 1] / max(np.linalg.norm(Ro[:3, 1]), 1e-12)
        axis = np.zeros(3)
        axis[int(np.argmax(np.abs(up_cam)))] = 1.0
        self.up_world = axis if axis @ up_cam > 0 else -axis

    def move(self, vec: np.ndarray, dist: float) -> None:
        n = float(np.linalg.norm(vec))
        if n > 1e-12:
            self.pos = self.pos + vec / n * dist


# --------------------------------------------------------------------------- #
# Helpers: trajectory + intrinsics loading
# --------------------------------------------------------------------------- #

def _ts_key(p: Path):
    try:
        return float(p.stem.split(".")[0])
    except ValueError:
        return float("inf")


def load_trajectory(traj_dir: str) -> List[np.ndarray]:
    """Load droid_c2w/*.txt (np.savetxt 4x4 c2w per frame, e.g. 000123.0.txt)."""
    d = Path(traj_dir)
    if not d.is_dir():
        raise FileNotFoundError("trajectory dir not found: %s" % traj_dir)
    poses: List[np.ndarray] = []
    for f in sorted(d.glob("*.txt"), key=_ts_key):
        try:
            arr = np.loadtxt(f, dtype=np.float64)
        except Exception as exc:
            print("[roam] skipping %s: %s" % (f.name, exc))
            continue
        arr = np.asarray(arr).reshape(-1)
        if arr.size == 16:
            poses.append(arr.reshape(4, 4))
        elif arr.size == 12:  # 3x4 -> pad
            m = np.vstack([arr.reshape(3, 4), [0.0, 0.0, 0.0, 1.0]])
            poses.append(m)
        else:
            print("[roam] skipping %s: %d values (want 16)" % (f.name, arr.size))
    if not poses:
        raise ValueError("no usable c2w txt files in %s" % traj_dir)
    print("[roam] trajectory: %d poses from %s" % (len(poses), traj_dir))
    return poses


def parse_intrinsics(text: str, W: int, H: int) -> Intrinsics:
    vals = [float(v) for v in text.replace(",", " ").split()]
    if len(vals) != 4:
        raise ValueError("--intrinsics wants 'fx fy cx cy', got %r" % text)
    return Intrinsics(fx=vals[0], fy=vals[1], cx=vals[2], cy=vals[3], W=W, H=H)


def auto_intrinsics(ply_path: Path, W: int, H: int) -> Optional[Intrinsics]:
    """Look for intrinsic.npy next to the PLY (dict, (3,3), or (4,) array)."""
    for cand in (ply_path.parent / "intrinsic.npy",
                 ply_path.parent.parent / "intrinsic.npy"):
        if not cand.is_file():
            continue
        try:
            obj = np.load(str(cand), allow_pickle=True)
        except Exception as exc:
            print("[roam] could not read %s: %s" % (cand, exc))
            continue
        try:
            if isinstance(obj, np.ndarray) and obj.dtype == object:
                obj = obj.item()  # unwrap pickled dict
            if isinstance(obj, dict):
                d = obj
                fx = float(d.get("fx", d.get("fu", 0.0)))
                fy = float(d.get("fy", d.get("fv", fx)))
                cx = float(d.get("cx", d.get("cu", W / 2.0)))
                cy = float(d.get("cy", d.get("cv", H / 2.0)))
                tw = int(d.get("W", d.get("width", 0)) or 0)
                th = int(d.get("H", d.get("height", 0)) or 0)
            else:
                arr = np.asarray(obj, dtype=np.float64).reshape(-1)
                if arr.size == 9 or arr.size == 12:
                    m = arr.reshape(-1, 4) if arr.size == 12 else arr.reshape(3, 3)
                    fx, fy, cx, cy = float(m[0, 0]), float(m[1, 1]), float(m[0, 2]), float(m[1, 2])
                    tw = th = 0
                elif arr.size == 4:
                    fx, fy, cx, cy = [float(v) for v in arr]
                    tw = th = 0
                else:
                    raise ValueError("unrecognized layout size %d" % arr.size)
            if fx <= 0 or fy <= 0:
                raise ValueError("non-positive focal")
            intr = Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, W=tw or W, H=th or H)
            intr = intr.scaled_to(W, H)  # FOV-preserving rescale if train res differs
            print("[roam] intrinsics from %s: fx=%.2f fy=%.2f cx=%.2f cy=%.2f" %
                  (cand.name, intr.fx, intr.fy, intr.cx, intr.cy))
            return intr
        except Exception as exc:
            print("[roam] ignoring %s: %s" % (cand, exc))
    return None


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="gs-roam", description="WASD real-time roamer for 2DGS SLAM maps")
    p.add_argument("--ply", required=True, help="2DGS PLY (full_map.ply)")
    p.add_argument("--traj", default=None, help="droid_c2w dir; start at frame 0")
    p.add_argument("--play", action="store_true",
                   help="play back --traj frame by frame instead of free roam")
    p.add_argument("--play-fps", type=float, default=10.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--intrinsics", default=None, metavar="'FX FY CX CY'",
                   help="camera intrinsics; default: intrinsic.npy next to PLY "
                        "or fx=fy=0.6*W, centered principal point")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--bg", type=int, choices=(0, 1), default=0, help="0 black, 1 white")
    p.add_argument("--znear", type=float, default=0.01)
    p.add_argument("--zfar", type=float, default=1000.0)
    p.add_argument("--speed", type=float, default=1.0, help="initial speed m/s")
    p.add_argument("--mouse-sens", type=float, default=0.15, help="deg per pixel")
    p.add_argument("--up-y", type=int, choices=(1, -1), default=1,
                   help="world up axis sign (use -1 if the map is Y-down)")
    p.add_argument("--max-fps", type=int, default=0, help="0 = uncapped")
    p.add_argument("--headless", action="store_true",
                   help="SDL dummy driver; run --frames frames then exit")
    p.add_argument("--frames", type=int, default=30, help="frames in --headless")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    bg_color = (1.0, 1.0, 1.0) if args.bg == 1 else (0.0, 0.0, 0.0)
    up_y = float(args.up_y)

    # ---- scene (torch/CUDA) ----
    ply_path = Path(args.ply)
    if not ply_path.is_file():
        print("[E] PLY not found: %s" % ply_path)
        return 2
    scene = load_2dgs_ply(str(ply_path), device=args.device)
    renderer = GaussianRenderer(device=args.device, znear=args.znear, zfar=args.zfar)

    # ---- intrinsics ----
    if args.intrinsics:
        intr = parse_intrinsics(args.intrinsics, args.width, args.height)
    else:
        intr = auto_intrinsics(ply_path, args.width, args.height)
        if intr is None:
            fx = 0.6 * args.width
            intr = Intrinsics(fx=fx, fy=fx, cx=args.width / 2.0,
                              cy=args.height / 2.0, W=args.width, H=args.height)
            print("[roam] WARNING: no --intrinsics and no intrinsic.npy; "
                  "using fx=fy=%.1f, centered principal point" % fx)
    print("[roam] scene stats: %s" % scene.stats())

    # ---- trajectory ----
    poses: List[np.ndarray] = []
    if args.traj:
        poses = load_trajectory(args.traj)
        if args.play and len(poses) < 2:
            print("[E] --play needs >= 2 trajectory poses")
            return 2

    # ---- pygame ----
    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption("GS-Roam")
    clock = pygame.time.Clock()
    from pygame.surfarray import make_surface

    cam = CameraState()
    if poses:
        cam.set_from_c2w(poses[0])
    else:
        # sensible default: stand at centroid + backoff, look at it
        st = scene.stats()
        c = np.asarray(st["centroid"])
        ext = max(st["extent"]) or 1.0
        cam.pos = c + np.array([0.0, 0.0, -2.5 * ext])
        cam.set_from_c2w(cam.c2w())  # yaw=0 -> looking +Z toward centroid
    initial_c2w = cam.c2w()

    speed = float(args.speed)
    sens = math.radians(args.mouse_sens)
    dragging = False
    play_t0 = time.perf_counter()
    fps_ema = 0.0
    frame_idx = 0

    running = True
    while running:
        dt = max(clock.tick(args.max_fps) / 1000.0, 1e-4)

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_r:
                    cam = CameraState()
                    cam.set_from_c2w(initial_c2w)
                    play_t0 = time.perf_counter()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True
                pygame.mouse.get_rel()
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.MOUSEWHEEL:
                speed = float(np.clip(speed * (1.2 ** ev.y), 0.2, 20.0))

        # ---- pose update ----
        if args.play:
            n = len(poses)
            idx = int((time.perf_counter() - play_t0) * args.play_fps) % n
            c2w = poses[idx]
            play_label = "frame %d/%d" % (idx + 1, n)
        else:
            keys = pygame.key.get_pressed()
            f, r = cam.forward(), cam.right()
            mv = np.zeros(3)
            if keys[pygame.K_w]: mv += f
            if keys[pygame.K_s]: mv -= f
            if keys[pygame.K_d]: mv += r
            if keys[pygame.K_a]: mv -= r
            if keys[pygame.K_SPACE] or keys[pygame.K_e]: mv += (0.0, up_y, 0.0)
            if keys[pygame.K_LCTRL] or keys[pygame.K_RCTRL] or keys[pygame.K_q]:
                mv -= (0.0, up_y, 0.0)
            boost = 5.0 if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else 1.0
            cam.move(mv, speed * boost * dt)
            if dragging:
                dx, dy = pygame.mouse.get_rel()
                cam.look(dx * sens, -dy * sens * up_y)
            c2w = cam.c2w()
            play_label = "spd %.1f m/s" % speed

        # ---- render + blit ----
        img = renderer.render(scene, c2w, intr, bg=bg_color)  # (H,W,3) uint8 RGB
        surface = make_surface(np.ascontiguousarray(np.transpose(img, (1, 0, 2))))
        screen.blit(surface, (0, 0))
        pygame.display.flip()

        fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)
        pos = c2w[:3, 3]
        fwd = cam.forward()
        pygame.display.set_caption(
            "GS-Roam | %4.1f FPS | %s | pos [%.2f %.2f %.2f] | fwd [%.2f %.2f %.2f]"
            % (fps_ema, play_label, pos[0], pos[1], pos[2], fwd[0], fwd[1], fwd[2]))

        frame_idx += 1
        if args.headless and frame_idx >= args.frames:
            break

    pygame.quit()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
