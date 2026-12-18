#!/usr/bin/env python
"""绕 Bonn 2DGS 地图渲一圈轨道视频, 快速目检地图质量."""
import sys, os
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from viewer import gs_scene, renderer

PLY = "outputs/vings/12-18-22-36-tumrgbd-bonn_crowd2-/ply/idx=894_2dgs.ply"
OUT = "outputs/bonn_orbit.mp4"
N, W, H, FX = 72, 960, 540, 600.0

scene = gs_scene.load_2dgs_ply(PLY, device="cuda:0", verbose=True)
rend = renderer.GaussianRenderer(device="cuda:0")
intr = renderer.Intrinsics(fx=FX, fy=FX, cx=W / 2, cy=H / 2, W=W, H=H)

xyz = scene.xyz.cpu()
center = xyz.median(0).values.numpy()
span = (xyz.max(0).values - xyz.min(0).values).max().item()
radius = max(2.0, span * 0.45)

vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 24, (W, H))
for i in range(N):
    ang = 2 * np.pi * i / N
    pos = center + np.array([radius * np.sin(ang), 0.6, radius * np.cos(ang)])
    fwd = center - pos
    fwd /= np.linalg.norm(fwd)
    c2w = np.eye(4)
    c2w[:3, 3] = pos
    c2w[:3, 0] = np.cross(fwd, [0.0, 1.0, 0.0])
    c2w[:3, 1] = [0.0, -1.0, 0.0]
    c2w[:3, 2] = fwd
    img = rend.render(scene, c2w, intr, bg=(0.05, 0.05, 0.08))
    vw.write(img[:, :, ::-1])
    if i % 12 == 0:
        print("frame %d/%d" % (i, N), flush=True)
vw.release()
print("[OK]", OUT)
