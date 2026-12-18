#!/usr/bin/env python
"""画 VINGS 跟踪器输出的关键帧相机轨迹: 3D + 俯视 + 前视."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

TRAJ = Path(sys.argv[1] if len(sys.argv) > 1 else
            "outputs/vings/12-18-22-36-tumrgbd-bonn_crowd2-/droid_c2w")
OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/bonn_trajectory.png"

def load_c2w(d: Path):
    poses = []
    for f in sorted(d.glob("*.txt"), key=lambda p: float(p.stem)):
        v = np.loadtxt(f).reshape(-1)[:16]
        poses.append(v.reshape(4, 4))
    return np.array(poses)

T = load_c2w(TRAJ)
# droid_c2w: c2w in camera coords (lietorch SE3 convention: y down, z forward)
p = T[:, :3, 3]
fig = plt.figure(figsize=(18, 5))
ax = fig.add_subplot(131, projection="3d")
ax.plot(*p.T, "-o", ms=3, lw=1.2, c="tab:blue")
ax.plot(*p[0], "g^", ms=8, label="start")
ax.plot(*p[-1], "r*", ms=10, label="end")
ax.set_title("3D trajectory (%d kfs)" % len(p)); ax.legend()
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
for i, (a, b, t) in enumerate([(0, 1, "top-down x-y"), (0, 2, "side x-z"), (1, 2, "front y-z")]):
    ax2 = fig.add_subplot(1, 4, i + 2)
    ax2.plot(p[:, a], p[:, b], "-o", ms=3, lw=1.2, c="tab:blue")
    ax2.plot(p[0, a], p[0, b], "g^", ms=8)
    ax2.plot(p[-1, a], p[-1, b], "r*", ms=10)
    ax2.set_title(t); ax2.set_aspect("equal"); ax2.grid(alpha=.3)
    ax2.set_xlabel("xyz"[a]); ax2.set_ylabel("xyz"[b])
plt.tight_layout()
plt.savefig(OUT, dpi=130)
print("[OK]", OUT, "poses:", len(p))
