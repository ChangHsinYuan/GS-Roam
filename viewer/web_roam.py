"""GS-Roam 浏览器串流漫游服务端.

WebSocket 推 JPEG 帧 + 接收 WASD/鼠标控制; HTTP 服务内嵌前端页面.
用法:
    python viewer/web_roam.py --ply <2dgs.ply> --device cuda:0 --port 8765
浏览器打开 http://<服务器IP>:8765
"""
import argparse
import asyncio
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from roam import CameraState, load_trajectory  # noqa: E402  (roam.py 内含 CameraState)
import gs_scene  # noqa: E402
import renderer  # noqa: E402

import cv2  # noqa: E402
import websockets  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402

INDEX_HTML = (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")

# ---------------------------------------------------------------------------
# 步行模式物理: 从语义高斯(seg_vote.py 产物)烘焙地面高度图 + 障碍占用图.
# 类词表与 scripts/seg_vote.py PALETTE_NP 一致(索引即 cls id):
#   可行走面 = road/sidewalk; 障碍 = 车+建筑+栅栏; 细杆/植被/人 不参与.
SEG_PALETTE = ["car", "truck", "bus", "van", "pedestrian", "person", "rider",
               "bicycle", "motorcycle", "building", "house", "fence", "pole",
               "traffic sign", "traffic light", "road", "sidewalk",
               "vegetation", "tree", "sky"]
WALK_IDS = [SEG_PALETTE.index(c) for c in ("road", "sidewalk")]
OBS_IDS = [SEG_PALETTE.index(c) for c in
           ("car", "truck", "bus", "van", "building", "house", "fence")]
WALK_RES = 0.35     # 网格分辨率(米)
WALK_EYE = 1.7      # 眼高(米); odometry 数据为米制
WALK_GRAV = 12.0    # 重力(略重于真实, 手感更扎实)
WALK_JUMP = 4.5     # 起跳速度(≈0.84m 跳高)
WALK_RADIUS = 0.45  # 玩家半径(米), 预膨胀进障碍图

# 载具驾驶(GTA): 复用步行网格(高度图/可行走/障碍), 街机车physics.
DRIVE_MAX = 16.0    # 前进极速 m/s(≈58km/h)
DRIVE_MAX_TURBO = 24.0
DRIVE_REV = -5.0    # 倒车极速
DRIVE_ACC = 7.0     # 油门加速度
DRIVE_BRK = 16.0    # 刹车减速度
DRIVE_DRAG = 0.45   # 松油门滑行阻力(1/s)
DRIVE_HANDBRK = 28.0
DRIVE_STEER = 0.5   # 最大前轮角(rad)
DRIVE_WB = 2.7      # 轴距(自行车模型)
DRIVE_EYE = 1.30    # 司机眼高
HOOD_DIST = 0.9     # 第一视角机位前移(引擎盖上方)
HOOD_H = 1.65       # 机位高(≈KITTI cam2安装高, 贴训练分布的前视机位)
MISSION_N = 6       # 任务链点数
MISSION_R_WALK = 8.0
MISSION_R_DRIVE = 13.0


def _grid_shift(mask: np.ndarray, op: str):
    """3x3 形态学(不绕边): op='min' 腐蚀 / 'max' 膨胀."""
    p = np.pad(mask, 1, constant_values=(op == "min"))
    out = p[1:-1, 1:-1].copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            blk = p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
            if op == "min":
                out &= blk
            else:
                out |= blk
    return out


def _grid_fill_nan(a: np.ndarray, iters: int = 200):
    """nan 空洞由有效邻居均值逐轮内填(用于高度图平滑, 不改变可行走判定)."""
    for _ in range(iters):
        m = np.isnan(a)
        if not m.any():
            break
        vs = np.where(m, 0.0, a)
        valid = (~m).astype(np.float32)
        pv, pk = np.pad(vs, 1), np.pad(valid, 1)
        s = np.zeros_like(a)
        k = np.zeros_like(a)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                s += pv[dy:dy + a.shape[0], dx:dx + a.shape[1]]
                k += pk[dy:dy + a.shape[0], dx:dx + a.shape[1]]
        a = np.where(m & (k > 0), s / np.maximum(k, 1.0), a)
    return a


def _grid_blur(a: np.ndarray, valid: np.ndarray, passes: int = 2):
    """仅对有效区做 3x3 均值模糊(按有效邻居归一), 压路面重建噪声."""
    for _ in range(passes):
        pv = np.pad(np.where(valid, a, 0.0), 1)
        pk = np.pad(valid.astype(np.float32), 1)
        s = np.zeros_like(a)
        k = np.zeros_like(a)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                s += pv[dy:dy + a.shape[0], dx:dx + a.shape[1]]
                k += pk[dy:dy + a.shape[0], dx:dx + a.shape[1]]
        a = np.where(valid, s / np.maximum(k, 1.0), a)
    return a


def build_walk_grids(xyz, cls, labeled, up_world):
    """语义高斯 → 步行物理网格 dict(无可行走面时 None).

    xyz (N,3) numpy; cls (N,) int 类id; labeled (N,) bool 有效标签掩码.
    网格系: (u,v) 为与 up_world 垂直的水平正交基, 高程沿 w=up_world.
    """
    walk_m = labeled & np.isin(cls, WALK_IDS)
    if int(walk_m.sum()) < 1000:
        return None
    obs_m = labeled & np.isin(cls, OBS_IDS)
    w = np.asarray(up_world, dtype=np.float64)
    w = w / np.linalg.norm(w)
    a = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    pu, pv, el = xyz @ u, xyz @ v, xyz @ w
    # 可行走面范围(百分位裁掉远处语义飞点, 两米余量)
    lo = np.percentile(np.stack([pu[walk_m], pv[walk_m]]), 0.2, axis=1) - 2.0
    hi = np.percentile(np.stack([pu[walk_m], pv[walk_m]]), 99.8, axis=1) + 2.0
    x0, y0 = float(lo[0]), float(lo[1])
    nx = max(1, int(np.ceil((hi[0] - x0) / WALK_RES)))
    ny = max(1, int(np.ceil((hi[1] - y0) / WALK_RES)))
    if nx * ny > 30_000_000:
        print("[!] 步行网格过大(%dx%d), 放弃" % (nx, ny), flush=True)
        return None
    ix = np.clip(((pu - x0) / WALK_RES).astype(np.int64), 0, nx - 1)
    iy = np.clip(((pv - y0) / WALK_RES).astype(np.int64), 0, ny - 1)
    flat = iy * nx + ix
    sel = flat[walk_m]
    cnt = np.bincount(sel, minlength=nx * ny).reshape(ny, nx)
    hsum = np.bincount(sel, weights=el[walk_m],
                       minlength=nx * ny).reshape(ny, nx)
    # 路面基准高程: 格内均值 → 空洞内填(外推全场, 供几何补全参照)
    hbase = _grid_fill_nan(
        np.where(cnt > 0, hsum / np.maximum(cnt, 1), np.nan).astype(np.float32))
    # 几何补全: 无任何语义标签 且 最低高斯贴地(|minz-路面|<1.5m)的格并入.
    # 修复 DINO 遮挡漏检把路网切碎的问题(实测碎片 255→41, 连续面积×6.5);
    # 有标签格不参与 → 建筑/树冠天然排除, 只召回真正被遮挡的地面.
    minz = np.full(nx * ny, np.inf, dtype=np.float32)
    np.minimum.at(minz, flat, el.astype(np.float32))
    minz = minz.reshape(ny, nx)
    labc = np.bincount(flat[labeled], minlength=nx * ny).reshape(ny, nx)
    occ_raw = np.zeros(nx * ny, dtype=bool)
    if obs_m.any():
        occ_raw[flat[obs_m]] = True
    occ_raw = occ_raw.reshape(ny, nx)
    free = (labc == 0) & ~occ_raw
    walkable = (cnt > 0) | (free & (np.abs(minz - hbase) < 1.5))
    # 可行走面: 开运算去语义孤斑 → 强闭运算桥遮挡缺口
    # (每轮 膨胀×2+腐蚀×1, 6轮净扩 ≈2m/桥接≈4m, 实测连续面积×6.5)
    walkable = _grid_shift(_grid_shift(walkable, "min"), "max")
    for _ in range(6):
        walkable = _grid_shift(_grid_shift(
            _grid_shift(walkable, "max"), "max"), "min")
    walkable = _grid_shift(walkable, "max")
    # 高度图: 基准场 + 有效区平滑(压路面重建噪声)
    hmap = _grid_blur(hbase, walkable)
    # 障碍图: 占用 → 开运算去噪点 → 按玩家半径膨胀
    occ = occ_raw
    occ = _grid_shift(_grid_shift(occ, "min"), "max")
    for _ in range(max(1, int(round(WALK_RADIUS / WALK_RES)))):
        occ = _grid_shift(occ, "max")
    return dict(hmap=hmap, walkable=walkable, occ=occ,
                x0=x0, y0=y0, nx=nx, ny=ny, u=u, v=v, w=w)


def _render_ply_path(ply, orig: bool) -> str:
    """原色模式: 场景从基础 ply 加载(去语义染色), seg 副本仅作物理来源.

    seg3/seg2 副本与基础 ply 点数、点序完全一致, 语义 npz 对齐不受影响."""
    if not orig:
        return str(ply)
    base = re.sub(r"_?seg\d*\.ply$", ".ply", str(ply))
    return base if os.path.isfile(base) else str(ply)


class RoamSession:
    """单会话: 相机状态 + 按键表 + 渲染循环."""

    def __init__(self, scene, rend, intr, W, H, fps, quality, start_c2w=None,
                 traj=None, maps=None, dev="cuda:0"):
        self.scene, self.rend, self.intr = scene, rend, intr
        self.W, self.H, self.fps, self.quality = W, H, fps, quality
        self.dev = dev
        self.orig_colors = False
        # 多地图表: [{name,ply,scene,pts,start,up_world}], scene 懒加载缓存
        self.maps = maps or []
        self.active = 0
        self.cam = CameraState()
        if start_c2w is not None:
            # 数据集第一帧车载视角(真实驾驶机位), 远优于几何中心外推.
            self.cam.set_from_c2w(start_c2w)
        else:
            st = scene.stats()
            c = np.asarray(st["centroid"])
            ext = max(st["extent"]) or 1.0
            self.center = c
            self.cam.pos = c + np.array([0.0, 0.0, -0.8 * ext])
        # 复位用完整 c2w: set_from_c2w 会重新推导 up_world/basis(轴惯例不能丢,
        # 否则 KITTI(-X up) 复位后变回 Y-up 的错乱视角).
        self.initial_c2w = self.cam.c2w()
        self.speed = 3.0
        self.keys = set()
        self.mouse = [0.0, 0.0]
        self.boost = 1.0
        # 轨迹引导移动: 位置沿轨迹参数化推进(默认模式).
        # 旧版"最近点+差分切线+自由移动"在急弯处最近点跳到对面段、切线
        # 反向, W 按住时前进/倒退来回拉锯(鬼打墙). 参数化推进物理上不可能.
        self.traj = traj
        self.move_mode = "traj" if traj is not None else "free"
        self.walk_vz = 0.0  # 步行模式竖直速度(沿 up_world)
        # 载具/任务状态(game 分支): drive=街机驾驶, missions=任务链.
        self.drive_yaw = 0.0   # 车头朝向(在 g[u],g[v] 平面内的角度)
        self.drive_v = 0.0     # 纵向速度 m/s
        self.orbit = 0.0       # 第一视角视向偏航(鼠标扰动后自动回正)
        self.orbit_pitch = 0.0
        self.car_pu = None     # 车辆状态位(与渲染相机解耦)
        self.car_pv = None
        self.missions = None   # {"pu":[...], "pv":[...], "done":int}
        self.mission_flash = 0.0
        # 烘焙意图记忆: 网格后台构建期间按了 V/G, 烘完自动进入对应模式
        self._want_vehicle = False
        self._want_walk = False
        self.traj_right_sign = 1.0
        self.traj_s = 0.0    # 弧长(米, 恒速推进)
        self.traj_lat = 0.0  # 横向偏移(米, 沿切线垂向)
        self.look_yaw = 0.0    # 相对切线的视线偏航(轨迹模式)
        self.look_pitch = 0.0  # 相对水平的视线俯仰(轨迹模式)
        if traj is not None:
            seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
            self.traj_cum = np.concatenate([[0.0], np.cumsum(seg)])
            self.traj_s = float(self.traj_cum[int(
                np.linalg.norm(traj - self.cam.pos, axis=1).argmin())])
            # 定标横向符号: 轨迹起点切线的垂向与该处 c2w 的 right 列对齐.
            t0 = traj[min(2, len(traj) - 1)] - traj[0]
            n = np.linalg.norm(t0)
            if n > 1e-9:
                r0 = np.cross(self.cam.up_world, t0 / n)
                ref = self.initial_c2w[:3, 0]
                self.traj_right_sign = 1.0 if float(r0 @ ref) >= 0 else -1.0
            print("[i] 轨迹引导模式: %d 点, 总长 %.0fm, 横向符号 %+0.f, 起始 s=%.1fm"
                  % (len(traj), self.traj_cum[-1], self.traj_right_sign,
                     self.traj_s), flush=True)

    def reset(self):
        g = self._walk_grids()
        if self.move_mode in ("walk", "drive") and g is not None:
            # 游戏模式: 相机归位到出生锚点再重刷(回出生点, 速度/视角清零)
            self.cam = CameraState()
            self.cam.set_from_c2w(self.initial_c2w)
            self.drive_v = 0.0
            self.orbit = 0.0
            self.orbit_pitch = 0.0
            if self.move_mode == "drive":
                self._drive_spawn(g)
            else:
                self._walk_spawn(g)
            print("[i] R 重置: 回到出生点", flush=True)
            return
        self.cam = CameraState()
        self.cam.set_from_c2w(self.initial_c2w)
        self.look_yaw = 0.0
        self.look_pitch = 0.0
        if self.traj is not None:
            self.traj_s = float(self.traj_cum[int(
                np.linalg.norm(self.traj - self.cam.pos, axis=1).argmin())])
            self.traj_lat = 0.0
        if self.move_mode == "walk":
            g = self._walk_grids()
            if g is not None:
                self._walk_spawn(g)

    def switch_map(self, i: int):
        """切换地图(懒加载+缓存): 换场景/轨迹/起始机位, 回到轨迹模式起点."""
        if not (0 <= i < len(self.maps)) or i == self.active:
            return
        m = self.maps[i]
        if m["scene"] is None:
            rp = _render_ply_path(m["ply"], self.orig_colors)
            print("[i] 加载地图 %s%s ..." % (rp, " (原色)" if rp != str(m["ply"]) else ""),
                  flush=True)
            m["scene"] = gs_scene.load_2dgs_ply(rp, device=self.dev,
                                                verbose=True)
        self.scene = m["scene"]
        self.active = i
        self.sky_bg = None  # 天空底色与轨迹帧一一对应, 换图即失效
        self.traj = m.get("pts")
        self.traj_lat = 0.0
        self.traj_s = 0.0
        self.look_yaw = 0.0
        self.look_pitch = 0.0
        self.move_mode = "traj" if self.traj is not None else "free"
        self._want_vehicle = self._want_walk = False
        self._ensure_walk_built(i)  # 后台预热碰撞网格, 按V/G免等
        if self.traj is not None:
            seg = np.linalg.norm(np.diff(self.traj, axis=0), axis=1)
            self.traj_cum = np.concatenate([[0.0], np.cumsum(seg)])
            if m.get("up_world") is not None:
                self.cam.up_world = m["up_world"]
            if m.get("start") is not None:
                self.cam.set_from_c2w(m["start"])
            # 横向符号定标(同 __init__): 轨迹切线垂向对齐当前 right 列
            t0 = self.traj[min(2, len(self.traj) - 1)] - self.traj[0]
            n = np.linalg.norm(t0)
            if n > 1e-9:
                r0 = np.cross(self.cam.up_world, t0 / n)
                ref = self.cam.basis[:, 0]
                self.traj_right_sign = 1.0 if float(r0 @ ref) >= 0 else -1.0
        print("[i] 切换地图 -> [%d] %s (模式 %s, 轨迹 %s 点)"
              % (i, m["name"], self.move_mode,
                 len(self.traj) if self.traj is not None else 0), flush=True)

    def _traj_interp(self, s: float):
        """弧长 s(米) → (位置, 单位切线). 二分查找 + 线性插值."""
        s = float(np.clip(s, 0.0, self.traj_cum[-1]))
        i0 = int(np.searchsorted(self.traj_cum, s, side="right")) - 1
        i0 = max(0, min(i0, len(self.traj) - 2))
        seg_len = max(self.traj_cum[i0 + 1] - self.traj_cum[i0], 1e-9)
        f = (s - self.traj_cum[i0]) / seg_len
        base = self.traj[i0] * (1.0 - f) + self.traj[i0 + 1] * f
        t = self.traj[i0 + 1] - self.traj[i0]
        n = np.linalg.norm(t)
        return base, (t / n if n > 1e-9 else np.array([0.0, 0.0, 1.0]))

    def _apply_traj_pose(self):
        """按 (traj_s, traj_lat) 设置位置: 沿轨迹插值 + 横向偏移.
        姿态默认沿轨迹切线(水平), 鼠标拖动为相对切线的视线偏移."""
        base, t = self._traj_interp(self.traj_s)
        if abs(self.traj_lat) > 1e-9:
            side = np.cross(self.cam.up_world, t)
            ns = np.linalg.norm(side)
            if ns > 1e-9:
                base = base + side / ns * self.traj_lat * self.traj_right_sign
        self.cam.pos = base
        u = self.cam.up_world
        f = t - (t @ u) * u            # 切线的水平分量
        nf = np.linalg.norm(f)
        f = f / nf if nf > 1e-6 else t / max(np.linalg.norm(t), 1e-9)
        r = np.cross(f, u)             # OpenCV 基: right=f×up
        nr = np.linalg.norm(r)
        if nr < 1e-9:                  # 切线竖直(罕见): 保留原 right
            r = self.cam.basis[:, 0]
        else:
            r = r / nr
        d = np.cross(f, r)
        B = np.column_stack([r, d, f])
        if self.look_yaw:
            B = self.cam._rot(u, self.look_yaw) @ B
        if self.look_pitch:
            B = self.cam._rot(B[:, 0], self.look_pitch) @ B
        self.cam.basis = B

    def resync_traj(self):
        """free 模式游走后切回 traj: 用最近点重新校准弧长."""
        self.traj_s = float(self.traj_cum[int(
            np.linalg.norm(self.traj - self.cam.pos, axis=1).argmin())])
        self.traj_lat = 0.0
        self.look_yaw = 0.0
        self.look_pitch = 0.0

    def handle(self, msg: dict):
        t = msg.get("t")
        if t == "kd":
            self.keys.add(msg["k"])
            if msg["k"] == "c" and self.move_mode == "traj":
                self.look_yaw = 0.0
                self.look_pitch = 0.0
                print("[i] 视线回正(沿轨迹切线)", flush=True)
            elif msg["k"] == "g":
                if self.move_mode == "walk":
                    self.move_mode = "traj" if self.traj is not None else "free"
                    if self.move_mode == "traj":
                        self.resync_traj()
                    self._want_walk = False
                    print("[i] 移动模式 -> %s" % self.move_mode, flush=True)
                else:
                    g = self._walk_grids()
                    if g is not None:
                        self.move_mode = "walk"
                        self._walk_spawn(g)
                        print("[i] 移动模式 -> walk (GTA 步行: WASD+空格跳)", flush=True)
                    else:
                        self._want_walk = True
                        print("[i] 碰撞体构建中, 就绪后自动进入步行", flush=True)
            elif msg["k"] == "v":
                if self.move_mode == "drive":
                    self.move_mode = "traj" if self.traj is not None else "free"
                    if self.move_mode == "traj":
                        self.resync_traj()
                    self._want_vehicle = False
                    print("[i] 移动模式 -> %s (下车)" % self.move_mode, flush=True)
                else:
                    g = self._walk_grids()
                    if g is not None:
                        self.move_mode = "drive"
                        self._drive_spawn(g)
                        print("[i] 移动模式 -> drive (W油门 S刹车/倒车 A/D转向 空格手刹)", flush=True)
                    else:
                        self._want_vehicle = True
                        self._want_walk = False
                        print("[i] 碰撞体构建中, 就绪后自动上车", flush=True)
        elif t == "ku":
            self.keys.discard(msg["k"])
        elif t == "mouse":
            sens = math.radians(msg.get("sens", 0.0025))
            dx, dy = msg.get("dx", 0.0), msg.get("dy", 0.0)
            # 按住 X/Y/Z + 拖动 = 绕对应世界轴旋转视角(0.25°/px)
            for i, k in enumerate("xyz"):
                if k in self.keys:
                    self.cam.rotate_axis(i, math.radians(0.25) * (dx + dy))
                    return
            self.mouse[0] += dx * sens
            self.mouse[1] += dy * sens
        elif t == "wheel":
            self.speed = float(np.clip(self.speed * (1.2 ** msg.get("dy", 0)), 0.2, 20.0))
        elif t == "reset":
            self.reset()
        elif t == "boost":
            self.boost = msg.get("v", 1.0)
        elif t == "mode":
            if self.traj is not None:
                self.move_mode = "free" if self.move_mode == "traj" else "traj"
                if self.move_mode == "traj":
                    self.resync_traj()
                print("[i] 移动模式 -> %s" % self.move_mode, flush=True)
        elif t == "map":
            self.switch_map(int(msg.get("i", 0)))

    def step(self, dt: float):
        if self.move_mode == "traj":
            # 鼠标 = 相对切线的视线偏移(位置由轨迹参数化, 不用鼠标改绝对姿态)
            self.look_yaw += self.mouse[0]
            self.look_pitch = float(np.clip(self.look_pitch - self.mouse[1], -1.4, 1.4))
        else:
            self.cam.look(self.mouse[0], -self.mouse[1])
        self.mouse = [0.0, 0.0]
        # 轨迹模式: W/S 沿轨迹弧长恒速推进; A/D 绕竖直轴左右转头
        # (骑车转弯, 复用 look_yaw 机制, C 键回正); 视角默认沿切线.
        if self.move_mode == "traj":
            ds = self.speed * self.boost * dt
            if "w" in self.keys:
                self.traj_s += ds
            if "s" in self.keys:
                self.traj_s -= ds
            yaw_rate = min(1.2 * self.boost, 3.0)  # rad/s, Shift 加速转向
            if "a" in self.keys or "j" in self.keys:
                self.look_yaw += yaw_rate * dt
            if "d" in self.keys or "l" in self.keys:
                self.look_yaw -= yaw_rate * dt
            self.traj_s = float(np.clip(self.traj_s, 0.0, self.traj_cum[-1]))
            if self.traj_s >= self.traj_cum[-1] - 1e-6 and "w" in self.keys:
                self.traj_s = 0.0  # 到达终点后循环回起点, 按住W可持续巡游
            self.traj_lat = float(np.clip(self.traj_lat, -5.0, 5.0))
            self._apply_traj_pose()
        elif self.move_mode == "walk":
            self._step_walk(dt)
        elif self.move_mode == "drive":
            self._step_drive(dt)
        else:
            # 自由模式: J/L 绕世界竖直轴旋转视角(与轨迹模式同一手感)
            yaw_rate = min(1.2 * self.boost, 3.0)
            ang = 0.0
            if "j" in self.keys:
                ang += yaw_rate * dt
            if "l" in self.keys:
                ang -= yaw_rate * dt
            if ang:
                self.cam.basis = self.cam._rot(self.cam.up_world, ang) @ self.cam.basis
            f = self.cam.forward()
            r = self.cam.right()
            mv = np.zeros(3)
            if "w" in self.keys: mv += f
            if "s" in self.keys: mv -= f
            if "d" in self.keys: mv += r
            if "a" in self.keys: mv -= r
            if "e" in self.keys: mv += self.cam.up_world
            if "q" in self.keys: mv -= self.cam.up_world
            self.cam.move(mv, self.speed * self.boost * dt)

    # ------------------------------------------------------------------
    # 步行模式(GTA): 语义网格物理. 网格懒构建并缓存在 maps[i]["walk"].
    # ------------------------------------------------------------------
    def _walk_grids(self):
        """当前地图步行网格(后台线程构建, 不阻塞事件循环); 未就绪返回 None."""
        m = self.maps[self.active]
        if "walk" not in m:
            self._ensure_walk_built(self.active)
        return m.get("walk")

    def _ensure_walk_built(self, i: int):
        """为地图 i 启动后台烘焙线程(幂等); 完成时按意图自动上车/步行."""
        m = self.maps[i]
        if m.get("walk") is not None or m.get("baking"):
            return
        if not Path(str(m["ply"]).replace(".ply", "_seg.npz")).exists():
            print("[!] %s 无语义 npz, 步行/驾驶不可用" % m["name"], flush=True)
            m["walk"] = None
            return
        m["baking"] = True

        def work():
            try:
                t0 = time.time()
                d = np.load(Path(str(m["ply"]).replace(".ply", "_seg.npz")))
                xyz = m["scene"].xyz.detach().cpu().numpy().astype(np.float64)
                g = build_walk_grids(xyz, d["cls"], d["labeled"],
                                     self.cam.up_world)
                if g is not None:
                    mini, morg, msc = self._bake_minimap(g, m.get("pts"))
                    # missions 仅当该图仍为当前活跃图时才接管会话状态
                    if self.active == i:
                        self._gen_missions(g)
                    m["mini"] = mini
                    m["mini_org"] = morg
                    m["mini_scale"] = msc
                    m["walk"] = g
                    print("[i] %s 步行网格 %dx%d(%.2fm): 可行走 %.1f%%, "
                          "障碍 %.1f%%, 用时 %.1fs"
                          % (m["name"], g["nx"], g["ny"], WALK_RES,
                             100.0 * float(g["walkable"].mean()),
                             100.0 * float(g["occ"].mean()),
                             time.time() - t0), flush=True)
            except Exception as exc:
                print("[!] %s 烘焙失败 %r" % (m["name"], exc), flush=True)
            finally:
                m["baking"] = False
            # 烘完按意图进入模式(仅当前活跃图)
            if self.active == i and self.maps[i].get("walk") is not None:
                if self._want_vehicle and self.move_mode not in ("walk", "drive"):
                    self.move_mode = "drive"
                    self._drive_spawn(self.maps[i]["walk"])
                    print("[i] 碰撞体就绪, 自动上车", flush=True)
                elif self._want_walk and self.move_mode != "walk":
                    self.move_mode = "walk"
                    self._walk_spawn(self.maps[i]["walk"])
                    print("[i] 碰撞体就绪, 自动步行", flush=True)
                self._want_vehicle = self._want_walk = False

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _walk_cell(g, pu, pv):
        ix = int((pu - g["x0"]) / WALK_RES)
        iy = int((pv - g["y0"]) / WALK_RES)
        if not (0 <= ix < g["nx"] and 0 <= iy < g["ny"]):
            return -1, -1
        return ix, iy

    def _walk_passable(self, g, pu, pv):
        """可行走格 且 非障碍格; 出界/路沿外 = 空气墙."""
        ix, iy = self._walk_cell(g, pu, pv)
        if ix < 0:
            return False
        return bool(g["walkable"][iy, ix]) and not bool(g["occ"][iy, ix])

    @staticmethod
    def _walk_ground(g, pu, pv):
        """双线性插值地面高程(沿 up_world); 越界按边缘钳制."""
        fx = (pu - g["x0"]) / WALK_RES - 0.5
        fy = (pv - g["y0"]) / WALK_RES - 0.5
        ix, iy = int(math.floor(fx)), int(math.floor(fy))
        tx, ty = fx - ix, fy - iy
        h, nx, ny = g["hmap"], g["nx"], g["ny"]

        def s(y, x):
            return h[min(max(y, 0), ny - 1), min(max(x, 0), nx - 1)]
        val = (s(iy, ix) * (1 - tx) * (1 - ty) + s(iy, ix + 1) * tx * (1 - ty)
               + s(iy + 1, ix) * (1 - tx) * ty + s(iy + 1, ix + 1) * tx * ty)
        return float(val)

    def _walk_spawn(self, g):
        """落到最近可行走格(眼位 = 地面高程 + 眼高)."""
        u, v, w = g["u"], g["v"], g["w"]
        pu, pv = float(self.cam.pos @ u), float(self.cam.pos @ v)
        ix, iy = self._walk_cell(g, pu, pv)
        if not (0 <= ix < g["nx"] and 0 <= iy < g["ny"]
                and g["walkable"][iy, ix]):
            cx = (pu - g["x0"]) / WALK_RES
            cy = (pv - g["y0"]) / WALK_RES
            idx = np.flatnonzero(g["walkable"])
            if idx.size > 500_000:  # 大图抽样最近邻(0.35m 网格足够)
                idx = idx[np.random.default_rng(0).choice(
                    idx.size, 500_000, replace=False)]
            cy2, cx2 = np.unravel_index(idx, g["walkable"].shape)
            j = int(np.argmin((cx2 - cx) ** 2 + (cy2 - cy) ** 2))
            iy, ix = int(cy2[j]), int(cx2[j])
        pu = g["x0"] + (ix + 0.5) * WALK_RES
        pv = g["y0"] + (iy + 0.5) * WALK_RES
        ez = self._walk_ground(g, pu, pv) + WALK_EYE
        self.cam.pos = pu * u + pv * v + ez * w
        self.walk_vz = 0.0

    def _step_walk(self, dt: float):
        """GTA 步行: 视线自由, WASD 水平走(逐轴碰撞=沿墙滑动),
        重力+空格跳, 路沿即空气墙, 眼位锁定地面高程+眼高."""
        g = self._walk_grids()
        if g is None:  # 无标签图退化
            self.move_mode = "traj" if self.traj is not None else "free"
            return
        dt = min(dt, 0.1)  # 卡顿后 dt 尖峰防穿墙
        self.cam.look(self.mouse[0], -self.mouse[1])
        self.mouse = [0.0, 0.0]
        u, v, w = g["u"], g["v"], g["w"]
        f = self.cam.forward()
        f = f - w * float(f @ w)
        r = self.cam.right()
        r = r - w * float(r @ w)
        fn, rn = float(np.linalg.norm(f)), float(np.linalg.norm(r))
        mv = np.zeros(3)
        if "w" in self.keys and fn > 1e-6:
            mv += f / fn
        if "s" in self.keys and fn > 1e-6:
            mv -= f / fn
        if "d" in self.keys and rn > 1e-6:
            mv += r / rn
        if "a" in self.keys and rn > 1e-6:
            mv -= r / rn
        spd = min(self.speed, 3.5) * (2.2 if "shift" in self.keys else 1.0)
        pu, pv = float(self.cam.pos @ u), float(self.cam.pos @ v)
        du = float(mv @ u) * spd * dt
        dv = float(mv @ v) * spd * dt
        if self._walk_passable(g, pu + du, pv + dv):
            pu += du
            pv += dv
        elif du and self._walk_passable(g, pu + du, pv):
            pu += du  # 逐轴滑动: 贴墙前行不卡死
        elif dv and self._walk_passable(g, pu, pv + dv):
            pv += dv
        if " " in self.keys and self.walk_vz == 0.0:
            self.walk_vz = WALK_JUMP
        self.walk_vz -= WALK_GRAV * dt
        ez = float(self.cam.pos @ w) + self.walk_vz * dt
        ground = self._walk_ground(g, pu, pv) + WALK_EYE
        if ez <= ground:
            ez, self.walk_vz = ground, 0.0
        self.cam.pos = pu * u + pv * v + ez * w
        self._check_mission(g, pu, pv, MISSION_R_WALK)

    # ------------------------------------------------------------------
    # 载具驾驶(GTA): 街机车 physics, 复用步行网格.
    # ------------------------------------------------------------------
    def _drive_spawn(self, g):
        """把车放到最近可行走格, 车头沿当前视线水平方向."""
        u, v = g["u"], g["v"]
        pu, pv = float(self.cam.pos @ u), float(self.cam.pos @ v)
        ix, iy = self._walk_cell(g, pu, pv)
        if not (0 <= ix < g["nx"] and 0 <= iy < g["ny"]
                and g["walkable"][iy, ix] and not g["occ"][iy, ix]):
            cx = (pu - g["x0"]) / WALK_RES
            cy = (pv - g["y0"]) / WALK_RES
            idx = np.flatnonzero(g["walkable"] & ~g["occ"])
            if idx.size > 500_000:
                idx = idx[np.random.default_rng(0).choice(
                    idx.size, 500_000, replace=False)]
            cy2, cx2 = np.unravel_index(idx, g["walkable"].shape)
            j = int(np.argmin((cx2 - cx) ** 2 + (cy2 - cy) ** 2))
            iy, ix = int(cy2[j]), int(cx2[j])
        pu = g["x0"] + (ix + 0.5) * WALK_RES
        pv = g["y0"] + (iy + 0.5) * WALK_RES
        f = self.cam.forward()
        fu, fv = float(f @ u), float(f @ v)
        nf = math.hypot(fu, fv)
        self.drive_yaw = math.atan2(fv / max(nf, 1e-9), fu / max(nf, 1e-9))
        self.drive_v = 0.0
        self.orbit = 0.0
        self._place_car(g, pu, pv)
        self._snap_hood(g, pu, pv)

    def _place_car(self, g, pu, pv):
        """记录车辆状态位(任务/小地图/物理用), 渲染相机由 _snap_hood 摆放."""
        self.car_pu, self.car_pv = float(pu), float(pv)

    def _snap_hood(self, g, pu, pv):
        """驾驶第一视角: 引擎盖上方前视(贴近训练分布的贴地前视机位)."""
        u, v, w = g["u"], g["v"], g["w"]
        yaw = self.drive_yaw + self.orbit
        pitch = float(np.clip(self.orbit_pitch, -0.45, 0.45))
        fu, fv = math.cos(self.drive_yaw), math.sin(self.drive_yaw)
        cam_pu = pu + fu * HOOD_DIST
        cam_pv = pv + fv * HOOD_DIST
        ez = self._walk_ground(g, cam_pu, cam_pv) + HOOD_H
        self.cam.pos = cam_pu * u + cam_pv * v + ez * w
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        f = cp * cy * u + cp * sy * v + sp * w
        r = np.cross(f, w)
        nr = float(np.linalg.norm(r))
        r = r / nr if nr > 1e-9 else np.cross(f, u)
        d = np.cross(f, r)
        self.cam.basis = np.column_stack([r, d, f])

    def _step_drive(self, dt: float):
        g = self._walk_grids()
        if g is None:
            self.move_mode = "traj" if self.traj is not None else "free"
            return
        dt = min(dt, 0.1)
        u, v, w = g["u"], g["v"], g["w"]
        # --- 鼠标扰动视角, 无输入时自动回正前视 ---
        self.orbit += self.mouse[0]
        self.orbit_pitch = float(np.clip(
            self.orbit_pitch - self.mouse[1], -0.45, 0.45))
        self.mouse = [0.0, 0.0]
        if abs(self.orbit) > 1e-4:
            self.orbit *= math.exp(-2.2 * dt)
        if abs(self.orbit_pitch) > 1e-4:
            self.orbit_pitch *= math.exp(-2.2 * dt)
        # --- 纵向: 油门/刹车/倒车/手刹 ---
        vmax = DRIVE_MAX_TURBO if self.boost > 1.0 else DRIVE_MAX
        if " " in self.keys:
            self.drive_v -= math.copysign(
                DRIVE_HANDBRK * dt, self.drive_v) if abs(self.drive_v) > 0.2 else self.drive_v
        elif "w" in self.keys:
            self.drive_v += (DRIVE_ACC if self.drive_v >= 0 else DRIVE_ACC * 2.2) * dt
        elif "s" in self.keys:
            if self.drive_v > 0.3:
                self.drive_v -= DRIVE_BRK * dt
            else:
                self.drive_v -= DRIVE_ACC * 0.55 * dt
        else:
            self.drive_v -= self.drive_v * DRIVE_DRAG * dt
            if abs(self.drive_v) < 0.12:
                self.drive_v = 0.0
        self.drive_v = float(np.clip(self.drive_v, DRIVE_REV, vmax))
        # --- 转向: 自行车模型, 速度相关, 高速限角 ---
        steer = 0.0
        if "a" in self.keys:
            steer += 1.0
        if "d" in self.keys:
            steer -= 1.0
        yaw_rate = (self.drive_v / DRIVE_WB) * math.tan(steer * DRIVE_STEER)
        yaw_rate = float(np.clip(yaw_rate, -1.7, 1.7))
        self.drive_yaw += yaw_rate * dt
        # --- 平移 + 碰撞(3 采样点: 中心+左右翼, 车宽≈1.5m) ---
        cu, cv = math.cos(self.drive_yaw), math.sin(self.drive_yaw)
        if self.car_pu is None:
            self._drive_spawn(g)
            return
        pu, pv = self.car_pu, self.car_pv
        nu, nv = pu + cu * self.drive_v * dt, pv + cv * self.drive_v * dt
        lat_u, lat_v = -cv, cu
        probes = [(0.0, 0.0), (0.75, 0.0), (-0.75, 0.0)]

        def hit(du, dv):
            return not self._walk_passable(g, nu + du, nv + dv)
        if not any(hit(lu * lat_u, lv * lat_v) for lu, lv in probes):
            pu, pv = nu, nv
        elif self._walk_passable(g, nu, nv):
            pu, pv = nu, nv  # 中心可过(仅翼子板刮擦): 通过
        else:
            self.drive_v *= -0.18  # 迎面撞墙: 微反弹停车
        # 硬边界+数值兜底: 出格=空气墙, NaN 即重刷
        pu = float(np.clip(pu, g["x0"] + 1.0,
                           g["x0"] + (g["nx"] - 1) * WALK_RES - 1.0))
        pv = float(np.clip(pv, g["y0"] + 1.0,
                           g["y0"] + (g["ny"] - 1) * WALK_RES - 1.0))
        if not (math.isfinite(pu) and math.isfinite(pv)
                and math.isfinite(self.drive_yaw)):
            self._drive_spawn(g)
            return
        self._place_car(g, pu, pv)
        self._snap_hood(g, pu, pv)
        self._check_mission(g, pu, pv, MISSION_R_DRIVE)

    # ------------------------------------------------------------------
    # 任务链 + 小地图 + 游戏状态广播
    # ------------------------------------------------------------------
    def _gen_missions(self, g):
        """可行走格里最远点采样 MISSION_N 个任务点(近轨迹优先)."""
        idx = np.flatnonzero(g["walkable"] & ~g["occ"])
        if idx.size < 100:
            self.missions = None
            return
        if idx.size > 200_000:
            idx = idx[np.random.default_rng(1).choice(
                idx.size, 200_000, replace=False)]
        cy, cx = np.unravel_index(idx, g["walkable"].shape)
        pu = g["x0"] + (cx + 0.5) * WALK_RES
        pv = g["y0"] + (cy + 0.5) * WALK_RES
        # 起始点取轨迹最近格(有轨迹时), 否则随机
        if self.traj is not None and len(self.traj):
            tpu = self.traj @ g["u"]
            tpv = self.traj @ g["v"]
            d2m = ((pu[:, None] - tpu[None, ::40]) ** 2
                   + (pv[:, None] - tpv[None, ::40]) ** 2)
            r, _ = np.unravel_index(int(np.argmin(d2m)), d2m.shape)
            j = int(r)
        else:
            j = int(np.random.default_rng(2).integers(idx.size))
        # 连通域过滤: 任务点必须与出生锚点同一连通片, 否则直线飞不过空气墙
        try:
            from scipy.ndimage import label as _cc
            lab, _ = _cc(g["walkable"] & ~g["occ"])
            keep = lab[cy, cx] == lab[cy[j], cx[j]]
            if keep.sum() >= MISSION_N * 100:
                pu, pv = pu[keep], pv[keep]
                j = int(keep[:j].sum())
        except ImportError:
            print("[!] 无 scipy, 任务点不做连通性过滤", flush=True)
        sel = [j]
        d2 = (pu - pu[j]) ** 2 + (pv - pv[j]) ** 2
        min_sep = 60.0 ** 2
        while len(sel) < MISSION_N:
            far = int(np.argmax(d2))
            if d2[far] < min_sep:
                break
            sel.append(far)
            d2 = np.minimum(d2, (pu - pu[far]) ** 2 + (pv - pv[far]) ** 2)
        self.missions = {"pu": [float(pu[k]) for k in sel],
                         "pv": [float(pv[k]) for k in sel],
                         "done": 0}

    def _check_mission(self, g, pu, pv, radius):
        m = self.missions
        if m is None or m["done"] >= len(m["pu"]):
            return
        du = pu - m["pu"][m["done"]]
        dv = pv - m["pv"][m["done"]]
        if du * du + dv * dv < radius * radius:
            m["done"] += 1
            self.mission_flash = time.time()
            if m["done"] >= len(m["pu"]):
                print("[i] 任务链完成! 生成新任务链", flush=True)
                self._gen_missions(g)
            else:
                print("[i] 任务点 %d/%d 完成" % (m["done"], len(m["pu"])),
                      flush=True)

    def _bake_minimap(self, g, traj):
        """GTA 风格俯视小地图: 路=亮灰 障碍=深灰 轨迹=黄线.

        裁剪到路网外接框(+40m 边距): 高速/田野大图不再满屏黑;
        返回 (png, 裁剪原点世界坐标, 相对网格的最终缩放)."""
        m = g["walkable"] | g["occ"]
        ys, xs = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
        if ys.size == 0:
            return None, None, 1.0
        pad = int(40.0 / WALK_RES)
        y_lo, y_hi = max(0, int(ys[0]) - pad), min(g["ny"], int(ys[-1]) + 1 + pad)
        x_lo, x_hi = max(0, int(xs[0]) - pad), min(g["nx"], int(xs[-1]) + 1 + pad)
        img = np.full((y_hi - y_lo, x_hi - x_lo, 3), (30, 32, 38), np.uint8)
        img[g["walkable"][y_lo:y_hi, x_lo:x_hi]] = (198, 200, 204)
        img[g["occ"][y_lo:y_hi, x_lo:x_hi]] = (68, 66, 64)
        scale = min(1.0, 1024.0 / max(y_hi - y_lo, x_hi - x_lo))
        if scale < 1.0:
            img = cv2.resize(img, (max(1, int((x_hi - x_lo) * scale)),
                                   max(1, int((y_hi - y_lo) * scale))),
                             interpolation=cv2.INTER_AREA)
        # 降采样会把 0.35m 路格缩没: 沿路缘补一圈暗灰肩带保持可见
        road = (img.max(axis=2) > 140).astype(np.uint8)
        ring = cv2.dilate(road, np.ones((3, 3), np.uint8)) - road
        img[ring > 0] = (110, 112, 118)
        if traj is not None and len(traj):
            tu = ((traj @ g["u"]) - (g["x0"] + x_lo * WALK_RES)) \
                / WALK_RES * scale
            tv = ((traj @ g["v"]) - (g["y0"] + y_lo * WALK_RES)) \
                / WALK_RES * scale
            pts = np.stack([tu, tv], 1).astype(np.int32)
            ok = ((pts[:, 0] >= 0) & (pts[:, 0] < img.shape[1])
                  & (pts[:, 1] >= 0) & (pts[:, 1] < img.shape[0]))
            seg = np.concatenate([pts[:-1], pts[1:]], 1).reshape(-1, 2, 2)
            good = ok[:-1] & ok[1:]
            if good.any():
                cv2.polylines(img, seg[good], False, (40, 216, 255), 2,
                              cv2.LINE_AA)
        # 垂直翻转: 行号改为 v 向上, 成为正视俯视图(否则箭头转向与实际相反)
        img = cv2.flip(img, 0)
        ok, buf = cv2.imencode(".png", img)
        png = buf.tobytes() if ok else None
        org = (g["x0"] + x_lo * WALK_RES, g["y0"] + y_lo * WALK_RES)
        return png, org, scale

    def game_state(self):
        """周期广播的游戏状态(客户端画小地图/HUD)."""
        st = {"t": "state", "mode": self.move_mode}
        m = self.maps[self.active]
        st["ready"] = m.get("walk") is not None
        st["baking"] = bool(m.get("baking"))
        if self.move_mode == "drive":
            st["kmh"] = abs(self.drive_v) * 3.6
        g = m.get("walk")
        if self.move_mode in ("walk", "drive") and g is not None:
            if self.move_mode == "drive" and self.car_pu is not None:
                pu, pv = self.car_pu, self.car_pv
                st["yaw"] = self.drive_yaw
            else:
                pu, pv = float(self.cam.pos @ g["u"]), float(self.cam.pos @ g["v"])
                f = self.cam.forward()
                st["yaw"] = math.atan2(float(f @ g["v"]), float(f @ g["u"]))
            st["pos"] = [pu, pv]
            if m.get("mini_org") is not None:
                st["mmap"] = {"x0": m["mini_org"][0], "y0": m["mini_org"][1],
                              "res": WALK_RES, "scale": m["mini_scale"],
                              "flip": 1}
            else:
                st["mmap"] = {"x0": g["x0"], "y0": g["y0"], "res": WALK_RES,
                              "scale": min(1.0, 1024.0 / max(g["nx"], g["ny"])),
                              "flip": 0}
            if self.missions is not None:
                st["mission"] = {"done": self.missions["done"],
                                 "total": len(self.missions["pu"])}
                if self.missions["done"] < len(self.missions["pu"]):
                    st["wp"] = [self.missions["pu"][self.missions["done"]],
                                self.missions["pv"][self.missions["done"]]]
            st["flash"] = time.time() - self.mission_flash < 2.0
            st["mini"] = 1 if m.get("mini") else 0
        return st

    def _draw_traj(self, img):
        """把相机轨迹投影到画面(绿色折线+最近点标记), 提供移动指引.

        轨迹点与相机同高(车走过自己的足迹), 直接投影会缩成灭点附近的
        ~10px 小横线不可见 —— 按固定离地高度(1.6m)下移贴地. 不用全局中位
        数: 路线有坡道, 中位数差会在下坡段把指引线抬到地平线之上("飞天").
        """
        if self.traj is None:
            return img
        up = self.cam.up_world
        pts_w = self.traj - up * 1.6
        c2w = self.cam.c2w()
        w2c = np.linalg.inv(c2w)
        ph = np.hstack([pts_w, np.ones((len(pts_w), 1))])
        pc = (ph @ w2c.T)[:, :3]
        z = pc[:, 2]
        ok = z > 0.5
        if ok.sum() < 2:
            return img
        uv = np.stack([self.intr.fx * pc[:, 0] / np.maximum(z, 1e-6) + self.intr.cx,
                       self.intr.fy * pc[:, 1] / np.maximum(z, 1e-6) + self.intr.cy], 1)
        uv[~ok] = -1  # 无效点隔离
        pts = uv.astype(np.int32)
        vis = img.astype(np.uint8).copy()
        # 只连相邻两帧都可见的线段; seg 每项为 (2点) 独立线段
        # (不可 reshape(-1,1,2): 会拆成单点"折线", polylines 对单点不画)
        seg = np.concatenate([pts[:-1], pts[1:]], 1).reshape(-1, 2, 2)
        good = ok[:-1] & ok[1:]
        if good.any():
            cv2.polylines(vis, seg[good], False, (0, 230, 0), 3, cv2.LINE_AA)
        i = (int(np.searchsorted(self.traj_cum, self.traj_s, side="right")) - 1
             if self.move_mode == "traj"
             else int(np.linalg.norm(self.traj - self.cam.pos, axis=1).argmin()))
        if ok[i]:
            cv2.circle(vis, tuple(pts[i]), 5, (255, 220, 60), -1)
            cv2.circle(vis, tuple(pts[i]), 7, (0, 230, 0), 2)
        return vis

    def _draw_mission(self, img):
        """任务信标: 当前目标点投到画面画黄色光柱+脉冲圆(所见即所往)."""
        m = self.maps[self.active]
        g = m.get("walk")
        if (self.move_mode not in ("walk", "drive") or g is None
                or self.missions is None
                or self.missions["done"] >= len(self.missions["pu"])):
            return img
        k = self.missions["done"]
        pu, pv = float(self.missions["pu"][k]), float(self.missions["pv"][k])
        ez = self._walk_ground(g, pu, pv)
        pts_w = np.stack([
            pu * g["u"] + pv * g["v"] + (ez + 0.4) * g["w"],
            pu * g["u"] + pv * g["v"] + (ez + 7.0) * g["w"]])
        w2c = np.linalg.inv(self.cam.c2w())
        pc = (np.hstack([pts_w, np.ones((2, 1))]) @ w2c.T)[:, :3]
        z = pc[:, 2]
        if not (z > 0.5).all():
            return img
        uv = np.stack([self.intr.fx * pc[:, 0] / z + self.intr.cx,
                       self.intr.fy * pc[:, 1] / z + self.intr.cy], 1)
        H, W = img.shape[:2]
        if not ((uv[:, 0] > -60) & (uv[:, 0] < W + 60)
                & (uv[:, 1] > -60) & (uv[:, 1] < H + 60)).all():
            return img
        vis = img.astype(np.uint8).copy()
        p0, p1 = tuple(uv[0].astype(int)), tuple(uv[1].astype(int))
        cv2.line(vis, p0, p1, (255, 213, 74), 3, cv2.LINE_AA)
        pul = 9 + int(4 * math.sin(time.time() * 5.0))
        cv2.circle(vis, p0, pul + 6, (255, 213, 74), 2, cv2.LINE_AA)
        cv2.circle(vis, p0, pul - 3, (255, 213, 74), -1, cv2.LINE_AA)
        return vis

    def frame_jpeg(self) -> bytes:
        bg = (0.05, 0.05, 0.08)
        if getattr(self, "sky_bg", None) is not None and self.traj is not None:
            i = int(np.linalg.norm(self.traj - self.cam.pos, axis=1).argmin())
            bg = tuple(float(c) for c in self.sky_bg[i])
        img = self.rend.render(self.scene, self.cam.c2w(), self.intr, bg=bg)
        img = self._draw_traj(img)
        img = self._draw_mission(img)
        ok, buf = cv2.imencode(".jpg", img[:, :, ::-1],
                               [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        return buf.tobytes() if ok else b""


CLIENTS = set()


async def render_loop(sess: RoamSession):
    """单实例渲染循环: 渲染一次广播给所有客户端.

    旧版每连接起一个循环并同时 step 同一相机(状态竞争/双倍移动), 且慢
    客户端的 TCP 背压会 await ws.send 卡住整个循环 → 帧率骤降(2fps)、
    移动失效("走不动/鬼打墙"). 现在: 无客户端时空转省 GPU; 广播对慢
    客户端 wait_for 超时直接丢帧, 永不拖慢渲染.
    """
    interval = 1.0 / sess.fps
    n = 0
    while True:
        if not CLIENTS:
            await asyncio.sleep(0.1)
            continue
        t0 = time.perf_counter()
        sess.step(interval)
        try:
            jpeg = sess.frame_jpeg()
        except Exception as exc:
            print("[!] 帧渲染异常(已跳过) %r" % exc, flush=True)
            jpeg = b""
        n += 1
        if n % 120 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()  # 释放光栅器bucket缓存, 防止显存无界增长
        if n % 24 == 0:
            print("[i] cam pos %s spd %.2f keys=%s mode=%s"
                  % (np.round(sess.cam.pos, 2), sess.speed,
                     sorted(sess.keys), sess.move_mode), flush=True)
        if n % 6 == 0:
            state = json.dumps(sess.game_state())
            for ws in list(CLIENTS):
                try:
                    await asyncio.wait_for(ws.send(state), timeout=0.05)
                except Exception:
                    pass
        if jpeg:
            dead = []
            for ws in list(CLIENTS):
                try:
                    await asyncio.wait_for(ws.send(jpeg), timeout=0.1)
                except (asyncio.TimeoutError, Exception):
                    dead.append(ws)
            for ws in dead:
                CLIENTS.discard(ws)
        spent = time.perf_counter() - t0
        await asyncio.sleep(max(0.0, interval - spent))


def maps_state() -> dict:
    return {"t": "maps",
            "names": [m["name"] for m in SESS.maps] if SESS.maps else [],
            "labels": [m.get("label") for m in SESS.maps] if SESS.maps else [],
            "active": SESS.active}


async def handler(ws):
    print("[ws] 客户端接入", flush=True)
    CLIENTS.add(ws)
    try:
        if SESS.maps:
            await ws.send(json.dumps(maps_state()))
        async for raw in ws:
            if isinstance(raw, str):
                try:
                    msg = json.loads(raw)
                    SESS.handle(msg)
                    if msg.get("t") == "map":
                        await ws.send(json.dumps(maps_state()))
                except Exception as exc:
                    print("[ws] 消息错误 %r" % exc, flush=True)
    except websockets.ConnectionClosed:
        pass
    finally:
        CLIENTS.discard(ws)
        print("[ws] 客户端断开", flush=True)


async def http_handler(conn, req):
    """websockets 进程内 HTTP: 仅纯 HTTP 请求返回首页;
    带 Upgrade 头的 WebSocket 握手必须放行(返回 None), 否则连不上."""
    is_ws = (req.headers.get("Upgrade", "") or "").lower() == "websocket"
    if not is_ws and req.path in ("/", "/index.html"):
        from websockets.datastructures import Headers
        body = INDEX_HTML.encode()
        return websockets.http11.Response(
            200, "OK", Headers([("Content-Type", "text/html; charset=utf-8"),
                                ("Content-Length", str(len(body)))]), body)
    if not is_ws and req.path == "/mini":
        from websockets.datastructures import Headers
        if SESS is not None and SESS.maps:
            png = SESS.maps[SESS.active].get("mini")
            if png:
                return websockets.http11.Response(
                    200, "OK", Headers([("Content-Type", "image/png"),
                                        ("Content-Length", str(len(png)))]),
                    png)
        return websockets.http11.Response(
            404, "Not Found", Headers([("Content-Length", "0")]), b"")
    return None


SESS = None


async def main():
    global SESS
    ap = argparse.ArgumentParser(prog="gs-roam-web")
    ap.add_argument("--ply", required=True, nargs="+",
                    help="2DGS ply 列表(多地图可切换); 轨迹约定为同目录 "
                         "<ply名>_traj_c2w/ 目录")
    ap.add_argument("--label", nargs="+", default=None,
                    help="地图方法标注(显示在序号左侧): 给 1 个则应用到全部, "
                         "给多个则与 --ply 一一对应(按 ply 原始顺序)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--width", type=int, default=1241)
    ap.add_argument("--height", type=int, default=376)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--max-gaussians", type=int, default=None,
                    help="超过该高斯数时随机下采样(大场景提速)")
    ap.add_argument("--orig-colors", action="store_true",
                    help="渲染用基础ply原色(去语义染色), 语义仅用于物理")
    ap.add_argument("--fx", type=float, default=None,
                    help="相机焦距(默认718.856, KITTI raw cam2)")
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--start-c2w", default=None,
                    help="初始机位 c2w 4x4 txt(如数据集第一帧 droid_c2w/xxx.txt)")
    ap.add_argument("--traj", default=None,
                    help="相机轨迹目录(droid_c2w/*.txt), 启用轨迹引导移动(默认模式)")
    ap.add_argument("--sky-bg", default=None,
                    help="逐帧天空底色 npy (N,3), 与轨迹帧一一对应")
    args = ap.parse_args()

    import torch
    dev = args.device if torch.cuda.is_available() else "cpu"
    # 多地图: 每个 ply 配同目录 <ply名>_traj_c2w/ 轨迹目录(若存在)
    maps = []
    import re
    labels = args.label
    if labels and len(labels) == 1 and len(args.ply) > 1:
        labels = labels * len(args.ply)
    if labels and len(labels) != len(args.ply):
        print("[w] --label 数量与 --ply 不一致, 忽略标签", flush=True)
        labels = None
    def _natkey(s):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", Path(s).stem)]
    for p, lb in sorted(zip(args.ply, labels or [None]*len(args.ply)),
                        key=lambda x: _natkey(x[0])):
        lb = None if lb in (None, "", "-") else lb
        pp = Path(p)
        tdir = pp.with_name(pp.stem + "_traj_c2w")
        poses = load_trajectory(str(tdir)) if tdir.is_dir() else None
        m = {"name": pp.stem.replace("official", "") or pp.stem,
             "label": lb,
             "ply": str(pp), "scene": None, "poses": poses}
        if poses:
            up_cam = -poses[0][:3, 1]
            up_world = np.zeros(3)
            up_world[int(np.argmax(np.abs(up_cam)))] = 1.0
            if up_world @ up_cam < 0:
                up_world = -up_world
            m["up_world"] = up_world
            m["pts"] = np.array([q[:3, 3] for q in poses], dtype=np.float64)
            m["start"] = poses[0]
            print("[i] 地图[%d] %s: %d 轨迹点" % (len(maps), m["name"],
                  len(poses)), flush=True)
        else:
            print("[i] 地图[%d] %s: 无轨迹" % (len(maps), m["name"]),
                  flush=True)
        maps.append(m)
    m0 = maps[0]
    print("[i] 加载场景 %s -> %s" % (m0["ply"], dev), flush=True)
    m0["scene"] = gs_scene.load_2dgs_ply(
        _render_ply_path(m0["ply"], args.orig_colors), device=dev,
        verbose=True, max_points=args.max_gaussians)
    rend = renderer.GaussianRenderer(device=dev)
    # 内参对齐训练分布(KITTI cam2): 垂直视场29°, 避免看到从未训练过的
    # 天空/车头区域(那是漫游伪影的主要来源).
    intr = renderer.Intrinsics(
        fx=args.fx if args.fx is not None else 718.856,
        fy=args.fy if args.fy is not None else 718.856,
        cx=args.cx if args.cx is not None else args.width / 2 + 0.0,
        cy=args.cy if args.cy is not None else args.height / 2,
        W=args.width, H=args.height)
    start_c2w = m0.get("start")
    if args.start_c2w:
        start_c2w = np.loadtxt(args.start_c2w, dtype=np.float64).reshape(4, 4)
        print("[i] 初始机位(覆盖): pos=%s" % np.round(start_c2w[:3, 3], 2),
              flush=True)
    traj = m0.get("pts")
    if args.traj:  # 显式 --traj 覆盖约定目录
        traj = np.array([p[:3, 3] for p in load_trajectory(args.traj)],
                        dtype=np.float64)
        m0["pts"] = traj
    if traj is not None:
        # up 轴推断已存入 m0["up_world"](switch_map 也用); 首帧再校一次
        up_cam = -traj[0][:3, 1] if m0.get("up_world") is None else None
        if up_cam is not None:
            up_world = np.zeros(3)
            up_world[int(np.argmax(np.abs(up_cam)))] = 1.0
            if up_world @ up_cam < 0:
                up_world = -up_world
            m0["up_world"] = up_world
        SESS_UP_HINT = m0["up_world"]
        print("[i] 轨迹 up_world=%s, 平移序列 %s" % (SESS_UP_HINT,
              traj.shape), flush=True)
    else:
        SESS_UP_HINT = None
    SESS = RoamSession(m0["scene"], rend, intr, args.width, args.height,
                       args.fps, args.quality, start_c2w=start_c2w, traj=traj,
                       maps=maps, dev=dev)
    if SESS_UP_HINT is not None and start_c2w is None:
        SESS.cam.up_world = SESS_UP_HINT
        SESS._apply_traj_pose()
    sky_bg = None
    if args.sky_bg and os.path.isfile(args.sky_bg):
        sky_bg = np.load(args.sky_bg)
        if traj is not None and len(sky_bg) == len(traj):
            print("[i] 逐帧天空底色: %s" % (sky_bg.shape,), flush=True)
        else:
            sky_bg = None
    SESS.sky_bg = sky_bg
    SESS.orig_colors = args.orig_colors
    SESS._ensure_walk_built(0)  # 开机后台预热首图碰撞网格

    async with serve(handler, args.host, args.port, process_request=http_handler,
                     max_size=None):
        asyncio.create_task(render_loop(SESS))
        print("[OK] http://<本机IP>:%d  (本机: http://%s:%d)"
              % (args.port, "222.195.90.61", args.port), flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
