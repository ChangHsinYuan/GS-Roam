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
import sys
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


class RoamSession:
    """单会话: 相机状态 + 按键表 + 渲染循环."""

    def __init__(self, scene, rend, intr, W, H, fps, quality, start_c2w=None,
                 traj=None, maps=None, dev="cuda:0"):
        self.scene, self.rend, self.intr = scene, rend, intr
        self.W, self.H, self.fps, self.quality = W, H, fps, quality
        self.dev = dev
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
        self.cam = CameraState()
        self.cam.set_from_c2w(self.initial_c2w)
        self.look_yaw = 0.0
        self.look_pitch = 0.0
        if self.traj is not None:
            self.traj_s = float(self.traj_cum[int(
                np.linalg.norm(self.traj - self.cam.pos, axis=1).argmin())])
            self.traj_lat = 0.0

    def switch_map(self, i: int):
        """切换地图(懒加载+缓存): 换场景/轨迹/起始机位, 回到轨迹模式起点."""
        if not (0 <= i < len(self.maps)) or i == self.active:
            return
        m = self.maps[i]
        if m["scene"] is None:
            print("[i] 加载地图 %s ..." % m["ply"], flush=True)
            m["scene"] = gs_scene.load_2dgs_ply(m["ply"], device=self.dev,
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

    def frame_jpeg(self) -> bytes:
        bg = (0.05, 0.05, 0.08)
        if getattr(self, "sky_bg", None) is not None and self.traj is not None:
            i = int(np.linalg.norm(self.traj - self.cam.pos, axis=1).argmin())
            bg = tuple(float(c) for c in self.sky_bg[i])
        img = self.rend.render(self.scene, self.cam.c2w(), self.intr, bg=bg)
        img = self._draw_traj(img)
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
        jpeg = sess.frame_jpeg()
        n += 1
        if n % 120 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()  # 释放光栅器bucket缓存, 防止显存无界增长
        if n % 24 == 0:
            print("[i] cam pos %s spd %.2f keys=%s mode=%s"
                  % (np.round(sess.cam.pos, 2), sess.speed,
                     sorted(sess.keys), sess.move_mode), flush=True)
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
    m0["scene"] = gs_scene.load_2dgs_ply(m0["ply"], device=dev, verbose=True,
                                         max_points=args.max_gaussians)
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
