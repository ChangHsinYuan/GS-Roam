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

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from roam import CameraState  # noqa: E402  (roam.py 内含 CameraState)
import gs_scene  # noqa: E402
import renderer  # noqa: E402

import cv2  # noqa: E402
import websockets  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402

INDEX_HTML = (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")


class RoamSession:
    """单会话: 相机状态 + 按键表 + 渲染循环."""

    def __init__(self, scene, rend, intr, W, H, fps, quality):
        self.scene, self.rend, self.intr = scene, rend, intr
        self.W, self.H, self.fps, self.quality = W, H, fps, quality
        self.cam = CameraState()
        st = scene.stats()
        c = np.asarray(st["centroid"])
        ext = max(st["extent"]) or 1.0
        self.center = c
        self.cam.pos = c + np.array([0.0, 0.0, -2.5 * ext])
        self.initial = (self.cam.pos.copy(), self.cam.yaw, self.cam.pitch)
        self.speed = 1.5
        self.keys = set()
        self.mouse = [0.0, 0.0]
        self.boost = 1.0

    def reset(self):
        pos, yaw, pitch = self.initial
        self.cam = CameraState(pos.copy(), yaw, pitch)

    def handle(self, msg: dict):
        t = msg.get("t")
        if t == "kd":
            self.keys.add(msg["k"])
        elif t == "ku":
            self.keys.discard(msg["k"])
        elif t == "mouse":
            sens = math.radians(msg.get("sens", 0.0025))
            self.mouse[0] += msg.get("dx", 0.0) * sens
            self.mouse[1] += msg.get("dy", 0.0) * sens
        elif t == "wheel":
            self.speed = float(np.clip(self.speed * (1.2 ** msg.get("dy", 0)), 0.2, 20.0))
        elif t == "reset":
            self.reset()
        elif t == "boost":
            self.boost = msg.get("v", 1.0)

    def step(self, dt: float):
        self.cam.yaw += self.mouse[0]
        self.cam.pitch += -self.mouse[1]
        self.cam.clamp_pitch()
        self.mouse = [0.0, 0.0]
        f, r = self.cam.forward(), self.cam.right()
        mv = np.zeros(3)
        if "w" in self.keys: mv += f
        if "s" in self.keys: mv -= f
        if "d" in self.keys: mv += r
        if "a" in self.keys: mv -= r
        if "e" in self.keys: mv += (0.0, 1.0, 0.0)
        if "q" in self.keys: mv -= (0.0, 1.0, 0.0)
        self.cam.move(mv, self.speed * self.boost * dt)

    def frame_jpeg(self) -> bytes:
        img = self.rend.render(self.scene, self.cam.c2w(), self.intr,
                               bg=(0.05, 0.05, 0.08))
        ok, buf = cv2.imencode(".jpg", img[:, :, ::-1],
                               [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        return buf.tobytes() if ok else b""


async def render_loop(ws, sess: RoamSession):
    interval = 1.0 / sess.fps
    n = 0
    while True:
        t0 = time.perf_counter()
        sess.step(interval)
        jpeg = sess.frame_jpeg()
        n += 1
        if n % 24 == 0:
            print("[i] cam pos %s spd %.2f" % (np.round(sess.cam.pos, 2), sess.speed),
                  flush=True)
        if jpeg:
            await ws.send(jpeg)
        spent = time.perf_counter() - t0
        await asyncio.sleep(max(0.0, interval - spent))


async def handler(ws):
    print("[ws] 客户端接入", flush=True)
    task = asyncio.create_task(render_loop(ws, SESS))
    try:
        async for raw in ws:
            if isinstance(raw, str):
                try:
                    SESS.handle(json.loads(raw))
                except Exception as exc:
                    print("[ws] 消息错误 %r" % exc, flush=True)
    except websockets.ConnectionClosed:
        pass
    finally:
        task.cancel()
        print("[ws] 客户端断开", flush=True)


async def http_handler(conn, req):
    """websockets 进程内 HTTP: 首页."""
    if req.path in ("/", "/index.html"):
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
    ap.add_argument("--ply", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--quality", type=int, default=85)
    args = ap.parse_args()

    import torch
    dev = args.device if torch.cuda.is_available() else "cpu"
    print("[i] 加载场景 %s -> %s" % (args.ply, dev), flush=True)
    scene = gs_scene.load_2dgs_ply(args.ply, device=dev, verbose=True)
    rend = renderer.GaussianRenderer(device=dev)
    intr = renderer.Intrinsics(fx=600.0, fy=600.0, cx=args.width / 2,
                               cy=args.height / 2, W=args.width, H=args.height)
    SESS = RoamSession(scene, rend, intr, args.width, args.height,
                       args.fps, args.quality)

    async with serve(handler, args.host, args.port, process_request=http_handler,
                     max_size=None):
        print("[OK] http://<本机IP>:%d  (本机: http://%s:%d)"
              % (args.port, "222.195.90.61", args.port), flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
