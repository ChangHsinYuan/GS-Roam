# GS-Roam

> 有了高斯地图 `ply` 和相机轨迹，就能在浏览器里骑车逛 —— 插件式 3DGS 漫游查看器。

**Demo**（KITTI odometry 04/07 地图，轨迹骑行 + 自由漫游；高清版 [demo.mp4](demo.mp4)）：

![GS-Roam 漫游演示](assets/demo/demo.gif)

🌐 **在线交互 Demo**（浏览器直接骑行，无需装任何东西）：[web-demo](https://changhsinyuan.github.io/GS-Roam/web-demo/) —— GitHub Pages 静态托管，由 GaussianSplats3D 在访客浏览器本地渲染同一份 10 万高斯示例地图。

GS-Roam **只做一件事**：把现成的高斯地图（Gaussian Splatting PLY）+ 相机轨迹导入网页，提供流畅的实时交互漫游。**不包含任何建图/训练过程**——地图怎么来的，请各显神通。

```
任意方法产出的 3DGS/2DGS 地图  +  相机轨迹
  (DiskChunGS / VINGS-Mono / Photo-SLAM / SplaTAM / MonoGS / ...)
        │
        ▼  GS-Roam
  浏览器串流漫游：轨迹骑行 / WASD 自由飞 / 多地图切换
```

## 特性

- **轨迹骑行模式**（默认）：沿给定相机轨迹前进，`W/S` 加减速、`A/D` 绕竖直轴转头（骑车转弯）、`Q/E` 平移、`Shift` 冲刺、`C` 回正、`R` 回起点
- **自由漫游模式**：`T` 切换，鼠标指针锁定 + WASD 六自由度飞行
- **多地图切换**：`--ply` 传多个地图，页面底部按钮热切换（懒加载 + 缓存）
- **零客户端安装**：WebSocket 推 JPEG 串流，浏览器即开即用，支持触屏按钮盘
- **大场景友好**：超高斯数自动下采样、逐帧限速背压丢帧

## 30 秒跑通示例

仓库自带一份全质量示例：`assets/demo/kitti04s_demo.ply`（KITTI odometry 04 前 120 帧截断序列，上游 DiskChunGS 完整重建约 24.9 万高斯，PSNR 20.47）+ 对应 120 帧轨迹（网页版 [在线 Demo](https://changhsinyuan.github.io/GS-Roam/web-demo/) 即用它）：

```bash
python viewer/web_roam.py --ply assets/demo/kitti04s_demo.ply \
    --width 1226 --height 370 --fx 707.09 --fy 707.09 --cx 601.89 --cy 183.11
# 轨迹经 scripts/tum_to_c2w_dir.py 转换后以 --traj 传入, 浏览器打开 http://localhost:8770
```

## 快速开始

```bash
pip install torch numpy opencv-python-headless websockets plyfile
# 3DGS 地图需 diff-gaussian-rasterization，2DGS 地图需 diff-surfel-rasterization
# (各自从对应官方仓库安装 CUDA 扩展)

python viewer/web_roam.py \
    --ply map.ply \
    --traj traj_c2w \
    --width 1226 --height 370 \
    --fx 707.09 --fy 707.09 --cx 601.89 --cy 183.11 \
    --port 8770
# 浏览器打开 http://<host>:8770
```

多地图切换（轨迹目录按约定放在 ply 旁）：

```bash
python viewer/web_roam.py --ply map04.ply map07.ply --width 1226 --height 370
# 自动发现同目录 map04_traj_c2w/ map07_traj_c2w/
```

## 输入格式

| 输入 | 格式 |
|------|------|
| 高斯地图 | 标准 3DGS PLY（`x y z f_dc f_rest_* opacity scale_* rot_*`）或 2DGS PLY（`scale_0 scale_1`），按属性名解析，顺序无关 |
| 相机轨迹 | 目录内逐帧 4×4 c2w 矩阵 txt（`000000.txt` 起，`np.loadtxt` 可读）；或 TUM 格式 txt 用 `scripts/tum_to_c2w_dir.py` 一键转换 |

## Demo：KITTI odometry

用 [DiskChunGS](https://github.com/cmc-o612/DiskChunGS)（CVPR 2025）官方仓库对 KITTI odometry 序列建图，导出分块转 PLY 后直接漫游：

| 序列 | 帧数 | 高斯数 | PSNR | 轨迹误差 |
|------|------|--------|------|----------|
| 04 | 271 | 44.9 万 | 21.69 | 0.17 m / 2.80° |
| 04s（前 120 帧截断，网页示例） | 120 | 23.7 万 | 20.47 | — |
| 07 | 1101 | 123.7 万 | 19.78 | 0.36 m / 2.83° |

（得分为上游 DiskChunGS 方法本身的复现结果，与 GS-Roam 无关；GS-Roam 仅消费其输出。）

## 硬件

- NVIDIA GPU（官方方法产出地图的显存占用量级：45 万高斯 ≈ 5 GB，124 万高斯 ≈ 7 GB）
- 渲染与串流同卡即可，无训练负载

## 目录结构

```
GS-Roam/
├── viewer/
│   ├── web_roam.py    # WebSocket 服务器 + 渲染循环 + 多地图
│   ├── roam.py        # 相机状态机（骑行/自由漫游控制逻辑）
│   ├── gs_scene.py    # 2DGS/3DGS PLY 解析 → 激活张量
│   ├── renderer.py    # 离屏 CUDA 光栅化封装
│   └── web/index.html # 前端（按钮盘/地图条/按键处理）
├── scripts/
│   └── tum_to_c2w_dir.py  # TUM 轨迹 → 逐帧 c2w 目录
└── docs/survey.md     # 调研笔记
```

## 致谢

- [DiskChunGS](https://github.com/cmc-o612/DiskChunGS) / [VINGS-Mono](https://github.com/Fudan-MAGIC-Lab/VINGS-Mono) / [Photo-SLAM](https://github.com/hku-mars/Photo-SLAM) 等上游建图方法
- [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) (Kerbl et al.) 与 [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) (Huang et al.)
- [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3)

## License

MIT
