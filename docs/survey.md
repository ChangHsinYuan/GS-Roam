# 带相机位姿优化的 3DGS 方法调研

> 目标：在 KITTI 这类大场景街景数据上做 3DGS 重建（同时优化高斯点云与相机位姿），
> 之后接入自研的 WASD 实时漫游查看器。

## 0. 先回答你的问题："这种是不是叫 GS-SLAM？"

**不完全是。** 这两个方向有交集但不是一回事：

| | GS-SLAM（高斯SLAM） | 3DGS + 联合位姿优化（我们要的方向） |
|---|---|---|
| 工作模式 | **在线/增量**：逐帧跟踪位姿 + 增量建图，模拟机器人运行时 | **离线/全局**：所有帧一起迭代，位姿作为可微参数联合优化 |
| 位姿来源 | 逐帧跟踪估计（ICP / 光度对齐 / 特征） | 初始位姿（GPS/IMU）微调，或从零估计 |
| 典型评测 | 室内 Replica / TUM / ScanNet | 大场景：KITTI / Waymo / nuScenes / Mip-NeRF 360 |
| 大场景表现 | 内存随帧数增长、累积漂移，多数工作没跑街景 | 质量上限高，街景方法是主流 |
| 术语 | "Gaussian Splatting SLAM" | "COLMAP-free 3DGS"（完全无位姿）/ "3DGS with pose refinement"（有初始位姿做微调） |

你的 IDEA（WASD 漫游）**两条路都走得通**（GS-SLAM 跑完也有地图+轨迹），但离线方法的重建质量
通常显著更好、高斯数更可控，更适合做"游戏化漫游"的底座。

## 1. 三大流派对比

### 流派 A：离线 3DGS + 位姿联合优化 ⭐ 推荐

| 方法 | 会议 | 位姿处理 | 依赖 | 备注 |
|---|---|---|---|---|
| **CF-3DGS** | CVPR 2024 | 完全无初始位姿，视频流逐帧渐进估计+建图 | 仅图像 | 最贴合"同时建图+优化位姿"；但初始位姿差时质量有上限 |
| **InstantSplat** | 2024 | DUSt3R/MASt3R 初始化 + 联合优化 | 图像 | 面向稀疏视角小场景，不适合长序列街景 |
| **nerfstudio splatfacto** | 持续维护 | CameraOptimizer（SO3xR3 每帧残差微调） | 需 COLMAP/给定初始位姿 | 工程最成熟，但框架重、数据要转格式 |
| **gsplat 自写 trainer** | 持续维护（v1.5.3 on PyPI） | 渲染 API 接受任意可微位姿，位姿微调自己加（~100 行） | 图像 + 初始位姿 | ★ 我们的推荐路线，训练/查看器共用渲染代码 |

### 流派 B：GS-SLAM（在线增量）

| 方法 | 会议 | 传感器 | 备注 |
|---|---|---|---|
| SplaTAM | CVPR 2024 | RGB-D | 室内为主，你本地已有 splatam 环境 |
| MonoGS | CVPR 2024 | RGB / RGB-D | 你本地已有 monogs 环境 |
| Photo-SLAM | CVPR 2024 | RGB-D + 特征点 | 轻量快速 |
| Splat-SLAM / WildGS-SLAM | 2024/2025 | RGB / RGB（动态） | WildGS-SLAM 你本地已有环境 |
| GS-SLAM | CVPR 2024 | RGB-D | 名字就叫 GS-SLAM 的那篇 |

⚠️ 这些系统大多在**室内**评测。KITTI 序列几千帧，增量式高斯地图内存会爆炸，
单目尺度漂移在几百米街道上会很明显。**不建议作为本项目的底座。**

### 流派 C：城市驾驶专用动态 3DGS（质量上限最高，预处理最重）

| 方法 | 会议 | 数据集 | 需要的辅助数据 |
|---|---|---|---|
| Street Gaussians | ECCV 2024 | Waymo | 3D 跟踪框 + LiDAR 深度 + 天空 mask |
| DrivingGaussian | CVPR 2024 | nuScenes | LiDAR 初始化 + 跟踪框 |
| PVG | SIGGRAPH Asia 2024 | nuScenes / KITTI-360 | 周期振动建模动态物体 |
| DeSiRe-GS | CVPR 2024 | Waymo | 几何先验（免 LiDAR） |
| OmniRe | CVPR 2024 | nuScenes | 跟踪框 |
| StreetCrafter | CVPR 2025 | Waymo | +扩散模型增强 |

✅ 质量最高、专门处理动态车辆；❌ 预处理管线重，多数绑死 Waymo/nuScenes 数据格式。

## 2. 推荐路线（本项目）

**gsplat（SOTA 渲染库）+ 自写轻量 trainer：**

```
KITTI 图像 + GPS/IMU 初始位姿
      │
      ▼
trainer：高斯参数优化  ⊕  位姿微调（每帧 SE(3) 残差，可微）
      │   （KITTI 位姿准但非完美，微调能修掉 GPS/IMU 漂移）
      ▼
scene.ply / checkpoint
      │
      ▼
WASD 漫游查看器（与 trainer 共用 gsplat 渲染 API）
```

理由：
1. **KITTI 有 GPS/IMU 位姿** → 不必走完全 pose-free 的苦路（CF-3DGS），好初始位姿 = 质量上限高；
2. **GPS/IMU 确有漂移** → 联合微调修掉，"建点云 + 优化位姿"两头都要，正是你说的需求；
3. **gsplat 是 nerfstudio 团队维护的事实标准**（6.1k stars，已支持 CUDA 13、 fused SE(3) 算子、
   大规模渲染示例），PyPI 直装不需要 GitHub；
4. 渲染 API 训练/漫游共用，所见即所得。

后续扩展（二期）：
- 动态车辆处理：SAM2/YOLO 分割 mask 屏蔽（本地已有 sam2）或 PVG 式动态建模；
- 超长序列：VastGaussian/CityGaussian 式分块训练 + LOD（gsplat 也有 large_scale 示例）；
- 想玩"完全无位姿"时可以对照跑 CF-3DGS 消融。

## 3. 数据（已验证直链，2026-12-18）

| 内容 | 直链 | 大小 |
|---|---|---|
| odometry 全部彩色图（seq 00-21） | `https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip` | 65 GB |
| odometry 真值位姿 | `.../data_odometry_poses.zip` | 1.3 MB |
| odometry 标定 | `.../data_odometry_calib.zip` | 600 KB |
| 单序列 raw（seq 01 = 2011_10_03_drive_0042） | `.../raw_data/2011_10_03_drive_0042/2011_10_03_drive_0042_sync.zip` | 4.2 GB |
| raw 标定（2011_10_03 全天共用） | `.../raw_data/2011_10_03_calib.zip` | 4 KB |

建议：先下 `seq01 raw`（4.2GB）快速打通全流程，后台再下 65GB 全量包。
