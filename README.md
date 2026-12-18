# GS-Roam

> 3DGS 重建 KITTI 大场景 + WASD 实时漫游查看器 —— "开放世界"式自由探索重建的街景。

## 项目目标

```
KITTI 序列图像 + GPS/IMU 初始位姿
        │
        ▼   3DGS 训练（高斯优化 ⊕ 相机位姿联合微调）
   scene.ply（高斯点云）
        │
        ▼   自研实时查看器
   WASD/鼠标 控制位姿 → gsplat 实时光栅化 → 开放世界漫游
```

## 选型

- **重建方法**：[VINGS-Mono](https://github.com/Fudan-MAGIC-Lab/VINGS-Mono)（TRO 2025, 复旦MAGIC Lab）
  —— 视觉惯性 Gaussian Splatting SLAM：VIO前端估计位姿 ⊕ 增量2D高斯建图 ⊕ NVS回环 ⊕ 动态擦除，
  官方支持 KITTI（含 `2011_10_03_drive_0042` 即 odometry 序列01 的现成配置）
- **数据**：KITTI raw sync（10Hz IMU）序列 2011_10_03_drive_0042（= odometry seq 01, 2321帧）
- **查看器**：形态待定，直接加载 VINGS-Mono 产出的 2D 高斯地图做 WASD 实时漫游

## 当前状态 / Roadmap

- [x] 技术调研（见 [docs/survey.md](docs/survey.md)）
- [x] 数据下载脚本（并行分段下载器）
- [x] VINGS-Mono 部署脚本（资源拉取 + 环境安装）
- [ ] KITTI raw 解压 + 元数据放置（`scripts/prepare_kitti.py`）
- [ ] 跑通 VINGS-Mono 训练，导出高斯地图（PLY）
- [ ] WASD 实时漫游查看器（`viewer/`，形态待定）
- [ ] 二期：更多序列 / 更长轨迹、动态擦除调优

## 快速开始

```bash
# 1. 下载数据（默认 seq01 raw，4.2GB，快速验证；--full 为 65GB 全量）
bash scripts/download_kitti.sh --out data/kitti

# 2. 转换训练格式（TODO）
# 3. 训练（TODO）
# 4. 漫游（TODO）
```

## 目录结构

```
GS-Roam/
├── docs/survey.md          # 方法调研与选型报告
├── scripts/
│   ├── download_kitti.sh   # KITTI 数据下载（S3 直链，断点续传）
│   └── prepare_kitti.py    # KITTI → 训练格式转换（TODO）
├── train/                  # 3DGS 训练（位姿联合优化）（TODO）
├── viewer/                 # WASD 实时漫游查看器（TODO）
├── data/                   # 数据（gitignore）
└── outputs/                # 训练产物（gitignore）
```

## 环境

- GPU：RTX 4090 ×4（任选空闲卡）
- 依赖：PyTorch + gsplat（PyPI 安装，JIT 编译 CUDA）
- 数据：KITTI odometry（官方 S3 直链可直连，无需代理）
