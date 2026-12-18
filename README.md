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

## 当前状态 / Roadmap

- [x] 技术调研（见 [docs/survey.md](docs/survey.md)）
- [x] 数据下载脚本
- [ ] KITTI → 训练格式转换（`scripts/prepare_kitti.py`）
- [ ] 3DGS trainer：gsplat + 位姿联合微调（`train/`）
- [ ] WASD 实时漫游查看器（`viewer/`，形态待定）
- [ ] 二期：动态物体处理（SAM2/YOLO mask）、超长序列分块训练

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
