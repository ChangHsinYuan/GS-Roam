# GS-Roam — 2DGS SLAM 地图实时漫游查看器

针对 VINGS-Mono (2D Gaussian Splatting SLAM) 训练输出的 `full_map.ply`
(2DGS 格式) 的 WASD 实时漫游查看器。光栅化使用 vendored 的
`diff-surfel-rasterization` (离屏 CUDA 渲染), pygame 仅做 2D blit,
不依赖 OpenGL interop。

## 环境

conda env `vings_vio` (python3.9, torch2.0.1+cu117), 需要已安装:

```bash
pip install third_party/VINGS-Mono/submodules/diff-surfel-rasterization/
pip install pygame plyfile
```

## 使用

```bash
# 自由漫游 (内参自动从 PLY 同目录 intrinsic.npy 读取, 否则用默认值)
python viewer/roam.py --ply outputs/<seq>/full_map.ply

# 指定内参与轨迹起点
python viewer/roam.py --ply outputs/<seq>/full_map.ply \
    --traj outputs/<seq>/droid_c2w \
    --intrinsics '707.09 707.09 609.6 172.9'

# 按轨迹回放
python viewer/roam.py --ply ... --traj outputs/<seq>/droid_c2w --play --play-fps 10

# 无头冒烟 (CI / 无显示器): 渲染 30 帧后退出
python viewer/roam.py --ply ... --headless --frames 30
```

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ply` | 必填 | 2DGS PLY (`full_map.ply` 或任意 `*2dgs.ply`) |
| `--traj` | 无 | `droid_c2w` 目录; 启动时把相机放到第 0 帧位姿 |
| `--play` | off | 按帧回放轨迹而非自由漫游 (需 `--traj`) |
| `--play-fps` | 10 | 回放帧率 |
| `--width/--height` | 1280x720 | 窗口/渲染分辨率 |
| `--intrinsics` | 自动 | `'fx fy cx cy'`; 缺省读 PLY 同目录 `intrinsic.npy`, 再缺省 fx=fy=0.6·W、主点居中 (会打印警告) |
| `--device` | cuda:0 | torch 设备 |
| `--bg` | 0 | 背景色 0=黑 1=白 |
| `--znear/--zfar` | 0.01/1000 | 投影矩阵裁剪面 (注意: 光栅化器另有 0.2m 硬性近平面剔除) |
| `--speed` | 1.0 | 初始移动速度 m/s |
| `--mouse-sens` | 0.15 | 鼠标灵敏度 (度/像素) |
| `--up-y` | 1 | 世界 "上" 方向符号; 若地图世界系 Y 轴朝下设 `-1` |
| `--max-fps` | 0 | 0=不限制 |
| `--headless` | off | SDL dummy 驱动 + 渲染 `--frames` 帧后退出 |

## 按键表

| 按键 | 动作 |
|---|---|
| `W` / `S` | 沿相机视线 前 / 后 |
| `A` / `D` | 沿相机右轴 左 / 右平移 |
| `Space` / `Ctrl`(或 `E` / `Q`) | 沿世界上方向 升 / 降 |
| `Shift` | ×5 加速 |
| 鼠标左键拖动 | 视角旋转 (绕世界 Y 偏航 + 绕相机 X 俯仰, 无 roll) |
| 滚轮 | 移动速度 0.2–20 m/s |
| `R` | 回到初始位姿 (有 `--traj` 时即第 0 帧) |
| `Esc` / 关闭窗口 | 退出 |

标题栏实时显示 FPS、速度/回放帧号、相机位置与 yaw/pitch。

## 冒烟测试 (无头, 不开窗口)

```bash
python viewer/smoke_test.py --make-fake /tmp/gsroam_fake.ply   # 生成合成场景(墙+3彩球)
python viewer/smoke_test.py --ply /tmp/gsroam_fake.ply         # 分级检查 1-4
```

无 torch/CUDA 的机器上会自动跳过第 3/4 级 (只做 numpy 级 PLY 解析与
投影矩阵校验), 全绿后退出码 0。分级说明:

- `[1]` PLY 解析 + 激活数值检查 (纯 numpy)
- `[2]` 投影矩阵/w2c/漫游相机基的数学检查 (纯 numpy, 含任意主点
  fx·x/z+cx 的像素级对照、刚体逆往返、轨迹加载/3x4 补齐/坏文件跳过)
- `[3]` torch 场景张量上卡 + 统计
- `[4a]` **mock 光栅化器全管线检查**: 注入一个按源码契约断言输入输出的
  假 `diff_surfel_rasterization`, 真实跑通 renderer 全路径 —— 校验
  (N,2) scale、(N,1) opacity、means2D/scores=None、pixel_mask 形状、
  view/proj 矩阵与 numpy 参考一致、输出 (H,W,3) uint8 通道顺序。
  只要有 torch 即可运行 (CPU 亦可)。
- `[4]` 真·CUDA 光栅化器逐帧渲染 (需编译好的扩展; 帧间随位姿变化)

## 渲染 API 结论 (对照 vendored 源码逐条核实)

1. **scale 必须传 (N,2)**: `cuda_rasterizer/forward.cu` 的
   `preprocessCUDA` 把 scales 当 `const glm::vec2*` (步长 2 个 float)
   读取, `auxiliary.h: scale_to_mat()` 只设置 `S[0][0]/S[1][1]`
   (`S[2][2]` 被注释掉)。传 (N,3) 不会报错但会被错位解读成乱码。
   加载时 `exp(raw)` 激活, 维持 2 列。
2. **render 返回**: python 端返回 `(color, radii, depth)`; `color` 形状
   恰为 `(3,H,W)` (`rasterize_points.cu: torch::full({NUM_CHANNELS,H,W})`,
   `NUM_CHANNELS=3`), **没有第 4 通道**; 第三个返回值是 `out_others
   (7,H,W)` = depth/alpha/normal/distortion, RGB 渲染用不到。
   代码里取 `color[:3]` 并对 4 通道 fork 保持兼容。
3. **projmatrix**: 传 `(P @ w2c).T` (行主序缓冲 == 数学矩阵的列主序,
   与 `transformPoint4x4` 的索引方式一致)。P 对任意主点适配:
   `P[0,0]=2fx/W, P[1,1]=2fy/H, P[0,2]=2cx/W−1, P[1,2]=2cy/H−1`,
   z 行与 3DGS 标准一致; cx=W/2 时退化为经典 `getProjectionMatrix`。
   `viewmatrix = w2c.T`, `campos = c2w[:3,3]`,
   `tanfovx=W/(2fx), tanfovy=H/(2fy)` (仅影响失真正则累加器)。
4. **其余参数**: `pixel_mask` 是 vendored `GaussianRasterizationSettings`
   的必填字段 (bool `(H*W,)`, 只在 backward 用); `scores`(N,2) 与
   `means2D` 在 forward 中均不会传入 C++ (`storage_manage.py` 的推理
   路径即如此), 传 None 即可; `shs=None + colors_precomp=RGB(N,3)`,
   `sh_degree=0`, `scale_modifier=1.0`, `prefiltered=False`。
5. **四元数内存序 (w,x,y,z)**, kernel 内部会归一化; 近平面: `in_frustum`
   对视空间 `z<=0.2` 硬剔除, 与 znear 无关, zfar 不剔除颜色。

## 已知风险点

- **scale 形状**: 若误装成按 (N,3) 传 scale 的 3DGS fork, 画面会静默
  错乱 (不报错)。本仓库按 (N,2) 传并在加载时断言。
- **主点/内参**: 未提供 `--intrinsics` 且无 `intrinsic.npy` 时使用
  fx=0.6·W 的估计值, 视场角可能与训练时不符 (几何位置仍正确)。
- **世界竖直方向**: viewer 固定以世界 Y 为 "上"; 若数据集世界系 Y 朝下
  (常见于相机系为世界系的单目 SLAM), 上下方向观感会颠倒, 用 `--up-y -1`。
- **大地图性能**: 全部高斯常驻显存且每帧全量送入光栅化器 (无分块/LOD);
  千万级高斯时帧率受 prefill/duplicate 阶段限制。
- **数值**: PLY 中损坏的 raw scale/opacity 会做 nan/inf 清洗并夹紧;
  四元数零范数回退为单位四元数。
- `--play` 目前是最近邻取帧 (不做位姿插值), `--play-fps` 与采集帧率
  不一致时观感为跳帧。

## 环境装好后的验证序列

```bash
conda activate /mnt/disk_sdb/zxy/envs/vings_vio
cd /mnt/disk_sdb/zxy/GS-Roam
pip install third_party/VINGS-Mono/submodules/diff-surfel-rasterization/ pygame plyfile

# 0) 语法检查 (任意 python)
python3 -m py_compile viewer/*.py

# 1) 分级冒烟 (无头; [4a] 用 mock, [4] 用真光栅化器)
python viewer/smoke_test.py --make-fake /tmp/gsroam_fake.ply
python viewer/smoke_test.py --ply /tmp/gsroam_fake.ply --device cuda:0 --frames 5

# 2) 合成场景交互漫游 (墙在 z=4, 相机初始在原点看 +Z; 无显示器则加 --headless)
python viewer/roam.py --ply /tmp/gsroam_fake.ply --width 960 --height 540

# 3) 无头渲染若干帧验证不崩
SDL_VIDEODRIVER=dummy python viewer/roam.py --ply /tmp/gsroam_fake.ply \
    --headless --frames 20

# 4) 真实地图
python viewer/roam.py --ply outputs/<seq>/full_map.ply --traj outputs/<seq>/droid_c2w
python viewer/roam.py --ply outputs/<seq>/full_map.ply --traj outputs/<seq>/droid_c2w --play
```
