#!/usr/bin/env python3
"""合并 VINGS-Mono 最终地图: 活跃区PLY ⊕ 存储管理器离场高斯 -> full_map.ply
用法: python scripts/export_fullmap.py <save_dir>
  save_dir 下应有: ply/idx=*.ply (2dgs) 与 storage_final.pth (若训练时开了存储管理器)
输出: <save_dir>/full_map.ply (2dgs 格式: xyz normals f_dc f_rest opacity scale2 rot4)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

C0 = 0.28209479177387814


def storage_to_ply_rows(state: dict) -> np.ndarray:
    xyz = state["xyz"].float().numpy()
    rgb = state["rgb"].float().numpy()
    scaling = state["scaling"].float().numpy()          # raw (N,2)
    rotation = state["rotation"].float().numpy()        # raw quat (N,4)
    opacity = state["opacity"].float().numpy()          # raw logit (N,1)
    n = xyz.shape[0]
    f_dc = ((rgb - 0.5) / C0).astype(np.float32)
    f_rest = np.zeros((n, 45), dtype=np.float32)
    normals = np.zeros_like(xyz)
    return np.concatenate(
        [xyz, normals, f_dc, f_rest, opacity, scaling, rotation], axis=1
    ).astype(np.float32)


def main():
    save_dir = Path(sys.argv[1])
    plys = sorted((save_dir / "ply").glob("*2dgs.ply"))
    if not plys:
        sys.exit(f"[E] {save_dir}/ply 下没有 2dgs PLY")
    final_ply = plys[-1]
    print(f"[i] 活跃区 PLY: {final_ply.name}")

    active = PlyData.read(str(final_ply))["vertex"].data
    rows_active = np.stack(
        [active[name] for name in active.dtype.names], axis=1
    ).astype(np.float32)
    print(f"[i] 活跃高斯: {rows_active.shape[0]}")

    st_path = save_dir / "storage_final.pth"
    rows_all = rows_active
    if st_path.exists():
        state = torch.load(str(st_path), map_location="cpu")
        rows_st = storage_to_ply_rows(state)
        print(f"[i] 离场高斯: {rows_st.shape[0]}")
        rows_all = np.concatenate([rows_active, rows_st], axis=0)
    else:
        print("[W] 无 storage_final.pth, 只导出活跃区 (训练时存储管理器可能没触发卸载)")

    names = active.dtype.names
    dtype = [(n_, "f4") for n_ in names]
    el = PlyElement.describe(np.empty(rows_all.shape[0], dtype=dtype), "vertex")
    el.data[:] = rows_all
    out = save_dir / "full_map.ply"
    PlyData([el], text=False).write(str(out))
    print(f"[DONE] 完整地图 -> {out} ({rows_all.shape[0]} 高斯)")

    # 顺带保存相机轨迹 (tracking 输出) 供查看器初始化位置
    traj = save_dir / "droid_c2w"
    if traj.is_dir():
        print(f"[i] 轨迹目录: {traj} ({len(list(traj.glob('*.txt')))} 帧)")


if __name__ == "__main__":
    main()
