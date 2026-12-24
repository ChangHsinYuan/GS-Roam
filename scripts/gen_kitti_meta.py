#!/usr/bin/env python3
# 从 KITTI raw 原始数据生成 VINGS 期望的 metadata 三件套
#   camstamp.txt: t filename        (相机时间戳, epoch 秒)
#   imu.txt:      t gx gy gz ax ay az  (gyro: deg/s = 欧拉角差分; acc: m/s^2, 含重力, z 朝下)
#   c2i.txt:      4x4 T_cam_imu
# 实证依据: oxts $12-14 = xyz 系含重力比力(z 向上, 恒 ~9.8), 作者样本 az=-9.84 → 取负
import sys, math
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

def iso_to_epoch(line):
    line = line.strip()
    if not line:
        return None
    dt = datetime.strptime(line[:26], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
    return dt.timestamp() + float("0." + line[27:]) if len(line) > 26 else dt.timestamp()

def main():
    seq = sys.argv[1] if len(sys.argv) > 1 else "2011_10_03_drive_0042"
    day = seq[:10]
    root = Path("data/kitti")
    seq_dir = root / "raw" / day / f"{seq}_sync"
    calib_dir = root / "calib_extract" / day
    meta = seq_dir / "metadata"
    meta.mkdir(exist_ok=True)

    # 1. camstamp.txt
    ts = [iso_to_epoch(l) for l in open(seq_dir / "image_02" / "timestamps.txt") if l.strip()]
    n = len(ts)
    with open(meta / "camstamp.txt", "w") as f:
        for t, i in zip(ts, range(n)):
            f.write("%.6f %010d.png\n" % (t, i))
    print(f"[OK] camstamp.txt {n} 行")

    # 2. imu.txt: gyro = 欧拉角差分(deg/s), acc = -(oxts 12-14)
    ots = [iso_to_epoch(l) for l in open(seq_dir / "oxts" / "timestamps.txt") if l.strip()]
    rows = []
    prev_e = None
    for i, f in enumerate(sorted((seq_dir / "oxts" / "data").glob("*.txt"))):
        v = np.loadtxt(f)
        eul = v[3:6]  # roll pitch yaw (rad)
        if prev_e is None:
            d = np.zeros(3)
        else:
            d = eul - prev_e
            d[2] = (d[2] + math.pi) % (2 * math.pi) - math.pi  # yaw 环绕
        prev_e = eul
        acc = -v[11:14]
        rows.append([ots[i], *(d / 0.1), *acc])  # 10Hz → dt=0.1s
    # 首行差分复制第二行
    if len(rows) > 1:
        rows[0][1:4] = rows[1][1:4]
    np.savetxt(meta / "imu.txt", rows, fmt="%.6f")
    print(f"[OK] imu.txt {len(rows)} 行 (gyro deg/s, acc 含重力 z 朝下)")

    # 3. c2i.txt = T_cam_velo @ T_velo_imu
    def parse_calib(p):
        d = {}
        for line in open(p):
            k, _, val = line.partition(":")
            if k.strip() in ("R", "T"):
                d[k.strip()] = np.array([float(x) for x in val.split()])
        T = np.eye(4)
        T[:3, :3] = d["R"].reshape(3, 3)
        T[:3, 3] = d["T"]
        return T

    T_cv = parse_calib(calib_dir / "calib_velo_to_cam.txt")
    T_vi = parse_calib(calib_dir / "calib_imu_to_velo.txt")
    T_ci = T_cv @ T_vi
    np.savetxt(meta / "c2i.txt", T_ci, fmt="%.18e")
    print(f"[OK] c2i.txt 4x4, 平移 {T_ci[:3, 3].round(3)}")

    # 4. data_nosky 软链 (reader 硬编码路径)
    link = seq_dir / "image_02" / "data_nosky"
    if not link.exists():
        link.symlink_to("data")
        print("[OK] data_nosky -> data 软链")

if __name__ == "__main__":
    main()
