"""KITTI GT poses + LiDAR sparse depth for offline 2DGS training."""
import argparse, os, glob
import numpy as np
from PIL import Image

KITTI_ROOT = "data/kitti/raw/2011_10_03/2011_10_03_drive_0042_sync"
CALIB_ROOT = "data/kitti/calib_extract/2011_10_03"
OUT = "outputs/gtmap"


def read_key(path, key):
    for line in open(path):
        if line.startswith(key + ":"):
            return np.array([float(x) for x in line.split(":")[1].split()])
    raise KeyError(f"{key} not in {path}")


def load_calib():
    # devkit semantics: calib_velo_to_cam R|T maps velo -> cam0 (unrect)
    R = read_key(f"{CALIB_ROOT}/calib_velo_to_cam.txt", "R").reshape(3, 3)
    t = read_key(f"{CALIB_ROOT}/calib_velo_to_cam.txt", "T").reshape(3, 1)
    T_velo_cam0 = np.vstack([np.hstack([R, t]), [0, 0, 0, 1]])  # velo -> cam0
    R0 = np.eye(4); R0[:3, :3] = read_key(f"{CALIB_ROOT}/calib_cam_to_cam.txt", "R_rect_00").reshape(3, 3)
    r02 = read_key(f"{CALIB_ROOT}/calib_cam_to_cam.txt", "R_02").reshape(3, 3)
    t02 = read_key(f"{CALIB_ROOT}/calib_cam_to_cam.txt", "T_02").reshape(3, 1)
    T_cam0_cam2 = np.vstack([np.hstack([r02, t02]), [0, 0, 0, 1]])  # cam2 -> cam0
    # calib_imu_to_velo R|T maps imu -> velo
    T_imu_velo = np.vstack([np.hstack([read_key(f"{CALIB_ROOT}/calib_imu_to_velo.txt", "R").reshape(3, 3),
                                       read_key(f"{CALIB_ROOT}/calib_imu_to_velo.txt", "T").reshape(3, 1)]),
                            [0, 0, 0, 1]])

    T_cam0rect_velo = R0 @ T_velo_cam0                              # velo -> cam0rect
    T_cam2rect_velo = np.linalg.inv(T_cam0_cam2) @ T_cam0rect_velo  # velo -> cam2rect
    return T_cam2rect_velo, T_imu_velo


def oxts_to_T_w_imu(vals, lat0):
    lat, lon, alt = vals[0], vals[1], vals[2]
    roll, pitch, yaw = vals[3], vals[4], vals[5]
    er = 6378137.0
    scale = np.cos(lat0 * np.pi / 180.0)
    rx = scale * lon * np.pi * er / 180.0
    ry = scale * er * np.log(np.tan((90.0 + lat) * np.pi / 360.0))

    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T = np.eye(4); T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [rx, ry, alt]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=-1)
    ap.add_argument("--vis", type=int, default=3)
    args = ap.parse_args()

    T_cam2rect_velo, T_imu_velo = load_calib()
    print("T_cam2rect_velo:\n", np.round(T_cam2rect_velo, 4))

    oxts_files = sorted(glob.glob(f"{KITTI_ROOT}/oxts/data/*.txt"))
    velo_files = sorted(glob.glob(f"{KITTI_ROOT}/velodyne_points/data/*.bin"))
    n_frames = len(oxts_files)
    print(f"{n_frames} frames")

    os.makedirs(f"{OUT}/gt_c2w", exist_ok=True)
    os.makedirs(f"{OUT}/lidar_depth", exist_ok=True)
    os.makedirs(f"{OUT}/vis_lidar", exist_ok=True)

    lat0, pos0 = None, None
    for i in range(0, n_frames, args.stride):
        if 0 < args.max_frames <= i // args.stride:
            break
        vals = np.array([float(x) for x in open(oxts_files[i]).read().split()])
        if lat0 is None:
            lat0 = vals[0]
        T_w_imu = oxts_to_T_w_imu(vals, lat0)
        if pos0 is None:
            pos0 = T_w_imu[:3, 3].copy()
        T_w_imu[:3, 3] -= pos0

        T_w_velo = T_w_imu @ np.linalg.inv(T_imu_velo)
        T_w_cam2 = T_w_velo @ np.linalg.inv(T_cam2rect_velo)  # velo->cam is T_cam2rect_velo, so cam->world needs its inverse
        np.savetxt(f"{OUT}/gt_c2w/{i:010d}.txt", T_w_cam2)

        pts = np.fromfile(velo_files[i], dtype=np.float32).reshape(-1, 4)[:, :3]
        ph = np.hstack([pts, np.ones((len(pts), 1))])
        pc = (T_cam2rect_velo @ ph.T).T[:, :3]  # (right, down, forward) OpenCV cam frame
        fu = fv = 718.856; cu, cv_ = 607.1928, 185.2157
        z = pc[:, 2]
        u = fu * (pc[:, 0] / z) + cu
        v = fv * (pc[:, 1] / z) + cv_
        ok = (z > 0.5) & (z < 90) & (u >= 0) & (u < 1241) & (v >= 0) & (v < 376)
        ui, vi, zok = u[ok].astype(np.int32), v[ok].astype(np.int32), z[ok]
        np.savez(f"{OUT}/lidar_depth/{i:010d}.npz", u=ui, v=vi, z=zok.astype(np.float32))

        if i // args.stride < args.vis:
            img = np.array(Image.open(f"{KITTI_ROOT}/image_02/data/{i:010d}.png")).copy()
            dn = np.clip(zok, 0.5, 40) / 40.0
            img[vi, ui] = np.stack([255 * (1 - dn), 255 * dn, np.zeros_like(dn)], 1).astype(np.uint8)
            Image.fromarray(img).save(f"{OUT}/vis_lidar/{i:010d}.png")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
