#!/usr/bin/env python3
"""DiskChunGS chunk .bin -> standard 3DGS PLY.

chunk layout (src/model/model_storage.cpp):
  u32 magic=0x43484E4B, u32 version, i64 chunk_id, u32 num_points
  9 tensors (TensorHeader + data): xyz, features_dc, features_rest,
    scaling, rotation, opacity, exist_since, position_lrs, gaussian_ids
  6 param groups: i64 step + 2 tensors (exp_avg, exp_avg_sq)
TensorHeader: u32 dims, u32 sizes[8], u32 dtype, u64 data_size  (52 bytes)
dtype codes = torch ScalarType (float32=6, int64=4, ...)
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = 0x43484E4B
HDR_FMT = "<I8xIQ"  # u32 dims, u32[8] sizes (8xI), u64 data_size = 52B
DTYPE_NP = {6: np.float32, 4: np.int64, 3: np.int32, 5: np.float16,
            7: np.float64, 0: np.uint8, 11: np.bool_}


def read_header(f):
    raw = f.read(48)
    if len(raw) < 48:
        raise EOFError("truncated TensorHeader")
    dims, = struct.unpack_from("<I", raw, 0)
    sizes = struct.unpack_from("<8I", raw, 4)[:dims]
    dtype, = struct.unpack_from("<I", raw, 36)
    dsize, = struct.unpack_from("<Q", raw, 40)
    return list(sizes), dtype, dsize


def read_tensor(f):
    sizes, dtype, dsize = read_header(f)
    dt = DTYPE_NP[dtype]
    arr = np.frombuffer(f.read(dsize), dtype=dt)
    return arr.reshape(sizes) if sizes else arr


def parse_chunk(path):
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        if magic != MAGIC:
            raise ValueError(f"{path.name}: bad magic 0x{magic:08X}")
        chunk_id, num_points = struct.unpack("<qI", f.read(12))
        t = {}
        for name in ("xyz", "features_dc", "features_rest", "scaling",
                     "rotation", "opacity", "exist_since", "position_lrs",
                     "gaussian_ids"):
            t[name] = read_tensor(f)
        for _ in range(6):  # optimizer states: skip
            f.read(8)
            read_tensor(f)
            read_tensor(f)
        if f.read(1):
            print(f"warn: {path.name} has trailing bytes", file=sys.stderr)
        if t["xyz"].shape[0] != num_points:
            raise ValueError(f"{path.name}: count mismatch")
        return chunk_id, t


def write_ply(out, xyz, f_dc, f_rest, opacity, scale, rot):
    n = xyz.shape[0]
    props = ([("x", "float"), ("y", "float"), ("z", "float"),
              ("nx", "float"), ("ny", "float"), ("nz", "float")] +
             [(f"f_dc_{i}", "float") for i in range(3)] +
             [(f"f_rest_{i}", "float") for i in range(f_rest.shape[1])] +
             [("opacity", "float")] +
             [(f"scale_{i}", "float") for i in range(3)] +
             [(f"rot_{i}", "float") for i in range(4)])
    header = ["ply", "format binary_little_endian 1.0",
              f"element vertex {n}"]
    header += [f"property {t} {p}" for p, t in props]
    header += ["end_header"]
    data = np.empty(n, dtype=np.dtype(props))
    data["x"], data["y"], data["z"] = xyz.T
    data["nx"] = data["ny"] = data["nz"] = 0.0
    data["f_dc_0"], data["f_dc_1"], data["f_dc_2"] = f_dc.T
    for i in range(f_rest.shape[1]):
        data[f"f_rest_{i}"] = f_rest[:, i]
    data["opacity"] = opacity[:, 0]
    data["scale_0"], data["scale_1"], data["scale_2"] = scale.T
    data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"] = rot.T
    with open(out, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(Path(args.chunks).glob("*.bin"))
    if not files:
        sys.exit(f"no .bin under {args.chunks}")

    total = 0
    xyz_l, fdc_l, fr_l, op_l, sc_l, ro_l = [], [], [], [], [], []
    manifest = Path(args.chunks).with_name("chunk_manifest.json")
    if manifest.exists():
        n_exp = sum(json.loads(manifest.read_text())["chunk_gaussian_counts"])
        print(f"manifest expects {n_exp} gaussians in {len(files)} chunks")
    for p in files:
        cid, t = parse_chunk(p)
        total += t["xyz"].shape[0]
        xyz_l.append(t["xyz"].astype(np.float32))
        fdc_l.append(t["features_dc"].reshape(t["features_dc"].shape[0], -1).astype(np.float32))
        fr_l.append(t["features_rest"].reshape(t["features_rest"].shape[0], -1).astype(np.float32))
        op_l.append(t["opacity"].astype(np.float32))
        sc_l.append(t["scaling"].astype(np.float32))
        ro_l.append(t["rotation"].astype(np.float32))

    xyz = np.concatenate(xyz_l); fdc = np.concatenate(fdc_l)
    fr = np.concatenate(fr_l); op = np.concatenate(op_l)
    sc = np.concatenate(sc_l); ro = np.concatenate(ro_l)
    print(f"parsed {len(files)} chunks, {total} gaussians")
    print(f"shapes: xyz{xyz.shape} fdc{fdc.shape} fr{fr.shape} "
          f"op{op.shape} sc{sc.shape} ro{ro.shape}")

    write_ply(args.out, xyz, fdc, fr, op, sc, ro)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
