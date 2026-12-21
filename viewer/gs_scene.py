"""GS-Roam: 2DGS scene loading for VINGS-Mono full_map.ply.

Parses 2DGS-format PLY by property NAME (robust to ordering):
    xyz(3) normals(3) f_dc(3) f_rest(45) opacity(1) scale_0 scale_1 rot(4)

Produces render-ready (activated) tensors for diff-surfel-rasterization:
    xyz      (N,3) float32
    rgb      (N,3) float32 in [0,1] = clamp(f_dc * SH_C0 + 0.5)
    opacity  (N,1) float32 in [0,1] = sigmoid(raw)
    scaling  (N,2) float32, meters  = exp(raw)   <- (N,2), NOT (N,3): the
             vendored rasterizer reads scales as glm::vec2 (stride 2 floats)
             and its scale_to_mat() only uses x/y. Passing (N,3) would be
             silently misread as interleaved garbage.
    rotation (N,4) float32 (w,x,y,z), normalized.

torch is imported lazily so --make-fake / --help and the numpy-only smoke
checks work on hosts without torch installed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SH_C0 = 0.28209479177387814

# Standard 2DGS PLY layout (as written by VINGS-Mono / export_fullmap.py).
EXPECTED_PROPS = (
    ["x", "y", "z", "nx", "ny", "nz"]
    + ["f_dc_%d" % i for i in range(3)]
    + ["f_rest_%d" % i for i in range(45)]
    + ["opacity", "scale_0", "scale_1"]
    + ["rot_%d" % i for i in range(4)]
)

_PLY_TYPES = {
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
}


class PlyParseError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# PLY reading (uses plyfile when available, else a builtin binary/ascii parser)
# --------------------------------------------------------------------------- #

def _parse_header(fp) -> Tuple[str, int, List[Tuple[str, str]], int]:
    """Return (format, vertex_count, [(prop_name, np_dtype)], payload_offset)."""
    fp.seek(0)
    if fp.readline().strip() != b"ply":
        raise PlyParseError("not a PLY file (missing 'ply' magic)")

    fmt: Optional[str] = None
    n_verts: Optional[int] = None
    props: List[Tuple[str, str]] = []
    while True:
        line = fp.readline()
        if not line:
            raise PlyParseError("unterminated PLY header")
        tok = [t.decode("ascii", "replace") for t in line.strip().split()]
        if not tok:
            continue
        key = tok[0]
        if key == "format":
            fmt = tok[1]
        elif key == "element" and tok[1] == "vertex":
            n_verts = int(tok[2])
        elif key == "property" and len(tok) == 3 and tok[1] in _PLY_TYPES:
            props.append((tok[2], _PLY_TYPES[tok[1]]))
            # 'property list ...' rows (if any) are skipped: 2DGS maps are scalars.
        elif key == "end_header":
            break
    if fmt is None or n_verts is None:
        raise PlyParseError("PLY header missing 'format' or 'element vertex'")
    return fmt, n_verts, props, fp.tell()


def read_ply_vertices(path) -> Dict[str, np.ndarray]:
    """Read PLY vertex properties into a dict of numpy arrays (by name)."""
    path = str(path)
    try:
        from plyfile import PlyData  # type: ignore

        data = PlyData.read(path)["vertex"].data
        return {name: np.asarray(data[name]) for name in data.dtype.names}
    except ImportError:
        pass
    except Exception as exc:  # plyfile present but failed -> builtin parser
        print("[gs_scene] plyfile failed (%s); using builtin PLY parser" % exc)

    with open(path, "rb") as fp:
        fmt, n, props, offset = _parse_header(fp)
        if not props:
            raise PlyParseError("PLY has no scalar vertex properties")
        if fmt == "ascii":
            fp.seek(offset)
            cols: Dict[str, List[float]] = {name: [] for name, _ in props}
            for _ in range(n):
                vals = fp.readline().split()
                if len(vals) < len(props):
                    raise PlyParseError("truncated ascii PLY line")
                for (name, _t), raw in zip(props, vals):
                    cols[name].append(float(raw))
            return {k: np.asarray(v) for k, v in cols.items()}

        if fmt not in ("binary_little_endian", "binary_big_endian"):
            raise PlyParseError("unsupported PLY format '%s'" % fmt)
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(name, endian + t) for name, t in props])
        fp.seek(offset)
        buf = fp.read(dtype.itemsize * n)
        if len(buf) < dtype.itemsize * n:
            raise PlyParseError("truncated binary PLY payload")
        arr = np.frombuffer(buf, dtype=dtype, count=n)
        return {name: np.ascontiguousarray(arr[name]) for name in arr.dtype.names}


# --------------------------------------------------------------------------- #
# numpy-level property construction (unit-testable without torch)
# --------------------------------------------------------------------------- #

def _col(props: Dict[str, np.ndarray], name: str, n: int) -> np.ndarray:
    return np.asarray(props[name], dtype=np.float64).reshape(n)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def build_arrays(props: Dict[str, np.ndarray], warnings: Optional[List[str]] = None):
    """dict-of-columns -> (xyz, rgb, opacity, scaling, rotation) float64 arrays.

    scaling is (N,2); see module docstring. Pure numpy so it can be verified
    without torch.
    """
    if warnings is None:
        warnings = []
    if not props:
        raise PlyParseError("PLY has no vertex properties")
    n = len(next(iter(props.values())))
    if n == 0:
        raise ValueError("PLY contains 0 vertices")

    for axis in "xyz":
        if axis not in props:
            raise ValueError("PLY missing required property '%s'" % axis)
    xyz = np.stack([props["x"], props["y"], props["z"]], axis=1).astype(np.float64)

    # ---- color: f_dc (SH DC), else red/green/blue, else gray ----
    if all("f_dc_%d" % i in props for i in range(3)):
        f_dc = np.stack([props["f_dc_%d" % i] for i in range(3)], axis=1).astype(np.float64)
        rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0)
    elif all(c in props for c in ("red", "green", "blue")):
        rgb = np.stack([props["red"], props["green"], props["blue"]], axis=1).astype(np.float64)
        if rgb.max() > 1.5:  # uchar 0..255
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0.0, 1.0)
        warnings.append("no f_dc in PLY; using red/green/blue vertex colors")
    else:
        rgb = np.full((n, 3), 0.5)
        warnings.append("no f_dc / rgb in PLY; using gray 0.5")

    # ---- opacity: sigmoid(raw) ----
    if "opacity" in props:
        opacity = _sigmoid(_col(props, "opacity", n))
    else:
        opacity = np.ones(n)
        warnings.append("no opacity in PLY; using 1.0")

    # ---- scaling: exp(raw), 2 (2DGS) or 3 (3DGS) components ----
    if "scale_0" in props and "scale_1" in props:
        sd = 3 if "scale_2" in props else 2
        scaling = np.exp(np.stack([_col(props, "scale_%d" % i, n)
                                   for i in range(sd)], axis=1))
    else:
        raise ValueError("PLY missing scale_0/scale_1 (not a 2DGS PLY?)")
    scaling = np.clip(np.nan_to_num(scaling, nan=1e-4, posinf=1e4), 1e-8, 1e4)

    # ---- rotation: (w,x,y,z) normalized ----
    if all("rot_%d" % i in props for i in range(4)):
        rot = np.stack([props["rot_%d" % i] for i in range(4)], axis=1).astype(np.float64)
    else:
        rot = np.zeros((n, 4))
        rot[:, 0] = 1.0
        warnings.append("no rotation in PLY; using identity quaternion")
    rot = np.nan_to_num(rot, nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(rot, axis=1, keepdims=True)
    bad = (norm < 1e-12)[:, 0]
    if bad.any():
        rot[bad] = (1.0, 0.0, 0.0, 0.0)
        norm[bad] = 1.0
    rot = rot / norm

    xyz = np.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0)
    return xyz, rgb, opacity.reshape(n, 1), scaling, rot


# --------------------------------------------------------------------------- #
# torch scene container
# --------------------------------------------------------------------------- #

class GaussianScene:
    """Render-ready 2D Gaussian scene; tensors resident on one torch device."""

    def __init__(self, xyz, rgb, opacity, scaling, rotation, meta=None):
        self.xyz = xyz            # (N,3) torch float32
        self.rgb = rgb            # (N,3) torch float32 in [0,1]
        self.opacity = opacity    # (N,1) torch float32 in [0,1]
        self.scaling = scaling    # (N,2) 2DGS or (N,3) 3DGS, torch float32, meters
        self.rotation = rotation  # (N,4) torch float32 (w,x,y,z), unit
        self.scale_dim = int(scaling.shape[1])
        self.meta = dict(meta or {})

    @property
    def count(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def device(self):
        return self.xyz.device

    def to(self, device):
        self.xyz = self.xyz.to(device)
        self.rgb = self.rgb.to(device)
        self.opacity = self.opacity.to(device)
        self.scaling = self.scaling.to(device)
        self.rotation = self.rotation.to(device)
        return self

    def stats(self) -> Dict[str, Any]:
        lo = self.xyz.min(dim=0).values.detach().cpu().numpy()
        hi = self.xyz.max(dim=0).values.detach().cpu().numpy()
        centroid = self.xyz.mean(dim=0).detach().cpu().numpy()
        out = {
            "num_gaussians": self.count,
            "bbox_min": [round(float(v), 4) for v in lo],
            "bbox_max": [round(float(v), 4) for v in hi],
            "extent": [round(float(v), 4) for v in (hi - lo)],
            "centroid": [round(float(v), 4) for v in centroid],
            "scale_mean": float(self.scaling.mean().cpu()),
            "scale_max": float(self.scaling.max().cpu()),
            "opacity_mean": float(self.opacity.mean().cpu()),
            "device": str(self.device),
        }
        for k, v in self.meta.items():
            if k != "warnings":
                out[k] = v
        return out


def load_2dgs_ply(path, device="cuda:0", verbose=True, max_points=None) -> GaussianScene:
    """Load a 2DGS PLY into GPU tensors ready for diff-surfel-rasterization.

    max_points: 可选, 超过该值时随机下采样(大场景漫游用, 降光栅化负载).
    """
    import torch

    props = read_ply_vertices(path)
    warnings: List[str] = []
    xyz, rgb, opacity, scaling, rot = build_arrays(props, warnings)

    n = xyz.shape[0]
    if max_points is not None and n > int(max_points):
        sel = np.random.default_rng(0).choice(n, int(max_points), replace=False)
        xyz, rgb, opacity = xyz[sel], rgb[sel], opacity[sel]
        scaling, rot = scaling[sel], rot[sel]
        warnings.append("downsampled %d -> %d gaussians (max_points)" % (n, len(sel)))

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (%s) but torch.cuda is not available" % device)

    scene = GaussianScene(
        xyz=torch.from_numpy(np.ascontiguousarray(xyz, dtype=np.float32)).to(dev),
        rgb=torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32)).to(dev),
        opacity=torch.from_numpy(np.ascontiguousarray(opacity, dtype=np.float32)).to(dev),
        scaling=torch.from_numpy(np.ascontiguousarray(scaling, dtype=np.float32)).to(dev),
        rotation=torch.from_numpy(np.ascontiguousarray(rot, dtype=np.float32)).to(dev),
        meta={"source": str(path), "warnings": warnings},
    )
    if verbose:
        st = scene.stats()
        print("[gs_scene] %s: %d gaussians on %s" % (Path(path).name, st["num_gaussians"], dev))
        print("[gs_scene] bbox min=%s max=%s" % (st["bbox_min"], st["bbox_max"]))
        for w in warnings:
            print("[gs_scene] warning: %s" % w)
    return scene
