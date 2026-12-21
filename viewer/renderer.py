"""GS-Roam: single-frame 2DGS renderer wrapping diff-surfel-rasterization.

API facts verified against the vendored source
(third_party/VINGS-Mono/submodules/diff-surfel-rasterization/):

1. SCALES must be (N,2) float32 contiguous. cuda_rasterizer/forward.cu
   preprocessCUDA takes `const glm::vec2* scales` (stride 2 floats) and
   auxiliary.h scale_to_mat() sets only S[0][0]/S[1][1] (S[2][2] commented
   out). Passing (N,3) is silently misread.

2. The python wrapper returns `(color, radii, depth)` where `color` is
   out_color with shape EXACTLY (3,H,W) (rasterize_points.cu:
   torch::full({NUM_CHANNELS,H,W}), NUM_CHANNELS=3). The third return is
   out_others (7,H,W) = depth/alpha/normal/dist (not needed for RGB).

3. projmatrix = (P @ w2c) transposed before passing (row-major buffer ==
   column-major math matrix, matching transformPoint4x4's indexing).
   P adapts to arbitrary cx,cy (VINGS's getProjectionMatrix assumes center).

4. `pixel_mask` is a REQUIRED field of the vendored GaussianRasterizationSettings
   (bool tensor (H*W,)) but is only consumed in backward; `scores` (N,2) and
   `means2D` are likewise never forwarded to the C++ forward call, so None
   is fine for inference (storage_manage.py renders exactly this way).

5. in_frustum() hard-culls at view-space z <= 0.2 (independent of znear);
   zfar does not cull color. Quaternion memory order is (w,x,y,z).

All matrix math is pure numpy (unit-testable without torch); only the final
4x4s and the rasterizer call need CUDA.
"""
from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Intrinsics",
    "get_world2view",
    "get_projection_matrix",
    "build_full_proj",
    "GaussianRenderer",
    "render_frame",
]


# --------------------------------------------------------------------------- #
# Camera math (numpy, float64)
# --------------------------------------------------------------------------- #

@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    W: int
    H: int

    def scaled_to(self, W: int, H: int) -> "Intrinsics":
        """Rescale intrinsics from stored resolution to (W,H), FOV-preserving."""
        if W == self.W and H == self.H:
            return self
        s = self.__class__(
            fx=self.fx * W / self.W,
            fy=self.fy * H / self.H,
            cx=self.cx * W / self.W,
            cy=self.cy * H / self.H,
            W=W, H=H,
        )
        return s


def validate_c2w(c2w) -> np.ndarray:
    c2w = np.asarray(c2w, dtype=np.float64)
    if c2w.shape != (4, 4):
        raise ValueError("c2w must be 4x4, got %s" % (c2w.shape,))
    if not np.all(np.isfinite(c2w)):
        raise ValueError("c2w contains NaN/Inf")
    return c2w


def get_world2view(c2w: np.ndarray) -> np.ndarray:
    """c2w (4x4, rigid) -> w2c. Uses the rigid inverse (R^T, -R^T t)."""
    c2w = validate_c2w(c2w)
    R = c2w[:3, :3]
    t = c2w[:3, 3]
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -R.T @ t
    return w2c


def get_projection_matrix(fx: float, fy: float, cx: float, cy: float,
                          W: int, H: int, znear: float = 0.01,
                          zfar: float = 1000.0) -> np.ndarray:
    """Pinhole projection (camera space -> clip space) for ARBITRARY cx,cy.

    Equivalent to 3DGS/2DGS getProjectionMatrix when cx=W/2, cy=H/2:
        P[0,0]=1/tanHalfFovX=2fx/W, P[1,1]=1/tanHalfFovY=2fy/H,
        P[0,2]=P[1,2]=0, standard z rows, P[3,2]=1.
    Pixel mapping after divide-by-w: u = fx*x/z + cx, v = fy*y/z + cy.
    """
    if fx <= 0 or fy <= 0:
        raise ValueError("focal lengths must be positive")
    if not (0 < znear < zfar):
        raise ValueError("need 0 < znear < zfar")
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * fx / W
    P[1, 1] = 2.0 * fy / H
    P[0, 2] = 2.0 * cx / W - 1.0
    P[1, 2] = 2.0 * cy / H - 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    return P


def build_full_proj(w2c: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """full_proj = proj @ w2c (math matrices). Pass `.T` to the rasterizer."""
    return proj @ w2c


def campos_from_c2w(c2w: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(validate_c2w(c2w)[:3, 3], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Renderer
# --------------------------------------------------------------------------- #

class GaussianRenderer:
    """Renders a resident-GPU GaussianScene frame by frame.

    Per frame only the two 4x4 matrices + campos (a few hundred bytes) cross
    to the GPU; scene tensors never move.
    """

    def __init__(self, device: str = "cuda:0", znear: float = 0.01,
                 zfar: float = 1000.0):
        import torch
        import diff_surfel_rasterization as dsr

        self.torch = torch
        self._rasterize = dsr.rasterize_gaussians
        self._settings_cls = dsr.GaussianRasterizationSettings
        try:
            import diff_gaussian_rasterization as dgr
            self._gs3d_settings_cls = dgr.GaussianRasterizationSettings
            self._gs3d_rasterize = dgr.GaussianRasterizer
        except ImportError:
            self._gs3d_settings_cls = None
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (%s) but unavailable" % device)
        self.znear = float(znear)
        self.zfar = float(zfar)

        # ---- capability introspection (vendored fork vs upstream variants) --
        params = inspect.signature(self._rasterize).parameters
        self._has_scores = "scores" in params
        self._has_pixel_mask = "pixel_mask" in getattr(
            self._settings_cls, "_fields", ())

        self._bg_cache: Dict[Tuple[float, float, float], object] = {}
        self._pixel_mask_cache: Dict[Tuple[int, int], object] = {}
        self._means2d_cache: Dict[Tuple[int, object], object] = {}
        self._means2d_none_ok = True  # flip off if a fallback proves otherwise

    # --------------------------- small helpers --------------------------- #

    def _bg_tensor(self, bg: Sequence[float]):
        torch = self.torch
        key = (float(bg[0]), float(bg[1]), float(bg[2]))
        t = self._bg_cache.get(key)
        if t is None:
            t = torch.tensor(key, dtype=torch.float32,
                             device=self.device).contiguous()
            self._bg_cache[key] = t
        return t

    def _pixel_mask(self, H: int, W: int):
        torch = self.torch
        key = (H, W)
        t = self._pixel_mask_cache.get(key)
        if t is None:
            t = torch.ones(H * W, dtype=torch.bool, device=self.device)
            self._pixel_mask_cache[key] = t
        return t

    def _means2d(self, n: int):
        torch = self.torch
        key = (n, self.device)
        t = self._means2d_cache.get(key)
        if t is None:
            t = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
            self._means2d_cache[key] = t
        return t

    def _raster_settings(self, H: int, W: int, tanfovx: float, tanfovy: float,
                         view_t, proj_t, campos_t, bg_t):
        fields = {
            "image_height": int(H),
            "image_width": int(W),
            "tanfovx": float(tanfovx),
            "tanfovy": float(tanfovy),
            "bg": bg_t,
            "scale_modifier": 1.0,
            "viewmatrix": view_t,
            "projmatrix": proj_t,
            "sh_degree": 0,
            "campos": campos_t,
            "prefiltered": False,
            "debug": False,
        }
        if self._has_pixel_mask:
            fields["pixel_mask"] = self._pixel_mask(H, W)
        return self._settings_cls(**fields)

    def _invoke(self, means3d, colors, opacities, scales, rots, settings):
        """Call rasterize_gaussians positionally (order differs across forks)."""
        torch = self.torch
        shs = torch.empty(0, dtype=torch.float32, device=self.device)
        means2d = None if self._means2d_none_ok else self._means2d(means3d.shape[0])
        args = [means3d, means2d, shs, colors, opacities, scales, rots]
        if self._has_scores:
            args.append(None)  # scores: unused by the C++ forward
        args.append(torch.empty(0, dtype=torch.float32,
                                device=self.device))  # cov3Ds_precomp: 空张量=由scales现算
        args.append(settings)
        try:
            return self._rasterize(*args)
        except TypeError:
            # Older/newer fork with a different signature: retry with a real
            # means2D tensor and without the scores slot.
            self._means2d_none_ok = False
            args[1] = self._means2d(means3d.shape[0])
            return self._rasterize(*args)

    # ------------------------------ render ------------------------------- #

    def _render_3dgs(self, scene, c2w, intr, H, W, view_t, proj_t, campos_t,
                     bg_t, w2c):
        """Standard 3DGS via patched 5-channel rasterizer (rgb+depth+alpha)."""
        import numpy as _np
        torch = self.torch
        if self._gs3d_settings_cls is None:
            raise RuntimeError("3DGS PLY needs diff_gaussian_rasterization")
        xyz = scene.xyz
        pc = xyz @ torch.as_tensor(w2c[:3, :3], dtype=torch.float32,
                                   device=self.device).T \
            + torch.as_tensor(_np.ascontiguousarray(w2c[:3, 3]), dtype=torch.float32,
                              device=self.device)
        z_s = pc[:, 2].contiguous()
        colors5 = torch.cat([scene.rgb, z_s.unsqueeze(1),
                             torch.ones_like(z_s).unsqueeze(1)], 1).contiguous()
        bg5 = torch.cat([bg_t, torch.zeros(2, device=self.device)])
        settings = self._gs3d_settings_cls(
            image_height=int(H), image_width=int(W),
            tanfovx=W / (2.0 * intr.fx), tanfovy=H / (2.0 * intr.fy),
            bg=bg5, scale_modifier=1.0, viewmatrix=view_t, projmatrix=proj_t,
            sh_degree=0, campos=campos_t, prefiltered=False, debug=False)
        rasterizer = self._gs3d_rasterize(raster_settings=settings)
        with torch.no_grad():
            out, _radii = rasterizer(
                means3D=xyz, means2D=torch.zeros_like(xyz), shs=None,
                colors_precomp=colors5, opacities=scene.opacity,
                scales=scene.scaling, rotations=scene.rotation,
                cov3D_precomp=None)
            img = out[:3].clamp(0.0, 1.0).mul_(255.0).round_()
            img = img.to(torch.uint8).permute(1, 2, 0).contiguous()
            return img.cpu().numpy()

    def render(self, scene, c2w, intr: Intrinsics,
               bg: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        """Render one frame. Returns (H,W,3) uint8 RGB."""
        torch = self.torch
        c2w = validate_c2w(c2w)
        H, W = int(intr.H), int(intr.W)
        if H <= 0 or W <= 0:
            raise ValueError("invalid image size %dx%d" % (W, H))
        if scene.count == 0:
            return np.tile(np.asarray(bg, dtype=np.float32) * 255.0,
                           (H, W, 1)).round().astype(np.uint8)
        if str(scene.device) != str(self.device):
            scene.to(self.device)

        # Camera / projection matrices (numpy float64 -> tiny GPU tensors).
        w2c = get_world2view(c2w)
        proj = get_projection_matrix(intr.fx, intr.fy, intr.cx, intr.cy,
                                     W, H, self.znear, self.zfar)
        full = build_full_proj(w2c, proj)
        view_t = torch.from_numpy(np.ascontiguousarray(w2c.T)).float().to(self.device)
        proj_t = torch.from_numpy(np.ascontiguousarray(full.T)).float().to(self.device)
        campos_t = torch.from_numpy(campos_from_c2w(c2w)).float().to(self.device)

        bg_t = self._bg_tensor(bg)
        if getattr(scene, "scale_dim", 2) == 3:
            return self._render_3dgs(scene, c2w, intr, H, W, view_t, proj_t,
                                     campos_t, bg_t, w2c)
        settings = self._raster_settings(
            H, W,
            tanfovx=W / (2.0 * intr.fx),   # consistent: focal_x=W/(2*tanfovx)=fx
            tanfovy=H / (2.0 * intr.fy),
            view_t=view_t, proj_t=proj_t, campos_t=campos_t, bg_t=bg_t)

        with torch.no_grad():
            color, _radii, _others = self._invoke(
                means3d=scene.xyz, colors=scene.rgb, opacities=scene.opacity,
                scales=scene.scaling, rots=scene.rotation, settings=settings)
            # color: (3,H,W) float32 (NUM_CHANNELS==3, verified in source);
            # [:3] keeps it correct even for 4-channel forks.
            img = color[:3].clamp(0.0, 1.0).mul_(255.0).round_()
            img = img.to(torch.uint8).permute(1, 2, 0).contiguous()
            return img.cpu().numpy()


def render_frame(scene, c2w, intr: Intrinsics, device: str = "cuda:0",
                 bg: Sequence[float] = (0.0, 0.0, 0.0), **kw) -> np.ndarray:
    """One-shot convenience: builds a cached renderer on first call."""
    global _ONE_SHOT_RENDERER
    if _ONE_SHOT_RENDERER is None or str(_ONE_SHOT_RENDERER.device) != str(device):
        _ONE_SHOT_RENDERER = GaussianRenderer(device=device, **kw)
    return _ONE_SHOT_RENDERER.render(scene, c2w, intr, bg=bg)


_ONE_SHOT_RENDERER: Optional[GaussianRenderer] = None
