"""Low-level computer-vision, CIELAB, morphology, resampling, and stdio utilities.

Uses scipy.ndimage when installed (~100x faster C-backed labeling & filtering)
with clean pure-NumPy / Python fallbacks for full portability.
"""

from collections import deque
import math
import sys

import numpy as np

try:
    from scipy import ndimage as _ndi
    _HAS_SCIPY = True
except ImportError:
    _ndi = None
    _HAS_SCIPY = False

_ndimage = _ndi
_CONN4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_CONN8 = np.ones((3, 3), dtype=bool)


def configure_utf8_stdio():
    """Safely configure UTF-8 stdout/stderr on Windows consoles without crashing on pipes."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def rgb_to_lab(rgb):
    """Vectorized sRGB [0..255] -> CIELAB (D65)."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(arr.shape[:2] + (3,), dtype=np.float32) if arr.ndim >= 2 else np.zeros((0, 0, 3), dtype=np.float32)
    if arr.ndim == 2:
        arr = np.broadcast_to(arr[..., None], arr.shape + (3,))
    elif arr.ndim == 3 and arr.shape[2] in (1, 2):
        arr = np.broadcast_to(arr[..., :1], arr.shape[:2] + (3,))
    rgb3 = arr[..., :3]
    if not np.all(np.isfinite(rgb3)):
        rgb3 = np.nan_to_num(rgb3, nan=0.0, posinf=255.0, neginf=0.0)
    s = np.clip(rgb3 / 255.0, 0.0, 1.0)
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    X = (lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375) / 0.95047
    Y = (lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750) / 1.00000
    Z = (lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _f(t):
        return np.where(t > eps, np.cbrt(np.maximum(t, 1e-12)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = _f(X), _f(Y), _f(Z)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1).astype(np.float32)


def sobel_grad(L):
    """Normalized 3x3 Sobel gradient magnitude on a 2D float image."""
    arr = np.asarray(L, dtype=np.float32)
    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros_like(arr, dtype=np.float32)
    p = np.pad(arr, 1, mode="edge")
    gx = (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    return (np.hypot(gx, gy) / 4.0).astype(np.float32)


def _rgb_max_grad(rgb):
    """Per-channel max 3x3 Sobel gradient magnitude across RGB so isoluminant edges never vanish."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(arr.shape[:2], dtype=np.float32) if arr.ndim >= 2 else np.zeros((0, 0), dtype=np.float32)
    if arr.ndim == 2:
        return sobel_grad(arr)
    g0 = sobel_grad(arr[..., 0])
    g1 = sobel_grad(arr[..., 1])
    g2 = sobel_grad(arr[..., 2])
    return np.maximum(np.maximum(g0, g1), g2)


def gaussian_blur(img, sigma=2.0, use_scipy=True):
    """Fast vectorized separable Gaussian blur (scipy.ndimage or low-RAM O(H*W) NumPy loop)."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.size == 0 or sigma <= 0.0:
        return arr.copy()
    if use_scipy and _HAS_SCIPY:
        sig = (sigma, sigma) if arr.ndim == 2 else (sigma, sigma, 0.0)
        return _ndi.gaussian_filter(arr, sigma=sig, mode="nearest").astype(np.float32)

    rad = max(1, int(round(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    weights = [float(w) for w in k.tolist()]

    def _blur2d(plane):
        ph, pw = plane.shape
        px = np.pad(plane, ((0, 0), (rad, rad)), mode="edge")
        tmp = np.zeros((ph, pw), dtype=np.float32)
        for i, w in enumerate(weights):
            tmp += w * px[:, i:i + pw]
        py = np.pad(tmp, ((rad, rad), (0, 0)), mode="edge")
        res = np.zeros((ph, pw), dtype=np.float32)
        for i, w in enumerate(weights):
            res += w * py[i:i + ph, :]
        return res

    if arr.ndim == 2:
        return _blur2d(arr)
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        out[..., c] = _blur2d(arr[..., c])
    return out


def dilate1(mask):
    """1-pixel 8-connected binary dilation."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return m.copy()
    p = np.pad(m, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
        | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
        | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
    )


def erode1(mask):
    """1-pixel 8-connected binary erosion."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return m.copy()
    p = np.pad(m, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
        & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
        & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
    )


def erode(mask, radius=4):
    """4-connected iterative binary erosion."""
    out = np.asarray(mask, dtype=bool).copy()
    if out.size == 0 or radius <= 0:
        return out
    if _HAS_SCIPY:
        return _ndi.binary_erosion(out, structure=_CONN4, iterations=radius, border_value=0)
    for _ in range(radius):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return out


def label_components(mask, conn8=False, use_scipy=True):
    """Label connected components (1..N) of boolean mask. Returns (labels_int32, count)."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return np.zeros_like(m, dtype=np.int32), 0
    if use_scipy and _HAS_SCIPY:
        struct = _CONN8 if conn8 else _CONN4
        lbl, ncomp = _ndi.label(m, structure=struct)
        return lbl.astype(np.int32), int(ncomp)

    H, W = m.shape
    lbl = np.zeros((H, W), dtype=np.int32)
    cur = 0
    nbrs = (
        ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        if conn8 else ((-1, 0), (1, 0), (0, -1), (0, 1))
    )
    ys, xs = np.where(m)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lbl[y0, x0] != 0:
            continue
        cur += 1
        lbl[y0, x0] = cur
        q = deque([(y0, x0)])
        while q:
            cy, cx = q.popleft()
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W and m[ny, nx] and lbl[ny, nx] == 0:
                    lbl[ny, nx] = cur
                    q.append((ny, nx))
    return lbl, cur


def flood_from_seeds(allowed, seeds, use_scipy=True):
    """4-connected flood-fill inside `allowed` starting from `(y, x)` seed coordinates."""
    alw = np.asarray(allowed, dtype=bool)
    if alw.size == 0 or alw.shape[0] == 0 or alw.shape[1] == 0:
        return np.zeros_like(alw, dtype=bool)
    H, W = alw.shape
    if len(seeds) == 0:
        return np.zeros((H, W), dtype=bool)
    seeds_arr = np.asarray(seeds, dtype=np.int64)
    valid_s = (
        (seeds_arr[:, 0] >= 0) & (seeds_arr[:, 0] < H)
        & (seeds_arr[:, 1] >= 0) & (seeds_arr[:, 1] < W)
    )
    seeds_arr = seeds_arr[valid_s]
    if len(seeds_arr) == 0:
        return np.zeros((H, W), dtype=bool)

    if use_scipy and _HAS_SCIPY:
        lbl, ncomp = _ndi.label(alw, structure=_CONN4)
        if ncomp == 0:
            return np.zeros((H, W), dtype=bool)
        hit = lbl[seeds_arr[:, 0], seeds_arr[:, 1]]
        hit = np.unique(hit[hit > 0])
        if len(hit) == 0:
            return np.zeros((H, W), dtype=bool)
        lut = np.zeros(ncomp + 1, dtype=bool)
        lut[hit] = True
        return lut[lbl]

    vis = np.zeros((H, W), dtype=bool)
    q = deque()
    for y, x in seeds_arr.tolist():
        if alw[y, x] and not vis[y, x]:
            vis[y, x] = True
            q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < H and 0 <= nx < W and alw[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    return vis


def largest_component(mask, use_scipy=True):
    """Keep only the single largest 4-connected foreground component."""
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return np.zeros_like(m, dtype=bool)
    lbl, ncomp = label_components(m, conn8=False, use_scipy=use_scipy)
    if ncomp <= 0:
        return np.zeros_like(m, dtype=bool)
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    best_lbl = int(np.argmax(counts))
    if best_lbl == 0:
        return np.zeros_like(m, dtype=bool)
    return lbl == best_lbl


def keep_significant_components(mask, min_rel_frac=0.15, min_px=25, use_scipy=True):
    """Keep all 4-connected components >= max(min_px, min_rel_frac * max_comp_size)."""
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return np.zeros_like(m, dtype=bool)
    lbl, ncomp = label_components(m, conn8=False, use_scipy=use_scipy)
    if ncomp <= 0:
        return np.zeros_like(m, dtype=bool)
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    max_cnt = int(counts.max())
    if max_cnt <= 0:
        return np.zeros_like(m, dtype=bool)
    thresh = max(int(min_px), int(math.floor(max_cnt * min_rel_frac)))
    keep = counts >= thresh
    keep[0] = False
    return keep[lbl]


def fill_internal_holes(mask, use_scipy=True):
    """Fill 4-connected interior holes not touching the image border."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or m.shape[0] == 0 or m.shape[1] == 0:
        return m.copy()
    if use_scipy and _HAS_SCIPY:
        return _ndi.binary_fill_holes(m).astype(bool)
    H, W = m.shape
    inv = ~m
    seeds = []
    xs = np.where(inv[0, :])[0]
    if len(xs):
        seeds.extend((0, int(x)) for x in xs)
    xs = np.where(inv[H - 1, :])[0]
    if len(xs):
        seeds.extend((H - 1, int(x)) for x in xs)
    ys = np.where(inv[:, 0])[0]
    if len(ys):
        seeds.extend((int(y), 0) for y in ys)
    ys = np.where(inv[:, W - 1])[0]
    if len(ys):
        seeds.extend((int(y), W - 1) for y in ys)
    ext = flood_from_seeds(inv, seeds, use_scipy=False)
    return ~ext


def resample_array(arr, crown_y, scale, cx, out_h, out_w, y_dst=0.0, fill_val=0, interp="auto"):
    """Isotropic resample mapping `(crown_y, cx) -> (y_dst, out_w/2)` with `nearest` or pre-filtered `bilinear`."""
    src = np.asarray(arr)
    if out_h <= 0 or out_w <= 0:
        shape = (max(0, int(out_h)), max(0, int(out_w))) if src.ndim <= 2 else (max(0, int(out_h)), max(0, int(out_w)), src.shape[2])
        return np.full(shape, fill_val, dtype=src.dtype if src.dtype != object else np.float32)
    if src.size == 0 or src.ndim < 2 or src.shape[0] == 0 or src.shape[1] == 0 or scale <= 0.0:
        shape = (int(out_h), int(out_w)) if src.ndim <= 2 else (int(out_h), int(out_w), src.shape[2])
        return np.full(shape, fill_val, dtype=src.dtype if src.dtype != object else np.float32)

    if interp == "auto":
        use_bilinear = bool(np.issubdtype(src.dtype, np.floating))
    elif interp == "bilinear":
        use_bilinear = True
    else:
        use_bilinear = False

    h, w = src.shape[:2]
    ys_out = np.arange(out_h, dtype=np.float64)
    xs_out = np.arange(out_w, dtype=np.float64)
    sy_f = float(crown_y) + (ys_out - float(y_dst)) / float(scale)
    sx_f = float(cx) + (xs_out - float(out_w) * 0.5) / float(scale)

    if not use_bilinear:
        sy = np.round(sy_f).astype(np.int32)
        sx = np.round(sx_f).astype(np.int32)
        vy = (sy >= 0) & (sy < h)
        vx = (sx >= 0) & (sx < w)
        syc = np.clip(sy, 0, h - 1)
        sxc = np.clip(sx, 0, w - 1)
        valid = vy[:, None] & vx[None, :]
        if src.ndim == 2:
            out = src[syc[:, None], sxc[None, :]]
            return np.where(valid, out, fill_val)
        out = src[syc[:, None], sxc[None, :], :]
        return np.where(valid[:, :, None], out, fill_val)

    vy = (sy_f >= -0.5) & (sy_f <= h - 0.5)
    vx = (sx_f >= -0.5) & (sx_f <= w - 0.5)
    valid = vy[:, None] & vx[None, :]
    if not np.any(valid):
        shape = (int(out_h), int(out_w)) if src.ndim == 2 else (int(out_h), int(out_w), src.shape[2])
        return np.full(shape, fill_val, dtype=np.float32)

    work = src.astype(np.float32, copy=False)
    sy_work = sy_f
    sx_work = sx_f
    wh, ww = h, w
    if scale < 0.75:
        aa_sig = min(3.0, 0.35 / float(scale))
        pad = int(math.ceil(3.0 * aa_sig)) + 2
        ry0 = max(0, int(math.floor(float(sy_f.min()))) - pad)
        ry1 = min(h, int(math.ceil(float(sy_f.max()))) + pad + 1)
        rx0 = max(0, int(math.floor(float(sx_f.min()))) - pad)
        rx1 = min(w, int(math.ceil(float(sx_f.max()))) + pad + 1)
        if ry1 > ry0 and rx1 > rx0:
            if ry0 > 0 or ry1 < h or rx0 > 0 or rx1 < w:
                work = gaussian_blur(work[ry0:ry1, rx0:rx1], sigma=aa_sig)
                sy_work = sy_f - float(ry0)
                sx_work = sx_f - float(rx0)
                wh, ww = work.shape[:2]
            else:
                work = gaussian_blur(work, sigma=aa_sig)

    y0 = np.floor(sy_work).astype(np.int32)
    x0 = np.floor(sx_work).astype(np.int32)
    wy = (sy_work - y0).astype(np.float32)
    wx = (sx_work - x0).astype(np.float32)
    y0c = np.clip(y0, 0, wh - 1)
    y1c = np.clip(y0 + 1, 0, wh - 1)
    x0c = np.clip(x0, 0, ww - 1)
    x1c = np.clip(x0 + 1, 0, ww - 1)

    if work.ndim == 2:
        v00 = work[y0c[:, None], x0c[None, :]]
        v01 = work[y0c[:, None], x1c[None, :]]
        v10 = work[y1c[:, None], x0c[None, :]]
        v11 = work[y1c[:, None], x1c[None, :]]
        wy2 = wy[:, None]
        wx2 = wx[None, :]
        val = (1.0 - wy2) * ((1.0 - wx2) * v00 + wx2 * v01) + wy2 * ((1.0 - wx2) * v10 + wx2 * v11)
        return np.where(valid, val, np.float32(fill_val)).astype(np.float32)

    v00 = work[y0c[:, None], x0c[None, :], :]
    v01 = work[y0c[:, None], x1c[None, :], :]
    v10 = work[y1c[:, None], x0c[None, :], :]
    v11 = work[y1c[:, None], x1c[None, :], :]
    wy2 = wy[:, None, None]
    wx2 = wx[None, :, None]
    val = (1.0 - wy2) * ((1.0 - wx2) * v00 + wx2 * v01) + wy2 * ((1.0 - wx2) * v10 + wx2 * v11)
    fv = np.asarray(fill_val, dtype=np.float32)
    return np.where(valid[:, :, None], val, fv).astype(np.float32)


def row_bounds_vectorized(mask):
    """Fast vectorized per-row foreground bounds via np.argmax.

    Returns `(has_px, x_min, x_max, counts)` each of length `H`.
    Where `has_px` is False, `x_min` and `x_max` are 0 and `counts` is 0.
    """
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or m.ndim < 2:
        H = m.shape[0] if m.ndim >= 1 else 0
        return np.zeros(H, dtype=bool), np.zeros(H, dtype=np.int32), np.zeros(H, dtype=np.int32), np.zeros(H, dtype=np.int64)
    H, W = m.shape
    counts = m.sum(axis=1)
    has_px = counts > 0
    if W == 0:
        return has_px, np.zeros(H, dtype=np.int32), np.zeros(H, dtype=np.int32), counts
    x_min = np.argmax(m, axis=1).astype(np.int32)
    x_max = (W - 1 - np.argmax(m[:, ::-1], axis=1)).astype(np.int32)
    x_min = np.where(has_px, x_min, 0)
    x_max = np.where(has_px, x_max, 0)
    return has_px, x_min, x_max, counts


def sanitize_json_obj(obj):
    """Recursively convert non-finite floats to None and NumPy scalars to native Python types for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(x) for x in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj
