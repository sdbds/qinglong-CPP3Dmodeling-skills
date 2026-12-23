"""Shared opaque orthographic rasterizer. Coordinates are pixel centers, +Z toward the viewer."""
import numpy as np


def ortho_depth(tris, shape, owners=None, cull_backfaces=False):
    """Rasterize triangles; optionally fill the index of the frontmost triangle (-1 for background)."""
    height, width = shape
    depth = np.full(height * width, -np.inf)
    if owners is not None:
        if owners.shape != shape or not owners.flags.c_contiguous:
            raise ValueError("Expected a contiguous triangle owner buffer matching the image")
        owners.fill(-1)
        owners = owners.ravel()
    # Bound intermediate arrays even if a single projected triangle covers the frame.
    for start in range(0, len(tris), 96):
        tri = tris[start:start + 96]
        a, b, c = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        det = b[:, 0] * c[:, 1] - c[:, 0] * b[:, 1]
        ok = (det < -1e-9) if cull_backfaces else (np.abs(det) > 1e-9)
        lo = np.clip(np.ceil(tri[:, :, :2].min(1)), 0, [width, height]).astype(int)
        hi = np.clip(np.floor(tri[:, :, :2].max(1)) + 1, 0, [width, height]).astype(int)
        widths = np.maximum(0, hi - lo)
        widths[~ok] = 0
        areas = widths.prod(1)
        ends = areas.cumsum()
        if len(ends) == 0 or ends[-1] == 0:
            continue
        starts = ends - areas
        safe_det = np.where(ok, det, 1.0)
        for first in range(0, int(ends[-1]), 500_000):
            pix = np.arange(first, min(first + 500_000, int(ends[-1])))
            ids = np.searchsorted(ends, pix, side="right")
            k = pix - starts[ids]
            x = lo[ids, 0] + k % widths[ids, 0]
            y = lo[ids, 1] + k // widths[ids, 0]
            dx, dy = x - a[ids, 0], y - a[ids, 1]
            divisor = safe_det[ids]
            u = (dx * c[ids, 1] - dy * c[ids, 0]) / divisor
            v = (dy * b[ids, 0] - dx * b[ids, 1]) / divisor
            inside = ok[ids] & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0000001)
            z = (a[ids, 2] + u * b[ids, 2] + v * c[ids, 2])[inside]
            index = (y * width + x)[inside]
            np.maximum.at(depth, index, z)
            if owners is not None:
                front = z == depth[index]
                # Later faces win exact ties, consistently across chunk boundaries.
                np.maximum.at(owners, index[front], ids[inside][front] + start)
    return depth.reshape(shape)
