"""Image, texture luminance, UV atlas fill, and MToon/PBR material auditing for VRM 1.0 / glTF 2.0 avatars."""

import base64
from collections import defaultdict
import hashlib
import io
import json
import math
import posixpath
import struct
import urllib.parse

import numpy as np

from qa_lib.gltf_io import is_int, safe_float_list
from qa_lib.mesh_roles import (
    _NON_SKIN_MAT_EXCLUDE, is_hair_card_mesh_name, is_hair_dynamic_mesh_name,
    is_outline_material, tokenize_name,
)

try:
    from PIL import Image as _PILImage
    _HAS_PIL = True
except ImportError:
    _PILImage = None
    _HAS_PIL = False


def _png_has_trns(raw_bytes):
    pos = 8
    n = len(raw_bytes)
    while pos + 12 <= n:
        clen = struct.unpack(">I", raw_bytes[pos:pos + 4])[0]
        ctype = raw_bytes[pos + 4:pos + 8]
        if ctype == b"tRNS":
            return True
        if ctype in (b"IDAT", b"IEND"):
            break
        pos += 12 + clen
    return False


def probe_image_dimensions(raw_bytes):
    if len(raw_bytes) >= 26 and raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", raw_bytes[16:24])
        color_type = raw_bytes[25]
        return w, h, "PNG", color_type
    if len(raw_bytes) >= 4 and raw_bytes[:2] == b"\xff\xd8":
        i = 2
        n = len(raw_bytes)
        while i + 1 < n:
            while i < n and raw_bytes[i] != 0xFF:
                i += 1
            while i < n and raw_bytes[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = raw_bytes[i]
            i += 1
            # Standalone markers (0x00 byte-stuff, 0x01 TEM, 0xD0..0xD9 RST/SOI/EOI)
            if marker == 0x00 or marker == 0x01 or (0xD0 <= marker <= 0xD9):
                if marker == 0xD9:
                    break
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", raw_bytes[i:i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if (0xC0 <= marker <= 0xCF) and marker not in (0xC4, 0xC8, 0xCC):
                if i + 7 <= n:
                    h, w = struct.unpack(">HH", raw_bytes[i + 3:i + 7])
                    return w, h, "JPEG", None
                break
            i += seg_len
        return 0, 0, "JPEG", None
    if len(raw_bytes) >= 16 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        fourcc = raw_bytes[12:16]
        if fourcc == b"VP8 " and len(raw_bytes) >= 30 and raw_bytes[23:26] == b"\x9d\x01\x2a":
            w = struct.unpack("<H", raw_bytes[26:28])[0] & 0x3FFF
            h = struct.unpack("<H", raw_bytes[28:30])[0] & 0x3FFF
            return w, h, "WEBP", 0
        if fourcc == b"VP8L" and len(raw_bytes) >= 25 and raw_bytes[20] == 0x2F:
            b0 = struct.unpack("<I", raw_bytes[21:25])[0]
            w = (b0 & 0x3FFF) + 1
            h = ((b0 >> 14) & 0x3FFF) + 1
            has_a = 1 if ((b0 >> 28) & 1) else 0
            return w, h, "WEBP", has_a
        if fourcc == b"VP8X" and len(raw_bytes) >= 30:
            has_a = 1 if (raw_bytes[20] & 0x10) else 0
            w = (raw_bytes[24] | (raw_bytes[25] << 8) | (raw_bytes[26] << 16)) + 1
            h = (raw_bytes[27] | (raw_bytes[28] << 8) | (raw_bytes[29] << 16)) + 1
            return w, h, "WEBP", has_a
        return 0, 0, "WEBP", None
    if len(raw_bytes) >= 28 and raw_bytes[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
        w, h = struct.unpack("<II", raw_bytes[20:28])
        return w, h, "KTX2", None
    return 0, 0, "UNKNOWN", None


def _decode_data_uri(uri):
    if not isinstance(uri, str) or not uri.lower().startswith("data:"):
        return None
    comma = uri.find(",")
    if comma == -1:
        return None
    header = uri[:comma]
    payload = uri[comma + 1:]
    if ";base64" in header.lower():
        try:
            return base64.b64decode(payload)
        except Exception:
            return None
    return urllib.parse.unquote_to_bytes(payload)


def _extract_int_transparency_mask(pil_im, raw_arr):
    """Parse PNG/PIL `info['transparency']` (`int`/`float`, `tuple`/`list`, or `bytes`/`bytearray` `>H`/`>3H`) for `I*` modes."""
    t_val = pil_im.info.get("transparency")
    if t_val is None or raw_arr.ndim < 2:
        return None
    if isinstance(t_val, (int, float)) and not isinstance(t_val, bool):
        try:
            fv = float(t_val)
        except (OverflowError, ValueError, TypeError):
            return None
        if not math.isfinite(fv):
            return None
        if raw_arr.ndim == 2:
            return raw_arr == t_val
        if raw_arr.ndim == 3 and raw_arr.shape[2] == 3:
            return np.all(raw_arr == t_val, axis=2)
        return None
    if isinstance(t_val, (tuple, list)):
        if len(t_val) == 1 and isinstance(t_val[0], (int, float)) and not isinstance(t_val[0], bool):
            v0 = t_val[0]
            try:
                fv0 = float(v0)
            except (OverflowError, ValueError, TypeError):
                return None
            if not math.isfinite(fv0):
                return None
            if raw_arr.ndim == 2:
                return raw_arr == v0
            if raw_arr.ndim == 3 and raw_arr.shape[2] == 3:
                return np.all(raw_arr == v0, axis=2)
        elif len(t_val) == 3 and raw_arr.ndim == 3 and raw_arr.shape[2] == 3:
            for x in t_val:
                if not isinstance(x, (int, float)) or isinstance(x, bool):
                    return None
                try:
                    if not math.isfinite(float(x)):
                        return None
                except (OverflowError, ValueError, TypeError):
                    return None
            return np.all(raw_arr == np.asarray(t_val), axis=2)
        return None
    if isinstance(t_val, (bytes, bytearray)):
        if len(t_val) == 2:
            v = struct.unpack(">H", t_val)[0]
            if raw_arr.ndim == 2:
                return raw_arr == v
            if raw_arr.ndim == 3 and raw_arr.shape[2] == 3:
                return np.all(raw_arr == v, axis=2)
        elif len(t_val) == 6 and raw_arr.ndim == 3 and raw_arr.shape[2] == 3:
            v3 = struct.unpack(">3H", t_val)
            return np.all(raw_arr == np.asarray(v3), axis=2)
    return None


def _is_hdr_01_float(fin, max_fin, pos_fin, p99_pos):
    """Classify finite PIL mode `'F'` pixels with `max_fin > 1.5` as HDR `[0, 1+]` vs `[0, 255]`/`>255`."""
    if pos_fin.size == 0:
        return True
    med_pos = float(np.median(pos_fin))
    frac_mask = np.abs(pos_fin - np.rint(pos_fin)) > 1e-3
    frac_rate = float(np.mean(frac_mask))
    sub1_rate = float(np.mean((pos_fin > 1e-3) & (pos_fin < 1.0 - 1e-3)))
    if max_fin <= 16.0:
        if frac_rate >= 0.05 or sub1_rate >= 0.05:
            return True
        return p99_pos <= 1.5 and med_pos >= 0.02 and (frac_rate > 0.0 or pos_fin.size >= 0.10 * fin.size)
    sub15_frac_rate = float(np.mean(frac_mask & (pos_fin <= 1.5)))
    if med_pos <= 1.5 and sub15_frac_rate >= 0.50:
        return True
    p95_pos = float(np.percentile(pos_fin, 95))
    return p95_pos <= 16.0 and (sub1_rate >= 0.25 or (med_pos <= 1.5 and frac_rate >= 0.25))


def _scale_int_float_to_u8(raw_arr, mode):
    """Convert PIL `I;16*`/`I`/`F` array to finite `uint8` in `[0, 255]` (handling HDR `[0,1+]`, sparse `[0,255]`, `>255`, and `±inf`/`NaN`)."""
    if mode.startswith("I"):
        arr = raw_arr.astype(np.float64, copy=False)
        arr = np.nan_to_num(arr, nan=0.0, posinf=65535.0, neginf=0.0)
        max_v = float(np.max(arr)) if arr.size else 0.0
        if mode.startswith("I;16"):
            denom = 257.0
        elif max_v <= 255.0:
            denom = 1.0
        elif max_v <= 65535.0:
            denom = 257.0
        else:
            denom = max_v / 255.0
        return np.clip(np.rint(arr / max(denom, 1e-6)), 0.0, 255.0).astype(np.uint8)
    arr = raw_arr.astype(np.float32, copy=False)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return np.where(np.isposinf(arr), 255, 0).astype(np.uint8)
    max_fin = float(np.max(fin))
    is_hdr = max_fin <= 1.5
    p99_pos = 0.0
    if not is_hdr:
        pos_fin = fin[fin > 1e-6]
        p99_pos = float(np.percentile(pos_fin, 99)) if pos_fin.size else 0.0
        is_hdr = _is_hdr_01_float(fin, max_fin, pos_fin, p99_pos)
    if is_hdr:
        arr_c = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(np.rint(arr_c * 255.0), 0.0, 255.0).astype(np.uint8)
    if max_fin <= 255.5 or p99_pos <= 255.5:
        arr_c = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        return np.clip(np.rint(arr_c), 0.0, 255.0).astype(np.uint8)
    pos_inf = np.isposinf(arr)
    arr_c = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    denom = max(max_fin, 1e-6)
    u8 = np.clip(np.rint((arr_c.astype(np.float64) / denom) * 255.0), 0.0, 255.0).astype(np.uint8)
    if np.any(pos_inf):
        u8[pos_inf] = 255
    return u8


def _inspect_pil_image(raw_bytes, need_rgba=True, need_fullres_alpha=True):
    """Single-open PIL decoder returning (rgba_uint8_le1024, alpha_fullres_uint8_le4096, has_alpha_ch)."""
    if not _HAS_PIL or not raw_bytes:
        return None, None, False
    try:
        with _PILImage.open(io.BytesIO(raw_bytes)) as im:
            has_alpha_ch = ("A" in im.getbands()) or ("transparency" in im.info)
            if not need_rgba and not need_fullres_alpha:
                return None, None, has_alpha_ch
            mode = im.mode or ""
            is_int_float = mode.startswith(("I", "F"))
            w0, h0 = im.size
            if is_int_float:
                raw_arr = np.asarray(im)
                trans_mask = _extract_int_transparency_mask(im, raw_arr) if mode.startswith("I") else None
                if not need_rgba:
                    if not need_fullres_alpha:
                        return None, None, has_alpha_ch
                    a_full = np.full((h0, w0), 255, dtype=np.uint8)
                    if trans_mask is not None and trans_mask.shape == (h0, w0):
                        a_full[trans_mask] = 0
                    if max(w0, h0) > 4096:
                        sc_a = 4096.0 / float(max(w0, h0))
                        nw_a = max(1, int(round(w0 * sc_a)))
                        nh_a = max(1, int(round(h0 * sc_a)))
                        a_full = np.asarray(
                            _PILImage.fromarray(a_full, mode="L").resize((nw_a, nh_a), _PILImage.Resampling.NEAREST),
                            dtype=np.uint8,
                        )
                    return None, a_full, has_alpha_ch
                u8 = _scale_int_float_to_u8(raw_arr, mode)
                if u8.ndim == 2:
                    rgba_full = np.empty((u8.shape[0], u8.shape[1], 4), dtype=np.uint8)
                    rgba_full[..., :3] = u8[..., None]
                    rgba_full[..., 3] = 255
                    if trans_mask is not None and trans_mask.shape == u8.shape:
                        rgba_full[trans_mask, 3] = 0
                    im_rgba = _PILImage.fromarray(rgba_full, mode="RGBA")
                elif u8.ndim == 3 and u8.shape[2] == 3:
                    rgba_full = np.empty((u8.shape[0], u8.shape[1], 4), dtype=np.uint8)
                    rgba_full[..., :3] = u8
                    rgba_full[..., 3] = 255
                    if trans_mask is not None and trans_mask.shape == u8.shape[:2]:
                        rgba_full[trans_mask, 3] = 0
                    im_rgba = _PILImage.fromarray(rgba_full, mode="RGBA")
                elif u8.ndim == 3 and u8.shape[2] >= 4:
                    im_rgba = _PILImage.fromarray(u8[..., :4].copy(), mode="RGBA")
                else:
                    im_rgba = im.convert("RGBA")
                alpha_out = None
            else:
                im_rgba = im.convert("RGBA")
                alpha_out = None

            w, h = im_rgba.size
            rgba_out = None
            if max(w, h) <= 1024:
                if need_rgba:
                    rgba_out = np.asarray(im_rgba, dtype=np.uint8)
                    if need_fullres_alpha and alpha_out is None:
                        alpha_out = rgba_out[..., 3]
                elif need_fullres_alpha and alpha_out is None:
                    alpha_out = np.asarray(im_rgba.getchannel("A"), dtype=np.uint8)
            else:
                a_ch = im_rgba.getchannel("A") if (need_rgba or (need_fullres_alpha and alpha_out is None)) else None
                if need_rgba:
                    sc = 1024.0 / float(max(w, h))
                    nw = max(1, int(round(w * sc)))
                    nh = max(1, int(round(h * sc)))
                    # Resize RGB and Alpha independently so Pillow doesn't premultiply RGB by A=0 dilated gutters;
                    # use NEAREST for alpha so island boundaries never bleed into alpha=0 gutters.
                    rgb = im_rgba.convert("RGB").resize((nw, nh), _PILImage.Resampling.BILINEAR)
                    alpha_small = a_ch.resize((nw, nh), _PILImage.Resampling.NEAREST)
                    rgba_out = np.empty((nh, nw, 4), dtype=np.uint8)
                    rgba_out[..., :3] = np.asarray(rgb, dtype=np.uint8)
                    rgba_out[..., 3] = np.asarray(alpha_small, dtype=np.uint8)
                if need_fullres_alpha and alpha_out is None:
                    if max(w, h) > 4096:
                        sc_a = 4096.0 / float(max(w, h))
                        nw_a = max(1, int(round(w * sc_a)))
                        nh_a = max(1, int(round(h * sc_a)))
                        a_full = a_ch.resize((nw_a, nh_a), _PILImage.Resampling.NEAREST)
                    else:
                        a_full = a_ch
                    alpha_out = np.asarray(a_full, dtype=np.uint8)
            return rgba_out, alpha_out, has_alpha_ch
    except Exception:
        return None, None, False


def _decode_pil_rgba_and_alpha(raw_bytes, need_rgba=True, need_fullres_alpha=True):
    """Single-open PIL decoder returning (rgba_uint8_le1024, alpha_fullres_uint8_le4096) without double decompression."""
    rgba_out, alpha_out, _ = _inspect_pil_image(
        raw_bytes, need_rgba=need_rgba, need_fullres_alpha=need_fullres_alpha
    )
    return rgba_out, alpha_out


def _decode_pil_rgba(raw_bytes):
    return _decode_pil_rgba_and_alpha(raw_bytes, need_rgba=True, need_fullres_alpha=False)[0]


def _decode_pil_alpha_fullres(raw_bytes):
    """Decode image alpha channel at full native resolution (NEAREST downscale only if >4096px)."""
    return _decode_pil_rgba_and_alpha(raw_bytes, need_rgba=False, need_fullres_alpha=True)[1]


def _pil_has_alpha_channel(raw_bytes):
    return _inspect_pil_image(raw_bytes, need_rgba=False, need_fullres_alpha=False)[2]


def _resize_rgb_bilinear(rgba_arr, out_w, out_h):
    h, w = rgba_arr.shape[:2]
    if h == out_h and w == out_w:
        return rgba_arr[..., :3].astype(np.float32)
    if _HAS_PIL:
        rgb_im = _PILImage.fromarray(rgba_arr[..., :3], mode="RGB").resize(
            (out_w, out_h), _PILImage.Resampling.BILINEAR
        )
        return np.asarray(rgb_im, dtype=np.float32)
    ys = np.clip(np.floor((np.arange(out_h) + 0.5) * h / out_h).astype(np.int64), 0, h - 1)
    xs = np.clip(np.floor((np.arange(out_w) + 0.5) * w / out_w).astype(np.int64), 0, w - 1)
    return rgba_arr[ys[:, None], xs[None, :], :3].astype(np.float32)


def _grid_mask_for_shape(cov_grid, h, w):
    if cov_grid is None or int(np.sum(cov_grid)) < 16:
        return None
    gh, gw = cov_grid.shape[:2]
    gy = np.minimum(gh - 1, (np.arange(h, dtype=np.int64) * gh) // max(1, h))
    gx = np.minimum(gw - 1, (np.arange(w, dtype=np.int64) * gw) // max(1, w))
    cm = cov_grid[gy[:, None], gx[None, :]]
    return cm if int(np.sum(cm)) >= 64 else None


def _sample_uv_pixels(arr_rgb, uv_samples, wrap_s=10497, wrap_t=10497):
    if not uv_samples:
        return None
    uv = np.vstack(uv_samples)
    fin = np.all(np.isfinite(uv), axis=1)
    uv = uv[fin]
    if len(uv) == 0:
        return None
    h, w = arr_rgb.shape[:2]
    u = _wrap_uv_coord(uv[:, 0], wrap_s)
    v = _wrap_uv_coord(uv[:, 1], wrap_t)
    px = np.clip(np.floor(u * w).astype(np.int64), 0, w - 1)
    py = np.clip(np.floor(v * h).astype(np.int64), 0, h - 1)
    return arr_rgb[py, px]


def _sanitize_rgb_factor(raw_val):
    """Parse RGB factor list, sanitizing non-finite values to 1.0 and clamping to [0.0, 1e6] before float32 cast."""
    rgb_slice = list(raw_val[:3]) if isinstance(raw_val, (list, tuple)) and len(raw_val) >= 3 else None
    rgb = safe_float_list(rgb_slice, 3) if rgb_slice is not None else None
    if rgb is None:
        return [1.0, 1.0, 1.0]
    return [min(1e6, max(0.0, x)) if math.isfinite(x) else 1.0 for x in rgb]


def _srgb_to_linear(rgb01):
    x = np.asarray(rgb01, dtype=np.float64)
    x = np.where(np.isfinite(x), np.clip(x, 0.0, 1.0), 0.0).astype(np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin01):
    x = np.asarray(lin01, dtype=np.float64)
    x = np.where(np.isfinite(x), np.clip(x, 0.0, 1.0), 0.0).astype(np.float32)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (np.maximum(x, 0.0) ** (1.0 / 2.4)) - 0.055)


def _srgb_rgb_to_linear_lum(rgb01):
    lin = _srgb_to_linear(rgb01)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def _probe_tex_linear_luminance(raw_bytes, rgba_arr=None):
    """Estimate median linear luminance [0..1] of an embedded image for dark-skin/cloth checks."""
    arr = rgba_arr if rgba_arr is not None else _decode_pil_rgba(raw_bytes)
    if arr is None or arr.size == 0:
        return None
    alpha = arr[..., 3]
    rgb = arr[..., :3].astype(np.float32) / 255.0
    mask = alpha >= 128
    pts = rgb[mask] if np.any(mask) else rgb.reshape(-1, 3)
    return float(np.median(_srgb_rgb_to_linear_lum(pts)))


def _wrap_uv_coord(c, wrap_mode):
    if wrap_mode == 33071:  # CLAMP_TO_EDGE
        return np.clip(c, 0.0, 1.0 - 1e-7)
    if wrap_mode == 33648:  # MIRRORED_REPEAT
        m = np.mod(c, 2.0)
        return np.where(m <= 1.0, m, 2.0 - m)
    return np.where((c >= 0.0) & (c <= 1.0), c, np.mod(c, 1.0))


def transform_uv_khr(uv_src, tt):
    """Apply KHR_texture_transform (offset/scale/rotation) to VEC2 UV coordinates."""
    uv_samp = uv_src[:, :2]
    if not isinstance(tt, dict):
        return uv_samp

    def _fin_num(v, default):
        try:
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                return float(v)
        except OverflowError:
            pass
        return default

    def _num2(raw, d0, d1):
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            return _fin_num(raw[0], d0), _fin_num(raw[1], d1)
        return d0, d1

    ox, oy = _num2(tt.get("offset"), 0.0, 0.0)
    sx, sy = _num2(tt.get("scale"), 1.0, 1.0)
    rot = _fin_num(tt.get("rotation", 0.0), 0.0)
    c_r, s_r = math.cos(rot), math.sin(rot)
    su, sv = uv_samp[:, 0] * sx, uv_samp[:, 1] * sy
    return np.stack([su * c_r + sv * s_r + ox, -su * s_r + sv * c_r + oy], axis=1)


_UV_GRID_CENTERS = (np.arange(128, dtype=np.float64) + 0.5) / 128.0


def rasterize_uv_atlas_coverage(uv_for_atlas, i_u, src_p, wrap_s_a, wrap_t_a, uv_atlas_grids, uv_atlas_meshes, mname):
    """Rasterize primitive UV triangles onto a 128x128 boolean atlas coverage grid."""
    in_unit = np.all(np.isfinite(uv_for_atlas)) and np.all((uv_for_atlas >= -0.02) & (uv_for_atlas <= 1.02))
    can_wrap = np.all(np.isfinite(uv_for_atlas)) and (wrap_s_a in (10497, 33648) or wrap_t_a in (10497, 33648))
    if not (in_unit or can_wrap):
        return
    grid = uv_atlas_grids.get(src_p)
    if grid is None:
        grid = np.zeros((128, 128), dtype=bool)
        uv_atlas_grids[src_p] = grid
    ua, ub, uc = uv_for_atlas[i_u[:, 0]], uv_for_atlas[i_u[:, 1]], uv_for_atlas[i_u[:, 2]]
    bary_pts = np.vstack([
        ua, ub, uc, (ua + ub + uc) / 3.0,
        0.5 * (ua + ub), 0.5 * (ub + uc), 0.5 * (uc + ua),
        0.6 * ua + 0.2 * ub + 0.2 * uc, 0.2 * ua + 0.6 * ub + 0.2 * uc, 0.2 * ua + 0.2 * ub + 0.6 * uc,
    ])
    bu_w = _wrap_uv_coord(bary_pts[:, 0], wrap_s_a) if not in_unit else bary_pts[:, 0]
    bv_w = _wrap_uv_coord(bary_pts[:, 1], wrap_t_a) if not in_unit else bary_pts[:, 1]
    fin_b = np.isfinite(bu_w) & np.isfinite(bv_w)
    if np.any(fin_b):
        grid[
            np.clip((bv_w[fin_b] * 128.0).astype(np.int32), 0, 127),
            np.clip((bu_w[fin_b] * 128.0).astype(np.int32), 0, 127),
        ] = True

    lo_u = np.floor(np.minimum(np.minimum(ua[:, 0], ub[:, 0]), uc[:, 0]).astype(np.float64) * 128.0)
    hi_u = np.floor(np.maximum(np.maximum(ua[:, 0], ub[:, 0]), uc[:, 0]).astype(np.float64) * 128.0)
    lo_v = np.floor(np.minimum(np.minimum(ua[:, 1], ub[:, 1]), uc[:, 1]).astype(np.float64) * 128.0)
    hi_v = np.floor(np.maximum(np.maximum(ua[:, 1], ub[:, 1]), uc[:, 1]).astype(np.float64) * 128.0)
    if in_unit:
        lo_u, hi_u = np.clip(lo_u.astype(np.int32), 0, 127), np.clip(hi_u.astype(np.int32), 0, 127)
        lo_v, hi_v = np.clip(lo_v.astype(np.int32), 0, 127), np.clip(hi_v.astype(np.int32), 0, 127)
        big_idx = np.flatnonzero(((hi_u - lo_u) >= 2) | ((hi_v - lo_v) >= 2))
        big_lo_u, big_hi_u = lo_u[big_idx], hi_u[big_idx]
        big_lo_v, big_hi_v = lo_v[big_idx], hi_v[big_idx]
    else:
        valid_f = (
            np.isfinite(lo_u) & np.isfinite(hi_u) & np.isfinite(lo_v) & np.isfinite(hi_v)
            & (np.abs(lo_u) < 1e9) & (np.abs(hi_u) < 1e9)
            & (np.abs(lo_v) < 1e9) & (np.abs(hi_v) < 1e9)
            & ((hi_u - lo_u) <= 512.0) & ((hi_v - lo_v) <= 512.0)
        )
        valid_idx = np.flatnonzero(valid_f)
        if valid_idx.size > 0:
            v_lo_u = lo_u[valid_idx].astype(np.int64)
            v_hi_u = hi_u[valid_idx].astype(np.int64)
            v_lo_v = lo_v[valid_idx].astype(np.int64)
            v_hi_v = hi_v[valid_idx].astype(np.int64)
            big_m = ((v_hi_u - v_lo_u) >= 2) | ((v_hi_v - v_lo_v) >= 2)
            big_idx = valid_idx[big_m]
            big_lo_u, big_hi_u = v_lo_u[big_m], v_hi_u[big_m]
            big_lo_v, big_hi_v = v_lo_v[big_m], v_hi_v[big_m]
        else:
            big_idx = np.empty(0, dtype=np.int64)
            big_lo_u = big_hi_u = big_lo_v = big_hi_v = big_idx
    for k_b in range(len(big_idx)):
        ti_b = int(big_idx[k_b])
        x0b, x1b, y0b, y1b = int(big_lo_u[k_b]), int(big_hi_u[k_b]), int(big_lo_v[k_b]), int(big_hi_v[k_b])
        if in_unit:
            if grid[y0b:y1b + 1, x0b:x1b + 1].all():
                continue
            px_1d = _UV_GRID_CENTERS[x0b:x1b + 1][None, :]
            py_1d = _UV_GRID_CENTERS[y0b:y1b + 1][:, None]
        else:
            px_1d = ((np.arange(x0b, x1b + 1, dtype=np.float64) + 0.5) / 128.0)[None, :]
            py_1d = ((np.arange(y0b, y1b + 1, dtype=np.float64) + 0.5) / 128.0)[:, None]
        ax_, ay_ = float(ua[ti_b, 0]), float(ua[ti_b, 1])
        bx_, by_ = float(ub[ti_b, 0]), float(ub[ti_b, 1])
        cx_, cy_ = float(uc[ti_b, 0]), float(uc[ti_b, 1])
        denom_t = (by_ - cy_) * (ax_ - cx_) + (cx_ - bx_) * (ay_ - cy_)
        if abs(denom_t) > 1e-12:
            inv_d = 1.0 / denom_t
            w1 = ((by_ - cy_) * (px_1d - cx_) + (cx_ - bx_) * (py_1d - cy_)) * inv_d
            w2 = ((cy_ - ay_) * (px_1d - cx_) + (ax_ - cx_) * (py_1d - cy_)) * inv_d
            inside_t = (w1 >= -1e-4) & (w2 >= -1e-4) & ((1.0 - w1 - w2) >= -1e-4)
            if in_unit:
                grid[y0b:y1b + 1, x0b:x1b + 1] |= inside_t
            elif np.any(inside_t):
                iy_l, ix_l = np.nonzero(inside_t)
                iu_w = np.clip((_wrap_uv_coord(px_1d[0, ix_l], wrap_s_a) * 128.0).astype(np.int32), 0, 127)
                iv_w = np.clip((_wrap_uv_coord(py_1d[iy_l, 0], wrap_t_a) * 128.0).astype(np.int32), 0, 127)
                grid[iv_w, iu_w] = True
    uv_atlas_meshes[src_p].add(mname)


def _probe_mat_uv_linear_luminance(raw_bytes, uv_samples, rgba_arr=None, wrap_s=10497, wrap_t=10497):
    """Sample median linear luminance at actual primitive TEXCOORD coordinates respecting sampler wrap modes."""
    arr = rgba_arr if rgba_arr is not None else _decode_pil_rgba(raw_bytes)
    if arr is None or arr.size == 0:
        return None
    if not uv_samples:
        return _probe_tex_linear_luminance(raw_bytes, rgba_arr=arr)
    uv = np.vstack(uv_samples)
    fin = np.all(np.isfinite(uv), axis=1)
    uv = uv[fin]
    if len(uv) == 0:
        return _probe_tex_linear_luminance(raw_bytes, rgba_arr=arr)

    h, w = arr.shape[:2]
    u = _wrap_uv_coord(uv[:, 0], wrap_s)
    v = _wrap_uv_coord(uv[:, 1], wrap_t)
    px = np.clip(np.floor(u * w).astype(np.int64), 0, w - 1)
    py = np.clip(np.floor(v * h).astype(np.int64), 0, h - 1)
    samp = arr[py, px]
    alpha = samp[:, 3]
    mask = alpha >= 128
    pts = (samp[mask, :3] if np.any(mask) else samp[:, :3]).astype(np.float32) / 255.0
    return float(np.median(_srgb_rgb_to_linear_lum(pts)))


def _normalize_json_val(v):
    """Recursively normalize numeric ints/floats (-0.0 -> +0.0, 1 == 1.0) and dict keys for deterministic hashing."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            fv = float(v)
        except OverflowError:
            return str(v)
        return (round(fv, 6) + 0.0) if math.isfinite(fv) else str(fv)
    if isinstance(v, list):
        return [_normalize_json_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _normalize_json_val(val) for k, val in sorted(v.items())}
    return v


def _resolve_tex_source(tex_obj):
    """Resolve glTF texture image index, falling back to EXT_texture_webp / KHR_texture_basisu."""
    if not isinstance(tex_obj, dict):
        return None
    src = tex_obj.get("source")
    if is_int(src):
        return src
    tex_exts = tex_obj.get("extensions") if isinstance(tex_obj.get("extensions"), dict) else {}
    for ext_name in ("EXT_texture_webp", "KHR_texture_basisu"):
        ext_obj = tex_exts.get(ext_name)
        if isinstance(ext_obj, dict) and is_int(ext_obj.get("source")):
            return ext_obj["source"]
    return None


def _canonicalize_material_val(obj, textures, samplers, img_hashes, parent_key=""):
    """Canonicalize material dicts by resolving texture index refs into (image_sha256, sampler) payloads."""
    if isinstance(obj, dict):
        if parent_key.lower().endswith("texture") and "index" in obj:
            ti = obj["index"]
            out = {}
            for k, val in sorted(obj.items()):
                if k == "index":
                    if is_int(ti) and 0 <= ti < len(textures) and isinstance(textures[ti], dict):
                        tex_obj = textures[ti]
                        src_i = _resolve_tex_source(tex_obj)
                        img_sha = (
                            img_hashes[src_i]
                            if is_int(src_i) and 0 <= src_i < len(img_hashes)
                            else f"invalid_src:{src_i}"
                        )
                        samp_i = tex_obj.get("sampler")
                        samp_obj = (
                            dict(samplers[samp_i])
                            if is_int(samp_i) and 0 <= samp_i < len(samplers) and isinstance(samplers[samp_i], dict)
                            else {}
                        )
                        samp_obj.setdefault("wrapS", 10497)
                        samp_obj.setdefault("wrapT", 10497)
                        out["texture"] = {
                            "image_sha256": img_sha,
                            "sampler": _normalize_json_val(samp_obj),
                        }
                    else:
                        out["texture"] = {"invalid_index": _normalize_json_val(ti)}
                else:
                    out[k] = _canonicalize_material_val(val, textures, samplers, img_hashes, k)
            return {k: out[k] for k in sorted(out)}
        return {k: _canonicalize_material_val(val, textures, samplers, img_hashes, k) for k, val in sorted(obj.items())}
    if isinstance(obj, list):
        return [_canonicalize_material_val(x, textures, samplers, img_hashes, parent_key) for x in obj]
    return _normalize_json_val(obj)


def _hash_quantized(hasher, arr, scale):
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        hasher.update(b"NONFINITE")
        a = np.nan_to_num(a, nan=0.0, posinf=1e12, neginf=-1e12)
    lim = 4e18 / max(float(scale), 1.0)
    if a.size > 0 and float(np.max(np.abs(a))) > lim:
        a = np.clip(a, -lim, lim)
    q = np.round(a * scale) + 0.0
    hasher.update(q.astype(np.int64).tobytes())


def build_material_keys(materials):
    """Disambiguate material names for canonical per-primitive material binding hashes."""
    mat_keys = []
    mat_name_seen = defaultdict(int)
    for mi_m, mat_o in enumerate(materials):
        bname = str((mat_o.get("name") if isinstance(mat_o, dict) else None) or "")
        if not bname:
            mat_keys.append(f"<unnamed>#{mi_m}")
        else:
            occ = mat_name_seen[bname]
            mat_name_seen[bname] += 1
            mat_keys.append(bname if occ == 0 else f"{bname}#{occ}")
    return mat_keys


def audit_images(gltf, bin_data, glb_path=None):
    """Probe embedded/data-URI/external images for dimensions, alpha channel, SHA-256, and estimated BC7 VRAM."""
    materials = gltf.get("materials") if isinstance(gltf.get("materials"), list) else []
    textures = gltf.get("textures") if isinstance(gltf.get("textures"), list) else []
    images = gltf.get("images") if isinstance(gltf.get("images"), list) else []
    bvs = gltf.get("bufferViews") if isinstance(gltf.get("bufferViews"), list) else []

    basecolor_img_indices = set()
    for _m in materials:
        if not isinstance(_m, dict):
            continue
        _pbr = _m.get("pbrMetallicRoughness")
        _bct = _pbr.get("baseColorTexture") if isinstance(_pbr, dict) else None
        _ti = _bct.get("index") if isinstance(_bct, dict) else None
        if is_int(_ti) and 0 <= _ti < len(textures) and isinstance(textures[_ti], dict):
            _si = _resolve_tex_source(textures[_ti])
            if is_int(_si) and 0 <= _si < len(images):
                basecolor_img_indices.add(_si)

    img_info, img_raw_bytes, img_hashes = [], [], []
    oversized_imgs, flat_basecolor_imgs = [], []
    est_bc7_bytes = 0
    for ii, im in enumerate(images):
        if not isinstance(im, dict):
            im = {}
        w = h = nbytes = 0
        fmt, color_type, has_alpha, ihash, raw = "EXTERNAL", None, False, "", b""
        iname = im.get("name", f"img_{ii}")
        if "bufferView" in im and im["bufferView"] is not None:
            bv_idx = im["bufferView"]
            if not is_int(bv_idx) or bv_idx < 0 or bv_idx >= len(bvs) or not isinstance(bvs[bv_idx], dict):
                raise ValueError(f"Image[{ii}] has out-of-range bufferView={bv_idx!r}")
            bv = bvs[bv_idx]
            off = bv.get("byteOffset", 0)
            blen = bv.get("byteLength")
            if not is_int(off) or off < 0 or not is_int(blen) or blen < 0 or off + blen > len(bin_data):
                raise ValueError(f"Image[{ii}] bufferView slice out of bounds (offset={off}, len={blen})")
            raw = bin_data[off:off + blen]
        elif "uri" in im and isinstance(im["uri"], str):
            uri = im["uri"]
            if uri.lower().startswith("data:"):
                dec = _decode_data_uri(uri)
                if dec:
                    raw = dec
                else:
                    ihash = hashlib.sha256(f"invalid_data:{uri}".encode("utf-8")).hexdigest()
            else:
                if uri.lower().startswith(("http://", "https://", "file://")):
                    norm_uri = uri
                elif uri:
                    norm_uri = posixpath.normpath(uri.replace("\\", "/"))
                else:
                    norm_uri = ""
                ihash = hashlib.sha256(f"uri:{norm_uri}".encode("utf-8")).hexdigest()
        if raw:
            nbytes = len(raw)
            w, h, fmt, color_type = probe_image_dimensions(raw)
            if fmt == "PNG":
                has_alpha = (color_type in (4, 6)) or _png_has_trns(raw)
            elif fmt == "WEBP":
                has_alpha = bool(color_type == 1)
            ihash = hashlib.sha256(raw).hexdigest()
        img_raw_bytes.append(raw)
        img_hashes.append(ihash)
        if w > 2048 or h > 2048:
            oversized_imgs.append((iname, w, h))
        if (ii in basecolor_img_indices or "basecolor" in str(iname).lower()) and max(w, h) >= 1024 and 0 < nbytes < 90000:
            flat_basecolor_imgs.append((iname, w, h, round(nbytes / 1024.0, 1)))
        est_bc7_bytes += int(w * h * 1.333333)
        img_info.append({
            "name": iname, "w": w, "h": h, "fmt": fmt,
            "color_type": color_type, "has_alpha": has_alpha, "bytes": nbytes,
        })

    return {
        "img_info": img_info, "img_hashes": img_hashes, "img_raw_bytes": img_raw_bytes,
        "oversized_imgs": oversized_imgs, "flat_basecolor_imgs": flat_basecolor_imgs,
        "est_bc7_bytes": est_bc7_bytes,
    }


def _extract_tex_uv_binding(tex_info):
    """Extract canonical (texCoord, (ox, oy, sx, sy, rot)) from a glTF textureInfo dict."""
    if not isinstance(tex_info, dict):
        return 0, (0.0, 0.0, 1.0, 1.0, 0.0)
    t_ext = tex_info.get("extensions") if isinstance(tex_info.get("extensions"), dict) else {}
    tt = t_ext.get("KHR_texture_transform")
    if isinstance(tt, dict) and is_int(tt.get("texCoord")):
        tc = int(tt["texCoord"])
    elif is_int(tex_info.get("texCoord")):
        tc = int(tex_info["texCoord"])
    else:
        tc = 0
    if isinstance(tt, dict):
        def _fn(v, default):
            try:
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    return round(float(v), 6) + 0.0
            except OverflowError:
                pass
            return default

        raw_o = tt.get("offset")
        ox, oy = (
            (_fn(raw_o[0], 0.0), _fn(raw_o[1], 0.0))
            if isinstance(raw_o, (list, tuple)) and len(raw_o) >= 2
            else (0.0, 0.0)
        )
        raw_s = tt.get("scale")
        sx, sy = (
            (_fn(raw_s[0], 1.0), _fn(raw_s[1], 1.0))
            if isinstance(raw_s, (list, tuple)) and len(raw_s) >= 2
            else (1.0, 1.0)
        )
        rot = _fn(tt.get("rotation", 0.0), 0.0)
        tt_key = (ox, oy, sx, sy, rot)
    else:
        tt_key = (0.0, 0.0, 1.0, 1.0, 0.0)
    return tc, tt_key


def _invert_uv_khr(uv_arr, tt_key):
    """Invert canonical KHR_texture_transform key (ox, oy, sx, sy, rot) back to raw UVs when invertible."""
    ox, oy, sx, sy, rot = tt_key
    if abs(sx) <= 1e-12 or abs(sy) <= 1e-12:
        return None
    if ox == 0.0 and oy == 0.0 and sx == 1.0 and sy == 1.0 and rot == 0.0:
        return uv_arr
    c_r, s_r = math.cos(rot), math.sin(rot)
    du = uv_arr[:, 0] - ox
    dv = uv_arr[:, 1] - oy
    su = du * c_r - dv * s_r
    sv = du * s_r + dv * c_r
    return np.stack([su / sx, sv / sy], axis=1)


def audit_materials_and_uvs(
    materials, textures, samplers, img_info, img_hashes, img_raw_bytes,
    uv_atlas_grids, uv_atlas_meshes, mat_uv_samples, missing_material_prims,
    mat_bound_meshes=None, aux_uv_grids=None, need_fingerprints=True, mat_uv_centroids=None,
    normal_uv_samples=None,
):
    """Audit UV atlas coverage, MToon 1.0 + PBR contract, outline color harmony, and alpha-mode consistency."""
    low_fill_uv_atlases = []
    for src_p, grid in uv_atlas_grids.items():
        cov = float(np.mean(grid))
        if len(uv_atlas_meshes[src_p]) >= 2 and cov < 0.55:
            aname = img_info[src_p]["name"] if 0 <= src_p < len(img_info) else f"img_{src_p}"
            low_fill_uv_atlases.append((aname, round(cov * 100.0, 1), len(uv_atlas_meshes[src_p])))

    mtoon_count = pbr_tex_count = normal_tex_count = 0
    invalid_mtoon_mats, non_mtoon_vrm_mats, unlit_only_mats, mat_names = [], [], [], []
    harsh_skin_outlines, dark_skin_outline_warnings, outlined_colors = [], [], []
    broken_mask_alpha_mats, unused_hair_alpha_mats = [], []
    flat_normal_imgs, identical_shade_mats = [], []
    checked_normal_srcs = set()
    checked_shade_pairs = set()
    img_rgba_cache, img_alpha_cache, img_has_alpha_cache, tex_lum_cache = {}, {}, {}, {}

    # Track image sources actively consumed by any MASK / BLEND material so shared RGBA Hair v2 atlases
    # (OPAQUE solid Hair_Dynamic/Hair_Inner + MASK Hair_Cards) never false-warn on unused_hair_alpha_mats,
    # count how many materials share each baseColor image source (multi-material atlases), and identify which
    # image sources will actually require an RGBA decode (outline lum / normal / shade) so alpha-only checks
    # never wastefully build & downsample a 1024px RGBA buffer while dual-use atlases still decode in 1 open.
    alpha_consumed_tex_srcs = set()
    tex_src_mat_counts = defaultdict(int)
    rgba_needed_srcs = set()
    for _m in materials:
        if not isinstance(_m, dict):
            continue
        _pbr_a = _m.get("pbrMetallicRoughness") if isinstance(_m.get("pbrMetallicRoughness"), dict) else {}
        _bct_a = _pbr_a.get("baseColorTexture") if isinstance(_pbr_a, dict) else None
        _ti_a = _bct_a.get("index") if isinstance(_bct_a, dict) else None
        _si_bc = None
        if is_int(_ti_a) and 0 <= _ti_a < len(textures) and isinstance(textures[_ti_a], dict):
            _si_a = _resolve_tex_source(textures[_ti_a])
            if is_int(_si_a):
                _si_bc = _si_a
                tex_src_mat_counts[_si_a] += 1
                if _m.get("alphaMode", "OPAQUE") in ("MASK", "BLEND"):
                    alpha_consumed_tex_srcs.add(_si_a)
        _nt_a = _m.get("normalTexture")
        _nti_a = _nt_a.get("index") if isinstance(_nt_a, dict) else None
        if is_int(_nti_a) and 0 <= _nti_a < len(textures) and isinstance(textures[_nti_a], dict):
            _nsi_a = _resolve_tex_source(textures[_nti_a])
            if is_int(_nsi_a):
                rgba_needed_srcs.add(_nsi_a)
        _mexts_a = _m.get("extensions") if isinstance(_m.get("extensions"), dict) else {}
        _mt_a = _mexts_a.get("VRMC_materials_mtoon")
        if isinstance(_mt_a, dict) and _si_bc is not None:
            if _mt_a.get("outlineWidthMode", "none") != "none":
                _ow_a = _mt_a.get("outlineWidthFactor", 0.0)
                if isinstance(_ow_a, (int, float)) and not isinstance(_ow_a, bool):
                    try:
                        if math.isfinite(float(_ow_a)) and float(_ow_a) > 0.0:
                            rgba_needed_srcs.add(_si_bc)
                    except OverflowError:
                        pass
            _smt_a = _mt_a.get("shadeMultiplyTexture")
            _smti_a = _smt_a.get("index") if isinstance(_smt_a, dict) else None
            if is_int(_smti_a) and 0 <= _smti_a < len(textures) and isinstance(textures[_smti_a], dict):
                _shsi_a = _resolve_tex_source(textures[_smti_a])
                if is_int(_shsi_a):
                    rgba_needed_srcs.add(_si_bc)
                    rgba_needed_srcs.add(_shsi_a)

    def _ensure_decoded(src_idx, need_rgba, need_alpha):
        want_rgba = need_rgba and (src_idx not in img_rgba_cache)
        want_alpha = need_alpha and (src_idx not in img_alpha_cache)
        if not want_rgba and not want_alpha:
            return
        raw_b = img_raw_bytes[src_idx] if 0 <= src_idx < len(img_raw_bytes) else b""
        ii_m = img_info[src_idx] if 0 <= src_idx < len(img_info) else None
        has_a_meta = bool(
            (ii_m and (ii_m.get("has_alpha") or (ii_m.get("fmt") == "WEBP" and ii_m.get("color_type") is None)))
            or img_has_alpha_cache.get(src_idx)
        )
        grab_rgba = (src_idx not in img_rgba_cache) and (want_rgba or (want_alpha and (src_idx in rgba_needed_srcs)))
        grab_alpha = (src_idx not in img_alpha_cache) and (want_alpha or has_a_meta)
        rgba_out, alpha_out, has_a_ch = _inspect_pil_image(
            raw_b, need_rgba=grab_rgba, need_fullres_alpha=grab_alpha
        )
        img_has_alpha_cache[src_idx] = has_a_ch
        if grab_rgba:
            img_rgba_cache[src_idx] = rgba_out
        if grab_alpha:
            img_alpha_cache[src_idx] = alpha_out

    def _get_has_alpha_ch(src_idx):
        if src_idx in img_has_alpha_cache:
            return img_has_alpha_cache[src_idx]
        if src_idx in rgba_needed_srcs and src_idx not in img_rgba_cache:
            _ensure_decoded(src_idx, need_rgba=True, need_alpha=False)
            if src_idx in img_has_alpha_cache:
                return img_has_alpha_cache[src_idx]
        raw_b = img_raw_bytes[src_idx] if 0 <= src_idx < len(img_raw_bytes) else b""
        has_a = _pil_has_alpha_channel(raw_b)
        img_has_alpha_cache[src_idx] = has_a
        return has_a

    def _get_rgba(src_idx):
        _ensure_decoded(src_idx, need_rgba=True, need_alpha=False)
        return img_rgba_cache.get(src_idx)

    def _get_alpha_fullres(src_idx):
        _ensure_decoded(src_idx, need_rgba=False, need_alpha=True)
        return img_alpha_cache.get(src_idx)

    for mat_idx, mat in enumerate(materials):
        if not isinstance(mat, dict):
            mat_names.append("")
            continue
        mname = str(mat.get("name") or "")
        mat_names.append(mname)
        mat_exts = mat.get("extensions") if isinstance(mat.get("extensions"), dict) else {}
        has_mtoon = "VRMC_materials_mtoon" in mat_exts
        has_unlit = "KHR_materials_unlit" in mat_exts
        pbr = mat.get("pbrMetallicRoughness") if isinstance(mat.get("pbrMetallicRoughness"), dict) else {}
        bct = pbr.get("baseColorTexture") if isinstance(pbr, dict) else None
        alpha_mode = mat.get("alphaMode", "OPAQUE")

        bcf_raw = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]) if isinstance(pbr, dict) else [1.0, 1.0, 1.0, 1.0]
        bcf_rgb = _sanitize_rgb_factor(bcf_raw)
        bcf_alpha = 1.0
        if isinstance(bcf_raw, (list, tuple)) and len(bcf_raw) >= 4 and isinstance(bcf_raw[3], (int, float)) and not isinstance(bcf_raw[3], bool):
            try:
                _ba = float(bcf_raw[3])
                if math.isfinite(_ba):
                    bcf_alpha = _ba
            except OverflowError:
                pass

        tex_src_idx = None
        wrap_s, wrap_t = 10497, 10497
        bct_idx = bct.get("index") if isinstance(bct, dict) else None
        if is_int(bct_idx) and 0 <= bct_idx < len(textures):
            tex_obj = textures[bct_idx]
            samp_i = tex_obj.get("sampler") if isinstance(tex_obj, dict) else None
            if is_int(samp_i) and 0 <= samp_i < len(samplers) and isinstance(samplers[samp_i], dict):
                ws = samplers[samp_i].get("wrapS", 10497)
                wt = samplers[samp_i].get("wrapT", 10497)
                if is_int(ws):
                    wrap_s = ws
                if is_int(wt):
                    wrap_t = wt
            src_i = _resolve_tex_source(tex_obj)
            if is_int(src_i) and 0 <= src_i < len(img_info):
                tex_src_idx = src_i
                ii_meta = img_info[src_i]
                fmt_i = ii_meta["fmt"]
                if fmt_i == "PNG":
                    has_alpha_ch = bool(ii_meta["has_alpha"])
                elif fmt_i == "WEBP":
                    if ii_meta["color_type"] is None:
                        has_alpha_ch = _get_has_alpha_ch(src_i) if src_i < len(img_raw_bytes) else False
                    else:
                        has_alpha_ch = bool(ii_meta["has_alpha"])
                elif fmt_i == "JPEG":
                    has_alpha_ch = False
                else:
                    has_alpha_ch = None

                if has_alpha_ch is False and (alpha_mode == "MASK" or (alpha_mode == "BLEND" and bcf_alpha >= 0.99)):
                    broken_mask_alpha_mats.append((mname, ii_meta["name"]))
                elif alpha_mode == "OPAQUE" and has_alpha_ch is True and fmt_i in ("PNG", "WEBP"):
                    bound_names = [mname]
                    if mat_bound_meshes and mat_idx in mat_bound_meshes:
                        bound_names.extend(sorted(mat_bound_meshes[mat_idx]))
                    is_hc_bound = any(is_hair_card_mesh_name(nm) for nm in bound_names)
                    is_hd_bound = any(
                        any(k in nm.lower() for k in ("hair_lock", "hair_dynamic", "hair_inner", "locks"))
                        or is_hair_dynamic_mesh_name(nm)
                        for nm in bound_names
                    )
                    if is_hc_bound or (src_i not in alpha_consumed_tex_srcs and is_hd_bound):
                        # Solid 32-bit RGBA PNGs/WebPs (all interior UV-covered alpha >= 250) carry no feathered
                        # transparency. Evaluate ONLY at strictly interior UV samples of THIS material on native
                        # full-res alpha (no BILINEAR bleed, no raw seam vertices, no cross-material atlas union).
                        uv_pts_a = (
                            mat_uv_centroids.get(mat_idx)
                            if mat_uv_centroids is not None
                            else mat_uv_samples.get(mat_idx)
                        )
                        has_unused_alpha = False
                        if uv_pts_a:
                            alpha_a = _get_alpha_fullres(src_i) if src_i < len(img_raw_bytes) else None
                            if alpha_a is None:
                                has_unused_alpha = True
                            elif alpha_a.size > 0:
                                a_uv = _sample_uv_pixels(
                                    alpha_a[..., None], uv_pts_a, wrap_s=wrap_s, wrap_t=wrap_t
                                )
                                if a_uv is not None and len(a_uv) >= 1:
                                    has_unused_alpha = float(np.mean(a_uv[:, 0] < 250)) > 0.01
                        if has_unused_alpha:
                            unused_hair_alpha_mats.append((mname, ii_meta["name"]))

        if has_mtoon and isinstance(mat_exts.get("VRMC_materials_mtoon"), dict):
            mt = mat_exts["VRMC_materials_mtoon"]
            mt_sv = mt.get("specVersion")
            if mt_sv != "1.0":
                invalid_mtoon_mats.append((mname or f"mat_{mat_idx}", f"specVersion={mt_sv!r} (expected '1.0')"))
            else:
                mtoon_count += 1
            ow_mode = mt.get("outlineWidthMode", "none")
            ow_raw = mt.get("outlineWidthFactor", 0.0)
            ow_fac = 0.0
            if isinstance(ow_raw, (int, float)) and not isinstance(ow_raw, bool):
                try:
                    _ow_f = float(ow_raw)
                    if math.isfinite(_ow_f):
                        ow_fac = _ow_f
                except OverflowError:
                    pass
            if ow_mode != "none" and ow_fac > 0.0:
                oc_raw = mt.get("outlineColorFactor", [0.0, 0.0, 0.0])
                oc_slice = list(oc_raw[:3]) if isinstance(oc_raw, (list, tuple)) and len(oc_raw) >= 3 else None
                oc = safe_float_list(oc_slice, 3) if oc_slice is not None else None
                if oc is None:
                    oc = [0.0, 0.0, 0.0]
                olum = 0.2126 * oc[0] + 0.7152 * oc[1] + 0.0722 * oc[2]
                if not math.isfinite(olum):
                    oc = [0.0, 0.0, 0.0]
                    olum = 0.0
                outlined_colors.append((mname, tuple(round(x, 4) for x in oc[:3]), round(olum, 6), round(ow_fac, 6)))
                mtokens = set(tokenize_name(mname))
                is_skin_mat = bool(mtokens & {"face", "skin", "body"}) and not bool(mtokens & _NON_SKIN_MAT_EXCLUDE)
                is_light_cloth_mat = bool(mtokens & {"blouse", "white"})

                base_lum = 0.2126 * bcf_rgb[0] + 0.7152 * bcf_rgb[1] + 0.0722 * bcf_rgb[2]
                if not math.isfinite(base_lum):
                    base_lum = 1.0
                if tex_src_idx is not None:
                    uv_samples = mat_uv_samples.get(mat_idx)
                    rgba_arr = _get_rgba(tex_src_idx)
                    if uv_samples:
                        tlum = _probe_mat_uv_linear_luminance(
                            img_raw_bytes[tex_src_idx], uv_samples, rgba_arr=rgba_arr, wrap_s=wrap_s, wrap_t=wrap_t
                        )
                    else:
                        if tex_src_idx not in tex_lum_cache:
                            tex_lum_cache[tex_src_idx] = _probe_tex_linear_luminance(img_raw_bytes[tex_src_idx], rgba_arr=rgba_arr)
                        tlum = tex_lum_cache[tex_src_idx]
                    if tlum is not None:
                        base_lum *= tlum

                if is_skin_mat:
                    if olum < 0.03:
                        if base_lum >= 0.28:
                            harsh_skin_outlines.append((mname, f"near-black outline lum={olum:.4f} on light skin/body (base_lum={base_lum:.2f})"))
                        else:
                            dark_skin_outline_warnings.append((mname, f"dark outline lum={olum:.4f} on dark skin/body (base_lum={base_lum:.2f}) — verify silhouette contrast"))
                    if bool(mtokens & {"face", "skin", "body"}) and ow_mode == "worldCoordinates" and ow_fac > 0.00125:
                        harsh_skin_outlines.append((mname, f"thick skin/face outline {ow_fac * 1000:.2f}mm (>1.25mm)"))
                elif is_light_cloth_mat and base_lum >= 0.35 and olum < 0.03:
                    harsh_skin_outlines.append((mname, f"near-black outline lum={olum:.4f} on light cloth (base_lum={base_lum:.2f})"))
        elif has_mtoon:
            invalid_mtoon_mats.append((mname or f"mat_{mat_idx}", f"expected dict, got {type(mat_exts.get('VRMC_materials_mtoon')).__name__}"))
        elif has_unlit:
            unlit_only_mats.append(mname or "<unnamed>")
        elif not is_outline_material(mat):
            non_mtoon_vrm_mats.append(mname or f"mat_{mat_idx}")

        if isinstance(pbr, dict) and pbr.get("metallicRoughnessTexture") is not None:
            pbr_tex_count += 1
        if mat.get("normalTexture") is not None:
            normal_tex_count += 1
            nt_obj = mat.get("normalTexture")
            nt_i = nt_obj.get("index") if isinstance(nt_obj, dict) else None
            if is_int(nt_i) and 0 <= nt_i < len(textures) and isinstance(textures[nt_i], dict):
                ns_i = _resolve_tex_source(textures[nt_i])
                if is_int(ns_i) and 0 <= ns_i < len(img_raw_bytes) and ns_i not in checked_normal_srcs:
                    checked_normal_srcs.add(ns_i)
                    n_arr = _get_rgba(ns_i)
                    if n_arr is not None and n_arr.size > 0:
                        n_rgb = n_arr[..., :3].astype(np.float32)
                        n_wrap_s, n_wrap_t = 10497, 10497
                        n_samp_i = textures[nt_i].get("sampler")
                        if is_int(n_samp_i) and 0 <= n_samp_i < len(samplers) and isinstance(samplers[n_samp_i], dict):
                            nws = samplers[n_samp_i].get("wrapS", 10497)
                            nwt = samplers[n_samp_i].get("wrapT", 10497)
                            if is_int(nws):
                                n_wrap_s = nws
                            if is_int(nwt):
                                n_wrap_t = nwt
                        bc_tc, bc_tt = _extract_tex_uv_binding(bct) if isinstance(bct, dict) else (0, (0.0, 0.0, 1.0, 1.0, 0.0))
                        nt_tc, nt_tt = _extract_tex_uv_binding(nt_obj)
                        same_norm_uv = (not isinstance(bct, dict)) or ((bc_tc, bc_tt) == (nt_tc, nt_tt))
                        n_cov_grid = (aux_uv_grids or {}).get(ns_i)
                        if n_cov_grid is None and tex_src_idx is not None and same_norm_uv:
                            n_cov_grid = uv_atlas_grids.get(tex_src_idx)
                        cm_n = _grid_mask_for_shape(n_cov_grid, n_rgb.shape[0], n_rgb.shape[1])
                        if cm_n is not None:
                            n_px = n_rgb[cm_n]
                        else:
                            n_uv_samps = (normal_uv_samples or {}).get(mat_idx)
                            if not n_uv_samps:
                                if same_norm_uv:
                                    n_uv_samps = mat_uv_samples.get(mat_idx)
                                elif nt_tc == bc_tc and mat_uv_samples.get(mat_idx):
                                    nt_ext = nt_obj.get("extensions") if isinstance(nt_obj.get("extensions"), dict) else {}
                                    nt_tt_dict = nt_ext.get("KHR_texture_transform")
                                    re_samps = []
                                    for u_arr in mat_uv_samples.get(mat_idx):
                                        raw_u = _invert_uv_khr(u_arr, bc_tt)
                                        if raw_u is not None:
                                            re_samps.append(transform_uv_khr(raw_u, nt_tt_dict))
                                    n_uv_samps = re_samps if re_samps else None
                            uv_px = _sample_uv_pixels(n_rgb, n_uv_samps, wrap_s=n_wrap_s, wrap_t=n_wrap_t)
                            n_px = uv_px if (uv_px is not None and len(uv_px) >= 16) else n_rgb.reshape(-1, 3)
                        flat_n = (np.abs(n_px[:, 0] - 128.0) <= 2.0) & (np.abs(n_px[:, 1] - 128.0) <= 2.0) & (n_px[:, 2] >= 252.0)
                        flat_frac = float(np.mean(flat_n))
                        if flat_frac > 0.995:
                            nname = img_info[ns_i]["name"] if 0 <= ns_i < len(img_info) else f"img_{ns_i}"
                            flat_normal_imgs.append((nname, round(flat_frac * 100.0, 2)))
        if has_mtoon and isinstance(mat_exts.get("VRMC_materials_mtoon"), dict) and tex_src_idx is not None:
            mt_sh = mat_exts["VRMC_materials_mtoon"]
            smt = mt_sh.get("shadeMultiplyTexture")
            smt_i = smt.get("index") if isinstance(smt, dict) else None
            if is_int(smt_i) and 0 <= smt_i < len(textures) and isinstance(textures[smt_i], dict):
                sh_tex_obj = textures[smt_i]
                sh_src = _resolve_tex_source(sh_tex_obj)
                scf_raw = mt_sh.get("shadeColorFactor", [1.0, 1.0, 1.0])
                scf_rgb = _sanitize_rgb_factor(scf_raw)
                bcf_key = tuple(round(x, 3) for x in bcf_rgb)
                scf_key = tuple(round(x, 3) for x in scf_rgb)
                shared_atlas = tex_src_mat_counts[tex_src_idx] > 1
                has_mat_uv = bool(mat_uv_samples.get(mat_idx))
                bc_tc, bc_tt = _extract_tex_uv_binding(bct)
                sh_tc, sh_tt = _extract_tex_uv_binding(smt)
                same_uv_binding = (bc_tc, bc_tt) == (sh_tc, sh_tt)
                uv_bind_key = (bc_tc, bc_tt, sh_tc, sh_tt)
                shade_pair_key = (
                    (tex_src_idx, sh_src, bcf_key, scf_key, uv_bind_key, mat_idx)
                    if (shared_atlas and has_mat_uv and same_uv_binding)
                    else (tex_src_idx, sh_src, bcf_key, scf_key, uv_bind_key)
                )
                if is_int(sh_src) and 0 <= sh_src < len(img_raw_bytes) and shade_pair_key not in checked_shade_pairs:
                    checked_shade_pairs.add(shade_pair_key)
                    sh_wrap_s, sh_wrap_t = wrap_s, wrap_t
                    sh_samp_i = sh_tex_obj.get("sampler")
                    if is_int(sh_samp_i) and 0 <= sh_samp_i < len(samplers) and isinstance(samplers[sh_samp_i], dict):
                        sws = samplers[sh_samp_i].get("wrapS", 10497)
                        swt = samplers[sh_samp_i].get("wrapT", 10497)
                        if is_int(sws):
                            sh_wrap_s = sws
                        if is_int(swt):
                            sh_wrap_t = swt
                    b_arr = _get_rgba(tex_src_idx)
                    s_arr = b_arr if sh_src == tex_src_idx else _get_rgba(sh_src)
                    if b_arr is not None and s_arr is not None and b_arr.size > 0 and s_arr.size > 0:
                        if b_arr.shape[:2] != s_arr.shape[:2]:
                            b_rgb = _resize_rgb_bilinear(b_arr, 256, 256)
                            s_rgb = _resize_rgb_bilinear(s_arr, 256, 256)
                        else:
                            b_rgb = b_arr[..., :3].astype(np.float32)
                            s_rgb = s_arr[..., :3].astype(np.float32)
                        # Multiply sRGB texture colors by clamped linear glTF/MToon factors in linear space;
                        # normalize HDR channels (>1.0) by per-channel peak so distinct HDR factors don't clip to 255.
                        bcf_arr = np.asarray(bcf_rgb, dtype=np.float64)
                        scf_arr = np.asarray(scf_rgb, dtype=np.float64)
                        ch_peak = np.maximum(1.0, np.maximum(bcf_arr, scf_arr))
                        bcf_f32 = (bcf_arr / ch_peak).astype(np.float32)
                        scf_f32 = (scf_arr / ch_peak).astype(np.float32)
                        b_eff = _linear_to_srgb(_srgb_to_linear(b_rgb / 255.0) * bcf_f32[None, None, :]) * 255.0
                        s_eff = _linear_to_srgb(_srgb_to_linear(s_rgb / 255.0) * scf_f32[None, None, :]) * 255.0
                        diff_l1 = None
                        if same_uv_binding:
                            if shared_atlas and has_mat_uv:
                                b_uv = _sample_uv_pixels(b_eff, mat_uv_samples.get(mat_idx), wrap_s=wrap_s, wrap_t=wrap_t)
                                s_uv = _sample_uv_pixels(s_eff, mat_uv_samples.get(mat_idx), wrap_s=sh_wrap_s, wrap_t=sh_wrap_t)
                                if b_uv is not None and s_uv is not None and len(b_uv) >= 4:
                                    diff_l1 = float(np.mean(np.abs(b_uv - s_uv)))
                            if diff_l1 is None:
                                cm_s = _grid_mask_for_shape(uv_atlas_grids.get(tex_src_idx), b_eff.shape[0], b_eff.shape[1])
                                if cm_s is not None:
                                    diff_l1 = float(np.mean(np.abs(b_eff[cm_s] - s_eff[cm_s])))
                                else:
                                    b_uv = _sample_uv_pixels(b_eff, mat_uv_samples.get(mat_idx), wrap_s=wrap_s, wrap_t=wrap_t)
                                    s_uv = _sample_uv_pixels(s_eff, mat_uv_samples.get(mat_idx), wrap_s=sh_wrap_s, wrap_t=sh_wrap_t)
                                    if b_uv is not None and s_uv is not None and len(b_uv) >= 4:
                                        diff_l1 = float(np.mean(np.abs(b_uv - s_uv)))
                                    else:
                                        diff_l1 = float(np.mean(np.abs(b_eff - s_eff)))
                        else:
                            diff_l1 = float(np.mean(np.abs(b_eff - s_eff)))
                        if math.isfinite(diff_l1) and diff_l1 < 1.5:
                            identical_shade_mats.append((mname or f"mat_{mat_idx}", round(diff_l1, 2)))
                    elif sh_src == tex_src_idx and same_uv_binding and max(abs(b - s) for b, s in zip(bcf_rgb, scf_rgb)) < 0.01:
                        identical_shade_mats.append((mname or f"mat_{mat_idx}", 0.0))

    if missing_material_prims:
        non_mtoon_vrm_mats.extend(missing_material_prims)

    materials_sha = (
        hashlib.sha256(
            json.dumps([_canonicalize_material_val(m, textures, samplers, img_hashes) for m in materials], sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if need_fingerprints
        else ""
    )

    return {
        "low_fill_uv_atlases": low_fill_uv_atlases, "mtoon_count": mtoon_count,
        "invalid_mtoon_mats": invalid_mtoon_mats, "non_mtoon_vrm_mats": non_mtoon_vrm_mats,
        "unlit_only_mats": unlit_only_mats, "pbr_tex_count": pbr_tex_count,
        "normal_tex_count": normal_tex_count, "mat_names": mat_names,
        "harsh_skin_outlines": harsh_skin_outlines, "dark_skin_outline_warnings": dark_skin_outline_warnings,
        "outlined_colors": outlined_colors, "broken_mask_alpha_mats": broken_mask_alpha_mats,
        "unused_hair_alpha_mats": unused_hair_alpha_mats, "flat_normal_imgs": flat_normal_imgs,
        "identical_shade_mats": identical_shade_mats, "materials_sha": materials_sha,
    }
