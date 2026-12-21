"""glTF image decoding, UV transform/wrap/rasterization, stretch/density math, and sheet helpers."""

import base64
import io
import math
import os
from pathlib import Path
import stat
import struct
from urllib.parse import unquote, unquote_to_bytes

import numpy as np
from PIL import Image, ImageDraw

from qa_lib.gltf_io import is_int
from qa_lib.mesh_roles import tokenize_set


def _mesh_mirror_stem(name):
    toks = [t for t in tokenize_set(name) if t not in ("l", "r", "left", "right")]
    return "_".join(sorted(toks))


def are_lr_mirror_twins(name_a, name_b):
    """Return True when two mesh names are explicit left/right mirror twins (e.g. Shoe_L vs Shoe_R)."""
    ta = tokenize_set(name_a)
    tb = tokenize_set(name_b)
    a_l, a_r = bool(ta & {"l", "left"}), bool(ta & {"r", "right"})
    b_l, b_r = bool(tb & {"l", "left"}), bool(tb & {"r", "right"})
    if not ((a_l and not a_r and b_r and not b_l) or (a_r and not a_l and b_l and not b_r)):
        return False
    stem_a = _mesh_mirror_stem(name_a)
    stem_b = _mesh_mirror_stem(name_b)
    return bool(stem_a) and stem_a == stem_b


def decode_data_uri(uri):
    if not isinstance(uri, str) or not uri.lower().startswith("data:"):
        return b""
    comma = uri.find(",")
    if comma < 0:
        return b""
    meta = uri[:comma].lower()
    payload = uri[comma + 1:]
    if ";base64" in meta:
        try:
            return base64.b64decode(payload)
        except Exception:
            return b""
    try:
        return unquote_to_bytes(payload)
    except Exception:
        return b""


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


_MAX_EXTERNAL_BYTES = 64 * 1024 * 1024
_MAX_EXTERNAL_PIXELS = 4096 * 4096


def _read_local_texture(model_dir, uri):
    """External images must be regular files within the selected model's directory."""
    if not model_dir:
        raise ValueError("External textures require an explicit --texture-root")
    root = Path(model_dir).resolve(strict=True)
    for name in dict.fromkeys((unquote(uri), uri)):
        name = name.replace("\\", "/")
        if name.startswith("/") or ":" in name or "\0" in name or ".." in name.split("/"):
            raise ValueError("Expected a relative texture path inside the model directory")
        try:
            candidate = (root / name).resolve(strict=True)
        except FileNotFoundError:
            continue
        if not candidate.is_relative_to(root):
            raise ValueError("Texture resolves outside the model directory")
        before = candidate.stat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Expected a regular texture file")
        if before.st_size > _MAX_EXTERNAL_BYTES:
            raise ValueError("External texture exceeds 64 MiB")
        with candidate.open("rb") as stream:
            if not os.path.samestat(before, os.fstat(stream.fileno())):
                raise ValueError("Texture changed while opening")
            raw = stream.read(before.st_size + 1)
            if len(raw) != before.st_size:
                raise ValueError("Texture changed while reading")
            return raw
    return b""


def load_glb_image_rgba(gltf, bin_data, img_idx, model_dir="", cache=None):
    """Decode embedded or external glTF image as `(rgba_uint8, raw_bytes, meta)`."""
    if cache is not None and img_idx in cache:
        return cache[img_idx]
    images = gltf.get("images") or []
    bvs = gltf.get("bufferViews") or []
    if not is_int(img_idx) or img_idx < 0 or img_idx >= len(images) or not isinstance(images[img_idx], dict):
        res = (None, b"", {"name": f"img_{img_idx}", "w": 0, "h": 0, "bytes": 0})
        if cache is not None:
            cache[img_idx] = res
        return res

    im = images[img_idx]
    iname = str(im.get("name") or f"img_{img_idx}")
    raw = b""
    external = False
    if "bufferView" in im and im["bufferView"] is not None:
        bv_i = im["bufferView"]
        if is_int(bv_i) and 0 <= bv_i < len(bvs) and isinstance(bvs[bv_i], dict):
            bv = bvs[bv_i]
            off = bv.get("byteOffset", 0)
            blen = bv.get("byteLength", 0)
            if is_int(off) and is_int(blen) and off >= 0 and blen > 0 and off + blen <= len(bin_data):
                raw = bin_data[off:off + blen]
    elif isinstance(im.get("uri"), str):
        uri = im["uri"]
        if uri.lower().startswith("data:"):
            raw = decode_data_uri(uri)
        elif uri:
            external = True
            raw = _read_local_texture(model_dir, uri)

    rgba = None
    w = h = 0
    is_ktx2 = (
        (raw.startswith(b"\xabKTX 20\xbb\r\n\x1a\n") if raw else False)
        or str(im.get("mimeType") or "").lower() == "image/ktx2"
        or str(im.get("uri") or "").lower().endswith(".ktx2")
    )
    meta = {"name": iname, "w": 0, "h": 0, "bytes": len(raw)}
    if raw and not is_ktx2:
        try:
            with Image.open(io.BytesIO(raw)) as pil_im:
                if external and pil_im.width * pil_im.height > _MAX_EXTERNAL_PIXELS:
                    raise ValueError("External texture exceeds the 4096 x 4096 pixel budget")
                mode = pil_im.mode or ""
                if mode.startswith(("I", "F")):
                    raw_arr = np.asarray(pil_im)
                    trans_mask = _extract_int_transparency_mask(pil_im, raw_arr) if mode.startswith("I") else None
                    u8 = _scale_int_float_to_u8(raw_arr, mode)
                    if u8.ndim == 2:
                        rgba = np.empty((u8.shape[0], u8.shape[1], 4), dtype=np.uint8)
                        rgba[..., :3] = u8[..., None]
                        rgba[..., 3] = 255
                        if trans_mask is not None and trans_mask.shape == u8.shape:
                            rgba[trans_mask, 3] = 0
                    elif u8.ndim == 3 and u8.shape[2] == 3:
                        rgba = np.empty((u8.shape[0], u8.shape[1], 4), dtype=np.uint8)
                        rgba[..., :3] = u8
                        rgba[..., 3] = 255
                        if trans_mask is not None and trans_mask.shape == u8.shape[:2]:
                            rgba[trans_mask, 3] = 0
                    elif u8.ndim == 3 and u8.shape[2] >= 4:
                        rgba = u8[..., :4].copy()
                    else:
                        rgba = np.asarray(pil_im.convert("RGBA"), dtype=np.uint8)
                else:
                    rgba = np.asarray(pil_im.convert("RGBA"), dtype=np.uint8)
                h, w = int(rgba.shape[0]), int(rgba.shape[1])
        except Exception as exc:
            if external:
                raise ValueError(f"Cannot decode external texture: {exc}") from exc
            rgba = None
    if is_ktx2 and rgba is None:
        meta["format_unsupported"] = "ktx2"
        meta["warning"] = (
            f"Image [{iname}] uses KTX2/BasisU compression (KHR_texture_basisu); "
            f"Pillow cannot decode KTX2 natively — skipping pixel forensics for this image"
        )
    meta["w"] = w
    meta["h"] = h
    res = (rgba, raw, meta)
    if cache is not None:
        cache[img_idx] = res
    return res


def tex_source_and_sampler(gltf, tex_info):
    """Resolve `(image_src_idx, wrap_s, wrap_t, tex_coord, khr_texture_transform)` for a glTF textureInfo dict."""
    if not isinstance(tex_info, dict):
        return None, 10497, 10497, 0, None
    ti = tex_info.get("index")
    textures = gltf.get("textures") or []
    samplers = gltf.get("samplers") or []
    if not is_int(ti) or ti < 0 or ti >= len(textures) or not isinstance(textures[ti], dict):
        return None, 10497, 10497, 0, None
    tex = textures[ti]
    src = tex.get("source")
    if not is_int(src):
        tex_exts = tex.get("extensions") if isinstance(tex.get("extensions"), dict) else {}
        for ext_name in ("EXT_texture_webp", "KHR_texture_basisu"):
            ext_obj = tex_exts.get(ext_name)
            if isinstance(ext_obj, dict) and is_int(ext_obj.get("source")):
                src = ext_obj["source"]
                break
    if not is_int(src):
        return None, 10497, 10497, 0, None
    wrap_s, wrap_t = 10497, 10497
    si = tex.get("sampler")
    if is_int(si) and 0 <= si < len(samplers) and isinstance(samplers[si], dict):
        ws = samplers[si].get("wrapS", 10497)
        wt = samplers[si].get("wrapT", 10497)
        if is_int(ws):
            wrap_s = ws
        if is_int(wt):
            wrap_t = wt
    exts = tex_info.get("extensions") if isinstance(tex_info.get("extensions"), dict) else {}
    tt = exts.get("KHR_texture_transform") if isinstance(exts.get("KHR_texture_transform"), dict) else None
    if isinstance(tt, dict) and is_int(tt.get("texCoord")):
        tc = int(tt["texCoord"])
    elif is_int(tex_info.get("texCoord")):
        tc = int(tex_info["texCoord"])
    else:
        tc = 0
    return int(src), wrap_s, wrap_t, tc, tt


def apply_uv_transform(uv, tt):
    """Apply glTF `KHR_texture_transform` (scale -> rotate -> offset) onto `(N, 2)` float64 UVs."""
    arr = np.asarray(uv[:, :2], dtype=np.float64)
    if not isinstance(tt, dict):
        return arr

    def _fnum(v, default):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
        return default

    off = tt.get("offset")
    ox = _fnum(off[0], 0.0) if isinstance(off, (list, tuple)) and len(off) >= 2 else 0.0
    oy = _fnum(off[1], 0.0) if isinstance(off, (list, tuple)) and len(off) >= 2 else 0.0
    sc = tt.get("scale")
    sx = _fnum(sc[0], 1.0) if isinstance(sc, (list, tuple)) and len(sc) >= 2 else 1.0
    sy = _fnum(sc[1], 1.0) if isinstance(sc, (list, tuple)) and len(sc) >= 2 else 1.0
    rot = _fnum(tt.get("rotation", 0.0), 0.0)
    cr, sr = math.cos(rot), math.sin(rot)
    su = arr[:, 0] * sx
    sv = arr[:, 1] * sy
    return np.stack([su * cr + sv * sr + ox, -su * sr + sv * cr + oy], axis=1)


def wrap_uv_coord(vals, wrap_mode):
    arr = np.asarray(vals, dtype=np.float64)
    if wrap_mode == 33071:  # CLAMP_TO_EDGE
        return np.clip(arr, 0.0, 1.0)
    if wrap_mode == 33648:  # MIRRORED_REPEAT
        snapped = np.where((arr >= -1e-5) & (arr <= 0.0), 0.0, arr)
        m = np.mod(snapped, 2.0)
        return np.where(m <= 1.0, m, 2.0 - m)
    # Default 10497 REPEAT: snap tiny negative jitter [-1e-5, 0] to 0 and preserve 1.0 cleanly
    snapped = np.where((arr >= -1e-5) & (arr <= 0.0), 0.0, arr)
    out = np.mod(snapped, 1.0)
    return np.where((snapped >= 1.0 - 1e-6) & (snapped <= 1.0 + 1e-6), 1.0, out)


def _normalize_tri_axis_safe(c_snap, c_min, c_max):
    """Normalize `(T, 3)` axis coordinates into `[0, 1]` without float64 overflow on huge finite UVs."""
    half_min = c_min * 0.5
    half_span = (c_max * 0.5) - half_min
    return np.clip(((c_snap * 0.5) - half_min) / np.maximum(half_span, 0.5e-12), 0.0, 1.0)


def _wrap_tri_axis_uv(c_tri, wrap_mode):
    """Wrap `(T, 3)` per-triangle UV axis coords; preserve `[k, k+1]` and `>= 1.0` tiles without collapsing."""
    if wrap_mode == 33071:
        return np.clip(c_tri, 0.0, 1.0)
    c_snap = np.where((c_tri >= -1e-5) & (c_tri <= 0.0), 0.0, c_tri)
    c_min = np.min(c_snap, axis=1, keepdims=True)
    c_max = np.max(c_snap, axis=1, keepdims=True)
    half_span = ((c_max * 0.5) - (c_min * 0.5))[:, 0]
    k_min = np.floor(c_min + 1e-5)
    cand_single = half_span <= 0.5 + 0.5e-5
    c_for_shift = np.where(cand_single[:, None], c_snap, k_min)
    shifted = c_for_shift - k_min
    in_single_tile = cand_single & (np.max(shifted, axis=1) <= 1.0 + 1e-5)
    if wrap_mode == 33648:
        is_odd = (np.mod(k_min[:, 0], 2.0) != 0.0)[:, None]
        single_out = np.where(is_odd, np.clip(1.0 - shifted, 0.0, 1.0), np.clip(shifted, 0.0, 1.0))
    else:
        single_out = np.clip(shifted, 0.0, 1.0)
    if np.all(in_single_tile):
        return single_out
    spans_full = (~in_single_tile) & (half_span >= 0.5 - 0.5e-5)
    wrapped = wrap_uv_coord(c_snap, 33648 if wrap_mode == 33648 else 10497)
    out = np.where(in_single_tile[:, None], single_out, wrapped)
    if np.any(spans_full):
        normed = _normalize_tri_axis_safe(c_snap, c_min, c_max)
        out = np.where(spans_full[:, None], normed, out)
    return out


def _prepare_axis_tiles(c_raw, wrap_mode):
    """Classify per-triangle UV axis into single-tile fast path vs tile ranges `[k_min..k_max]`."""
    n = len(c_raw)
    if wrap_mode == 33071:
        clipped = np.clip(c_raw, 0.0, 1.0)
        zeros = np.zeros((n, 1), dtype=np.float64)
        return (
            np.ones(n, dtype=bool),
            clipped,
            clipped,
            zeros,
            np.ones(n, dtype=np.int64),
            np.zeros(n, dtype=bool),
            clipped,
        )
    c_snap = np.where((c_raw >= -1e-5) & (c_raw <= 0.0), 0.0, c_raw)
    c_min = np.min(c_snap, axis=1, keepdims=True)
    c_max = np.max(c_snap, axis=1, keepdims=True)
    half_span = ((c_max * 0.5) - (c_min * 0.5))[:, 0]
    k_min = np.floor(c_min + 1e-5)
    cand_single = half_span <= 0.5 + 0.5e-5
    c_for_shift = np.where(cand_single[:, None], c_snap, k_min)
    shifted = c_for_shift - k_min
    in_single = cand_single & (np.max(shifted, axis=1) <= 1.0 + 1e-5)
    if wrap_mode == 33648:
        is_odd = (np.mod(k_min[:, 0], 2.0) != 0.0)[:, None]
        single_val = np.where(is_odd, np.clip(1.0 - shifted, 0.0, 1.0), np.clip(shifted, 0.0, 1.0))
    else:
        single_val = np.clip(shifted, 0.0, 1.0)
    k_max = np.maximum(k_min, np.ceil(c_max - 1e-5) - 1.0)
    half_k_span = ((k_max * 0.5) - (k_min * 0.5))[:, 0]
    small_k = half_k_span <= 2.0
    k_max_safe = np.where(small_k[:, None], k_max, k_min)
    n_tiles_f = np.where(small_k, (k_max_safe - k_min + 1.0)[:, 0], 5.0)
    # Huge multi-tile spans (> 4 tiles along one axis) normalize across [0, 1] instead of exploding copies
    use_norm = (~in_single) & ((n_tiles_f > 4.0) | (~np.isfinite(n_tiles_f)))
    n_tiles = np.where(use_norm, 1, np.clip(np.nan_to_num(n_tiles_f, nan=1.0, posinf=4.0, neginf=1.0), 1.0, 4.0)).astype(np.int64)
    if np.any(use_norm):
        normed = _normalize_tri_axis_safe(c_snap, c_min, c_max)
    else:
        normed = None
    return in_single, single_val, c_snap, k_min, n_tiles, use_norm, normed


def _expand_wrapped_tris(u_raw, v_raw, wrap_s, wrap_t):
    """Expand seam-crossing REPEAT / MIRRORED_REPEAT triangles into shifted/reflected `[0,1]` tile copies."""
    in_su, single_u, u_snap, ku_min, nu, norm_u_mask, u_norm = _prepare_axis_tiles(u_raw, wrap_s)
    in_sv, single_v, v_snap, kv_min, nv, norm_v_mask, v_norm = _prepare_axis_tiles(v_raw, wrap_t)

    ok = in_su & in_sv
    if np.all(ok):
        return single_u, single_v

    u_chunks = []
    v_chunks = []
    if np.any(ok):
        u_chunks.append(single_u[ok])
        v_chunks.append(single_v[ok])

    cross = ~ok
    cu = u_snap[cross]
    cv = v_snap[cross]
    ku0 = ku_min[cross]
    kv0 = kv_min[cross]
    nu_c = nu[cross]
    nv_c = nv[cross]
    nu_norm = norm_u_mask[cross]
    nv_norm = norm_v_mask[cross]
    cu_norm = u_norm[cross] if u_norm is not None else None
    cv_norm = v_norm[cross] if v_norm is not None else None

    _MAX_UV_TILES_PER_AXIS = 4
    nu_c = np.clip(nu_c, 1, _MAX_UV_TILES_PER_AXIS)
    nv_c = np.clip(nv_c, 1, _MAX_UV_TILES_PER_AXIS)
    max_du = min(_MAX_UV_TILES_PER_AXIS, int(nu_c.max()))
    max_dv = min(_MAX_UV_TILES_PER_AXIS, int(nv_c.max()))
    for du in range(max_du):
        for dv in range(max_dv):
            sel = (du < nu_c) & (dv < nv_c)
            if not np.any(sel):
                continue
            if wrap_s == 33071:
                u_cp = cu[sel]
            else:
                nm_u = nu_norm[sel]
                if cu_norm is not None and np.all(nm_u):
                    u_cp = cu_norm[sel]
                else:
                    ku = ku0[sel] + float(du)
                    has_nm_u = cu_norm is not None and np.any(nm_u)
                    cu_s = np.where(nm_u[:, None], ku, cu[sel]) if has_nm_u else cu[sel]
                    if wrap_s == 33648:
                        is_odd_u = np.mod(ku, 2.0) != 0.0
                        u_cp = np.where(is_odd_u, (ku + 1.0) - cu_s, cu_s - ku)
                    else:
                        u_cp = cu_s - ku
                    if has_nm_u:
                        u_cp = np.where(nm_u[:, None], cu_norm[sel], u_cp)

            if wrap_t == 33071:
                v_cp = cv[sel]
            else:
                nm_v = nv_norm[sel]
                if cv_norm is not None and np.all(nm_v):
                    v_cp = cv_norm[sel]
                else:
                    kv = kv0[sel] + float(dv)
                    has_nm_v = cv_norm is not None and np.any(nm_v)
                    cv_s = np.where(nm_v[:, None], kv, cv[sel]) if has_nm_v else cv[sel]
                    if wrap_t == 33648:
                        is_odd_v = np.mod(kv, 2.0) != 0.0
                        v_cp = np.where(is_odd_v, (kv + 1.0) - cv_s, cv_s - kv)
                    else:
                        v_cp = cv_s - kv
                    if has_nm_v:
                        v_cp = np.where(nm_v[:, None], cv_norm[sel], v_cp)

            u_chunks.append(u_cp)
            v_chunks.append(v_cp)

    return np.concatenate(u_chunks, axis=0), np.concatenate(v_chunks, axis=0)


def downsample_mask(mask, target_size):
    """Downsample a 2D boolean coverage mask to `(target_size, target_size)` via conservative max/any block pooling."""
    src = np.asarray(mask, dtype=bool)
    G = int(target_size)
    if G <= 0:
        return np.zeros((0, 0), dtype=bool)
    if src.ndim != 2 or src.size == 0:
        return np.zeros((G, G), dtype=bool)
    sh, sw = src.shape
    if sh == G and sw == G:
        return src.copy()
    if sh >= G and sw >= G and (sh % G == 0) and (sw % G == 0):
        bh, bw = sh // G, sw // G
        return src.reshape(G, bh, G, bw).any(axis=(1, 3))
    if sh > G or sw > G:
        y_edges = np.linspace(0, sh, G + 1, dtype=np.int32)
        x_edges = np.linspace(0, sw, G + 1, dtype=np.int32)
        ps = np.zeros((sh + 1, sw + 1), dtype=np.int32)
        np.cumsum(src, axis=0, out=ps[1:, 1:])
        np.cumsum(ps[1:, 1:], axis=1, out=ps[1:, 1:])
        y0, y1 = y_edges[:-1], np.minimum(sh, np.maximum(y_edges[1:], y_edges[:-1] + 1))
        x0, x1 = x_edges[:-1], np.minimum(sw, np.maximum(x_edges[1:], x_edges[:-1] + 1))
        cnt = (
            ps[y1[:, None], x1[None, :]]
            - ps[y0[:, None], x1[None, :]]
            - ps[y1[:, None], x0[None, :]]
            + ps[y0[:, None], x0[None, :]]
        )
        return cnt > 0
    im = Image.fromarray(src.astype(np.uint8) * 255, mode="L").resize((G, G), Image.Resampling.NEAREST)
    return np.asarray(im, dtype=np.uint8) > 0


def rasterize_uv_triangles(uv, idx, grid_res, wrap_s=10497, wrap_t=10497, fill_grid=None, strict_interior=False):
    """Fast hybrid triangle rasterizer onto a `(grid_res, grid_res)` boolean mask.

    When `strict_interior=False` (default), conservatively stamps vertices/midpoints/centroids
    plus C-backed `PIL.ImageDraw.polygon` fills so sub-pixel triangles are never missed.
    When `strict_interior=True`, skips conservative point stamps and uses center-sampled
    C-backed polygon rasterization so valid UV gutters never trigger false overlaps.
    """
    G = int(grid_res)
    mask = fill_grid if fill_grid is not None else np.zeros((G, G), dtype=bool)
    if uv is None or len(uv) == 0 or len(idx) == 0 or G <= 0:
        return mask

    valid_i = np.all((idx >= 0) & (idx < len(uv)), axis=1)
    idx = idx[valid_i]
    if len(idx) == 0:
        return mask

    u_all = np.asarray(uv[:, 0], dtype=np.float64)
    v_all = np.asarray(uv[:, 1], dtype=np.float64)
    fin_v = np.isfinite(u_all) & np.isfinite(v_all)
    if not np.all(fin_v):
        idx = idx[np.all(fin_v[idx], axis=1)]
        if len(idx) == 0:
            return mask

    u_raw = u_all[idx]  # (T, 3)
    v_raw = v_all[idx]  # (T, 3)
    u_tri, v_tri = _expand_wrapped_tris(u_raw, v_raw, wrap_s, wrap_t)
    if len(u_tri) == 0:
        return mask

    if strict_interior:
        # Center-aligned 2x C-backed PIL polygon fill: floor(u * 2G + 0.5) maps odd sub-texel
        # 2i+1 symmetrically to [(i + 0.25)/G, (i + 0.75)/G) and even sub-texel 2i to the
        # boundary gutter, eliminating Pillow 12 float truncation bias while preserving sub-0.5px
        # edge strips like [0, 0.49/G] and keeping >= 0.5px gutters (and [0.55/G, 0.85/G] vs
        # [0.90/G, 1.40/G]) strictly disjoint. Unclipped tile-copy coords let Pillow clip cleanly.
        use_2x = G <= 2048
        scale = float(2 * G) if use_2x else float(G - 1)
        dim = 2 * G if use_2x else G
        cx = u_tri * scale
        cy = v_tri * scale
        area2 = np.abs((cx[:, 1] - cx[:, 0]) * (cy[:, 2] - cy[:, 0]) - (cx[:, 2] - cx[:, 0]) * (cy[:, 1] - cy[:, 0]))
        in_vp = (
            (np.max(cx, axis=1) >= -0.5) & (np.min(cx, axis=1) <= float(dim) + 0.5)
            & (np.max(cy, axis=1) >= -0.5) & (np.min(cy, axis=1) <= float(dim) + 0.5)
        )
        keep = (area2 > 1e-4) & in_vp
        if not np.any(keep):
            return mask
        safe_lim = float(16 * dim)
        px = np.clip(np.floor(cx[keep] + 0.5), -safe_lim, safe_lim).astype(np.int32)
        py = np.clip(np.floor(cy[keep] + 0.5), -safe_lim, safe_lim).astype(np.int32)
        x0, x1, x2 = px[:, 0], px[:, 1], px[:, 2]
        y0, y1, y2 = py[:, 0], py[:, 1], py[:, 2]
        im = Image.new("L", (dim, dim), 0)
        poly = ImageDraw.Draw(im).polygon
        for a, b, c, d, e, f in zip(
            x0.tolist(), y0.tolist(), x1.tolist(), y1.tolist(), x2.tolist(), y2.tolist()
        ):
            poly((a, b, c, d, e, f), fill=255)
        arr = np.asarray(im, dtype=np.uint8)
        drawn = (arr[1::2, 1::2] > 0) if use_2x else (arr > 0)
        mask |= drawn
        return mask

    scale_cov = float(G - 1)
    safe_cov = float(16 * G)
    px = np.clip(u_tri * scale_cov, -safe_cov, safe_cov)
    py = np.clip(v_tri * scale_cov, -safe_cov, safe_cov)
    x0, x1, x2 = px[:, 0], px[:, 1], px[:, 2]
    y0, y1, y2 = py[:, 0], py[:, 1], py[:, 2]

    # Vectorized stamp of in-viewport vertices + edge midpoints + centroid so sub-pixel triangles are never missed
    sx = np.concatenate([
        x0, x1, x2,
        0.5 * (x0 + x1), 0.5 * (x1 + x2), 0.5 * (x2 + x0),
        (x0 + x1 + x2) / 3.0,
    ])
    sy = np.concatenate([
        y0, y1, y2,
        0.5 * (y0 + y1), 0.5 * (y1 + y2), 0.5 * (y2 + y0),
        (y0 + y1 + y2) / 3.0,
    ])
    ix = np.round(sx).astype(np.int64)
    iy = np.round(sy).astype(np.int64)
    in_b = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
    if np.any(in_b):
        mask[iy[in_b], ix[in_b]] = True

    # Fast C-backed PIL polygon fill for any triangle spanning >= 2 grid cells or crossing viewport edges
    min_x = np.floor(np.minimum(np.minimum(x0, x1), x2))
    max_x = np.ceil(np.maximum(np.maximum(x0, x1), x2))
    min_y = np.floor(np.minimum(np.minimum(y0, y1), y2))
    max_y = np.ceil(np.maximum(np.maximum(y0, y1), y2))
    overlaps_vp = (max_x >= 0) & (min_x <= G - 1) & (max_y >= 0) & (min_y <= G - 1)
    crosses_vp = (min_x < 0) | (max_x > G - 1) | (min_y < 0) | (max_y > G - 1)

    big = np.flatnonzero(overlaps_vp & (((max_x - min_x) >= 2) | ((max_y - min_y) >= 2) | crosses_vp))
    if len(big) == 0:
        return mask

    im = Image.new("L", (G, G), 0)
    poly = ImageDraw.Draw(im).polygon
    for a, b, c, d, e, f in zip(
        x0[big].tolist(), y0[big].tolist(),
        x1[big].tolist(), y1[big].tolist(),
        x2[big].tolist(), y2[big].tolist(),
    ):
        poly((a, b, c, d, e, f), fill=255)
    mask |= (np.asarray(im, dtype=np.uint8) > 0)
    return mask


def compute_uv_stretch_and_density(pos_w, uv, idx, img_w, img_h):
    """Return `(stretch_p95, texel_density_px_per_m, total_area_3d_m2)` for one primitive."""
    if len(idx) == 0 or uv is None or len(uv) == 0 or img_w <= 0 or img_h <= 0:
        return 1.0, 0.0, 0.0
    valid_i = np.all((idx >= 0) & (idx < len(pos_w)) & (idx < len(uv)), axis=1)
    idx = idx[valid_i]
    if len(idx) == 0:
        return 1.0, 0.0, 0.0

    pos_f = np.asarray(pos_w, dtype=np.float64)
    uv_f = np.asarray(uv[:, :2], dtype=np.float64)
    p0, p1, p2 = pos_f[idx[:, 0]], pos_f[idx[:, 1]], pos_f[idx[:, 2]]
    u0, u1, u2 = uv_f[idx[:, 0]], uv_f[idx[:, 1]], uv_f[idx[:, 2]]
    uv_lim = 1e140 / max(float(img_w), float(img_h), 1.0)
    pos_lim = 1e70
    fin = (
        np.all(np.isfinite(p0) & (np.abs(p0) <= pos_lim), axis=1)
        & np.all(np.isfinite(p1) & (np.abs(p1) <= pos_lim), axis=1)
        & np.all(np.isfinite(p2) & (np.abs(p2) <= pos_lim), axis=1)
        & np.all(np.isfinite(u0) & (np.abs(u0) <= uv_lim), axis=1)
        & np.all(np.isfinite(u1) & (np.abs(u1) <= uv_lim), axis=1)
        & np.all(np.isfinite(u2) & (np.abs(u2) <= uv_lim), axis=1)
    )
    if not np.any(fin):
        return 1.0, 0.0, 0.0
    p0, p1, p2 = p0[fin], p1[fin], p2[fin]
    u0, u1, u2 = u0[fin], u1[fin], u2[fin]

    e1 = p1 - p0
    e2 = p2 - p0
    e1_len = np.linalg.norm(e1, axis=1)
    area_3d = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    du1 = (u1[:, 0] - u0[:, 0]) * float(img_w)
    dv1 = (u1[:, 1] - u0[:, 1]) * float(img_h)
    du2 = (u2[:, 0] - u0[:, 0]) * float(img_w)
    dv2 = (u2[:, 1] - u0[:, 1]) * float(img_h)
    area_uv_px = 0.5 * np.abs(du1 * dv2 - dv1 * du2)

    fin_tri = (
        np.isfinite(e1_len) & np.isfinite(area_3d)
        & np.isfinite(du1) & np.isfinite(dv1) & np.isfinite(du2) & np.isfinite(dv2)
        & np.isfinite(area_uv_px)
    )
    if not np.any(fin_tri):
        return 1.0, 0.0, 0.0
    if not np.all(fin_tri):
        e1, e2, e1_len, area_3d = e1[fin_tri], e2[fin_tri], e1_len[fin_tri], area_3d[fin_tri]
        du1, dv1, du2, dv2, area_uv_px = du1[fin_tri], dv1[fin_tri], du2[fin_tri], dv2[fin_tri], area_uv_px[fin_tri]

    tot_3d = float(np.sum(area_3d))
    tot_uv = float(np.sum(area_uv_px))
    density = math.sqrt(tot_uv / max(tot_3d, 1e-9)) if (tot_3d > 1e-8 and math.isfinite(tot_3d) and math.isfinite(tot_uv)) else 0.0

    good = (e1_len > 1e-6) & (area_3d > 1e-8) & (area_uv_px > 0.25)
    if not np.any(good):
        return 1.0, density, tot_3d

    e1g = e1[good]
    e2g = e2[good]
    l1 = e1_len[good]
    t1 = e1g / l1[:, None]
    x2 = np.einsum("ij,ij->i", e2g, t1)
    y2 = np.linalg.norm(e2g - x2[:, None] * t1, axis=1)
    ok_y = y2 > 1e-6
    if not np.any(ok_y):
        return 1.0, density, tot_3d

    l1 = l1[ok_y]
    x2 = x2[ok_y]
    y2 = y2[ok_y]
    w_tri = area_3d[good][ok_y]
    a = du1[good][ok_y] / l1
    c = dv1[good][ok_y] / l1
    b = (du2[good][ok_y] - x2 * a) / y2
    d = (dv2[good][ok_y] - x2 * c) / y2

    j_scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), np.maximum(np.abs(c), np.abs(d)))
    j_norm = np.where(j_scale > 1e60, j_scale, 1.0)
    a_s, b_s, c_s, d_s = a / j_norm, b / j_norm, c / j_norm, d / j_norm
    tr = a_s * a_s + b_s * b_s + c_s * c_s + d_s * d_s
    det = a_s * d_s - b_s * c_s
    disc = np.sqrt(np.maximum(0.0, tr * tr - 4.0 * det * det))
    s_max = np.sqrt(np.maximum(0.0, 0.5 * (tr + disc)))
    s_min = np.sqrt(np.maximum(0.0, 0.5 * (tr - disc)))
    stretch = np.clip(s_max / np.maximum(s_min, 1e-5 / j_norm), 1.0, 50.0)

    order = np.argsort(stretch)
    cw = np.cumsum(w_tri[order])
    cutoff = 0.95 * float(cw[-1])
    p95_idx = min(len(order) - 1, max(0, int(np.searchsorted(cw, cutoff))))
    return float(stretch[order[p95_idx]]), density, tot_3d


def resize_rgba(rgba, out_w, out_h, cache=None, cache_key=None):
    """Resize RGBA uint8 image without premultiplying RGB by Alpha (preserves dilated A=0 gutters)."""
    if rgba is None:
        return None
    out_w, out_h = int(out_w), int(out_h)
    key = None
    if cache is not None and cache_key is not None:
        key = (cache_key, out_w, out_h)
        if key in cache:
            return cache[key]
    if rgba.shape[0] == out_h and rgba.shape[1] == out_w and rgba.ndim == 3 and rgba.shape[2] == 4:
        out = rgba.copy()
    else:
        rgb_src = np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)
        rgb = np.asarray(
            Image.fromarray(rgb_src, mode="RGB").resize((out_w, out_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        out = np.empty((out_h, out_w, 4), dtype=np.uint8)
        out[..., :3] = rgb
        if rgba.ndim == 3 and rgba.shape[2] >= 4:
            a_src = np.ascontiguousarray(rgba[..., 3], dtype=np.uint8)
            out[..., 3] = np.asarray(
                Image.fromarray(a_src, mode="L").resize((out_w, out_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        else:
            out[..., 3] = 255
    if key is not None:
        cache[key] = out
    return out


def draw_banner(img_rgb, text, bg_rgb=(28, 30, 38), fg_rgb=(242, 244, 248)):
    im = Image.fromarray(img_rgb, mode="RGB")
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 20], fill=bg_rgb)
    dr.text((6, 4), text[:84], fill=fg_rgb)
    return np.asarray(im, dtype=np.uint8)
