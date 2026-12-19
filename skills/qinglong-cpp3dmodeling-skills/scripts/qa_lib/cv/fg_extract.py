"""Foreground mask extraction and studio backdrop estimation utilities."""

import math
import os
import struct

import numpy as np
from PIL import Image

from .image_ops import (
    _CONN4,
    _HAS_SCIPY,
    _ndi,
    _rgb_max_grad,
    dilate1,
    erode1,
    flood_from_seeds,
    label_components,
)


def _estimate_backdrop_rgb(rgb):
    """Estimate solid backdrop color via consensus clustering across all 4 corners + border edge strips."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.size == 0:
        return np.array([238.0, 240.0, 244.0], dtype=np.float32)
    if arr.ndim == 2:
        arr = np.broadcast_to(arr[..., None], arr.shape + (3,))
    elif arr.ndim == 3 and arr.shape[2] in (1, 2):
        arr = np.broadcast_to(arr[..., :1], arr.shape[:2] + (3,))
    arr = arr[..., :3]
    H, W = arr.shape[:2]

    k = max(1, min(12, H // 4, W // 4))
    corners = [
        arr[:k, :k].reshape(-1, 3),
        arr[:k, W - k:].reshape(-1, 3),
        arr[H - k:, :k].reshape(-1, 3),
        arr[H - k:, W - k:].reshape(-1, 3),
    ]

    sh = min(4, H)
    sw = min(4, W)
    strips = [
        arr[:sh, :].reshape(-1, 3),
        arr[H - sh:, :].reshape(-1, 3),
        arr[:, :sw].reshape(-1, 3),
        arr[:, W - sw:].reshape(-1, 3),
    ]

    cands = []
    for patch in corners:
        cands.append(np.median(patch, axis=0))
    for st in (arr[:sh, :], arr[H - sh:, :]):
        for q0, q1 in ((0, W // 3), (W // 3, (2 * W) // 3), ((2 * W) // 3, W)):
            seg = st[:, q0:max(q0 + 1, q1)].reshape(-1, 3)
            if len(seg):
                cands.append(np.median(seg, axis=0))
    for st in (arr[:, :sw], arr[:, W - sw:]):
        for q0, q1 in ((0, H // 3), (H // 3, (2 * H) // 3), ((2 * H) // 3, H)):
            seg = st[q0:max(q0 + 1, q1), :].reshape(-1, 3)
            if len(seg):
                cands.append(np.median(seg, axis=0))

    border_pts = np.vstack(strips + corners)
    if len(border_pts) > 8000:
        step = max(1, len(border_pts) // 8000)
        border_pts = border_pts[::step]

    uniq_cands = []
    for c in cands:
        if all(float(np.linalg.norm(c - uc)) > 8.0 for uc in uniq_cands):
            uniq_cands.append(c)

    best_sup = -1
    best_std = 1e9
    best_med = uniq_cands[0] if uniq_cands else np.median(border_pts, axis=0)
    for c in uniq_cands:
        dists = np.linalg.norm(border_pts - c[None, :], axis=1)
        m = dists <= 12.0
        sup = int(np.sum(m))
        if sup > best_sup:
            best_sup = sup
            best_std = float(np.mean(np.std(border_pts[m], axis=0))) if sup > 0 else 1e9
            best_med = np.median(border_pts[m], axis=0) if sup > 0 else c
        elif sup == best_sup and sup > 0:
            c_std = float(np.mean(np.std(border_pts[m], axis=0)))
            if c_std < best_std:
                best_std = c_std
                best_med = np.median(border_pts[m], axis=0)

    dists = np.linalg.norm(border_pts - best_med[None, :], axis=1)
    final_m = dists <= 12.0
    if np.any(final_m):
        return np.median(border_pts[final_m], axis=0).astype(np.float32)
    return best_med.astype(np.float32)


def _flood_border_bg(raw_bg, use_scipy=True):
    """Find 4-connected background pixels connected to any image border."""
    rb = np.asarray(raw_bg, dtype=bool)
    if rb.size == 0 or rb.shape[0] == 0 or rb.shape[1] == 0:
        return np.zeros_like(rb, dtype=bool)
    H, W = rb.shape
    if use_scipy and _HAS_SCIPY:
        lbl, ncomp = _ndi.label(rb, structure=_CONN4)
        if ncomp == 0:
            return np.zeros((H, W), dtype=bool)
        border_lbls = np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
        border_lbls = border_lbls[border_lbls > 0]
        if len(border_lbls) == 0:
            return np.zeros((H, W), dtype=bool)
        lut = np.zeros(ncomp + 1, dtype=bool)
        lut[border_lbls] = True
        return lut[lbl]

    seeds = []
    for x in np.where(rb[0, :])[0]:
        seeds.append((0, int(x)))
    for x in np.where(rb[H - 1, :])[0]:
        seeds.append((H - 1, int(x)))
    for y in np.where(rb[:, 0])[0]:
        seeds.append((int(y), 0))
    for y in np.where(rb[:, W - 1])[0]:
        seeds.append((int(y), W - 1))
    return flood_from_seeds(rb, seeds, use_scipy=False)


def _has_meaningful_alpha_border(alpha):
    """Return True only when an RGBA image has >= 1.0% transparent border pixels (never 1 stray pixel)."""
    if alpha.size == 0 or float(np.min(alpha)) >= 200.0:
        return False
    border_alpha = np.concatenate([alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]])
    if border_alpha.size == 0:
        return False
    trans_b = border_alpha < 128.0
    return bool(float(np.mean(trans_b)) >= 0.01 and int(np.sum(trans_b)) >= 3)


def _validate_pocket_components(plbl, pcnt, rgb, bg_med, bg_std, min_px=16, max_med_diff=3.5):
    """Keep only candidate interior pocket components that strictly match exact border backdrop."""
    if pcnt <= 0:
        return np.zeros(plbl.shape, dtype=bool)
    counts = np.bincount(plbl.ravel())
    counts[0] = 0
    cand_ids = np.where(counts >= min_px)[0]
    if len(cand_ids) == 0:
        return np.zeros(plbl.shape, dtype=bool)

    max_std = max(2.0, float(bg_std) * 1.5)
    keep = np.zeros(pcnt + 1, dtype=bool)
    for cid in cand_ids.tolist():
        pts = rgb[plbl == cid]
        if len(pts) < min_px:
            continue
        comp_med = np.median(pts, axis=0)
        if float(np.linalg.norm(comp_med - bg_med)) > max_med_diff:
            continue
        comp_std = float(np.sqrt(np.mean(np.sum((pts - comp_med[None, :]) ** 2, axis=1))))
        if comp_std <= max_std:
            keep[cid] = True
    return keep[plbl]


def _has_large_fg_component(fg, min_px=500):
    """Fast pure-NumPy check whether `fg` contains an 8-connected component >= `min_px`."""
    H, W = fg.shape
    total = int(fg.sum())
    if total < min_px:
        return False
    f = max(4, int(math.ceil(max(H, W) / 128.0)))
    pad_h = (f - (H % f)) % f
    pad_w = (f - (W % f)) % f
    fg_p = np.pad(fg, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False) if (pad_h or pad_w) else fg
    sh, sw = fg_p.shape[0] // f, fg_p.shape[1] // f
    blocks = fg_p.reshape(sh, f, sw, f)
    blk_all = blocks.all(axis=(1, 3))
    if np.any(blk_all):
        cell_area = f * f
        if cell_area >= min_px:
            return True
        blbl, bcnt = label_components(blk_all, conn8=True, use_scipy=False)
        if bcnt > 0:
            bc = np.bincount(blbl.ravel())
            bc[0] = 0
            if int(bc.max()) * cell_area >= min_px:
                return True
    blk_cnt = blocks.sum(axis=(1, 3))
    blbl2, bcnt2 = label_components(blk_cnt > 0, conn8=True, use_scipy=False)
    if bcnt2 <= 0:
        return False
    comp_sums = np.bincount(blbl2.ravel(), weights=blk_cnt.ravel())
    comp_sums[0] = 0.0
    return bool(float(comp_sums.max()) >= float(min_px))


def _scaled_area_thresholds(H, W):
    """Scale 512x512 baseline speck/main/pocket area thresholds proportionally to image area (exact at 512x512)."""
    area_scale = float(max(1, H * W)) / (512.0 * 512.0)
    max_speck_px = max(4, min(1024, int(round(16.0 * area_scale))))
    min_main_px = max(64, min(32768, int(round(500.0 * area_scale))))
    pocket_min_px = max(4, min(1024, int(round(16.0 * area_scale))))
    return max_speck_px, min_main_px, pocket_min_px


def _strip_small_fg_specks_numpy(fg, max_speck_px=16, min_main_px=500):
    """Strip isolated <=max_speck_px 8-connected islands without running full-res Python BFS over millions of fg px."""
    total = int(fg.sum())
    if total < min_main_px:
        return fg
    if total <= 4096:
        flbl, fcnt = label_components(fg, conn8=True, use_scipy=False)
        if fcnt > 1:
            fcounts = np.bincount(flbl.ravel())
            fcounts[0] = 0
            if int(fcounts.max()) >= min_main_px:
                keep_fg = fcounts > max_speck_px
                keep_fg[0] = False
                return keep_fg[flbl]
        return fg

    # Any pixel surviving k iterations of 8-conn erosion has a solid (2k+1)x(2k+1) > max_speck_px neighborhood.
    k_er = max(2, int(math.ceil((math.sqrt(float(max_speck_px + 1)) - 1.0) * 0.5)))
    core = fg
    for _ in range(k_er):
        core = erode1(core)
        if not np.any(core):
            break
    if np.any(core):
        if not _has_large_fg_component(fg, min_px=min_main_px):
            return fg
        reached = core
        for _ in range(2 * k_er):
            nxt = dilate1(reached) & fg
            if np.array_equal(nxt, reached):
                break
            reached = nxt
    else:
        reached = np.zeros_like(fg, dtype=bool)

    rem = fg & (~reached)
    n_rem = int(rem.sum())
    if n_rem == 0:
        return fg

    if n_rem <= 50000:
        has_reached = bool(np.any(reached))
        touch_reached = (dilate1(reached) & rem) if has_reached else None
        rys, rxs = np.where(rem)
        ry0, ry1 = int(rys.min()), int(rys.max()) + 1
        rx0, rx1 = int(rxs.min()), int(rxs.max()) + 1
        rem_sub = rem[ry0:ry1, rx0:rx1]
        rlbl, rcnt = label_components(rem_sub, conn8=True, use_scipy=False)
        if rcnt <= 0:
            return fg
        rcounts = np.bincount(rlbl[rem_sub], minlength=rcnt + 1)
        rcounts[0] = 0
        if not has_reached and int(rcounts.max()) < min_main_px:
            return fg
        keep_rem = rcounts > max_speck_px
        if touch_reached is not None:
            tr_sub = touch_reached[ry0:ry1, rx0:rx1]
            if np.any(tr_sub):
                keep_rem[np.unique(rlbl[tr_sub])] = True
        keep_rem[0] = False
        out = reached.copy()
        out_sub = out[ry0:ry1, rx0:rx1]
        out_sub[rem_sub] = keep_rem[rlbl[rem_sub]]
        return out

    # Extreme fallback (>50k non-core pixels without scipy): (2*rad+1)^2 integral-image box sum.
    # Any 8-connected component of size <= max_speck_px fits inside the window around any of its pixels.
    if not np.any(reached) and not _has_large_fg_component(fg, min_px=min_main_px):
        return fg
    rad = max(16, min(max(fg.shape), int(max_speck_px)))
    win = 2 * rad + 1
    p = np.pad(fg.astype(np.int32), rad, mode="constant", constant_values=0)
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant", constant_values=0)
    cs = cs.cumsum(axis=0).cumsum(axis=1)
    box = cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]
    return fg & (reached | (box > max_speck_px))


def _strip_fg_specks(fg, use_scipy=True, max_speck_px=16, min_main_px=500):
    """Strip tiny isolated background compression specks (<= max_speck_px 8-connected islands)."""
    if not np.any(fg):
        return fg
    if use_scipy and _HAS_SCIPY:
        flbl, fcnt = label_components(fg, conn8=True, use_scipy=True)
        if fcnt > 1:
            fcounts = np.bincount(flbl.ravel())
            fcounts[0] = 0
            if int(fcounts.max()) >= min_main_px:
                keep_fg = fcounts > max_speck_px
                keep_fg[0] = False
                return keep_fg[flbl]
        return fg
    return _strip_small_fg_specks_numpy(fg, max_speck_px=max_speck_px, min_main_px=min_main_px)


def _estimate_backdrop_field(rgb, bg_rgb=None):
    """Return `(bg_field_Hx1x3_or_1x1x3, bg_solid_rgb, border_std, is_gradient)`."""
    H, W = rgb.shape[:2]
    if bg_rgb is not None:
        bg = np.asarray(bg_rgb, dtype=np.float32).reshape(3)
        border = np.vstack([
            rgb[:min(4, H), :].reshape(-1, 3),
            rgb[max(0, H - 4):, :].reshape(-1, 3),
            rgb[:, :min(4, W)].reshape(-1, 3),
            rgb[:, max(0, W - 4):].reshape(-1, 3),
        ])
        d_b = np.linalg.norm(border - bg[None, :], axis=1)
        m_b = d_b <= 14.0
        b_std = float(np.sqrt(np.mean(np.sum((border[m_b] - bg[None, :]) ** 2, axis=1)))) if np.any(m_b) else 3.0
        return bg[None, None, :], bg, b_std, False

    bg = _estimate_backdrop_rgb(rgb)
    sh = min(4, H)
    sw = min(4, W)
    # Detect smooth top-to-bottom studio gradient backdrops (linear OR smooth non-linear vertical ramps such as t^1.8,
    # tolerant of wide sleeves/skirts touching the side edges at mid-height, while rejecting flat backdrops + bottom shadow).
    if H >= 32 and W >= 32:
        k = max(2, min(12, H // 8, W // 8))
        tl, tr = rgb[:k, :k].reshape(-1, 3), rgb[:k, W - k:].reshape(-1, 3)
        bl, br = rgb[H - k:, :k].reshape(-1, 3), rgb[H - k:, W - k:].reshape(-1, 3)
        top_med = np.median(np.vstack([tl, tr]), axis=0)
        bot_med = np.median(np.vstack([bl, br]), axis=0)
        top_lr_diff = float(np.linalg.norm(np.median(tl, axis=0) - np.median(tr, axis=0)))
        bot_lr_diff = float(np.linalg.norm(np.median(bl, axis=0) - np.median(br, axis=0)))
        top_std = float(np.mean(np.std(np.vstack([tl, tr]), axis=0)))
        bot_std = float(np.mean(np.std(np.vstack([bl, br]), axis=0)))
        v_dir = bot_med - top_med
        tb_diff = float(np.linalg.norm(v_dir))
        if tb_diff > 12.0 and top_lr_diff < 8.0 and bot_lr_diff < 8.0 and top_std < 4.0 and bot_std < 4.0:
            v_unit = v_dir / max(tb_diff, 1e-6)
            med_l = np.median(rgb[:, :sw], axis=1)
            med_r = np.median(rgb[:, W - sw:], axis=1)
            std_l = np.mean(np.std(rgb[:, :sw], axis=1), axis=1)
            std_r = np.mean(np.std(rgb[:, W - sw:], axis=1), axis=1)

            def _side_proj_perp(med_side):
                rel = med_side - top_med[None, :]
                proj = (rel @ v_unit) / max(tb_diff, 1e-6)
                proj_c = np.clip(proj, 0.0, 1.0)
                perp = np.linalg.norm(rel - proj_c[:, None] * v_dir[None, :], axis=1)
                return proj, perp

            proj_l, perp_l = _side_proj_perp(med_l)
            proj_r, perp_r = _side_proj_perp(med_r)
            ok_l = (std_l < 4.5) & (perp_l < 6.0) & (proj_l >= -0.08) & (proj_l <= 1.08)
            ok_r = (std_r < 4.5) & (perp_r < 6.0) & (proj_r >= -0.08) & (proj_r <= 1.08)
            valid_row = ok_l | ok_r
            if float(np.mean(valid_row)) >= 0.45:
                # Choose clean side per row; when both sides are clean and agree, average them.
                both_ok = ok_l & ok_r
                lr_agree = np.abs(proj_l - proj_r) * tb_diff < 8.0
                row_proj = np.where(
                    both_ok & lr_agree,
                    0.5 * (proj_l + proj_r),
                    np.where(
                        both_ok,
                        np.where(perp_l <= perp_r, proj_l, proj_r),
                        np.where(ok_l, proj_l, proj_r),
                    ),
                )
                row_perp = np.where(
                    both_ok & lr_agree,
                    0.5 * (perp_l + perp_r),
                    np.where(
                        both_ok,
                        np.minimum(perp_l, perp_r),
                        np.where(ok_l, perp_l, perp_r),
                    ),
                )
                vy = np.flatnonzero(valid_row)
                vp = np.clip(row_proj[vy], 0.0, 1.0)
                # Interpolate across sleeve-occluded mid-rows and lightly smooth
                y_all = np.arange(H, dtype=np.float32)
                p_interp = np.interp(y_all, vy.astype(np.float32), vp.astype(np.float32)).astype(np.float32)
                # Smooth monotonicity & non-step validation (accepts linear & t^1.8, rejects flat+bottom shadow)
                p_mid = float(np.median(p_interp[int(H * 0.44):max(int(H * 0.44) + 1, int(H * 0.56))]))
                step_win = max(2, H // 16)
                diffs = p_interp[step_win:] - p_interp[:-step_win]
                max_drop = float(np.min(diffs)) if len(diffs) else 0.0
                max_jump = float(np.max(diffs)) if len(diffs) else 0.0
                side_p85_err = float(np.percentile(row_perp[vy], 85))
                if (
                    0.12 <= p_mid <= 0.88
                    and max_drop >= -0.08
                    and max_jump <= 0.35
                    and side_p85_err < 5.5
                ):
                    field = (top_med[None, None, :] + p_interp[:, None, None] * v_dir[None, None, :]).astype(np.float32)
                    mid_rgb = (top_med + p_mid * v_dir).astype(np.float32)
                    return field, mid_rgb, max(top_std, bot_std, side_p85_err), True

    border = np.vstack([
        rgb[:sh, :].reshape(-1, 3),
        rgb[H - sh:, :].reshape(-1, 3),
        rgb[:, :sw].reshape(-1, 3),
        rgb[:, W - sw:].reshape(-1, 3),
    ])
    d_b = np.linalg.norm(border - bg[None, :], axis=1)
    m_b = d_b <= 14.0
    b_std = float(np.sqrt(np.mean(np.sum((border[m_b] - bg[None, :]) ** 2, axis=1)))) if np.any(m_b) else 3.0
    return bg[None, None, :], bg, b_std, False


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


def _scale_float_f_to_255(raw_arr):
    """Convert PIL mode `'F'` array (HDR `[0, 1+]`, sparse/dense `[0, 255]`, or `>255`) to finite float32 in `[0, 255]`."""
    arr = raw_arr.astype(np.float32, copy=False)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return np.where(np.isposinf(arr), 255.0, 0.0).astype(np.float32)
    max_fin = float(np.max(fin))
    is_hdr = max_fin <= 1.5
    p99_pos = 0.0
    if not is_hdr:
        pos_fin = fin[fin > 1e-6]
        p99_pos = float(np.percentile(pos_fin, 99)) if pos_fin.size else 0.0
        is_hdr = _is_hdr_01_float(fin, max_fin, pos_fin, p99_pos)
    if is_hdr:
        arr_c = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        return np.clip(np.rint(arr_c * 255.0), 0.0, 255.0).astype(np.float32)
    if max_fin <= 255.5 or p99_pos <= 255.5:
        arr_c = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        return np.clip(np.rint(arr_c), 0.0, 255.0).astype(np.float32)
    pos_inf = np.isposinf(arr)
    arr_c = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    denom = max(max_fin, 1e-6)
    scaled = np.clip(np.rint((arr_c.astype(np.float64) / denom) * 255.0), 0.0, 255.0).astype(np.float32)
    if np.any(pos_inf):
        scaled[pos_inf] = 255.0
    return scaled


def _pil_to_rgba_float32(pil_im):
    """Convert any PIL Image (including 16-bit `I;16`, 32-bit `I`, and float `F`) to float32 RGBA in `[0, 255]`."""
    mode = pil_im.mode or ""
    if mode.startswith(("I", "F")):
        raw_arr = np.asarray(pil_im)
        trans_mask = None
        if mode.startswith("I"):
            trans_mask = _extract_int_transparency_mask(pil_im, raw_arr)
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
            scaled = np.clip(np.rint(arr / max(denom, 1e-6)), 0.0, 255.0).astype(np.float32)
        else:
            scaled = _scale_float_f_to_255(raw_arr)
        if scaled.ndim == 2:
            rgba = np.empty((scaled.shape[0], scaled.shape[1], 4), dtype=np.float32)
            rgba[..., :3] = scaled[..., None]
            rgba[..., 3] = 255.0
            if trans_mask is not None:
                rgba[trans_mask, 3] = 0.0
            return rgba
        if scaled.ndim == 3 and scaled.shape[2] == 3:
            rgba = np.empty((scaled.shape[0], scaled.shape[1], 4), dtype=np.float32)
            rgba[..., :3] = scaled
            rgba[..., 3] = 255.0
            if trans_mask is not None:
                rgba[trans_mask, 3] = 0.0
            return rgba
        if scaled.ndim == 3 and scaled.shape[2] >= 4:
            return scaled[..., :4].copy()
    return np.asarray(pil_im.convert("RGBA"), dtype=np.float32)


def extract_fg_mask(rgb_or_rgba, bg_tol=18.0, detect_interior_pockets=False, use_scipy=True, bg_rgb=None, _return_bg=False):
    """Extract foreground boolean mask from an RGB/RGBA/grayscale image array, PIL Image, or file path.

    Handles:
      - Genuine RGBA alpha (min_alpha < 200 and >= 1.0% transparent border pixels) with alpha >= 128
      - Solid and linear-gradient studio backdrop RGB/grayscale images with per-channel Sobel outline barrier
      - Dynamic backdrop tolerance tightening on clean lossless solid backdrops (protects pale/white hair & clothes)
      - Full-resolution scipy.ndimage.label up to 4096px, and exact boundary band flood recovery when downsampled
      - Optional strict detection of enclosed interior exact-backdrop pockets (between legs/arms) matching
        (bg_med, bg_std) within tight RGB tolerance without punching holes in white shirts or eye sclerae.
    """
    if isinstance(rgb_or_rgba, (str, os.PathLike)):
        with Image.open(rgb_or_rgba) as pil_im:
            arr = _pil_to_rgba_float32(pil_im)
    elif isinstance(rgb_or_rgba, Image.Image):
        arr = _pil_to_rgba_float32(rgb_or_rgba)
    else:
        arr = np.asarray(rgb_or_rgba, dtype=np.float32)

    if arr.size == 0 or arr.ndim < 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        empty = np.zeros(arr.shape[:2], dtype=bool) if arr.ndim >= 2 else np.zeros((0, 0), dtype=bool)
        return (empty, np.array([238.0, 240.0, 244.0], dtype=np.float32)) if _return_bg else empty

    H, W = arr.shape[:2]
    max_speck_px, min_main_px, pocket_min_px = _scaled_area_thresholds(H, W)
    if arr.ndim == 2:
        rgb = np.broadcast_to(arr[..., None], (H, W, 3)).astype(np.float32)
    elif arr.shape[2] == 1:
        rgb = np.broadcast_to(arr, (H, W, 3)).astype(np.float32)
    elif arr.shape[2] == 2:
        alpha = arr[..., 1]
        if _has_meaningful_alpha_border(alpha):
            fg_a = _strip_fg_specks(
                (alpha >= 128.0).astype(bool), use_scipy=use_scipy, max_speck_px=max_speck_px, min_main_px=min_main_px
            ).astype(bool)
            return (fg_a, np.array([238.0, 240.0, 244.0], dtype=np.float32)) if _return_bg else fg_a
        rgb = np.broadcast_to(arr[..., :1], (H, W, 3)).astype(np.float32)
    else:
        rgb = arr[..., :3]

    if arr.ndim == 3 and arr.shape[2] >= 4:
        alpha = arr[..., 3]
        if _has_meaningful_alpha_border(alpha):
            fg_a = _strip_fg_specks(
                (alpha >= 128.0).astype(bool), use_scipy=use_scipy, max_speck_px=max_speck_px, min_main_px=min_main_px
            ).astype(bool)
            return (fg_a, np.array([238.0, 240.0, 244.0], dtype=np.float32)) if _return_bg else fg_a

    bg_field, bg, border_std, is_gradient = _estimate_backdrop_field(rgb, bg_rgb=bg_rgb)
    dist = np.linalg.norm(rgb - bg_field, axis=2)
    grad = _rgb_max_grad(rgb)

    # Dynamically tighten tolerance on clean lossless solid backdrops (std < 1.2) so white/pale
    # hair and garments on pure white or light-grey backdrops aren't flooded into background,
    # and tighten smoothly on dark studio backdrops (bg_lum < 45) so dark hair/cloth isn't eaten.
    eff_bg_tol = float(bg_tol)
    if (not is_gradient) and border_std < 1.2:
        eff_bg_tol = min(eff_bg_tol, max(10.0, 7.5 + 6.0 * border_std))
    bg_lum = float(0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2])
    if bg_lum < 45.0 and float(np.max(bg)) < 75.0:
        t_dark = max(0.0, min(1.0, bg_lum / 45.0))
        dark_scale = 0.55 + 0.45 * t_dark
        eff_bg_tol = min(eff_bg_tol, max(7.0, eff_bg_tol * dark_scale))

    raw_bg = (dist <= eff_bg_tol) & (grad < 5.5)
    border_seed_tol = min(eff_bg_tol, max(5.0, eff_bg_tol * 0.45))
    raw_bg[0, :] = (dist[0, :] <= eff_bg_tol) & ((grad[0, :] < 5.5) | (dist[0, :] <= border_seed_tol))
    raw_bg[-1, :] = (dist[-1, :] <= eff_bg_tol) & ((grad[-1, :] < 5.5) | (dist[-1, :] <= border_seed_tol))
    raw_bg[:, 0] = (dist[:, 0] <= eff_bg_tol) & ((grad[:, 0] < 5.5) | (dist[:, 0] <= border_seed_tol))
    raw_bg[:, -1] = (dist[:, -1] <= eff_bg_tol) & ((grad[:, -1] < 5.5) | (dist[:, -1] <= border_seed_tol))

    max_dim = max(H, W)
    need_downsample = (max_dim > 1024 and not (use_scipy and _HAS_SCIPY)) or (max_dim > 4096)
    if need_downsample:
        factor = max(2, int(math.ceil(float(max_dim) / 1024.0)))
        pad_h = (factor - (H % factor)) % factor
        pad_w = (factor - (W % factor)) % factor
        barrier = ~raw_bg
        if pad_h or pad_w:
            barrier_p = np.pad(barrier, ((0, pad_h), (0, pad_w)), mode="edge")
        else:
            barrier_p = barrier
        sh = barrier_p.shape[0] // factor
        sw = barrier_p.shape[1] // factor
        bar_small = barrier_p.reshape(sh, factor, sw, factor).any(axis=(1, 3))
        raw_bg_small = ~bar_small
        ext_small = _flood_border_bg(raw_bg_small, use_scipy=use_scipy)
        ext_up = np.repeat(np.repeat(ext_small, factor, axis=0), factor, axis=1)[:H, :W]

        band = raw_bg & (~ext_up)
        if np.any(band):
            # Use 4-connected dilation (not 8-connected dilate1) so diagonal leaks across 1px outlines
            # cannot happen when seeding 4-connected flood_from_seeds.
            p_ext = np.pad(ext_up, 1, mode="constant", constant_values=False)
            ext_up_d4 = (
                p_ext[1:-1, 1:-1]
                | p_ext[:-2, 1:-1]
                | p_ext[2:, 1:-1]
                | p_ext[1:-1, :-2]
                | p_ext[1:-1, 2:]
            )
            seed_mask = ext_up_d4 & band
            seed_mask[0, :] |= band[0, :]
            seed_mask[-1, :] |= band[-1, :]
            seed_mask[:, 0] |= band[:, 0]
            seed_mask[:, -1] |= band[:, -1]
            seeds = np.argwhere(seed_mask)
            ext_band = flood_from_seeds(band, seeds, use_scipy=use_scipy)
            ext_bg = ext_up | ext_band
        else:
            ext_bg = ext_up
    else:
        ext_bg = _flood_border_bg(raw_bg, use_scipy=use_scipy)

    fg = ~ext_bg

    if detect_interior_pockets and np.any(fg):
        ext_clean = ext_bg & (~dilate1(fg))
        if not np.any(ext_clean):
            ext_clean = ext_bg
        # On vertical studio gradients, evaluate interior pockets in residual space (rgb - bg_field)
        # so tall enclosed leg gaps and A-pose arm loops match the per-row backdrop cleanly.
        pocket_val = (rgb - bg_field).astype(np.float32) if is_gradient else rgb
        if np.any(ext_clean):
            bg_pts = pocket_val[ext_clean]
            if len(bg_pts) > 50000:
                bg_pts = bg_pts[::max(1, len(bg_pts) // 50000)]
            bg_med = np.median(bg_pts, axis=0).astype(np.float32)
            bg_std = float(np.sqrt(np.mean(np.sum((bg_pts - bg_med[None, :]) ** 2, axis=1))))
        else:
            bg_med = np.zeros(3, dtype=np.float32) if is_gradient else bg
            bg_std = 0.0

        dist_med = np.linalg.norm(pocket_val - bg_med[None, None, :], axis=2)
        grad_p = _rgb_max_grad(pocket_val) if is_gradient else grad
        # On near-pure-white lossless solid backdrops (#FFFFFF, min>=248, std<1.5), tighten pocket matching to <=2.4 RGB
        # (handles 8-bit quantization/AA #FEFEFE pockets dist=1.73 while protecting shaded off-white shirts <=#FCFCFC dist>=5.2).
        pure_white_bg = (not is_gradient) and (float(np.min(bg_med)) >= 248.0) and (bg_std < 1.5)
        if pure_white_bg:
            pix_tol = 2.4
            max_med_diff = 2.0
        else:
            pix_tol = max(3.5, min(5.0, max(3.5, min(float(eff_bg_tol) * 0.35, 3.0 * bg_std))))
            max_med_diff = 3.5
        tight_pockets = fg & (dist_med <= pix_tol) & (grad_p < (1.8 if pure_white_bg else 2.2))

        if np.any(tight_pockets):
            if need_downsample and int(tight_pockets.sum()) <= 250000:
                # Re-label pockets at full resolution on their tight bounding box to avoid coarse factor x factor merging
                pys, pxs = np.where(tight_pockets)
                py0, py1 = int(pys.min()), int(pys.max()) + 1
                px0, px1 = int(pxs.min()), int(pxs.max()) + 1
                tp_sub = tight_pockets[py0:py1, px0:px1]
                plbl_sub, pcnt_sub = label_components(tp_sub, conn8=False, use_scipy=use_scipy)
                pockets = np.zeros((H, W), dtype=bool)
                pockets[py0:py1, px0:px1] = _validate_pocket_components(
                    plbl_sub, pcnt_sub, pocket_val[py0:py1, px0:px1], bg_med, bg_std, min_px=pocket_min_px, max_med_diff=max_med_diff
                )
            elif need_downsample:
                if pad_h or pad_w:
                    tp_p = np.pad(tight_pockets, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
                else:
                    tp_p = tight_pockets
                tp_small = tp_p.reshape(sh, factor, sw, factor).any(axis=(1, 3))
                plbl_s, pcnt_s = label_components(tp_small, conn8=False, use_scipy=use_scipy)
                if pcnt_s > 0:
                    counts_s = np.bincount(plbl_s.ravel())
                    counts_s[0] = 0
                    min_p_s = max(1, int(math.ceil(float(pocket_min_px) / float(factor * factor))))
                    keep_s = counts_s >= min_p_s
                    keep_s[0] = False
                    plbl_up = np.repeat(np.repeat(np.where(keep_s[plbl_s], plbl_s, 0), factor, axis=0), factor, axis=1)[:H, :W]
                    plbl_up = np.where(tight_pockets, plbl_up, 0).astype(np.int32)
                    pockets = _validate_pocket_components(plbl_up, pcnt_s, pocket_val, bg_med, bg_std, min_px=pocket_min_px, max_med_diff=max_med_diff)
                else:
                    pockets = np.zeros((H, W), dtype=bool)
            else:
                plbl, pcnt = label_components(tight_pockets, conn8=False, use_scipy=use_scipy)
                pockets = _validate_pocket_components(plbl, pcnt, pocket_val, bg_med, bg_std, min_px=pocket_min_px, max_med_diff=max_med_diff)

            if np.any(pockets):
                pockets = pockets | (dilate1(pockets) & raw_bg & fg)
                fg = fg & (~pockets)

    # Strip tiny isolated background compression specks (resolution-scaled from 16 px @ 512x512)
    fg = _strip_fg_specks(fg, use_scipy=use_scipy, max_speck_px=max_speck_px, min_main_px=min_main_px)

    fg_b = fg.astype(bool)
    return (fg_b, bg.astype(np.float32)) if _return_bg else fg_b


def load_rgb_fg(path, bg_tol=18.0, detect_interior_pockets=False):
    """Load an image file as `(rgb_float32, fg_mask_bool, bg_rgb_float32)`."""
    with Image.open(path) as pil_im:
        arr = _pil_to_rgba_float32(pil_im)
    rgb = arr[..., :3].copy()
    alpha = arr[..., 3]
    if _has_meaningful_alpha_border(alpha):
        bg = np.array([238.0, 240.0, 244.0], dtype=np.float32)
        a = np.clip(alpha / 255.0, 0.0, 1.0)[..., None]
        rgb = (rgb * a + bg[None, None, :] * (1.0 - a)).astype(np.float32)
        max_speck_px, min_main_px, _ = _scaled_area_thresholds(*alpha.shape)
        fg = _strip_fg_specks(
            (alpha >= 128.0).astype(bool), max_speck_px=max_speck_px, min_main_px=min_main_px
        ).astype(bool)
    else:
        fg, bg = extract_fg_mask(rgb, bg_tol=bg_tol, detect_interior_pockets=detect_interior_pockets, _return_bg=True)
    return rgb, fg, bg
