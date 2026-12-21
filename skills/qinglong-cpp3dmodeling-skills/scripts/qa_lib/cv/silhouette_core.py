"""Core orthographic silhouette registration, edge-error computation, diff rendering, and gate evaluation."""

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .face_anchors import _extract_view_anchors, load_face_anchors, load_head_calibration
from .fg_extract import extract_fg_mask
from .image_ops import resample_array, row_bounds_vectorized
from .silhouette_bands import (  # noqa: F401
    BODY_BANDS,
    HEAD_BANDS,
    _CANONICAL_VIEWS,
    _central_interval_bounds,
    _detect_arm_and_cliff_rows,
    _estimate_body_head_frac,
    _row_interval_counts,
    build_adaptive_body_bands,
    build_conflict_masks,
    load_reference_conflicts,
)

GRID_H = 512
GRID_W = 512
GRID_W_BODY = 640


def extract_foreground_mask(img_path, bg_tol=18.0, detect_interior_pockets=True):
    return extract_fg_mask(img_path, bg_tol=bg_tol, detect_interior_pockets=detect_interior_pockets)


def compute_side_view_cx(mask, y0, y1):
    """Anchor side-view body midline cx to upper-torso/neck + lower-ankle core rows.

    Uses [0.14..0.38 H] U [0.82..0.95 H] rows after dropping ultra-thin hat-tip/spike rows
    (width < 0.35 * median_body_width in the upper hat zone when no solid head sits above 0.14 H,
    or < 0.03 * H anywhere), then takes the narrowest p30 midline (falling back to p20 on bimodal
    70%-height trailing capes) so tilted tall hats, floor-length dresses, and trailing capes cannot
    pull the side-view centerline off the true body midline.
    """
    H = mask.shape[0]
    h_span = max(1, y1 - y0)
    c0 = max(0, y0 + int(h_span * 0.06))
    c1 = min(H, max(c0 + 1, y0 + int(h_span * 0.94)))
    core = mask[c0:c1, :]
    has_r, r_xmin, r_xmax, r_cnt = row_bounds_vectorized(core)
    valid_r = has_r & (r_cnt >= 4)
    med_body_w = (
        float(np.median((r_xmax[valid_r] - r_xmin[valid_r] + 1).astype(np.float64)))
        if np.any(valid_r) else 0.0
    )

    # Detect whether a solid head exists above 0.14 H vs a thin tilted hat cone/spire
    top0 = max(0, y0 + int(h_span * 0.04))
    top1 = min(H, max(top0 + 1, y0 + int(h_span * 0.14)))
    has_t, t_xmin, t_xmax, t_cnt = row_bounds_vectorized(mask[top0:top1, :])
    valid_t = has_t & (t_cnt >= 4)
    top_med_w = (
        float(np.median((t_xmax[valid_t] - t_xmin[valid_t] + 1).astype(np.float64)))
        if np.any(valid_t) else 0.0
    )
    has_solid_head_above = top_med_w >= 0.09 * float(h_span)

    a0 = max(0, y0 + int(h_span * 0.14))
    a1 = min(H, max(a0 + 1, y0 + int(h_span * 0.38)))
    b0 = max(0, y0 + int(h_span * 0.82))
    b1 = min(H, max(b0 + 1, y0 + int(h_span * 0.95)))
    zone = np.zeros(H, dtype=bool)
    zone[a0:a1] = True
    zone[b0:b1] = True
    zone_ys = np.flatnonzero(zone)
    sub_z = mask[zone, :]
    has_z, z_xmin, z_xmax, z_cnt = row_bounds_vectorized(sub_z)
    valid_z = has_z & (z_cnt >= 4)
    if int(np.sum(valid_z)) >= 8:
        zw_all = (z_xmax[valid_z] - z_xmin[valid_z] + 1).astype(np.float64)
        zmid_all = 0.5 * (z_xmin[valid_z] + z_xmax[valid_z]).astype(np.float64)
        zys_all = zone_ys[valid_z]
        min_abs_w = max(4.0, 0.03 * float(h_span))
        keep_z = zw_all >= min_abs_w
        if med_body_w > 0.0 and not has_solid_head_above:
            hat_zone = zys_all < (y0 + int(h_span * 0.20))
            keep_z &= (~hat_zone) | (zw_all >= 0.35 * med_body_w)
        if int(np.sum(keep_z)) >= 8:
            zw = zw_all[keep_z]
            zmid = zmid_all[keep_z]
        else:
            zw = zw_all
            zmid = zmid_all
        w_p30 = float(np.percentile(zw, 30))
        w_p20 = float(np.percentile(zw, 20))
        w_thr = w_p20 if (w_p20 > 0.0 and w_p30 > max(w_p20 * 2.2, 0.20 * float(h_span))) else w_p30
        narrow_z = zw <= (w_thr + 1e-6)
        if int(np.sum(narrow_z)) >= 5:
            return float(np.median(zmid[narrow_z]))
        return float(np.median(zmid))

    if np.any(valid_r):
        row_w = (r_xmax[valid_r] - r_xmin[valid_r] + 1).astype(np.float64)
        row_mid = 0.5 * (r_xmin[valid_r] + r_xmax[valid_r]).astype(np.float64)
        w_p20 = float(np.percentile(row_w, 20))
        narrow = row_w <= (w_p20 + 1e-6)
        return float(np.median(row_mid[narrow])) if int(np.sum(narrow)) >= 5 else float(np.median(row_mid))
    _, cxs = np.where(core)
    if len(cxs):
        return float(np.median(cxs))
    _, xs = np.where(mask)
    return float(np.median(xs))


def crop_to_vertical_bounds(mask, kind="body", is_side_view=False):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("Empty foreground mask (no subject pixels detected)")
    y0, y1 = int(ys.min()), int(ys.max())
    if is_side_view and kind == "body":
        return y0, y1, compute_side_view_cx(mask, y0, y1)
    c0 = y0 + int((y1 - y0) * (0.15 if kind == "head" else 0.25))
    c1 = y0 + int((y1 - y0) * (0.68 if kind == "head" else 0.92))
    core = mask[c0:max(c0 + 1, c1), :]
    _, cxs = np.where(core)
    cx = float(np.median(cxs)) if len(cxs) else float(np.median(xs))
    return y0, y1, cx


def resample_mask_aligned(mask, y0, y1, cx, out_h=GRID_H, out_w=GRID_W):
    """Resample foreground mask so [y0..y1] maps uniformly to [0..out_h-1] and cx maps to out_w/2."""
    src_h = max(1, y1 - y0)
    scale = (out_h - 1) / float(src_h)
    return resample_array(mask, float(y0), scale, cx, out_h, out_w, y_dst=0.0, fill_val=False, interp="nearest").astype(bool)


def compute_adaptive_grid_width(ref_raw, ren_raw, kind, is_side_view=False):
    base_w = GRID_W if kind == "head" else GRID_W_BODY
    max_aspect = 1.0
    for m in (ref_raw, ren_raw):
        ys, xs = np.where(m)
        if len(ys) > 0:
            y0, y1, cx = crop_to_vertical_bounds(m, kind=kind, is_side_view=is_side_view)
            h_span = max(1, y1 - y0 + 1)
            half_w = max(cx - float(xs.min()), float(xs.max()) - cx)
            max_aspect = max(max_aspect, (2.0 * half_w) / float(h_span))
    if max_aspect > (base_w / 512.0 - 0.10):
        w = int(math.ceil((512.0 * (max_aspect + 0.14)) / 16.0) * 16)
        return min(1536, max(base_w, w))
    return base_w


def _portrait_landmarks(ref_path, ren_path, view, shape, ref_bounds):
    """Only pair a traced reference with the exact orthographic render it was measured against."""
    anchors_file = Path(ref_path).parent.parent / "config/face_anchors.json"
    if not anchors_file.is_file():
        return None
    camera = load_head_calibration(ren_path, view)
    if camera is None:
        return None
    try:
        anchors = load_face_anchors(anchors_file)
        trace = _extract_view_anchors(anchors, view)
        mirror = view == "head_back" and not (trace and trace.get("chin_xy"))
        if mirror:
            # The back has no visible chin; transfer only on a registered turnaround.
            front = Path(ref_path).with_name("head_front.png")
            with Image.open(front) as image:
                if image.size != shape[::-1]:
                    return None
            trace = _extract_view_anchors(anchors, "head_front")
        if not trace or not trace.get("crown_xy") or not trace.get("chin_xy"):
            return None
        cx, cy = map(float, trace["chin_xy"])
        crown = float(trace["crown_xy"][1])
        if not (0 < cx < 1 and 0 <= crown < cy < 1):
            return None
        if mirror:
            front_mask = extract_foreground_mask(front, detect_interior_pockets=False)
            fy0, fy1, _ = crop_to_vertical_bounds(front_mask, kind="head")
            if max(abs(fy0 - ref_bounds[0]), abs(fy1 - ref_bounds[1])) > 0.05 * (cy - crown) * shape[0]:
                return None
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return (1 - cx if mirror else cx), cy, crown, *camera


def _long_portrait(ref, ren, ref_bounds, ren_bounds, landmarks, head_mm):
    """Put both complete silhouettes on one metric canvas, with the chin as origin."""
    cx, cy, crown, mx, my, span = landmarks
    rh, rw = ref.shape
    mh, mw = ren.shape
    ry0, ry1 = ref_bounds
    my0, my1 = ren_bounds
    head_px = (cy - crown) * rh
    # Keep the established framing for short cuts and ordinary bust crops.
    if head_px < 10 or not ry0 <= cy * rh <= ry1 or ry1 - cy * rh < 0.35 * head_px:
        return None
    ref_mm, ren_mm = head_mm / head_px, span / mh
    rx, ry, mx, my = cx * rw, cy * rh, mx * mw, my * mh
    above = max(head_mm, (ry - ry0) * ref_mm, (my - my0) * ren_mm)
    below = max((ry1 + 1 - ry) * ref_mm, (my1 + 1 - my) * ren_mm)
    half_width = 0.0
    for mask, x, pitch in ((ref, rx, ref_mm), (ren, mx, ren_mm)):
        cols = np.flatnonzero(mask.any(axis=0))
        if cols.size == 0:
            return None
        half_width = max(half_width, (x - cols[0]) * pitch, (cols[-1] + 1 - x) * pitch)
    pitch = max((above + below) / GRID_H, 2 * half_width / 1536)
    width = min(1536, max(GRID_W, 16 * math.ceil(2 * half_width / pitch / 16)))
    chin = above / pitch
    calibration = {"chin_row": chin, "crown_row": chin - head_mm / pitch, "mm_per_px": pitch}

    def place(mask, x, y, source_pitch):
        return resample_array(mask, y, source_pitch / pitch, x, GRID_H, width,
                              y_dst=chin, fill_val=False, interp="nearest").astype(bool)

    return place(ref, rx, ry, ref_mm), place(ren, mx, my, ren_mm), calibration


def _precompute_edge_geometry(ref_m, ren_m, physical_height_mm, view_name="", kind="body", pose="auto", head_frac_hint=None):
    """Precompute conflict-independent row bounds, head_frac, and arm/cliff masks for reuse across conflict passes."""
    h, _ = ref_m.shape
    mm_per_px = physical_height_mm / float(h)
    is_front_back_body = (kind == "body") and any(k in view_name.lower() for k in ("front", "back"))
    r_bounds = row_bounds_vectorized(ref_m)
    m_bounds = row_bounds_vectorized(ren_m)
    r_has, r_xmin, r_xmax, _ = r_bounds
    m_has, m_xmin, m_xmax, _ = m_bounds
    ref_widths = np.where(r_has, (r_xmax - r_xmin).astype(np.float64), 0.0)
    ren_widths = np.where(m_has, (m_xmax - m_xmin).astype(np.float64), 0.0)
    widths = np.maximum(ref_widths, ren_widths)
    head_frac = _estimate_body_head_frac(ref_widths, head_frac_hint, ref_m=ref_m) if kind == "body" else 0.16
    arm_cliff = None
    if is_front_back_body:
        arm_cliff = _detect_arm_and_cliff_rows(
            h, ref_m, ren_m, ref_widths, ren_widths, widths, mm_per_px, physical_height_mm, pose=pose, head_frac=head_frac
        )
    return {
        "r_bounds": r_bounds,
        "m_bounds": m_bounds,
        "ref_widths": ref_widths,
        "ren_widths": ren_widths,
        "widths": widths,
        "head_frac": head_frac,
        "arm_cliff": arm_cliff,
    }


def horizontal_edge_errors_mm(ref_m, ren_m, physical_height_mm, view_name="", kind="body", conflicts=None, pose="auto", head_frac_hint=None, _precomputed=None, calibration=None):
    h, w = ref_m.shape
    mm_per_px = physical_height_mm / float(h)
    row_errs = np.full(h, np.nan, dtype=np.float64)
    row_max_errs = np.full(h, np.nan, dtype=np.float64)
    exempt_left, exempt_right, exempt_iou = build_conflict_masks(h, w, conflicts)
    is_front_back_body = (kind == "body") and any(k in view_name.lower() for k in ("front", "back"))

    if _precomputed is not None:
        r_has, r_xmin, r_xmax, r_cnt = _precomputed["r_bounds"]
        m_has, m_xmin, m_xmax, m_cnt = _precomputed["m_bounds"]
        ref_widths = _precomputed["ref_widths"]
        ren_widths = _precomputed["ren_widths"]
        widths = _precomputed["widths"]
        head_frac = _precomputed["head_frac"]
    else:
        r_has, r_xmin, r_xmax, r_cnt = row_bounds_vectorized(ref_m)
        m_has, m_xmin, m_xmax, m_cnt = row_bounds_vectorized(ren_m)
        ref_widths = np.where(r_has, (r_xmax - r_xmin).astype(np.float64), 0.0)
        ren_widths = np.where(m_has, (m_xmax - m_xmin).astype(np.float64), 0.0)
        widths = np.maximum(ref_widths, ren_widths)
        head_frac = _estimate_body_head_frac(ref_widths, head_frac_hint, ref_m=ref_m) if kind == "body" else 0.16

    both_valid = (r_cnt >= 2) & (m_cnt >= 2)
    left_err = np.abs(m_xmin.astype(np.float64) - r_xmin.astype(np.float64)) * mm_per_px
    right_err = np.abs(m_xmax.astype(np.float64) - r_xmax.astype(np.float64)) * mm_per_px

    both_ex = exempt_left & exempt_right
    only_l_ex = exempt_left & (~exempt_right)
    only_r_ex = exempt_right & (~exempt_left)
    no_ex = (~exempt_left) & (~exempt_right)

    mask_l = both_valid & only_l_ex
    mask_r = both_valid & only_r_ex
    mask_n = both_valid & no_ex

    row_errs[mask_l] = right_err[mask_l]
    row_max_errs[mask_l] = right_err[mask_l]
    row_errs[mask_r] = left_err[mask_r]
    row_max_errs[mask_r] = left_err[mask_r]
    row_errs[mask_n] = 0.5 * (left_err[mask_n] + right_err[mask_n])
    row_max_errs[mask_n] = np.maximum(left_err[mask_n], right_err[mask_n])

    core_mask = np.isfinite(row_errs)
    arm_dil = np.zeros(h, dtype=bool)
    cliff_rows = np.zeros(h, dtype=bool)
    shoulder_rows = np.zeros(h, dtype=bool)
    arm_strip_iou_mask = np.zeros((h, w), dtype=bool)

    arm_presence_ratio = None
    arm_presence_min_side = None
    if is_front_back_body:
        if _precomputed is not None and _precomputed.get("arm_cliff") is not None:
            arm_dil_p, cliff_rows_p, has_arm_gaps_ref, has_arm_gaps_ren = _precomputed["arm_cliff"]
            arm_dil = arm_dil_p.copy()
            cliff_rows = cliff_rows_p.copy()
        else:
            arm_dil, cliff_rows, has_arm_gaps_ref, has_arm_gaps_ren = _detect_arm_and_cliff_rows(
                h, ref_m, ren_m, ref_widths, ren_widths, widths, mm_per_px, physical_height_mm, pose=pose, head_frac=head_frac
            )
        # Measure bilateral arm presence across the pose-tolerant lateral arm zone whenever the reference
        # contains exempted arm rows/columns, so armless or one-armed torsos never pass with IoU=1.0.
        if np.any(arm_dil):
            hf_a = max(0.16, min(0.52, float(head_frac)))

            def _bf_a(std_f):
                if hf_a <= 0.19:
                    return std_f
                if std_f <= 0.16:
                    return std_f * (hf_a / 0.16)
                return hf_a + ((std_f - 0.16) / 0.84) * (1.0 - hf_a)

            t_y0 = int(h * _bf_a(0.27))
            t_y1 = int(h * _bf_a(0.44))
            t_rows_m = np.zeros(h, dtype=bool)
            t_rows_m[max(0, t_y0):min(h, max(t_y0 + 1, t_y1))] = True
            thc, txl, txr = _central_interval_bounds(ref_m, t_rows_m)
            if np.any(thc):
                torso_hw_a = 0.5 * float(np.median(txr[thc] - txl[thc] + 1))
                cx_a = 0.5 * float(np.median(txl[thc] + txr[thc]))
            else:
                torso_hw_a = 0.5 * float(np.median(ref_widths[ref_widths > 0])) if np.any(ref_widths > 0) else 40.0
                cx_a = 0.5 * float(w)
            # Constrain lateral arm zone strictly to arm_dil vertical span (capped <= 0.35 H for T-pose,
            # <= 0.48 H for A-pose) so wide capes, wings, skirts, or twintails at [0.48..0.60 H] cannot
            # mask an armless model while valid A-pose arms vs a T-pose reference still pass.
            ay_all = np.flatnonzero(arm_dil)
            arm_y0 = int(ay_all.min())
            arm_y1 = int(ay_all.max()) + 1
            tpose_cap = min(h, int(h * _bf_a(0.35)))
            apose_cap = min(h, int(h * _bf_a(0.48)))
            is_ref_apose = (
                (pose == "apose")
                or (arm_y1 > tpose_cap)
                or bool(np.any(arm_dil & has_arm_gaps_ref & (np.arange(h) >= int(h * _bf_a(0.30)))))
            )
            az_y0 = max(0, arm_y0)
            az_y1 = max(az_y0 + 1, min(apose_cap if is_ref_apose else tpose_cap, arm_y1))
            ren_az_rows = np.zeros(h, dtype=bool)
            ren_az_rows[az_y0:az_y1] = True
            if (not is_ref_apose) and az_y1 < apose_cap:
                # Allow valid A-pose model arms vs T-pose reference strictly via contiguous separated arm
                # rows descending from [az_y1 .. tpose_cap] (0.35 H) so steep A-pose bell sleeves separating
                # around 0.28 H aren't dropped when az_y1 ~ 0.25 H, while rejecting head twintails/skirts.
                head_g_lo, head_g_hi = int(h * _bf_a(0.06)), max(int(h * _bf_a(0.06)) + 1, int(h * _bf_a(0.14)))
                head_g_ren = int(np.sum(has_arm_gaps_ren[head_g_lo:head_g_hi])) >= 4
                head_w_ren = float(np.max(ren_widths[head_g_lo:head_g_hi])) if head_g_hi > head_g_lo else 0.0
                start_rr = None
                if bool(np.any(has_arm_gaps_ren[max(0, az_y1 - 8):min(h, az_y1 + 2)])):
                    start_rr = az_y1
                else:
                    scan_hi = min(tpose_cap, apose_cap)
                    for cand_r in range(az_y1, scan_hi):
                        if has_arm_gaps_ren[cand_r]:
                            if head_g_ren and head_w_ren > 0.0 and ren_widths[cand_r] <= head_w_ren * 1.20:
                                continue
                            if ren_widths[cand_r] <= torso_hw_a * 2.36:
                                continue
                            # Ensure wide descending sleeve continuity from az_y1 to cand_r
                            if cand_r == az_y1 or bool(np.all(ren_widths[az_y1:cand_r] > torso_hw_a * 2.15)):
                                start_rr = cand_r
                                ren_az_rows[az_y1:cand_r] = True
                                break
                if start_rr is not None:
                    for rr in range(start_rr, apose_cap):
                        if not has_arm_gaps_ren[rr]:
                            break
                        if head_g_ren and head_w_ren > 0.0 and ren_widths[rr] <= head_w_ren * 1.20:
                            break
                        if ren_widths[rr] <= torso_hw_a * 2.36:
                            break
                        ren_az_rows[rr] = True
            elif is_ref_apose:
                # Preserve lower rows (>= 0.34 H) on A-pose references when separated arms are present
                # OR when pressed-close A-pose arms (< 2px gap) descend continuously from the shoulder/upper-arm
                # band wider than upper torso (> 1.12 * torso_w_upper) without flaring abruptly wider below
                # the waist (like a flared skirt/cape on an armless model).
                apose_skirt_y = min(h, int(h * _bf_a(0.34)))
                apose_flare_y = min(h, int(h * _bf_a(0.38)))
                if az_y1 > apose_skirt_y:
                    torso_w_upper = 2.0 * torso_hw_a
                    upper_arm_lo = max(az_y0, int(h * _bf_a(0.18)))
                    upper_arm_slice = ren_widths[upper_arm_lo:apose_skirt_y]
                    rw_upper_arm_max = float(np.max(upper_arm_slice)) if len(upper_arm_slice) > 0 else 0.0
                    upper_sep_lo = max(az_y0, int(h * _bf_a(0.20)))
                    cont_from_sep = bool(
                        np.any(has_arm_gaps_ren[upper_sep_lo:apose_skirt_y])
                        and np.any(has_arm_gaps_ren[max(az_y0, apose_skirt_y - 6):apose_skirt_y])
                    )
                    tail_slice = ren_widths[max(az_y0, apose_skirt_y - 6):apose_skirt_y]
                    cont_pressed = bool(
                        rw_upper_arm_max > torso_w_upper * 1.12
                        and len(tail_slice) > 0
                        and float(np.median(tail_slice)) > torso_w_upper * 1.12
                    )
                    running_max_w = rw_upper_arm_max
                    for rr in range(apose_skirt_y, az_y1):
                        rw_r = float(ren_widths[rr])
                        if has_arm_gaps_ren[rr]:
                            ren_az_rows[rr] = True
                            cont_from_sep = True
                            cont_pressed = rw_r > torso_w_upper * 1.12
                            running_max_w = max(running_max_w, rw_r)
                        elif cont_from_sep and rw_r > torso_hw_a * 2.36:
                            ren_az_rows[rr] = True
                        elif cont_pressed and rw_r > torso_w_upper * 1.12:
                            if (rr >= apose_flare_y and rw_r > rw_upper_arm_max * 1.15) or (
                                rw_r > running_max_w * 1.15
                            ):
                                ren_az_rows[rr] = False
                                cont_pressed = False
                            else:
                                ren_az_rows[rr] = True
                        else:
                            ren_az_rows[rr] = False
                            cont_from_sep = False
                            cont_pressed = False
            xs_a = np.arange(w, dtype=np.float64)[None, :]
            lat_l_col = xs_a < (cx_a - max(12.0, torso_hw_a * 1.18))
            lat_r_col = xs_a > (cx_a + max(12.0, torso_hw_a * 1.18))
            ref_lat_l = np.zeros((h, w), dtype=bool)
            ref_lat_r = np.zeros((h, w), dtype=bool)
            ref_lat_l[az_y0:az_y1, :] = lat_l_col
            ref_lat_r[az_y0:az_y1, :] = lat_r_col
            ren_lat_l = ren_az_rows[:, None] & lat_l_col
            ren_lat_r = ren_az_rows[:, None] & lat_r_col
            if np.any(exempt_iou):
                ref_lat_l &= (~exempt_iou)
                ref_lat_r &= (~exempt_iou)
                ren_lat_l &= (~exempt_iou)
                ren_lat_r &= (~exempt_iou)
            ref_l_px = int(np.sum(ref_m & ref_lat_l))
            ref_r_px = int(np.sum(ref_m & ref_lat_r))
            ren_l_px = int(np.sum(ren_m & ren_lat_l))
            ren_r_px = int(np.sum(ren_m & ren_lat_r))
            ref_arm_tot = ref_l_px + ref_r_px
            if ref_arm_tot >= 180:
                arm_presence_ratio = round(float(ren_l_px + ren_r_px) / float(ref_arm_tot), 4)
                side_ratios = []
                if ref_l_px >= 120:
                    side_ratios.append(float(ren_l_px) / float(ref_l_px))
                if ref_r_px >= 120:
                    side_ratios.append(float(ren_r_px) / float(ref_r_px))
                if side_ratios:
                    arm_presence_min_side = round(min(side_ratios), 4)
        # For separated A-pose arm rows (where reference arms & torso are distinct intervals), strip ONLY outer arm
        # segments instead of blanking out the entire Torso_Blouse/Waist_Belt/Skirt_Hips row! Triggering on
        # has_arm_gaps_ref alone ensures models whose arms accidentally glue to the torso FAIL instead of exempting.
        sep_arm_rows = arm_dil & (~cliff_rows) & has_arm_gaps_ref
        torso_recovered = np.zeros(h, dtype=bool)
        if np.any(sep_arm_rows):
            rh_c, rxl_c, rxr_c = _central_interval_bounds(ref_m, sep_arm_rows)
            mh_c, mxl_c, mxr_c = _central_interval_bounds(ren_m, sep_arm_rows)
            rec = sep_arm_rows & rh_c & mh_c & (~both_ex)
            if np.any(rec):
                l_e = np.abs(mxl_c[rec].astype(np.float64) - rxl_c[rec].astype(np.float64)) * mm_per_px
                r_e = np.abs(mxr_c[rec].astype(np.float64) - rxr_c[rec].astype(np.float64)) * mm_per_px
                rec_idx = np.flatnonzero(rec)
                for ii_r, rr in enumerate(rec_idx.tolist()):
                    if only_l_ex[rr]:
                        row_errs[rr] = r_e[ii_r]
                        row_max_errs[rr] = r_e[ii_r]
                    elif only_r_ex[rr]:
                        row_errs[rr] = l_e[ii_r]
                        row_max_errs[rr] = l_e[ii_r]
                    else:
                        row_errs[rr] = 0.5 * (l_e[ii_r] + r_e[ii_r])
                        row_max_errs[rr] = max(l_e[ii_r], r_e[ii_r])
                    # Mask outer arm columns out of IoU while keeping central torso (and any glued arm gap) scored
                    if has_arm_gaps_ren[rr]:
                        t_l = max(0, min(int(rxl_c[rr]), int(mxl_c[rr])) - 4)
                        t_r = min(w - 1, max(int(rxr_c[rr]), int(mxr_c[rr])) + 4)
                    else:
                        gap_pad = max(8, int((rxr_c[rr] - rxl_c[rr]) * 0.25))
                        t_l = max(0, int(rxl_c[rr]) - gap_pad)
                        t_r = min(w - 1, int(rxr_c[rr]) + gap_pad)
                    if t_l > 0:
                        arm_strip_iou_mask[rr, :t_l] = True
                    if t_r + 1 < w:
                        arm_strip_iou_mask[rr, t_r + 1:] = True
                torso_recovered = rec
        unrecovered_arm = arm_dil & (~torso_recovered)
        core_mask = np.isfinite(row_errs) & (~unrecovered_arm) & (~cliff_rows)
        arm_dil = unrecovered_arm
    elif kind == "head" and any(k in view_name.lower() for k in ("front", "back")):
        # Compute shoulder_rows strictly from REFERENCE width (never ren_widths) with a sharp step requirement
        # starting at 0.78 H so gradual twintails/flared hair cannot self-exempt Jaw_Chin.
        mid_slice = ref_widths[int(h * 0.22):int(h * 0.50)]
        mid_head_w = float(np.median(mid_slice[mid_slice > 0])) if np.any(mid_slice > 0) else 0.0
        if mid_head_w > 20.0:
            sh_start = None
            consec = 0
            for r in range(int(h * 0.78), h):
                jump_w = float(ref_widths[r]) - float(ref_widths[max(0, r - 8)])
                if (ref_widths[r] > mid_head_w * 1.48) or (ref_widths[r] > mid_head_w * 1.28 and jump_w > 0.22 * mid_head_w):
                    consec += 1
                    if consec >= 4:
                        sh_start = r - 3
                        break
                else:
                    consec = 0
            if sh_start is not None:
                shoulder_rows[sh_start:] = True
                core_mask = core_mask & (~shoulder_rows)

    core_errs = row_errs[core_mask]
    mean_mm = float(np.mean(core_errs)) if len(core_errs) else 999.0
    p95_mm = float(np.percentile(core_errs, 95)) if len(core_errs) else 999.0

    # Per-band metrics (exempt whole band cleanly when >=60% of its rows are arm/cliff/shoulder/conflict-exempted)
    bands_def = HEAD_BANDS if kind == "head" else build_adaptive_body_bands(head_frac)
    if calibration:
        crown = calibration["crown_row"] / h
        chin = calibration["chin_row"] / h
        cuts = [0.0] + [crown + f * (chin - crown) for _, f, _ in HEAD_BANDS[1:4]] + [chin, 1.0]
        bands_def = [(name, lo, hi) for (name, _, _), lo, hi in zip(HEAD_BANDS, cuts, cuts[1:])]
    band_stats = []
    exempt_any_row = arm_dil | cliff_rows | shoulder_rows | both_ex
    for bname, f0, f1 in bands_def:
        r0, r1 = int(h * f0), int(h * f1)
        total_rows = max(0, r1 - r0)
        bm = core_mask[r0:r1]
        be = row_errs[r0:r1][bm]
        bmx = row_max_errs[r0:r1][bm]
        valid_rows = int(len(be))
        ex_cnt = int(np.sum(exempt_any_row[r0:r1]))
        is_exempted = total_rows > 0 and ex_cnt >= max(1, int(math.ceil(total_rows * 0.6)))
        if is_exempted or valid_rows < 3:
            band_stats.append({
                "band": bname,
                "status": "insufficient_rows",
                "exempted": is_exempted,
                "valid_rows": valid_rows,
                "total_rows": total_rows,
                "mean_mm": None,
                "p95_mm": None,
                "max_side_p95_mm": None,
            })
        else:
            band_stats.append({
                "band": bname,
                "status": "ok",
                "valid_rows": valid_rows,
                "total_rows": total_rows,
                "mean_mm": round(float(np.mean(be)), 2),
                "p95_mm": round(float(np.percentile(be, 95)), 2),
                "max_side_p95_mm": round(float(np.percentile(bmx, 95)), 2),
            })

    valid_iou = np.ones((h, w), dtype=bool)
    if calibration:
        # A missing/extra length of hair has no paired edge, but still contributes to IoU.
        valid_iou &= ~shoulder_rows[:, None]
    elif is_front_back_body or (kind == "head" and any(k in view_name.lower() for k in ("front", "back"))):
        valid_iou &= core_mask[:, None]
    if np.any(arm_strip_iou_mask):
        valid_iou &= (~arm_strip_iou_mask)
    if np.any(exempt_iou):
        valid_iou &= (~exempt_iou)
    r_slice = ref_m & valid_iou
    m_slice = ren_m & valid_iou
    inter = float(np.sum(r_slice & m_slice))
    union = float(np.sum(r_slice | m_slice))
    iou = inter / union if union > 0 else 0.0

    res_stats = {
        "iou": round(iou, 4),
        "mean_abs_edge_mm": round(mean_mm, 2),
        "p95_abs_edge_mm": round(p95_mm, 2),
        "bands": band_stats,
    }
    if arm_presence_ratio is not None:
        res_stats["arm_presence_ratio"] = arm_presence_ratio
    if arm_presence_min_side is not None:
        res_stats["arm_presence_min_side"] = arm_presence_min_side
    return res_stats


def save_diff_heatmap(ref_m, ren_m, out_path, conflicts=None):
    h, w = ref_m.shape
    canvas = np.full((h, w, 3), 238, dtype=np.uint8)
    both = ref_m & ren_m
    ref_only = ref_m & (~ren_m)
    ren_only = ren_m & (~ref_m)
    canvas[both] = [110, 125, 140]
    canvas[ref_only] = [0, 175, 220]
    canvas[ren_only] = [230, 55, 65]
    if conflicts:
        _, _, ex_iou = build_conflict_masks(h, w, conflicts)
        amber = np.array([245, 180, 45], dtype=np.float32)
        canvas[ex_iou] = np.clip(canvas[ex_iou].astype(np.float32) * 0.72 + amber * 0.28, 0, 255).astype(np.uint8)
        for c in conflicts:
            r0 = max(0, int(round(c["y_range"][0] * h)))
            r1 = min(h - 1, int(round(c["y_range"][1] * h)) - 1)
            xr = c.get("x_range")
            if xr is not None:
                c0, c1 = max(0, int(round(xr[0] * w))), min(w - 1, int(round(xr[1] * w)) - 1)
            elif c["edge"] == "left":
                c0, c1 = 0, w // 2 - 1
            elif c["edge"] == "right":
                c0, c1 = w // 2, w - 1
            else:
                c0, c1 = 0, w - 1
            canvas[max(0, r0):min(h, r0 + 2), c0:c1 + 1] = [220, 140, 0]
            canvas[max(0, r1 - 1):min(h, r1 + 1), c0:c1 + 1] = [220, 140, 0]
            canvas[r0:r1 + 1, max(0, c0):min(w, c0 + 2)] = [220, 140, 0]
            canvas[r0:r1 + 1, max(0, c1 - 1):min(w, c1 + 1)] = [220, 140, 0]
    Image.fromarray(canvas).save(out_path)


def compare_pair(ref_path, ren_path, kind, physical_height_mm, view_name, out_diff=None, conflicts=None, pose="auto", head_frac_hint=None):
    use_pockets = (kind == "body")
    is_side_view = (kind == "body") and any(k in view_name.lower() for k in ("left", "right"))
    ref_raw = extract_foreground_mask(ref_path, detect_interior_pockets=use_pockets)
    ren_raw = extract_foreground_mask(ren_path, detect_interior_pockets=use_pockets)
    ry0, ry1, rcx = crop_to_vertical_bounds(ref_raw, kind=kind, is_side_view=is_side_view)
    my0, my1, mcx = crop_to_vertical_bounds(ren_raw, kind=kind, is_side_view=is_side_view)
    portrait = None
    if kind == "head":
        landmarks = _portrait_landmarks(ref_path, ren_path, view_name, ref_raw.shape, (ry0, ry1))
        if landmarks:
            portrait = _long_portrait(ref_raw, ren_raw, (ry0, ry1), (my0, my1), landmarks, physical_height_mm)
    calibration = None
    if portrait is not None:
        ref_m, ren_m, calibration = portrait
        physical_height_mm = calibration["mm_per_px"] * GRID_H
    else:
        grid_w = compute_adaptive_grid_width(ref_raw, ren_raw, kind, is_side_view=is_side_view)
        ref_m = resample_mask_aligned(ref_raw, ry0, ry1, rcx, out_h=GRID_H, out_w=grid_w)
        ren_m = resample_mask_aligned(ren_raw, my0, my1, mcx, out_h=GRID_H, out_w=grid_w)
    options = dict(view_name=view_name, kind=kind, pose=pose, head_frac_hint=head_frac_hint)
    if conflicts:
        options["_precomputed"] = _precompute_edge_geometry(ref_m, ren_m, physical_height_mm, **options)
    stats = horizontal_edge_errors_mm(ref_m, ren_m, physical_height_mm,
                                      conflicts=conflicts, calibration=calibration, **options)
    if conflicts:
        stats["raw_unmasked"] = horizontal_edge_errors_mm(
            ref_m, ren_m, physical_height_mm, calibration=calibration, **options)
        stats["conflicts_applied"] = conflicts
    if calibration:
        stats["calibration"] = calibration
    stats["grid_width_px"] = ref_m.shape[1]
    if out_diff:
        os.makedirs(os.path.dirname(os.path.abspath(out_diff)), exist_ok=True)
        save_diff_heatmap(ref_m, ren_m, out_diff, conflicts=conflicts)
    return stats


def evaluate_view(view_name, kind, stats):
    failures = []
    if kind == "head":
        if stats["mean_abs_edge_mm"] > 8.0:
            failures.append(f"{view_name}: mean edge error {stats['mean_abs_edge_mm']} mm > 8.0 mm")
        if stats["p95_abs_edge_mm"] > 17.0:
            failures.append(f"{view_name}: p95 edge error {stats['p95_abs_edge_mm']} mm > 17.0 mm")
        if stats["iou"] < 0.87:
            failures.append(f"{view_name}: silhouette IoU {stats['iou']:.3f} < 0.870")
        for b in stats["bands"]:
            if b.get("status") == "insufficient_rows":
                if not b.get("exempted", False):
                    failures.append(f"{view_name} [{b['band']}]: insufficient_rows (valid={b['valid_rows']}/{b['total_rows']}) — missing silhouette in band")
                continue
            if b["p95_mm"] > 22.0:
                failures.append(f"{view_name} [{b['band']}]: p95 {b['p95_mm']} mm > 22.0 mm")
            if (b.get("max_side_p95_mm") or 0.0) > 28.0:
                failures.append(f"{view_name} [{b['band']}]: single-side max p95 {b['max_side_p95_mm']} mm > 28.0 mm")
    else:
        if stats["mean_abs_edge_mm"] > 20.0:
            failures.append(f"{view_name}: core mean edge error {stats['mean_abs_edge_mm']} mm > 20.0 mm")
        if stats["p95_abs_edge_mm"] > 40.0:
            failures.append(f"{view_name}: core p95 edge error {stats['p95_abs_edge_mm']} mm > 40.0 mm")
        if stats["iou"] < 0.83:
            failures.append(f"{view_name}: core silhouette IoU {stats['iou']:.3f} < 0.830")
        ap_rat = stats.get("arm_presence_ratio")
        ap_side = stats.get("arm_presence_min_side")
        if (ap_rat is not None and ap_rat < 0.25) or (ap_side is not None and ap_side < 0.20):
            failures.append(
                f"{view_name}: missing_arms — lateral arm presence ratio={ap_rat} (min_side={ap_side}) < 0.25"
            )
        for b in stats["bands"]:
            if b.get("status") == "insufficient_rows":
                if not b.get("exempted", False):
                    failures.append(f"{view_name} [{b['band']}]: insufficient_rows (valid={b['valid_rows']}/{b['total_rows']}) — missing silhouette in band")
                continue
            if b["p95_mm"] > 32.0:
                failures.append(f"{view_name} [{b['band']}]: avg-edge p95 {b['p95_mm']} mm > 32.0 mm (excessive drape/silhouette drift)")
            if (b.get("max_side_p95_mm") or 0.0) > 38.0:
                failures.append(f"{view_name} [{b['band']}]: single-side max p95 {b['max_side_p95_mm']} mm > 38.0 mm (asymmetrical bulge/collapse)")
    return failures
