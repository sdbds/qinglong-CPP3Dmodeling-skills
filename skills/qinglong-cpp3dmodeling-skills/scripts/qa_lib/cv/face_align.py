"""Crown-to-chin isotropic alignment, diagnostic rendering, side-eye depth, and iris contrast helpers."""

import os

import numpy as np
from PIL import Image

from .image_ops import (
    dilate1,
    erode1,
    fill_internal_holes,
    flood_from_seeds,
    keep_significant_components,
    largest_component,
    resample_array,
    rgb_to_lab,
    row_bounds_vectorized,
)
from .face_anchors import (
    CHIN_Y_DST,
    CROWN_Y_DST,
    HEAD_SPAN_PX,
    OUT_H,
    OUT_W,
    _get_lab,
    _is_colored_semantic_mask,
    calc_iou,
    coarse_normalize,
    estimate_skull_crown_y_c,
    map_norm_box_to_aligned,
    map_norm_box_to_coarse,
    map_norm_pt_to_aligned,
)
from .face_seg_front import segment_front_face
from .face_seg_profile import segment_profile_face


def _dilate_k(mask, k):
    """Apply 8-connected 1-px dilation `k` times."""
    out = mask
    for _ in range(k):
        out = dilate1(out)
    return out


def _crop_morph(mask, fn, pad=1):
    """Run morphological/component op `fn` on the tight padded ROI bbox of `mask` (exact full-canvas parity)."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not np.any(m):
        return np.zeros_like(m, dtype=bool)
    ys, xs = np.where(m)
    H, W = m.shape
    p = max(0, int(pad))
    y0 = max(0, int(ys.min()) - p)
    y1 = min(H, int(ys.max()) + 1 + p)
    x0 = max(0, int(xs.min()) - p)
    x1 = min(W, int(xs.max()) + 1 + p)
    res = fn(m[y0:y1, x0:x1])
    out = np.zeros_like(m, dtype=bool)
    out[y0:y1, x0:x1] = res
    return out


def _aperture_to_raw(ap_c, raw_shape, y0_c, scale_c, cx_c):
    """Map a coarse-space aperture mask back to raw image coordinates and return `(aperture_raw, ap_top_raw)`."""
    ap_ys_c = np.where(ap_c)[0]
    ap_top_raw = (float(y0_c) + float(ap_ys_c.min()) / float(scale_c)) if len(ap_ys_c) >= 20 else None
    raw_h, raw_w = int(raw_shape[0]), int(raw_shape[1])
    inv_scale = 1.0 / max(float(scale_c), 1e-6)
    cx_inv = float(OUT_W) * 0.5 + (float(raw_w) * 0.5 - float(cx_c)) * float(scale_c)
    ap_raw = resample_array(
        ap_c, 0.0, inv_scale, cx_inv, raw_h, raw_w,
        y_dst=float(y0_c), fill_val=False, interp="nearest",
    ).astype(bool)
    return ap_raw, ap_top_raw


def _estimate_front_eye_y_c(seg_c, mask_c, fg_c, crown_y_c, eye_boxes_c=None):
    chin_y = float(seg_c["chin_y"])
    span = max(10.0, chin_y - float(crown_y_c))
    y0 = max(0, int(crown_y_c + 0.50 * span))
    y1 = min(fg_c.shape[0], int(crown_y_c + 0.74 * span))
    if eye_boxes_c:
        eb_y0 = max(0, int(min(b[1] for b in eye_boxes_c)) - 2)
        eb_y1 = min(fg_c.shape[0], int(max(b[3] for b in eye_boxes_c)) + 2)
        y0 = min(y0, eb_y0)
        y1 = max(y1, eb_y1)
    if mask_c is not None and _is_colored_semantic_mask(mask_c) and y1 > y0:
        r, g, b = mask_c[..., 0], mask_c[..., 1], mask_c[..., 2]
        em = fg_c & (b > 130) & (r < 110) & (g < 140)
        em[:y0, :] = False
        em[y1:, :] = False
        eys = np.where(em)[0]
        if len(eys) >= 10:
            return float(np.median(eys)), True
    if y1 > y0:
        ap = seg_c["face_aperture"].copy()
        ap[:y0, :] = False
        ap[y1:, :] = False
        vals = seg_c["feat_map"][ap]
        if len(vals) >= 20:
            thr = max(0.25, float(np.percentile(vals, 80)))
            eys = np.where(ap & (seg_c["feat_map"] >= thr))[0]
            if len(eys) >= 10:
                return float(np.median(eys)), True
    return float(crown_y_c + 0.65 * span), False


def _resample_front_aligned(raw_pack, anchor_raw, iso_scale, y_dst=CROWN_Y_DST):
    rgb_raw = raw_pack["rgb_raw"]
    fg_raw = raw_pack["fg_raw"]
    mask_raw = raw_pack["mask_raw"]
    seg_c = raw_pack["seg_c"]
    scale_c = raw_pack["scale_c"]
    anchor_c = (anchor_raw - raw_pack["y0_c"]) * scale_c
    cx_raw = raw_pack["cx_raw"]

    rgb_a = resample_array(rgb_raw, anchor_raw, iso_scale, cx_raw, OUT_H, OUT_W, y_dst=y_dst, fill_val=238.0, interp="bilinear").astype(np.float32)
    fg_a = resample_array(fg_raw, anchor_raw, iso_scale, cx_raw, OUT_H, OUT_W, y_dst=y_dst, fill_val=False, interp="nearest").astype(bool)
    mask_a = resample_array(mask_raw, anchor_raw, iso_scale, cx_raw, OUT_H, OUT_W, y_dst=y_dst, fill_val=0.0, interp="nearest").astype(np.float32) if mask_raw is not None else None
    ap_a = resample_array(seg_c["face_aperture"], anchor_c, iso_scale / scale_c, seg_c["face_cx"], OUT_H, OUT_W, y_dst=y_dst, fill_val=False, interp="nearest").astype(bool)
    skin_a = resample_array(seg_c["exposed_skin"], anchor_c, iso_scale / scale_c, seg_c["face_cx"], OUT_H, OUT_W, y_dst=y_dst, fill_val=False, interp="nearest").astype(bool)
    feat_a = resample_array(seg_c["feat_map"], anchor_c, iso_scale / scale_c, seg_c["face_cx"], OUT_H, OUT_W, y_dst=y_dst, fill_val=0.0, interp="bilinear").astype(np.float32)
    ap_a[int(CHIN_Y_DST) + 2:, :] = False
    skin_a[int(CHIN_Y_DST) + 2:, :] = False
    eye_y_dst = y_dst + (raw_pack["eye_y_raw"] - anchor_raw) * iso_scale
    eye_boxes_aligned = []
    ref_prior = raw_pack.get("ref_prior")
    if ref_prior and ref_prior.get("anchors") and ref_prior["anchors"].get("eye_boxes"):
        oh, ow = rgb_raw.shape[:2]
        for eb in ref_prior["anchors"]["eye_boxes"]:
            ab = map_norm_box_to_aligned(eb, oh, ow, anchor_raw, iso_scale, cx_raw, y_dst=y_dst)
            if ab is not None:
                eye_boxes_aligned.append(ab)
    return {
        "rgb": rgb_a,
        "fg": fg_a,
        "mask": mask_a,
        "aperture": ap_a,
        "skin": skin_a,
        "feat_map": feat_a,
        "skin_lab": seg_c["skin_lab"],
        "hair_lab": seg_c["hair_lab"],
        "hair_labs": seg_c.get("hair_labs", [seg_c["hair_lab"]]),
        "bridge_hair_labs": seg_c.get("bridge_hair_labs", [seg_c["hair_lab"]]),
        "used_semantic_mask": seg_c["used_semantic_mask"],
        "used_anchors": bool(seg_c.get("used_anchors", False)),
        "ref_skin_seg_suspect": bool(seg_c.get("ref_skin_seg_suspect", False)),
        "eye_boxes_aligned": eye_boxes_aligned,
        "trimmed_hw": raw_pack["trimmed_hw"],
        "hw_covers_top": raw_pack["hw_covers_top"],
        "crown_y_anchored": bool(raw_pack.get("crown_y_anchored", False)),
        "eye_y": float(eye_y_dst),
        "eye_y_measured": bool(raw_pack.get("eye_y_measured", False)),
        "_raw_pack": raw_pack,
    }


def crown_chin_align_front(rgb_raw, fg_raw, mask_raw=None, allow_hw_trim=True, ref_d=None, ref_prior=None,
                           calibration=None):
    """Segment in coarse space to find exact skull crown_y, chin_y, face_cx, then resample isotropically."""
    if ref_d is not None and mask_raw is not None and not ref_d.get("trimmed_hw", False):
        allow_hw_trim = False
    rgb_c, fg_c, mask_c, y0_c, scale_c, cx_c = coarse_normalize(rgb_raw, fg_raw, mask_raw)
    coarse_meta = (rgb_raw.shape[0], rgb_raw.shape[1], y0_c, scale_c, cx_c)
    seg_c = segment_front_face(rgb_c, fg_c, mask_rgb=mask_c, ref_prior=ref_prior, coarse_meta=coarse_meta)
    crown_y_c, hw_info = estimate_skull_crown_y_c(
        rgb_c, fg_c, seg_c["chin_y"], mask_c=mask_c, ap_mask=seg_c["face_aperture"],
        allow_hw_trim=allow_hw_trim, return_info=True, lab_c=seg_c.get("lab_c"),
    )
    crown_no_trim_c = hw_info["crown_no_trim"]
    crown_y_anchored = False
    if seg_c.get("crown_y_anchor_c") is not None:
        ca = float(seg_c["crown_y_anchor_c"])
        if 0.0 <= ca < seg_c["chin_y"] - 20.0:
            crown_y_c = ca
            crown_y_anchored = True
            hw_info["trimmed_hw"] = bool(ca > hw_info["crown_no_trim"] + 6.0)
    if crown_y_c >= seg_c["chin_y"] - 20.0:
        crown_y_c = 0.0
    if crown_no_trim_c >= seg_c["chin_y"] - 20.0:
        crown_no_trim_c = 0.0

    crown_raw = float(y0_c) + crown_y_c / scale_c
    crown_no_trim_raw = float(y0_c) + crown_no_trim_c / scale_c
    chin_raw = float(y0_c) + seg_c["chin_y"] / scale_c
    if calibration is not None and ref_d is not None and seg_c["used_semantic_mask"]:
        # Orthographic projection uses pixel edges; the CV grid uses pixel centers.
        projected = calibration[1] * rgb_raw.shape[0] - 0.5
        if projected > crown_raw + 10:
            chin_raw = projected
    eye_boxes_c = []
    if ref_prior and ref_prior.get("anchors") and ref_prior["anchors"].get("eye_boxes"):
        oh_r, ow_r = rgb_raw.shape[:2]
        for eb in ref_prior["anchors"]["eye_boxes"]:
            cb = map_norm_box_to_coarse(eb, oh_r, ow_r, y0_c, scale_c, cx_c)
            if cb is not None:
                eye_boxes_c.append(cb)
    eye_y_c, eye_y_measured = _estimate_front_eye_y_c(seg_c, mask_c, fg_c, crown_y_c, eye_boxes_c=eye_boxes_c)
    eye_y_raw = float(y0_c) + eye_y_c / scale_c
    cx_raw = cx_c + (seg_c["face_cx"] - OUT_W * 0.5) / scale_c
    iso_scale = HEAD_SPAN_PX / max(10.0, chin_raw - crown_raw)
    ap_raw, ap_top_raw = _aperture_to_raw(seg_c["face_aperture"], rgb_raw.shape[:2], y0_c, scale_c, cx_c)

    raw_pack = {
        "rgb_raw": rgb_raw,
        "fg_raw": fg_raw,
        "mask_raw": mask_raw,
        "aperture_raw": ap_raw,
        "ap_top_raw": ap_top_raw,
        "seg_c": seg_c,
        "ref_prior": ref_prior,
        "lab_c": seg_c.get("lab_c"),
        "y0_c": float(y0_c),
        "scale_c": float(scale_c),
        "cx_raw": float(cx_raw),
        "crown_no_trim_raw": float(crown_no_trim_raw),
        "chin_raw": float(chin_raw),
        "eye_y_raw": float(eye_y_raw),
        "eye_y_measured": bool(eye_y_measured),
        "trimmed_hw": bool(hw_info["trimmed_hw"]),
        "hw_covers_top": bool(hw_info["hw_covers_top"]),
        "crown_y_anchored": bool(crown_y_anchored),
    }
    return _resample_front_aligned(raw_pack, crown_raw, iso_scale, y_dst=CROWN_Y_DST)


def _estimate_profile_eye_y_c(seg_c, mask_c, fg_c, crown_y_c, rgb_c=None, facing_left=True, lab_c=None):
    chin_y = float(seg_c["chin_y"])
    span = max(10.0, chin_y - float(crown_y_c))
    fallback = float(crown_y_c + 0.65 * span)
    if mask_c is not None and _is_colored_semantic_mask(mask_c):
        y0 = max(0, int(crown_y_c + 0.45 * span))
        y1 = min(fg_c.shape[0], int(crown_y_c + 0.78 * span))
        if y1 > y0:
            r, g, b = mask_c[..., 0], mask_c[..., 1], mask_c[..., 2]
            em = fg_c & (b > 130) & (r < 110) & (g < 140)
            em[:y0, :] = False
            em[y1:, :] = False
            eys = np.where(em)[0]
            if len(eys) >= 6:
                return float(np.median(eys)), True
        return fallback, False

    if rgb_c is not None:
        H, W = fg_c.shape
        y0 = max(0, int(crown_y_c + 0.54 * span))
        y1 = min(H, int(crown_y_c + 0.71 * span))
        if y1 > y0 + 2:
            ap = seg_c["prof_aperture"]
            ap_core = erode1(ap)
            if int(ap_core[y0:y1, :].sum()) < 50:
                ap_core = ap & erode1(fg_c)
            _, r_xmin, r_xmax, r_cnt = row_bounds_vectorized(ap)
            ant_roi = np.zeros((H, W), dtype=bool)
            ant_depth = max(18, int(round(0.32 * span)))
            valid_r = r_cnt[y0:y1] >= 4
            if np.any(valid_r):
                rx_lo = r_xmin[y0:y1]
                rx_hi = r_xmax[y0:y1] + 1
                if facing_left:
                    ax0 = rx_lo
                    ax1 = np.minimum(rx_hi, rx_lo + ant_depth)
                else:
                    ax1 = rx_hi
                    ax0 = np.maximum(rx_lo, rx_hi - ant_depth)
                xs_b = np.arange(W, dtype=rx_lo.dtype)[None, :]
                ant_roi[y0:y1, :] = valid_r[:, None] & (xs_b >= ax0[:, None]) & (xs_b < ax1[:, None])
            search = ap_core & ant_roi
            if int(search.sum()) >= 20:
                lab = lab_c if lab_c is not None else (seg_c.get("lab_c") if seg_c.get("lab_c") is not None else rgb_to_lab(rgb_c))
                L = lab[..., 0]
                skin_L = float(seg_c["skin_lab"][0])
                # Prefer darker-than-skin eye core (rejects warm blush and light specular highlights).
                eye_cand = search & ((skin_L - L) > 16.0)
                if skin_L < 55.0:
                    # On dark skin, also capture bright sclera adjacent to a dark lash/iris within ant_roi.
                    bright_eye = search & ((L - skin_L) > 18.0)
                    dark_nbr = search & (((skin_L - L) > 8.0) | (L < max(12.0, skin_L - 4.0)))
                    if np.any(bright_eye) and np.any(dark_nbr):
                        d_bright = _crop_morph(bright_eye, lambda c: _dilate_k(c, 6), pad=6)
                        d_dark = _crop_morph(dark_nbr, lambda c: _dilate_k(c, 6), pad=6)
                        eye_cand = eye_cand | (bright_eye & d_dark) | (dark_nbr & d_bright)
                if int(eye_cand.sum()) >= 15:
                    sig_comps = _crop_morph(
                        eye_cand,
                        lambda c: keep_significant_components(dilate1(c), min_rel_frac=0.15, min_px=15),
                        pad=2,
                    )
                    eye_clean = eye_cand & sig_comps
                    if int(eye_clean.sum()) >= 15:
                        # Anchor to the primary eye component so distant nostril/brow specks cannot pull the median
                        prim_mask = _crop_morph(
                            eye_clean,
                            lambda c: largest_component(_dilate_k(c, 2)),
                            pad=3,
                        ) & eye_clean
                        eys = np.where(prim_mask if int(prim_mask.sum()) >= 15 else eye_clean)[0]
                        if len(eys) >= 15:
                            return float(np.median(eys)), True
    return fallback, False


def _build_profile_dict(raw_pack, anchor_raw, iso_scale, y_dst=CROWN_Y_DST):
    rgb_raw = raw_pack["rgb_raw"]
    fg_raw = raw_pack["fg_raw"]
    mask_raw = raw_pack["mask_raw"]
    seg_c = raw_pack["seg_c"]
    scale_c = raw_pack["scale_c"]
    facing_left = raw_pack["facing_left"]
    anchor_c = (anchor_raw - raw_pack["y0_c"]) * scale_c
    cx_raw = raw_pack["cx_raw"]
    dome_cx_c = raw_pack["dome_cx_c"]

    rgb_a = resample_array(rgb_raw, anchor_raw, iso_scale, cx_raw, OUT_H, OUT_W, y_dst=y_dst, fill_val=238.0, interp="bilinear").astype(np.float32)
    fg_a = resample_array(fg_raw, anchor_raw, iso_scale, cx_raw, OUT_H, OUT_W, y_dst=y_dst, fill_val=False, interp="nearest").astype(bool)
    mask_a = resample_array(mask_raw, anchor_raw, iso_scale, cx_raw, OUT_H, OUT_W, y_dst=y_dst, fill_val=0.0, interp="nearest").astype(np.float32) if mask_raw is not None else None
    ap_a = resample_array(seg_c["prof_aperture"], anchor_c, iso_scale / scale_c, dome_cx_c, OUT_H, OUT_W, y_dst=y_dst, fill_val=False, interp="nearest").astype(bool)
    ap_a[int(CHIN_Y_DST) + 2:, :] = False

    curve = np.full(OUT_H, np.nan, dtype=np.float64)
    y_start = int(CROWN_Y_DST + 0.30 * HEAD_SPAN_PX)
    y_end = int(CHIN_Y_DST)
    has_px, x_min, x_max, counts = row_bounds_vectorized(ap_a)
    for y in range(y_start, y_end):
        if counts[y] >= 3:
            curve[y] = float(x_min[y] if facing_left else x_max[y])

    eye_boxes_aligned = []
    nose_anchor = None
    ref_prior = raw_pack.get("ref_prior")
    oh, ow = rgb_raw.shape[:2]
    if ref_prior and ref_prior.get("anchors"):
        anc = ref_prior["anchors"]
        for eb in (anc.get("eye_boxes") or []):
            ab = map_norm_box_to_aligned(eb, oh, ow, anchor_raw, iso_scale, cx_raw, y_dst=y_dst)
            if ab is not None:
                eye_boxes_aligned.append(ab)
        if isinstance(anc.get("nose_tip_xy"), (list, tuple)) and len(anc["nose_tip_xy"]) >= 2:
            nose_anchor = map_norm_pt_to_aligned(anc["nose_tip_xy"][0], anc["nose_tip_xy"][1], oh, ow, anchor_raw, iso_scale, cx_raw, y_dst=y_dst)

    ny_lo = int(CROWN_Y_DST + 0.62 * HEAD_SPAN_PX)
    ny_hi = int(CROWN_Y_DST + 0.84 * HEAD_SPAN_PX)
    if nose_anchor is not None:
        ny_lo = max(int(CROWN_Y_DST + 0.35 * HEAD_SPAN_PX), int(round(nose_anchor[1])) - 18)
        ny_hi = min(int(CHIN_Y_DST) - 2, int(round(nose_anchor[1])) + 18)
    ny_lo = max(0, min(OUT_H - 1, ny_lo))
    ny_hi = max(ny_lo, min(OUT_H, ny_hi))
    if ny_hi > ny_lo:
        ny_band = np.arange(ny_lo, ny_hi)
        valid_ny = ny_band[np.isfinite(curve[ny_band])]
    else:
        valid_ny = np.array([], dtype=np.int64)
    if len(valid_ny) > 0:
        idx = int(np.argmin(curve[valid_ny]) if facing_left else np.argmax(curve[valid_ny]))
        nose_y = int(valid_ny[idx])
        nose_x = float(curve[nose_y])
    elif nose_anchor is not None:
        nose_x, nose_y = float(nose_anchor[0]), int(round(nose_anchor[1]))
    else:
        nose_y, nose_x = int(CROWN_Y_DST + 0.74 * HEAD_SPAN_PX), float(OUT_W * 0.35 if facing_left else OUT_W * 0.65)

    eye_y_dst = y_dst + (raw_pack["eye_y_raw"] - anchor_raw) * iso_scale
    return {
        "rgb": rgb_a,
        "fg": fg_a,
        "mask": mask_a,
        "aperture": ap_a,
        "curve": curve,
        "nose_x": nose_x,
        "nose_y": nose_y,
        "facing_left": facing_left,
        "skin_lab": seg_c["skin_lab"],
        "hair_lab": seg_c["hair_lab"],
        "hair_labs": seg_c.get("hair_labs", [seg_c["hair_lab"]]),
        "bridge_hair_labs": seg_c.get("bridge_hair_labs", [seg_c["hair_lab"]]),
        "used_semantic_mask": seg_c["used_semantic_mask"],
        "used_anchors": bool(seg_c.get("used_anchors", False)),
        "ref_skin_seg_suspect": bool(seg_c.get("ref_skin_seg_suspect", False)),
        "eye_boxes_aligned": eye_boxes_aligned,
        "trimmed_hw": raw_pack["trimmed_hw"],
        "hw_covers_top": raw_pack["hw_covers_top"],
        "crown_y_anchored": bool(raw_pack.get("crown_y_anchored", False)),
        "eye_y": float(eye_y_dst),
        "eye_y_measured": bool(raw_pack.get("eye_y_measured", False)),
        "_raw_pack": raw_pack,
    }


def crown_chin_align_profile(rgb_raw, fg_raw, facing_left=True, ref_skin_lab=None, mask_raw=None, allow_hw_trim=True, ref_d=None, ref_prior=None):
    if ref_d is not None and mask_raw is not None and not ref_d.get("trimmed_hw", False):
        allow_hw_trim = False
    rgb_c, fg_c, mask_c, y0_c, scale_c, cx_c = coarse_normalize(rgb_raw, fg_raw, mask_raw)
    coarse_meta = (rgb_raw.shape[0], rgb_raw.shape[1], y0_c, scale_c, cx_c)
    seg_c = segment_profile_face(
        rgb_c, fg_c, facing_left=facing_left, ref_skin_lab=ref_skin_lab,
        mask_rgb=mask_c, ref_prior=ref_prior, coarse_meta=coarse_meta,
    )
    crown_y_c, hw_info = estimate_skull_crown_y_c(
        rgb_c, fg_c, seg_c["chin_y"], mask_c=mask_c, ap_mask=seg_c["prof_aperture"],
        allow_hw_trim=allow_hw_trim, return_info=True, lab_c=seg_c.get("lab_c"),
    )
    crown_no_trim_c = hw_info["crown_no_trim"]
    crown_y_anchored = False
    if seg_c.get("crown_y_anchor_c") is not None:
        ca = float(seg_c["crown_y_anchor_c"])
        if 0.0 <= ca < seg_c["chin_y"] - 20.0:
            crown_y_c = ca
            crown_y_anchored = True
            hw_info["trimmed_hw"] = bool(ca > hw_info["crown_no_trim"] + 6.0)
    if crown_y_c >= seg_c["chin_y"] - 20.0:
        crown_y_c = 0.0
    if crown_no_trim_c >= seg_c["chin_y"] - 20.0:
        crown_no_trim_c = 0.0

    crown_raw = float(y0_c) + crown_y_c / scale_c
    crown_no_trim_raw = float(y0_c) + crown_no_trim_c / scale_c
    chin_raw = float(y0_c) + seg_c["chin_y"] / scale_c
    eye_y_c, eye_y_measured = _estimate_profile_eye_y_c(
        seg_c, mask_c, fg_c, crown_y_c, rgb_c=rgb_c, facing_left=facing_left, lab_c=seg_c.get("lab_c"),
    )
    eye_y_raw = float(y0_c) + eye_y_c / scale_c
    iso_scale = HEAD_SPAN_PX / max(10.0, chin_raw - crown_raw)

    dome_y0 = int(crown_y_c + 0.05 * (seg_c["chin_y"] - crown_y_c))
    dome_y1 = int(crown_y_c + 0.65 * (seg_c["chin_y"] - crown_y_c))
    _, dxs = np.where(fg_c[dome_y0:max(dome_y0 + 5, dome_y1), :])
    dome_cx_c = float(np.median(dxs)) if len(dxs) else OUT_W * 0.5
    cx_raw = cx_c + (dome_cx_c - OUT_W * 0.5) / scale_c
    ap_raw, ap_top_raw = _aperture_to_raw(seg_c["prof_aperture"], rgb_raw.shape[:2], y0_c, scale_c, cx_c)

    raw_pack = {
        "rgb_raw": rgb_raw,
        "fg_raw": fg_raw,
        "mask_raw": mask_raw,
        "aperture_raw": ap_raw,
        "ap_top_raw": ap_top_raw,
        "seg_c": seg_c,
        "ref_prior": ref_prior,
        "lab_c": seg_c.get("lab_c"),
        "y0_c": float(y0_c),
        "scale_c": float(scale_c),
        "cx_raw": float(cx_raw),
        "dome_cx_c": float(dome_cx_c),
        "facing_left": facing_left,
        "crown_no_trim_raw": float(crown_no_trim_raw),
        "chin_raw": float(chin_raw),
        "eye_y_raw": float(eye_y_raw),
        "eye_y_measured": bool(eye_y_measured),
        "trimmed_hw": bool(hw_info["trimmed_hw"]),
        "hw_covers_top": bool(hw_info["hw_covers_top"]),
        "crown_y_anchored": bool(crown_y_anchored),
    }
    return _build_profile_dict(raw_pack, crown_raw, iso_scale, y_dst=CROWN_Y_DST)


def save_triptych_diff(ref_rgb, ren_rgb, ref_ap, ren_ap, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    p1 = np.clip(ref_rgb, 0, 255).astype(np.uint8).copy()
    p1[ref_ap] = np.clip(p1[ref_ap].astype(np.float32) * 0.58 + np.array([0.0, 215.0, 125.0], dtype=np.float32) * 0.42, 0, 255).astype(np.uint8)
    p2 = np.clip(ren_rgb, 0, 255).astype(np.uint8).copy()
    p2[ren_ap] = np.clip(p2[ren_ap].astype(np.float32) * 0.58 + np.array([0.0, 215.0, 125.0], dtype=np.float32) * 0.42, 0, 255).astype(np.uint8)
    p3 = np.full((OUT_H, OUT_W, 3), 240, dtype=np.uint8)
    p3[ref_ap & ren_ap] = [125, 140, 155]
    p3[ref_ap & (~ren_ap)] = [0, 180, 230]
    p3[(~ref_ap) & ren_ap] = [235, 50, 65]
    canvas = np.concatenate([p1, p2, p3], axis=1)
    Image.fromarray(canvas).save(out_path)


def save_eye_closeup_sheet(ref_f, ren_f, prof_pairs, out_path):
    """Save 4x magnified front-eye + Lab ΔE heatmap + side-profile eye diagnostic sheet."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ra, ma = ref_f["aperture"], ren_f["aperture"]
    eboxes_f = ref_f.get("eye_boxes_aligned") or []
    if eboxes_f:
        ux0 = max(0, int(min(b[0] for b in eboxes_f)) - 10)
        ux1 = min(OUT_W, int(max(b[2] for b in eboxes_f)) + 10)
        ey0 = max(0, int(min(b[1] for b in eboxes_f)) - 12)
        ey1 = min(OUT_H, int(max(b[3] for b in eboxes_f)) + 12)
    else:
        ux = np.where(ra | ma)[1]
        ux0 = max(0, int(ux.min()) - 6) if len(ux) else 155
        ux1 = min(OUT_W, int(ux.max()) + 6) if len(ux) else 357
        ey0 = int(CROWN_Y_DST + 0.54 * HEAD_SPAN_PX)
        ey1 = int(CROWN_Y_DST + 0.76 * HEAD_SPAN_PX)
    if ux1 <= ux0 + 4:
        ux0, ux1 = 155, 357
    if ey1 <= ey0 + 4:
        ey0, ey1 = int(CROWN_Y_DST + 0.54 * HEAD_SPAN_PX), int(CROWN_Y_DST + 0.76 * HEAD_SPAN_PX)

    ref_crop = np.clip(ref_f["rgb"][ey0:ey1, ux0:ux1], 0, 255).astype(np.uint8)
    ren_crop = np.clip(ren_f["rgb"][ey0:ey1, ux0:ux1], 0, 255).astype(np.uint8)
    ref_lab = _get_lab(ref_f)[ey0:ey1, ux0:ux1]
    ren_lab = _get_lab(ren_f)[ey0:ey1, ux0:ux1]
    de = np.linalg.norm(ren_lab - ref_lab, axis=2)
    t = np.clip(de / 45.0, 0.0, 1.0)
    hm = np.zeros_like(ref_crop)
    hm[..., 0] = np.clip(60 + 195 * np.clip(t * 2.0, 0.0, 1.0), 0, 255).astype(np.uint8)
    hm[..., 1] = np.clip(180 * (1.0 - np.clip((t - 0.35) / 0.65, 0.0, 1.0)) + 40, 0, 255).astype(np.uint8)
    hm[..., 2] = np.clip(90 * (1.0 - t), 0, 255).astype(np.uint8)
    ap_u = (ra | ma)[ey0:ey1, ux0:ux1]
    hm[~ap_u] = [232, 235, 240]

    tw, th = 420, 210
    p_ref = Image.fromarray(ref_crop).resize((tw, th), Image.Resampling.LANCZOS)
    p_ren = Image.fromarray(ren_crop).resize((tw, th), Image.Resampling.LANCZOS)
    p_hm = Image.fromarray(hm).resize((tw, th), Image.Resampling.NEAREST)

    if prof_pairs:
        sheet = Image.new("RGB", (tw * 3, th * 2 + 8), (240, 242, 246))
        sheet.paste(p_ref, (0, 0))
        sheet.paste(p_ren, (tw, 0))
        sheet.paste(p_hm, (tw * 2, 0))
        sw = (tw * 3) // max(2, len(prof_pairs) * 2)
        def_sy0 = int(CROWN_Y_DST + 0.54 * HEAD_SPAN_PX)
        def_sy1 = int(CROWN_Y_DST + 0.78 * HEAD_SPAN_PX)
        slot = 0
        for rp, mp, fl in prof_pairs:
            p_boxes = rp.get("eye_boxes_aligned") or []
            if p_boxes:
                sy0 = max(0, int(min(b[1] for b in p_boxes)) - 14)
                sy1 = min(OUT_H, int(max(b[3] for b in p_boxes)) + 14)
                sx0 = max(0, int(min(b[0] for b in p_boxes)) - 20)
                sx1 = min(OUT_W, int(max(b[2] for b in p_boxes)) + 20)
            else:
                sy0, sy1 = def_sy0, def_sy1
                valid_x = rp["curve"][np.isfinite(rp["curve"])]
                anchor = int(np.median(valid_x)) if len(valid_x) else (170 if fl else 342)
                if fl:
                    sx0, sx1 = max(0, anchor - 14), min(OUT_W, anchor + 110)
                else:
                    sx0, sx1 = max(0, anchor - 110), min(OUT_W, anchor + 14)
            if sx1 <= sx0 + 4:
                sx0, sx1 = 120, 260
            if sy1 <= sy0 + 4:
                sy0, sy1 = def_sy0, def_sy1
            for img_d in (rp, mp):
                sc = Image.fromarray(np.clip(img_d["rgb"][sy0:sy1, sx0:sx1], 0, 255).astype(np.uint8)).resize((sw, th), Image.Resampling.LANCZOS)
                sheet.paste(sc, (slot * sw, th + 8))
                slot += 1
    else:
        sheet = Image.new("RGB", (tw * 3, th), (240, 242, 246))
        sheet.paste(p_ref, (0, 0))
        sheet.paste(p_ren, (tw, 0))
        sheet.paste(p_hm, (tw * 2, 0))
    sheet.save(out_path)


def extract_side_eye_mask(prof_d, skin_lab, hair_lab, use_semantic_mask=True, y_bounds=None):
    """Extract 2D side-view eye+lash mask inside head_left / head_right anterior orbital ROI."""
    ap = prof_d["aperture"]
    fg = prof_d["fg"]
    fl = prof_d.get("facing_left", True)
    y0 = int(CROWN_Y_DST + 0.53 * HEAD_SPAN_PX)
    y1 = int(CROWN_Y_DST + 0.78 * HEAD_SPAN_PX)
    p_boxes = prof_d.get("eye_boxes_aligned") or []
    box_x0, box_x1 = None, None
    if p_boxes:
        y0 = max(0, int(min(b[1] for b in p_boxes)) - 6)
        y1 = min(OUT_H, int(max(b[3] for b in p_boxes)) + 6)
        box_x0 = max(0, int(min(b[0] for b in p_boxes)) - 10)
        box_x1 = min(OUT_W, int(max(b[2] for b in p_boxes)) + 10)
    elif y_bounds is not None:
        y0 = max(0, min(OUT_H, int(y_bounds[0])))
        y1 = max(y0, min(OUT_H, int(y_bounds[1])))
    band = np.zeros((OUT_H, OUT_W), dtype=bool)
    if box_x0 is not None and box_x1 is not None and box_x1 > box_x0 + 8:
        band[y0:y1, box_x0:box_x1] = True
    else:
        band[y0:y1, :] = True

    mask_rgb = prof_d.get("mask")
    if use_semantic_mask and mask_rgb is not None and _is_colored_semantic_mask(mask_rgb):
        r, g, b = mask_rgb[..., 0], mask_rgb[..., 1], mask_rgb[..., 2]
        return _crop_morph(band & (b > 130) & (r < 110) & (g < 140), largest_component, pad=1)

    lab = _get_lab(prof_d)
    ap_ys, ap_xs = np.where(ap[y0:min(OUT_H, y1 + 26), :])
    if len(ap_xs) < 20:
        return np.zeros((OUT_H, OUT_W), dtype=bool)
    x_lo, x_hi = int(ap_xs.min()) + 1, int(ap_xs.max()) - 1
    # Bound horizontal search strictly to the anterior orbital zone behind the eye-bridge curve
    # (never drifting 100 px back into hair/cheek shadow near the ear!).
    max_eye_back_px = int(round(0.32 * HEAD_SPAN_PX))
    roi = np.zeros((OUT_H, OUT_W), dtype=bool)
    if y1 > y0:
        c_sub = prof_d["curve"][y0:y1]
        c_fin = np.isfinite(c_sub)
        c_int = np.where(c_fin, np.trunc(np.where(c_fin, c_sub, 0.0)), 0.0).astype(np.int64)
        if fl:
            a_x = np.where(c_fin, np.maximum(x_lo, c_int + 1), x_lo)
            b_x = np.where(c_fin, np.minimum(x_hi, c_int + max_eye_back_px), x_hi)
        else:
            a_x = np.where(c_fin, np.maximum(x_lo, c_int - max_eye_back_px), x_lo)
            b_x = np.where(c_fin, np.minimum(x_hi, c_int - 1), x_hi)
        if box_x0 is not None and box_x1 is not None:
            a_x = np.maximum(a_x, box_x0)
            b_x = np.minimum(b_x, box_x1)
        xs_r = np.arange(OUT_W, dtype=np.int64)[None, :]
        roi[y0:y1, :] = (xs_r >= a_x[:, None]) & (xs_r < b_x[:, None])

    chroma = np.hypot(lab[..., 1], lab[..., 2])
    d_skin = np.linalg.norm(lab - skin_lab[None, None, :], axis=2)
    d_hair = np.linalg.norm(lab - hair_lab[None, None, :], axis=2)
    has_distinct_hair = float(np.linalg.norm(skin_lab - hair_lab)) > 12.0
    # Inside the already hair-stripped face aperture `ap`, DO NOT exclude `d_hair <= 20` so characters whose
    # iris color matches their hair color (red hair + red iris, black hair + black iris, etc.) keep their full iris!
    # Apply hair exclusion only on the outer boundary outside `ap`.
    if has_distinct_hair:
        non_hair_cond = ap | (d_hair > 22.0)
    else:
        non_hair_cond = np.ones_like(fg)
    # Exclude skin pixels (preserve dark lashes, chromatic iris, AND bright white sclera even on ultra-pale skin;
    # gate dark-skin sclera L* cleanly so neutral cheek shadows never leak into sclera!).
    skin_L = float(skin_lab[0])
    scl_L_min = max(58.0, skin_L - 2.0) if skin_L >= 55.0 else (skin_L + 10.0)
    d_skin_scl_ok = (d_skin > 5.0) | ((skin_L >= 90.0) & (lab[..., 0] >= 96.0) & (d_skin > 2.5))
    is_sclera = d_skin_scl_ok & (lab[..., 0] >= scl_L_min) & (chroma < 7.0)
    is_dark_or_iris = (
        ((d_skin > 11.0) & (chroma > 9.0))
        | ((d_skin > 14.0) & (lab[..., 0] < skin_L - 12.0))
        | ((d_skin > 16.0) & (np.abs(lab[..., 0] - skin_L) > 15.0))
    )
    # Restrict outer wing extension slightly beyond `ap` only if connected to the eye inside `ap`
    ap_d3 = _crop_morph(ap, lambda c: _dilate_k(c, 3), pad=3)
    cand = roi & fg & ap_d3 & non_hair_cond & (is_sclera | is_dark_or_iris)
    main = _crop_morph(cand, lambda c: largest_component(dilate1(c)) & c, pad=2)
    return _crop_morph(main, fill_internal_holes, pad=1) if np.any(main) else main


def measure_side_eye_depth_mm(prof_d, skin_lab, hair_lab, head_mm, y_bounds=None):
    """Measure horizontal Z-depth (mm) of the visible side-view eye in head_left / head_right."""
    mm_per_px = head_mm / HEAD_SPAN_PX
    eye_px = extract_side_eye_mask(prof_d, skin_lab, hair_lab, use_semantic_mask=True, y_bounds=y_bounds)
    xs = np.where(eye_px)[1]
    if len(xs) < 10:
        return 0.0
    depth_px = float(np.percentile(xs, 99) - np.percentile(xs, 1)) + 1.0
    return depth_px * mm_per_px


def _filter_runs_1d(arr, min_run=6, max_run=None):
    """Return 1D mask keeping only contiguous True runs of length within [min_run, max_run]."""
    if len(arr) < min_run or not np.any(arr):
        return np.zeros_like(arr, dtype=bool)
    p = np.concatenate(([False], arr, [False]))
    starts = np.where((~p[:-1]) & p[1:])[0]
    ends = np.where(p[:-1] & (~p[1:]))[0]
    out = np.zeros_like(arr, dtype=bool)
    for s, e in zip(starts.tolist(), ends.tolist()):
        w = e - s
        if w >= min_run and (max_run is None or w <= max_run):
            out[s:e] = True
    return out


def _scan_sclera_flanked_iris(
    L_img, skin_L, shared_open, ux0, ux1, cx_m, ren_int_g98=None,
    eye_boxes_aligned=None, lab_img=None, skin_lab=None,
):
    """Detect whether at least one eye in shared_open has a real sclera-flanked painted iris or pale-iris dark pupil."""
    if int(shared_open.sum()) < 60:
        return False

    non_skin_scl = None
    chroma_img = None
    skin_chroma = 0.0
    if lab_img is not None and skin_lab is not None:
        chroma_img = np.hypot(lab_img[..., 1], lab_img[..., 2])
        skin_chroma = float(np.hypot(skin_lab[1], skin_lab[2]))
        d_skin_img = np.linalg.norm(lab_img - skin_lab[None, None, :], axis=2)
        non_skin_scl = (d_skin_img > 4.5) | ((skin_chroma >= 7.0) & (chroma_img < max(4.0, skin_chroma - 3.0)))

    def _check_band(
        y0, y1, scl_thr, diff_thr, min_side_px, allow_pale_pupil=True,
        min_br_side=2, min_aspect=0.24, anchor_y_low_only=False, min_band_rows=10, min_band_px=160,
        scl_mask=None,
    ):
        if y1 <= y0:
            return False, 0, 0
        band_rows = 0
        band_px = 0
        max_side_px = 0
        y_box0 = y0 if anchor_y_low_only else min(y0, int(CROWN_Y_DST + 0.605 * HEAD_SPAN_PX))
        y_box1 = y1 if anchor_y_low_only else max(y1, int(CROWN_Y_DST + 0.72 * HEAD_SPAN_PX))
        h_box = y_box1 - y_box0
        if h_box <= 0:
            return False, 0, 0
        r_sub0, r_sub1 = y0 - y_box0, y1 - y_box0
        for hx0, hx1 in ((ux0, cx_m), (cx_m, ux1)):
            w_h = hx1 - hx0
            if w_h <= 10:
                continue
            rm_2d = shared_open[y_box0:y_box1, hx0:hx1]
            row_ok = rm_2d.sum(axis=1) >= 10
            if not np.any(row_ok):
                continue
            rL_2d = L_img[y_box0:y_box1, hx0:hx1]
            Lv_2d = np.where(rm_2d, rL_2d, -1e3)
            pm_2d = np.maximum.accumulate(Lv_2d, axis=1)
            sm_2d = np.maximum.accumulate(Lv_2d[:, ::-1], axis=1)[:, ::-1]
            br_2d = rm_2d & (rL_2d >= scl_thr)
            if scl_mask is not None:
                br_2d = br_2d & scl_mask[y_box0:y_box1, hx0:hx1]
            lc_br_2d = np.cumsum(br_2d, axis=1)
            rc_br_2d = np.cumsum(br_2d[:, ::-1], axis=1)[:, ::-1]
            flank_ok_2d = rm_2d & row_ok[:, None] & (lc_br_2d >= min_br_side) & (rc_br_2d >= min_br_side)
            min_lr_2d = np.minimum(pm_2d, sm_2d) - rL_2d
            fl_raw_2d = flank_ok_2d & (min_lr_2d >= diff_thr)

            fl_full = np.zeros((h_box, w_h), dtype=bool)
            for ri in np.flatnonzero(fl_raw_2d.sum(axis=1) >= 6).tolist():
                fl_keep = _filter_runs_1d(fl_raw_2d[ri], min_run=6)
                if np.any(fl_keep):
                    fl_full[ri] = fl_keep

            pupil_2d = np.zeros((h_box, w_h), dtype=bool)
            if allow_pale_pupil and r_sub1 > r_sub0:
                pfl_raw_2d = flank_ok_2d[r_sub0:r_sub1] & (min_lr_2d[r_sub0:r_sub1] >= 25.0)
                cand_p_rows = np.flatnonzero(pfl_raw_2d.sum(axis=1) >= 6)
                if len(cand_p_rows) > 0:
                    bright_sub = rm_2d[r_sub0:r_sub1] & (rL_2d[r_sub0:r_sub1] >= (scl_thr - 3.0))
                    br_cs = np.pad(np.cumsum(bright_sub, axis=1, dtype=np.int32), ((0, 0), (1, 0)), mode="constant")
                    for dr in cand_p_rows.tolist():
                        p_keep = _filter_runs_1d(pfl_raw_2d[dr], min_run=6, max_run=24)
                        if np.any(p_keep):
                            pp = np.concatenate(([False], p_keep, [False]))
                            ps = np.where((~pp[:-1]) & pp[1:])[0]
                            pe = np.where(pp[:-1] & (~pp[1:]))[0]
                            cs_row = br_cs[dr]
                            ri = r_sub0 + dr
                            for s, e in zip(ps.tolist(), pe.tolist()):
                                if int(cs_row[s] - cs_row[max(0, s - 28)]) >= 4 and int(cs_row[min(w_h, e + 28)] - cs_row[e]) >= 4:
                                    pupil_2d[ri, s:e] = True

            # Anchor full-eye bounding box over 0.605..0.72 H (or expanded eye_boxes_aligned / low_open)
            full_cols = fl_full.sum(axis=0) >= 7
            fl_full_filt = fl_full & full_cols[None, :]
            af_ys, af_xs = np.where(fl_full_filt)
            fl_2d = fl_full[r_sub0:r_sub1]
            valid_cols = fl_2d.sum(axis=0) >= 7
            fl_filt = fl_2d & valid_cols[None, :]
            s_rows = 0
            s_px = 0
            if len(af_ys) >= 24:
                ey0_a, ey1_a = int(af_ys.min()), int(af_ys.max())
                ex0_a, ex1_a = int(af_xs.min()), int(af_xs.max())
                eh_a, fw_a = ey1_a - ey0_a, ex1_a - ex0_a
                if eh_a >= 7 and fw_a >= 6:
                    cy1_a = min(ey1_a + 1, ey0_a + max(7, int(round(0.68 * eh_a)) + 1))
                    cx0_a = ex0_a + int(0.26 * fw_a)
                    cx1_a = ex1_a - int(0.26 * fw_a) + 1
                    sub_y0 = max(r_sub0, ey0_a)
                    sub_y1 = min(r_sub1, cy1_a)
                    if sub_y1 > sub_y0:
                        cbox = (
                            fl_full_filt[sub_y0:sub_y1, cx0_a:cx1_a]
                            if cx1_a > cx0_a else fl_full_filt[sub_y0:sub_y1, ex0_a:ex1_a + 1]
                        )
                        c_rows = int(np.sum(cbox.sum(axis=1) >= 4))
                        c_frac = float(cbox.mean()) if cbox.size else 0.0
                        if c_rows >= 6 and c_frac >= 0.12:
                            row_cnts = fl_filt.sum(axis=1)
                            valid_r = row_cnts >= 6
                            cand_rows = int(np.sum(valid_r))
                            cand_px = int(fl_filt[valid_r].sum()) if cand_rows > 0 else 0
                            med_w = float(np.median(row_cnts[valid_r])) if cand_rows > 0 else 0.0
                            min_rows_req = max(8, int(round(min_aspect * med_w)))
                            if cand_rows >= min_rows_req:
                                s_rows = cand_rows
                                s_px = cand_px
                                if s_px >= min_side_px:
                                    return True, s_rows, s_px
                    if allow_pale_pupil:
                        p_cols = pupil_2d.sum(axis=0) >= 6
                        p_filt = pupil_2d & p_cols[None, :]
                        p_box = (
                            p_filt[ey0_a:cy1_a, cx0_a:cx1_a]
                            if cx1_a > cx0_a else p_filt[ey0_a:cy1_a, ex0_a:ex1_a + 1]
                        )
                        p_rows = int(np.sum(p_box.sum(axis=1) >= 5))
                        p_px = int(p_box.sum())
                        if p_rows >= 6 and p_px >= 35:
                            return True, p_rows, p_px
            band_rows = max(band_rows, s_rows)
            band_px += s_px
            max_side_px = max(max_side_px, s_px)
        return (band_rows >= min_band_rows and band_px >= min_band_px and max_side_px >= min(80, min_side_px)), band_rows, band_px

    y_open0 = int(CROWN_Y_DST + 0.605 * HEAD_SPAN_PX)
    y_open1 = int(CROWN_Y_DST + 0.72 * HEAD_SPAN_PX)
    y_low0 = int(CROWN_Y_DST + 0.635 * HEAD_SPAN_PX)
    y_low1 = int(CROWN_Y_DST + 0.695 * HEAD_SPAN_PX)
    if eye_boxes_aligned:
        eb_y0 = max(0, int(min(b[1] for b in eye_boxes_aligned)))
        eb_y1 = min(OUT_H, int(max(b[3] for b in eye_boxes_aligned)) + 2)
        y_open0 = min(y_open0, eb_y0)
        y_open1 = max(y_open1, eb_y1)
        y_low0 = min(y_low0, eb_y0)
        y_low1 = max(y_low1, eb_y1)

    main_scl_mask = None
    if skin_L >= 85.0 and chroma_img is not None and non_skin_scl is not None and (skin_L >= 87.0 or skin_chroma >= 7.0):
        scl_thr = min(88.0, skin_L - 1.5)
        main_scl_mask = (chroma_img < 9.0) & non_skin_scl
    elif skin_L >= 63.0:
        scl_thr = min(93.0, skin_L + 2.0)
    else:
        eye_p80 = float(np.percentile(L_img[shared_open], 80))
        scl_thr = min(93.0, max(skin_L + 5.0, eye_p80 - 12.0))
    ok_main, fl_rows, _ = _check_band(
        y_open0, y_open1, scl_thr, 12.0, min_side_px=100, allow_pale_pupil=True,
        min_br_side=2, min_aspect=0.24, min_band_px=160, scl_mask=main_scl_mask,
    )
    if ok_main:
        return True

    if ren_int_g98 is not None and fl_rows >= 8 and ren_int_g98 >= 4.0:
        mid_frac = float(np.mean((L_img[shared_open] >= 28.0) & (L_img[shared_open] <= 72.0)))
        if mid_frac >= 0.12:
            return True

    # Only run dim-sclera (< skin_L) fallback when bright sclera (> scl_thr) is absent next to dark eye pixels;
    # prevents Stage-3 clayTintMats (solid bright #dce3ee eyeball + #22252b lash) from using surrounding skin as fake sclera.
    dark_in_open = shared_open & (L_img < (skin_L - 12.0))
    near_dark = _crop_morph(dark_in_open, lambda c: _dilate_k(c, 3), pad=3)
    bright_scl_mask = shared_open & (L_img >= scl_thr) & near_dark
    if main_scl_mask is not None:
        bright_scl_mask = bright_scl_mask & main_scl_mask
    bright_scl_near_dark = int(np.sum(bright_scl_mask))
    if bright_scl_near_dark < 35:
        low_open = shared_open.copy()
        low_open[:y_low0, :] = False
        low_open[y_low1:, :] = False
        if int(low_open.sum()) >= 60:
            low_scl_thr = max(25.0, min(93.0, skin_L - 5.0))
            ok_low, _, _ = _check_band(
                y_low0, y_low1, low_scl_thr, 16.0, min_side_px=90, allow_pale_pupil=False,
                min_br_side=4, min_aspect=0.45, anchor_y_low_only=True, min_band_rows=8, min_band_px=140,
                scl_mask=non_skin_scl,
            )
            if ok_low:
                return True
    return False


def _ref_has_open_iris(ref_d, ref_lab, shared_open, ux0, ux1, cx_m):
    """Check whether a monochrome reference actually displays a visible sclera-flanked open iris."""
    return _scan_sclera_flanked_iris(
        ref_lab[..., 0], float(ref_d["skin_lab"][0]), shared_open, ux0, ux1, cx_m,
        ren_int_g98=None, eye_boxes_aligned=ref_d.get("eye_boxes_aligned"),
        lab_img=ref_lab, skin_lab=ref_d.get("skin_lab"),
    )


def _has_painted_monochrome_iris(
    ren_d, ren_lab, ma, open_roi, shared_open, ux0, ux1, ren_int_g98, eye_boxes_aligned=None,
):
    """Distinguish real B&W/monochrome painted irises from Stage-3 clayTintMats (solid #dce3ee eyeball + #22252b lash)."""
    ren_L = ren_lab[..., 0]
    ren_mask = ren_d.get("mask")
    cx_m = OUT_W // 2
    if ren_mask is not None and _is_colored_semantic_mask(ren_mask):
        blue_open = open_roi & ren_d["fg"] & (ren_mask[..., 2] > 130) & (ren_mask[..., 0] < 110) & (ren_mask[..., 1] < 140)
        if int(blue_open.sum()) >= 60:
            side_ok = []
            for hm in (np.arange(OUT_W)[None, :] < cx_m, np.arange(OUT_W)[None, :] >= cx_m):
                em = blue_open & hm
                if int(em.sum()) >= 25:
                    # Isolate eyeball component from any disconnected low brow dipping into open_roi
                    scl_L_init = float(np.percentile(ren_L[em], 95))
                    bright_seeds = np.argwhere(em & (ren_L >= max(45.0, scl_L_init - 14.0)))
                    if len(bright_seeds) >= 8:
                        em_scl = flood_from_seeds(em, bright_seeds)
                        em = largest_component(em_scl) if int(em_scl.sum()) >= 25 else largest_component(em)
                    else:
                        em = largest_component(em)
                eys, exs = np.where(em)
                if len(eys) >= 25:
                    y0_e, y1_e = int(eys.min()), int(eys.max())
                    x0_e, x1_e = int(exs.min()), int(exs.max())
                    eh, ew = y1_e - y0_e, x1_e - x0_e
                    if eh >= 6 and ew >= 6:
                        scl_L = float(np.percentile(ren_L[em], 95))
                        core = em.copy()
                        core[:y0_e + int(0.38 * eh), :] = False
                        core[y0_e + int(0.74 * eh) + 1:, :] = False
                        core[:, :x0_e + int(0.26 * ew)] = False
                        core[:, x1_e - int(0.26 * ew) + 1:] = False
                        core_int = core & erode1(em)
                        region = core_int if int(core_int.sum()) >= 12 else core
                        has_iris = False
                        if int(region.sum()) >= 12:
                            has_iris = float(np.mean(ren_L[region] < (scl_L - 12.0))) >= 0.12
                        if not has_iris:
                            pbox = em.copy()
                            pbox[:y0_e + int(0.42 * eh), :] = False
                            pbox[y0_e + int(0.70 * eh) + 1:, :] = False
                            pbox[:, :x0_e + int(0.32 * ew)] = False
                            pbox[:, x0_e + int(0.68 * ew) + 1:] = False
                            pbox_int = pbox & erode1(em)
                            preg = pbox_int if int(pbox_int.sum()) >= 10 else pbox
                            if int(preg.sum()) >= 10:
                                dark_p = ren_L[preg] < (scl_L - 25.0)
                                if int(dark_p.sum()) >= 4 and float(np.mean(dark_p)) >= 0.12:
                                    has_iris = True
                        side_ok.append(has_iris)
            if side_ok:
                return any(side_ok)

    if int(shared_open.sum()) >= 60:
        eboxes = eye_boxes_aligned if eye_boxes_aligned is not None else ren_d.get("eye_boxes_aligned")
        return _scan_sclera_flanked_iris(
            ren_L, float(ren_d["skin_lab"][0]), shared_open, ux0, ux1, cx_m,
            ren_int_g98=ren_int_g98, eye_boxes_aligned=eboxes,
            lab_img=ren_lab, skin_lab=ren_d.get("skin_lab"),
        )

    return ren_int_g98 >= 4.0
