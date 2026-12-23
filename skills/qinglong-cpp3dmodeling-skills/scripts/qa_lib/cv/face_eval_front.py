"""Front-view face interior, bangs/forehead, jaw/cheek contour, eye/iris, and clay-eye evaluation."""

import numpy as np

from .image_ops import (
    dilate1,
    erode1,
    fill_internal_holes,
    flood_from_seeds,
    keep_significant_components,
    label_components,
    largest_component,
    row_bounds_vectorized,
    sobel_grad,
)
from .face_anchors import (
    CHIN_Y_DST,
    CROWN_Y_DST,
    HEAD_SPAN_PX,
    OUT_H,
    OUT_W,
    _W_LAB,
    _get_lab,
    _is_colored_semantic_mask,
    evaluate_headwear_coverage,
)
from .face_align import (
    _crop_morph,
    _dilate_k,
    _has_painted_monochrome_iris,
    _ref_has_open_iris,
    _resample_front_aligned,
    calc_iou,
    save_triptych_diff,
)


def evaluate_front(ref_d, ren_d, head_height_mm, out_diff=None, allow_clay=False, out_aligned=None, strict_pixel_gates=False):
    # Prevent asymmetric crown cropping when one or both sides trimmed headwear at different heights,
    # honoring authoritative crown_xy / semantic-mask anchors on ref via (eye_y, chin_y) or facial-aperture alignment.
    ref_auth = bool(ref_d.get("crown_y_anchored") or ref_d.get("used_semantic_mask"))
    ren_auth = bool(ren_d.get("crown_y_anchored") or ren_d.get("used_semantic_mask"))
    if ren_d.get("trimmed_hw") and not ref_d.get("trimmed_hw") and ren_d.get("_raw_pack") and not ren_auth:
        rp = dict(ren_d["_raw_pack"])
        rp["trimmed_hw"] = False
        rp["crown_y_anchored"] = False
        c_nt = rp["crown_no_trim_raw"]
        s_nt = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - c_nt)
        ren_d = _resample_front_aligned(rp, c_nt, s_nt, y_dst=CROWN_Y_DST)
    elif ref_d.get("trimmed_hw") and not ren_d.get("trimmed_hw") and ref_d.get("_raw_pack"):
        aligned_via_eye = False
        if ref_auth and ren_d.get("_raw_pack") and ref_d.get("eye_y_measured") and ren_d.get("eye_y_measured"):
            rp = dict(ren_d["_raw_pack"])
            ren_span = rp["chin_raw"] - rp["eye_y_raw"]
            dst_span = CHIN_Y_DST - ref_d["eye_y"]
            base_scale = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - rp["crown_no_trim_raw"])
            if ren_span > 20.0 and dst_span > 20.0:
                cand_scale = dst_span / ren_span
                if 0.65 <= (cand_scale / max(base_scale, 1e-6)) <= 2.20:
                    rp["trimmed_hw"] = True
                    ren_d = _resample_front_aligned(rp, rp["eye_y_raw"], cand_scale, y_dst=ref_d["eye_y"])
                    aligned_via_eye = True
        if not aligned_via_eye and ref_auth and ren_d.get("_raw_pack"):
            # Fallback when eyes are closed/occluded: align ren facial-aperture span to ref aperture span
            ref_ap_ys = np.where(ref_d["aperture"])[0]
            rp = dict(ren_d["_raw_pack"])
            ren_ap_y0 = rp.get("ap_top_raw")
            if ren_ap_y0 is None:
                raw_ap = rp.get("aperture_raw")
                ren_ap_ys = np.where(raw_ap)[0] if raw_ap is not None else np.array([], dtype=np.int64)
                if len(ren_ap_ys) >= 20:
                    ren_ap_y0 = float(ren_ap_ys.min())
            if len(ref_ap_ys) >= 20 and ren_ap_y0 is not None:
                ref_ap_y0 = float(ref_ap_ys.min())
                ren_ap_y0 = float(ren_ap_y0)
                ren_span = rp["chin_raw"] - ren_ap_y0
                dst_span = CHIN_Y_DST - ref_ap_y0
                base_scale = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - rp["crown_no_trim_raw"])
                if ren_span > 20.0 and dst_span > 20.0:
                    cand_scale = dst_span / ren_span
                    if 0.65 <= (cand_scale / max(base_scale, 1e-6)) <= 2.20:
                        rp["trimmed_hw"] = True
                        ren_d = _resample_front_aligned(rp, ren_ap_y0, cand_scale, y_dst=ref_ap_y0)
                        aligned_via_eye = True
        if not aligned_via_eye and not ref_d.get("crown_y_anchored"):
            rp = dict(ref_d["_raw_pack"])
            rp["trimmed_hw"] = False
            rp["crown_y_anchored"] = False
            c_nt = rp["crown_no_trim_raw"]
            s_nt = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - c_nt)
            ref_d = _resample_front_aligned(rp, c_nt, s_nt, y_dst=CROWN_Y_DST)
    # Reconcile dual-side headwear trims (different brim heights) or top-covering headwear via measured (eye_y, chin_y)
    if (
        (ref_d.get("trimmed_hw") or ren_d.get("trimmed_hw") or ren_d.get("hw_covers_top") or ref_d.get("hw_covers_top"))
        and ref_d.get("eye_y_measured")
        and ren_d.get("eye_y_measured")
        and ren_d.get("_raw_pack")
    ):
        both_trimmed = bool(ref_d.get("trimmed_hw") and ren_d.get("trimmed_hw"))
        eye_dy = abs(ren_d.get("eye_y", 0.0) - ref_d.get("eye_y", 0.0))
        if both_trimmed and 8.0 < eye_dy <= 96.0:
            rp = dict(ren_d["_raw_pack"])
            ren_span = rp["chin_raw"] - rp["eye_y_raw"]
            dst_span = CHIN_Y_DST - ref_d["eye_y"]
            base_scale = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - rp["crown_no_trim_raw"])
            if ren_span > 20.0 and dst_span > 20.0:
                cand_scale = dst_span / ren_span
                if 0.65 <= (cand_scale / max(base_scale, 1e-6)) <= 2.00:
                    ren_d = _resample_front_aligned(rp, rp["eye_y_raw"], cand_scale, y_dst=ref_d["eye_y"])
        elif (not ref_d.get("trimmed_hw")) and (ref_d.get("hw_covers_top") or ren_d.get("trimmed_hw")) and 16.0 < eye_dy <= 48.0:
            rp = ren_d["_raw_pack"]
            ref_eye_y = ref_d["eye_y"]
            clamped_eye_y = ren_d["eye_y"] + float(np.clip(ref_eye_y - ren_d["eye_y"], -28.0, 28.0))
            ren_span = rp["chin_raw"] - rp["eye_y_raw"]
            dst_span = CHIN_Y_DST - clamped_eye_y
            base_scale = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - rp["crown_no_trim_raw"])
            if ren_span > 20.0 and dst_span > 20.0:
                cand_scale = dst_span / ren_span
                if 0.85 <= (cand_scale / max(base_scale, 1e-6)) <= 1.18:
                    ren_d = _resample_front_aligned(rp, rp["eye_y_raw"], cand_scale, y_dst=clamped_eye_y)

    if isinstance(out_aligned, dict):
        out_aligned["ref"] = ref_d
        out_aligned["ren"] = ren_d

    mm_per_px = head_height_mm / HEAD_SPAN_PX
    ra, ma = ref_d["aperture"], ren_d["aperture"]
    ap_iou = calc_iou(ra, ma)

    union_xs = np.where(ra | ma)[1]
    ux0 = max(0, int(union_xs.min()) - 6) if len(union_xs) else 150
    ux1 = min(OUT_W, int(union_xs.max()) + 6) if len(union_xs) else 362
    bang_zone = np.zeros((OUT_H, OUT_W), dtype=bool)
    bang_zone[int(CROWN_Y_DST + 0.28 * HEAD_SPAN_PX):int(CROWN_Y_DST + 0.72 * HEAD_SPAN_PX), ux0:ux1] = True
    bang_iou = calc_iou(ra & bang_zone, ma & bang_zone)

    # Lower Jaw & Cheek Skin Contour Error (0.72 .. 0.99 of crown-to-chin)
    r_has, r_xmin, r_xmax, r_cnt = row_bounds_vectorized(ra)
    m_has, m_xmin, m_xmax, m_cnt = row_bounds_vectorized(ma)
    jy0 = int(CROWN_Y_DST + 0.72 * HEAD_SPAN_PX)
    jy1 = int(CHIN_Y_DST) - 2
    j_ok = (r_cnt[jy0:jy1] >= 4) & (m_cnt[jy0:jy1] >= 4)
    if np.any(j_ok):
        rx0_j = r_xmin[jy0:jy1][j_ok].astype(np.float64)
        rx1_j = r_xmax[jy0:jy1][j_ok].astype(np.float64)
        mx0_j = m_xmin[jy0:jy1][j_ok].astype(np.float64)
        mx1_j = m_xmax[jy0:jy1][j_ok].astype(np.float64)
        jaw_errs = 0.5 * (np.abs(mx0_j - rx0_j) + np.abs(mx1_j - rx1_j)) * mm_per_px
        jaw_mean_mm = float(np.mean(jaw_errs))
        jaw_p95_mm = float(np.percentile(jaw_errs, 95))
        jaw_max_mm = float(np.max(jaw_errs))
        rw_j = rx1_j - rx0_j
        w_ok = rw_j > 20.0
        jaw_width_ratio = float(np.median((mx1_j[w_ok] - mx0_j[w_ok]) / rw_j[w_ok])) if np.any(w_ok) else 1.0
    else:
        jaw_mean_mm = jaw_p95_mm = jaw_max_mm = 99.0
        jaw_width_ratio = 1.0

    eboxes = ref_d.get("eye_boxes_aligned") or []
    ey_lo = int(CROWN_Y_DST + 0.56 * HEAD_SPAN_PX)
    ey_hi = int(CROWN_Y_DST + 0.72 * HEAD_SPAN_PX)
    oy_lo = int(CROWN_Y_DST + 0.605 * HEAD_SPAN_PX)
    oy_hi = int(CROWN_Y_DST + 0.72 * HEAD_SPAN_PX)
    if eboxes:
        eb_y0 = int(min(b[1] for b in eboxes))
        eb_y1 = int(max(b[3] for b in eboxes))
        ey_lo = min(ey_lo, max(0, eb_y0 - 4))
        ey_hi = max(ey_hi, min(OUT_H, eb_y1 + 4))
        oy_lo = min(oy_lo, max(0, eb_y0))
        oy_hi = max(oy_hi, min(OUT_H, eb_y1 + 2))
    eye_roi = np.zeros((OUT_H, OUT_W), dtype=bool)
    eye_roi[ey_lo:ey_hi, ux0:ux1] = True
    open_roi = np.zeros((OUT_H, OUT_W), dtype=bool)
    open_roi[oy_lo:oy_hi, ux0:ux1] = True
    shared_eye = eye_roi & ra & ma
    shared_open = open_roi & ra & ma

    ref_lab = _get_lab(ref_d)
    ren_lab = _get_lab(ren_d)

    # Distinguish clay vs textured renders using CIELAB chroma (sees green/magenta too, not just R-B)
    ref_c_arr = np.hypot(ref_lab[ra, 1], ref_lab[ra, 2]) if ra.any() else np.zeros(1, dtype=np.float32)
    ren_c_arr = np.hypot(ren_lab[ma, 1], ren_lab[ma, 2]) if ma.any() else np.zeros(1, dtype=np.float32)
    ref_ab_std = float(np.hypot(np.std(ref_lab[ra, 1]), np.std(ref_lab[ra, 2]))) if ra.any() else 0.0
    ren_ab_std = float(np.hypot(np.std(ren_lab[ma, 1]), np.std(ren_lab[ma, 2]))) if ma.any() else 0.0
    ref_c90 = float(np.percentile(ref_c_arr, 90))
    ren_c90 = float(np.percentile(ren_c_arr, 90))
    eye_dr_ref = 0.0
    eye_dr_ren = 0.0
    if shared_eye.sum() > 50:
        ref_eye_Ls_tmp = ref_lab[shared_eye, 0]
        ren_eye_Ls_tmp = ren_lab[shared_eye, 0]
        eye_dr_ref = float(np.percentile(ref_eye_Ls_tmp, 99) - np.percentile(ref_eye_Ls_tmp, 2))
        eye_dr_ren = float(np.percentile(ren_eye_Ls_tmp, 99) - np.percentile(ren_eye_Ls_tmp, 2))

    if allow_clay:
        is_textured = False
    elif ref_ab_std >= 4.0:
        # Truly multi-hued chromatic reference: render must show chromatic variation
        has_ren_chroma = (ren_ab_std >= 2.5) and ((ren_ab_std / max(ref_ab_std, 1e-4)) >= 0.25)
        is_textured = has_ren_chroma or (ren_c90 >= 8.0 and eye_dr_ren > 22.0 and ren_ab_std >= 1.5)
    else:
        # Monochrome / single-tint (e.g. warm/cream-tinted) / soft B&W reference:
        # Must reject BOTH flat grey clay (even against low-contrast or misaligned refs) AND Stage-3 clayTintMats
        # (solid #dce3ee eyeball + #22252b lash/brow with no painted iris), while keeping crisp/soft B&W and
        # bangs-occluded monochrome renders passing.
        ren_Ls_all = ren_lab[ma, 0] if ma.any() else np.zeros(1, dtype=np.float32)
        ren_face_dr = float(np.percentile(ren_Ls_all, 99) - np.percentile(ren_Ls_all, 2)) if len(ren_Ls_all) > 20 else 0.0
        ren_face_dr_p1 = float(np.percentile(ren_Ls_all, 99) - np.percentile(ren_Ls_all, 1)) if len(ren_Ls_all) > 20 else 0.0
        ma_int = erode1(erode1(ma))
        if int(ma_int.sum()) > 50:
            my_i, mx_i = np.where(ma_int)
            gy0, gy1 = max(0, int(my_i.min()) - 1), min(OUT_H, int(my_i.max()) + 2)
            gx0, gx1 = max(0, int(mx_i.min()) - 1), min(OUT_W, int(mx_i.max()) + 2)
            ren_int_g98 = float(np.percentile(sobel_grad(ren_lab[gy0:gy1, gx0:gx1, 0])[ma_int[gy0:gy1, gx0:gx1]], 98))
        else:
            ren_int_g98 = 0.0

        if (ren_ab_std >= 2.5) or (ren_c90 >= 8.0 and ren_ab_std >= 1.8 and ren_face_dr >= 14.0):
            is_textured = True
        elif shared_eye.sum() <= 50:
            is_textured = (ren_int_g98 >= 4.0) and ((ren_face_dr >= 14.0) or (ren_face_dr_p1 >= 18.0))
            if is_textured and int((eye_roi & ra).sum()) > 50:
                ref_eye_only_L = ref_lab[eye_roi & ra, 0]
                if float(np.percentile(ref_eye_only_L, 99) - np.percentile(ref_eye_only_L, 2)) > 22.0 and ren_face_dr < 24.0:
                    is_textured = False
        elif (eye_dr_ren < 10.0) or (eye_dr_ref > 14.0 and eye_dr_ren < max(12.0, eye_dr_ref * 0.45)):
            is_textured = False
        else:
            cx_m = OUT_W // 2
            if not _ref_has_open_iris(ref_d, ref_lab, shared_open, ux0, ux1, cx_m):
                is_textured = (ren_int_g98 >= 4.0) and (eye_dr_ren >= max(10.0, eye_dr_ref * 0.45))
            else:
                is_textured = _has_painted_monochrome_iris(
                    ren_d, ren_lab, ma, open_roi, shared_open, ux0, ux1, ren_int_g98, eye_boxes_aligned=eboxes,
                )

    eye_ncc = None
    eye_contrast_ratio = None
    eye_feat_iou = None
    iris_iou = None
    iris_lab_de = None
    iris_pattern_ncc = None
    iris_vergence_error = None
    catchlight_drift_px = None
    _catchlight_max_ratio = None
    _catchlight_missing = False
    upper_lash_iou = None
    upper_lash_area_ratio = None
    upper_lash_wing_dy_mm = None
    eye_aspect_ratio = None

    if shared_eye.sum() > 200:
        a_f = ref_d["feat_map"][shared_eye]
        b_f = ren_d["feat_map"][shared_eye]
        if a_f.std() > 1e-3 and b_f.std() > 1e-3:
            eye_ncc = round(float(np.corrcoef(a_f, b_f)[0, 1]), 4)
        ref_eye_Ls = ref_lab[shared_eye, 0]
        ren_eye_Ls = ren_lab[shared_eye, 0]
        if len(ref_eye_Ls) > 50 and len(ren_eye_Ls) > 50:
            ref_dr = max(12.0, float(np.percentile(ref_eye_Ls, 99) - np.percentile(ref_eye_Ls, 2)))
            ren_dr = float(np.percentile(ren_eye_Ls, 99) - np.percentile(ren_eye_Ls, 2))
            eye_contrast_ratio = round(ren_dr / ref_dr, 3)

        if is_textured and shared_open.sum() > 120:
            ref_skin_L = float(ref_d["skin_lab"][0])
            ren_skin_L = float(ren_d["skin_lab"][0])
            # Adapt skin-distance cutoff for dark skin tones so brown/amber irises (dE ~ 13-17) aren't erased
            ef_thr_ref = 12.0 if ref_skin_L < 50.0 else 18.0
            ef_thr_ren = 12.0 if ren_skin_L < 50.0 else 18.0
            ry0_e = max(0, min(ey_lo, oy_lo))
            ry1_e = min(OUT_H, max(ey_hi, oy_hi))
            rx0_e = max(0, ux0)
            rx1_e = min(OUT_W, ux1)
            d_skin_ref = np.zeros((OUT_H, OUT_W), dtype=np.float32)
            d_skin_ren = np.zeros((OUT_H, OUT_W), dtype=np.float32)
            if ry1_e > ry0_e and rx1_e > rx0_e:
                d_skin_ref[ry0_e:ry1_e, rx0_e:rx1_e] = np.linalg.norm(
                    ref_lab[ry0_e:ry1_e, rx0_e:rx1_e] - ref_d["skin_lab"][None, None, :], axis=2
                )
                d_skin_ren[ry0_e:ry1_e, rx0_e:rx1_e] = np.linalg.norm(
                    ren_lab[ry0_e:ry1_e, rx0_e:rx1_e] - ren_d["skin_lab"][None, None, :], axis=2
                )
            ref_ef = (d_skin_ref > ef_thr_ref) & shared_open
            ren_ef = (d_skin_ren > ef_thr_ren) & shared_open
            if ref_ef.sum() >= 60:
                eye_feat_iou = round(calc_iou(ref_ef, ren_ef), 4)

            if ref_skin_L < 63.0:
                bright_ref = shared_open & (ref_lab[..., 0] > ref_skin_L + 5.0)
                ref_scl_est = (
                    float(np.percentile(ref_lab[bright_ref, 0], 65))
                    if int(bright_ref.sum()) >= 30
                    else float(np.percentile(ref_lab[shared_open, 0], 80))
                )
            else:
                ref_scl_est = float(np.percentile(ref_lab[shared_open, 0], 95))
            if ren_skin_L < 63.0:
                bright_ren = shared_open & (ren_lab[..., 0] > ren_skin_L + 5.0)
                ren_scl_est = (
                    float(np.percentile(ren_lab[bright_ren, 0], 65))
                    if int(bright_ren.sum()) >= 30
                    else float(np.percentile(ren_lab[shared_open, 0], 80))
                )
            else:
                ren_scl_est = float(np.percentile(ren_lab[shared_open, 0], 95))
            ref_not_sclera = ref_lab[..., 0] < min(90.0, ref_scl_est - 4.0)
            ren_not_sclera = ren_lab[..., 0] < min(90.0, ren_scl_est - 4.0)

            ref_ch = np.zeros((OUT_H, OUT_W), dtype=np.float32)
            ren_ch = np.zeros((OUT_H, OUT_W), dtype=np.float32)
            if ry1_e > ry0_e and rx1_e > rx0_e:
                ref_ch[ry0_e:ry1_e, rx0_e:rx1_e] = np.hypot(
                    ref_lab[ry0_e:ry1_e, rx0_e:rx1_e, 1], ref_lab[ry0_e:ry1_e, rx0_e:rx1_e, 2]
                )
                ren_ch[ry0_e:ry1_e, rx0_e:rx1_e] = np.hypot(
                    ren_lab[ry0_e:ry1_e, rx0_e:rx1_e, 1], ren_lab[ry0_e:ry1_e, rx0_e:rx1_e, 2]
                )
            ref_skin_ch = float(np.hypot(ref_d["skin_lab"][1], ref_d["skin_lab"][2]))
            ren_skin_ch = float(np.hypot(ren_d["skin_lab"][1], ren_d["skin_lab"][2]))
            # Exclude bright tinted sclera and dark-brown thin lash slivers when extracting chromatic iris
            ref_iris_ch = ref_ef & ref_not_sclera & (ref_ch > 12.0) & (ref_lab[..., 0] > 14.0)
            ren_iris_ch = ren_ef & ren_not_sclera & (ren_ch > 12.0) & (ren_lab[..., 0] > 14.0)
            # Also check if an achromatic/dark iris has a solid non-sclera body
            ref_max_L = min(78.0, ref_scl_est - 10.0)
            ren_max_L = min(78.0, ren_scl_est - 10.0)
            ref_l_thr = 22.0 if ref_skin_L >= 55.0 else min(22.0, max(10.0, ref_skin_L * 0.30))
            ren_l_thr = 22.0 if ren_skin_L >= 55.0 else min(22.0, max(10.0, ren_skin_L * 0.30))
            ref_iris_lum = ref_ef & (ref_lab[..., 0] < ref_max_L) & (np.abs(ref_lab[..., 0] - ref_skin_L) > ref_l_thr)
            ren_iris_lum = ren_ef & (ren_lab[..., 0] < ren_max_L) & (np.abs(ren_lab[..., 0] - ren_skin_L) > ren_l_thr)
            # Evaluate chromatic vs luminance iris masks per left/right eye hemisphere independently
            # (handles heterochromia with one vivid + one pale/dark iris) and require vertical iris
            # height >= 6 px (measured continuously inside shared_eye so high-set irises aren't clipped
            # at oy_lo) or per-hemisphere sclera-flanked confirmation so closed-eye lashes do not
            # trigger false iris_iou failures.
            ref_ef_eye = (d_skin_ref > ef_thr_ref) & shared_eye
            ref_iris = np.zeros((OUT_H, OUT_W), dtype=bool)
            ren_iris = np.zeros((OUT_H, OUT_W), dtype=bool)
            ref_lash_excl_iris = np.zeros((OUT_H, OUT_W), dtype=bool)
            ren_lash_excl_iris = np.zeros((OUT_H, OUT_W), dtype=bool)

            def _union_dark_iris_core(s_ch, ef_m, not_scl, L_img, side_m_cur):
                """Union dark interior/pupil core (L<=18) connected to chromatic rim inside eye box below lash top."""
                if not np.any(s_ch):
                    return s_ch
                ch_ys, ch_xs = np.where(s_ch)
                cy0, cy1 = int(ch_ys.min()), int(ch_ys.max())
                cx0, cx1 = int(ch_xs.min()), int(ch_xs.max())
                side_scl = shared_open & side_m_cur & (~not_scl)
                if np.any(side_scl):
                    scl_y0 = int(np.where(side_scl)[0].min())
                    core_y0 = min(cy0, max(0, max(scl_y0, cy0 - max(4, cy1 - cy0 + 2))))
                else:
                    core_y0 = cy0
                core_box = np.zeros((OUT_H, OUT_W), dtype=bool)
                core_box[core_y0:cy1 + 1, max(0, cx0):min(OUT_W, cx1 + 1)] = True
                dark_cand = ef_m & not_scl & (L_img <= 18.0) & side_m_cur & core_box
                if not np.any(dark_cand):
                    return s_ch
                seeds_d = np.argwhere(_crop_morph(s_ch, dilate1, pad=1) & dark_cand)
                if len(seeds_d) == 0:
                    return s_ch
                return s_ch | flood_from_seeds(dark_cand, seeds_d)

            def _lum_iris_below_lash(s_lum, not_scl, side_m_cur, d_skin_cur, ch_cur, skin_ch_cur, skin_L_cur, anchor_mask=None):
                """Return luminance-only iris mask restricted strictly below the upper lash arch."""
                if not np.any(s_lum):
                    return s_lum
                if skin_L_cur >= 85.0:
                    non_skin_scl = (d_skin_cur > 4.5) & (ch_cur < 9.0)
                else:
                    non_skin_scl = (d_skin_cur > 4.5) | ((skin_ch_cur >= 7.0) & (ch_cur < max(4.0, skin_ch_cur - 3.0)))
                side_scl = shared_open & side_m_cur & (~not_scl) & non_skin_scl
                if np.any(side_scl):
                    y_cut = int(np.where(side_scl)[0].min())
                elif anchor_mask is not None and np.any(anchor_mask):
                    y_cut = int(np.where(anchor_mask)[0].min())
                else:
                    lys = np.where(s_lum)[0]
                    ly_min, ly_max = int(lys.min()), int(lys.max())
                    y_cut = ly_min + max(3, int(0.28 * (ly_max - ly_min + 1)))
                out_l = s_lum.copy()
                if y_cut > 0:
                    out_l[:y_cut, :] = False
                return out_l

            x_grid_i = np.arange(OUT_W)[None, :]
            for side_m in (x_grid_i < OUT_W // 2, x_grid_i >= OUT_W // 2):
                s_ref_ch = ref_iris_ch & side_m
                s_ren_ch = ren_iris_ch & side_m
                s_ref_lum = ref_iris_lum & side_m
                s_ren_lum = ren_iris_lum & side_m
                s_ref_ch_base = s_ref_ch
                s_ren_ch_base = s_ren_ch
                used_lum = False
                ren_used_lum = False
                if int(s_ref_ch.sum()) >= 15:
                    s_ref_ch_med = float(np.median(ref_ch[s_ref_ch]))
                    # Apply soft pastel chroma threshold (C*>7.5) SYMMETRICALLY to both ref and render
                    # so pastel gradient irises never inflate one mask 3-5x larger than the other.
                    if int(s_ren_ch.sum()) < max(8, int(0.30 * int(s_ref_ch.sum()))) and s_ref_ch_med < 22.0:
                        s_ren_soft = ren_ef & ren_not_sclera & (ren_ch > 7.5) & (ren_lab[..., 0] > 14.0) & side_m
                        s_ref_soft = ref_ef & ref_not_sclera & (ref_ch > 7.5) & (ref_lab[..., 0] > 14.0) & side_m
                        if int(s_ren_soft.sum()) >= 8 and int(s_ref_soft.sum()) >= 15:
                            s_ref_ch_base, s_ren_ch_base = s_ref_soft, s_ren_soft
                            s_ref_i = _union_dark_iris_core(s_ref_soft, ref_ef, ref_not_sclera, ref_lab[..., 0], side_m)
                            s_ren_i = _union_dark_iris_core(s_ren_soft, ren_ef, ren_not_sclera, ren_lab[..., 0], side_m)
                            s_eye_dom = ref_ef_eye & ref_not_sclera & (ref_ch > 7.5) & (ref_lab[..., 0] > 14.0) & side_m
                        else:
                            if int(s_ref_lum.sum()) >= 15:
                                s_ref_i = s_ref_lum
                                s_eye_dom = ref_ef_eye & (ref_lab[..., 0] < ref_max_L) & (np.abs(ref_lab[..., 0] - ref_skin_L) > ref_l_thr) & side_m
                                used_lum = True
                            else:
                                s_ref_i = _union_dark_iris_core(s_ref_ch, ref_ef, ref_not_sclera, ref_lab[..., 0], side_m)
                                s_eye_dom = ref_ef_eye & ref_not_sclera & (ref_ch > 12.0) & (ref_lab[..., 0] > 14.0) & side_m
                            s_ren_i = s_ren_lum
                            ren_used_lum = True
                    else:
                        s_ref_i = _union_dark_iris_core(s_ref_ch, ref_ef, ref_not_sclera, ref_lab[..., 0], side_m)
                        s_ren_i = _union_dark_iris_core(s_ren_ch, ren_ef, ren_not_sclera, ren_lab[..., 0], side_m)
                        s_eye_dom = ref_ef_eye & ref_not_sclera & (ref_ch > 12.0) & (ref_lab[..., 0] > 14.0) & side_m
                elif int(s_ref_lum.sum()) >= 15:
                    s_ref_i, s_ren_i = s_ref_lum, s_ren_lum
                    s_eye_dom = ref_ef_eye & (ref_lab[..., 0] < ref_max_L) & (np.abs(ref_lab[..., 0] - ref_skin_L) > ref_l_thr) & side_m
                    used_lum = True
                    ren_used_lum = True
                elif ref_skin_L >= 82.0:
                    # Bright pale pastel iris fallback (C* in [7.5, 12], L=65..78) on pale skin inside sclera-flanked eye box
                    s_ref_p_base = (
                        (d_skin_ref > 12.0) & shared_open & ref_not_sclera
                        & (ref_ch >= 7.5) & (ref_lab[..., 0] > 14.0) & (ref_lab[..., 0] < ref_skin_L - 10.0) & side_m
                    )
                    if int(s_ref_p_base.sum()) < 15 or not _ref_has_open_iris(ref_d, ref_lab, shared_open & side_m, ux0, ux1, OUT_W // 2):
                        continue
                    s_ren_p_base = (
                        (d_skin_ren > 12.0) & shared_open & ren_not_sclera
                        & (ren_ch >= 7.5) & (ren_lab[..., 0] > 14.0) & (ren_lab[..., 0] < ren_skin_L - 10.0) & side_m
                    )
                    s_ref_scl_b = (shared_open & side_m) & (~ref_not_sclera)
                    if np.any(s_ref_scl_b):
                        sy_b, sx_b = np.where(s_ref_scl_b)
                        eb_m = np.zeros((OUT_H, OUT_W), dtype=bool)
                        eb_m[max(0, int(sy_b.min()) - 2):min(OUT_H, int(sy_b.max()) + 3),
                             max(0, int(sx_b.min()) - 2):min(OUT_W, int(sx_b.max()) + 3)] = True
                        s_ref_p_base = s_ref_p_base & eb_m
                        s_ren_p_base = s_ren_p_base & eb_m
                    if int(s_ref_p_base.sum()) < 15:
                        continue
                    s_ref_ch_base, s_ren_ch_base = s_ref_p_base, s_ren_p_base
                    s_ref_i = _union_dark_iris_core(s_ref_p_base, (d_skin_ref > 12.0) & shared_open, ref_not_sclera, ref_lab[..., 0], side_m)
                    s_ren_i = _union_dark_iris_core(s_ren_p_base, (d_skin_ren > 12.0) & shared_open, ren_not_sclera, ren_lab[..., 0], side_m)
                    s_eye_dom = (
                        (d_skin_ref > 12.0) & shared_eye & ref_not_sclera
                        & (ref_ch >= 7.5) & (ref_lab[..., 0] > 14.0) & (ref_lab[..., 0] < ref_skin_L - 10.0) & side_m
                    )
                else:
                    continue

                s_ext = flood_from_seeds(s_eye_dom | s_ref_i, np.argwhere(s_ref_i))
                s_main = largest_component(s_ext)
                s_ys, s_xs = np.where(s_main)
                s_vh = (int(s_ys.max()) - int(s_ys.min()) + 1) if len(s_ys) else 0
                s_vw = (int(s_xs.max()) - int(s_xs.min()) + 1) if len(s_xs) else 0
                s_col_h = int(s_main.sum(axis=0).max()) if len(s_ys) else 0
                # Require sclera-flanked open-iris confirmation whenever luminance-only fallback is used
                # (pitch-black curved/slanted closed-eye lashes!) or max column thickness < 10 px.
                if used_lum or s_vh < 6 or s_col_h < 10:
                    if not _ref_has_open_iris(ref_d, ref_lab, shared_open & side_m, ux0, ux1, OUT_W // 2):
                        continue
                    # Guard against dim-sclera fallback misfiring on curved/slanted closed-eye lashes surrounded
                    # only by skin (zero bright sclera next to s_main and thin/ribbon-like vertical thickness).
                    # On dark skin, use the 80th percentile instead of 95th so bright specular catchlights
                    # (>= 5%) do not inflate scl_thr_s above dim gray/blue sclera (L = 65..78).
                    ref_non_skin_scl = (d_skin_ref > 4.5) | ((ref_skin_ch >= 7.0) & (ref_ch < max(4.0, ref_skin_ch - 3.0)))
                    if ref_skin_L >= 85.0 and (ref_skin_L >= 87.0 or ref_skin_ch >= 7.0):
                        scl_thr_s = min(88.0, ref_skin_L - 1.5)
                        scl_cond_s = (ref_lab[..., 0] >= scl_thr_s) & (ref_ch < 9.0) & ref_non_skin_scl
                    elif ref_skin_L >= 63.0:
                        scl_thr_s = min(93.0, ref_skin_L + 2.0)
                        scl_cond_s = (ref_lab[..., 0] >= scl_thr_s) & ref_non_skin_scl
                    else:
                        ref_scl_p80 = float(np.percentile(ref_lab[shared_open, 0], 80))
                        scl_thr_s = min(93.0, max(ref_skin_L + 5.0, min(ref_scl_est, ref_scl_p80) - 12.0))
                        scl_cond_s = (ref_lab[..., 0] >= scl_thr_s) & ref_non_skin_scl
                    near_main = _crop_morph(s_main, lambda c: _dilate_k(c, 3), pad=3) & (shared_open & side_m) & (~s_main)
                    has_bright_scl = int(np.sum(near_main & scl_cond_s)) >= 12
                    if (not has_bright_scl) and (s_col_h < 10 or (s_col_h < 14 and s_vw > s_col_h * 2.6)):
                        continue
                ref_iris |= s_ref_i
                ren_iris |= s_ren_i
                ref_lash_excl_iris |= (
                    _lum_iris_below_lash(s_ref_i, ref_not_sclera, side_m, d_skin_ref, ref_ch, ref_skin_ch, ref_skin_L)
                    if used_lum
                    else (
                        s_ref_ch_base
                        | _lum_iris_below_lash(
                            s_ref_i & (~s_ref_ch_base), ref_not_sclera, side_m, d_skin_ref, ref_ch, ref_skin_ch, ref_skin_L,
                            anchor_mask=s_ref_ch_base,
                        )
                    )
                )
                ren_lash_excl_iris |= (
                    _lum_iris_below_lash(s_ren_i, ren_not_sclera, side_m, d_skin_ren, ren_ch, ren_skin_ch, ren_skin_L)
                    if ren_used_lum
                    else (
                        s_ren_ch_base
                        | _lum_iris_below_lash(
                            s_ren_i & (~s_ren_ch_base), ren_not_sclera, side_m, d_skin_ren, ren_ch, ren_skin_ch, ren_skin_L,
                            anchor_mask=s_ren_ch_base,
                        )
                    )
                )
            if int(ref_iris.sum()) >= 30:
                iu_ys, iu_xs = np.where(ref_iris | ren_iris)
                iy0 = max(0, int(iu_ys.min()) - 2)
                iy1 = min(OUT_H, int(iu_ys.max()) + 3)
                ix0 = max(0, int(iu_xs.min()) - 2)
                ix1 = min(OUT_W, int(iu_xs.max()) + 3)
                ref_ic = ref_iris[iy0:iy1, ix0:ix1]
                ren_ic = ren_iris[iy0:iy1, ix0:ix1]
                ch_i, cw_i = ref_ic.shape
                n_ref_i = int(ref_ic.sum())
                n_ren_i = int(ren_ic.sum())
                p_ren_im = np.pad(ren_ic, ((2, 2), (2, 2)), mode="constant", constant_values=False)
                inter0_i = int(np.sum(ref_ic & ren_ic))
                union0_i = n_ref_i + n_ren_i - inter0_i
                best_iiou = float(inter0_i) / float(union0_i) if union0_i > 0 else 1.0
                for dy in (-2, -1, 0, 1, 2):
                    y_st = 2 + dy
                    for dx in (-2, -1, 0, 1, 2):
                        if dy == 0 and dx == 0:
                            continue
                        x_st = 2 + dx
                        inter_i = int(np.sum(ref_ic & p_ren_im[y_st:y_st + ch_i, x_st:x_st + cw_i]))
                        union_i = n_ref_i + n_ren_i - inter_i
                        v_iou = float(inter_i) / float(union_i) if union_i > 0 else 1.0
                        if v_iou > best_iiou:
                            best_iiou = v_iou
                iris_iou = round(best_iiou, 4)

                # Studio exposure compensation + per-eye rigid (dy, dx) in [-2..2]x[-2..2] evaluation (no non-rigid warping)
                skin_shared = ref_d["skin"] & ren_d["skin"]
                if int(skin_shared.sum()) >= 200:
                    bias_L = float(np.clip(np.median(ref_lab[skin_shared, 0] - ren_lab[skin_shared, 0]), -10.0, 10.0))
                else:
                    bias_L = float(np.clip(np.median(ref_lab[shared_eye, 0] - ren_lab[shared_eye, 0]), -10.0, 10.0))

                eye_des = []
                eye_weights = []
                for side_m in (np.arange(OUT_W)[None, :] < OUT_W // 2, np.arange(OUT_W)[None, :] >= OUT_W // 2):
                    side_iris = ref_iris & side_m
                    side_n = int(side_iris.sum())
                    if side_n < 15:
                        continue
                    iys, ixs = np.where(side_iris)
                    by0 = max(0, int(iys.min()) - 2)
                    by1 = min(OUT_H, int(iys.max()) + 3)
                    bx0 = max(0, int(ixs.min()) - 2)
                    bx1 = min(OUT_W, int(ixs.max()) + 3)
                    ref_box = ref_lab[by0:by1, bx0:bx1]
                    ren_box = ren_lab[by0:by1, bx0:bx1].copy()
                    ren_box[..., 0] = np.clip(ren_box[..., 0] + bias_L, 0.0, 100.0)
                    bh, bw = ref_box.shape[:2]
                    p_ren = np.pad(ren_box, ((2, 2), (2, 2), (0, 0)), mode="edge")
                    mask_box = side_iris[by0:by1, bx0:bx1]
                    ref_masked = ref_box[mask_box]
                    best_side_de = 999.0
                    for dy in (-2, -1, 0, 1, 2):
                        for dx in (-2, -1, 0, 1, 2):
                            shifted = p_ren[2 + dy:2 + dy + bh, 2 + dx:2 + dx + bw]
                            de_mean = float(np.linalg.norm(shifted[mask_box] - ref_masked, axis=-1).mean())
                            if de_mean < best_side_de:
                                best_side_de = de_mean
                    eye_des.append(best_side_de)
                    eye_weights.append(float(side_n))
                if not eye_des:
                    iys, ixs = np.where(ref_iris)
                    by0, by1 = max(0, int(iys.min()) - 2), min(OUT_H, int(iys.max()) + 3)
                    bx0, bx1 = max(0, int(ixs.min()) - 2), min(OUT_W, int(ixs.max()) + 3)
                    ref_box = ref_lab[by0:by1, bx0:bx1]
                    ren_box = ren_lab[by0:by1, bx0:bx1].copy()
                    ren_box[..., 0] = np.clip(ren_box[..., 0] + bias_L, 0.0, 100.0)
                    bh, bw = ref_box.shape[:2]
                    p_ren = np.pad(ren_box, ((2, 2), (2, 2), (0, 0)), mode="edge")
                    mask_box = ref_iris[by0:by1, bx0:bx1]
                    ref_masked = ref_box[mask_box]
                    best_side_de = 999.0
                    for dy in (-2, -1, 0, 1, 2):
                        for dx in (-2, -1, 0, 1, 2):
                            shifted = p_ren[2 + dy:2 + dy + bh, 2 + dx:2 + dx + bw]
                            de_mean = float(np.linalg.norm(shifted[mask_box] - ref_masked, axis=-1).mean())
                            if de_mean < best_side_de:
                                best_side_de = de_mean
                    eye_des.append(best_side_de)
                    eye_weights.append(float(int(ref_iris.sum())))
                w_tot = sum(eye_weights)
                iris_lab_de = round(
                    float(sum(d * w for d, w in zip(eye_des, eye_weights)) / w_tot) if w_tot > 0.0 else float(np.mean(eye_des)),
                    1,
                )

                iris_u = ref_iris | ren_iris
                pat_nccs = []
                for side_m in (np.arange(OUT_W)[None, :] < OUT_W // 2, np.arange(OUT_W)[None, :] >= OUT_W // 2):
                    sm = iris_u & side_m
                    sy, sx = np.where(sm)
                    if len(sy) > 30:
                        py0, py1 = max(0, int(sy.min()) - 4), min(OUT_H, int(sy.max()) + 5)
                        px0, px1 = max(0, int(sx.min()) - 4), min(OUT_W, int(sx.max()) + 5)
                        box_m = shared_open[py0:py1, px0:px1]
                        if box_m.sum() > 40:
                            rl = ref_lab[py0:py1, px0:px1, 0][box_m]
                            ml = ren_lab[py0:py1, px0:px1, 0][box_m]
                            if rl.std() > 1.0 and ml.std() > 1.0:
                                pat_nccs.append(float(np.corrcoef(rl, ml)[0, 1]))
                if pat_nccs:
                    iris_pattern_ncc = round(float(np.mean(pat_nccs)), 4)

                # Anti-Strabismus (Iris_Gaze_Vergence) & Specular Catchlight Alignment (Catchlight_Center_Drift)
                if not allow_clay:
                    def _sclera_cond_for_img(img_lab_cur, img_ch_cur, d_sk_cur, sk_L_cur, sk_ch_cur, scl_est_cur):
                        if sk_L_cur >= 92.0 and sk_ch_cur < 4.0:
                            bright_white = (img_lab_cur[..., 0] >= min(98.5, sk_L_cur + 1.2)) & (img_ch_cur < 6.0)
                            distinct_cool = (d_sk_cur > 2.0) & (img_lab_cur[..., 0] >= min(95.0, sk_L_cur - 2.0)) & (img_ch_cur < 8.0)
                            return bright_white | distinct_cool
                        non_sk = (d_sk_cur > 4.5) | ((sk_ch_cur >= 7.0) & (img_ch_cur < max(4.0, sk_ch_cur - 3.0)))
                        if sk_L_cur >= 85.0 and (sk_L_cur >= 87.0 or sk_ch_cur >= 7.0):
                            thr_s = min(88.0, sk_L_cur - 1.5)
                            return (img_lab_cur[..., 0] >= thr_s) & (img_ch_cur < 9.0) & non_sk
                        if sk_L_cur >= 63.0:
                            thr_s = min(93.0, sk_L_cur + 2.0)
                            ch_cap = min(13.0, max(9.0, sk_ch_cur - 3.5)) if sk_ch_cur >= 7.0 else 11.0
                            return (img_lab_cur[..., 0] >= thr_s) & (img_ch_cur < ch_cap) & non_sk
                        scl_p80_c = float(np.percentile(img_lab_cur[shared_open, 0], 80))
                        thr_s = min(93.0, max(sk_L_cur + 5.0, min(scl_est_cur, scl_p80_c) - 12.0))
                        return (img_lab_cur[..., 0] >= thr_s) & (img_ch_cur < 15.0) & non_sk

                    ref_scl_full = _sclera_cond_for_img(ref_lab, ref_ch, d_skin_ref, ref_skin_L, ref_skin_ch, ref_scl_est)
                    ren_scl_full = _sclera_cond_for_img(ren_lab, ren_ch, d_skin_ren, ren_skin_L, ren_skin_ch, ren_scl_est)

                    ref_ef_eye_all = (d_skin_ref > ef_thr_ref) & shared_eye
                    ren_ef_eye_all = (d_skin_ren > ef_thr_ren) & shared_eye
                    ref_lash_thr_g = max(16.0, min(ref_skin_L - 14.0, 56.0)) if ref_skin_L >= 36.0 else max(16.0, min(ref_skin_L - 4.0, 22.0))
                    ren_lash_thr_g = max(16.0, min(ren_skin_L - 14.0, 56.0)) if ren_skin_L >= 36.0 else max(16.0, min(ren_skin_L - 4.0, 22.0))
                    ref_iris_eye_dom = ref_ef_eye_all & ref_not_sclera & ((ref_ch > 7.5) | (ref_lab[..., 0] >= ref_lash_thr_g))
                    ren_iris_eye_dom = ren_ef_eye_all & ren_not_sclera & ((ren_ch > 7.5) | (ren_lab[..., 0] >= ren_lash_thr_g))

                    def _clean_iris_disc(s_ir, eye_dom_cur):
                        raw_core = largest_component(s_ir)
                        if not np.any(raw_core):
                            return s_ir, None
                        rc_ys, rc_xs = np.where(raw_core)
                        col_gate = np.zeros((OUT_H, OUT_W), dtype=bool)
                        col_gate[:, int(rc_xs.min()):int(rc_xs.max()) + 1] = True
                        s_ext_g = flood_from_seeds((eye_dom_cur & col_gate) | s_ir, np.argwhere(s_ir))
                        core_c = largest_component(s_ext_g)
                        if not np.any(core_c):
                            return s_ir, None
                        c_ys, c_xs = np.where(core_c)
                        c_dim = max(8, int(c_ys.max() - c_ys.min() + 1), int(c_xs.max() - c_xs.min() + 1))
                        pad_c = max(3, int(round(0.30 * c_dim)))
                        near_box = np.zeros((OUT_H, OUT_W), dtype=bool)
                        near_box[
                            max(0, int(c_ys.min()) - pad_c):min(OUT_H, int(c_ys.max()) + pad_c + 1),
                            max(0, int(rc_xs.min()) - 2):min(OUT_W, int(rc_xs.max()) + 3),
                        ] = True
                        s_keep = s_ext_g & near_box
                        s_filled = _crop_morph(
                            s_keep,
                            lambda c: erode1(fill_internal_holes(_dilate_k(c, 1))),
                            pad=2,
                        ) | s_keep
                        f_ys, f_xs = np.where(s_filled)
                        if len(f_ys) < 15:
                            return s_keep, None
                        iy0_d, iy1_d = int(f_ys.min()), int(f_ys.max())
                        ix0_d, ix1_d = int(f_xs.min()), int(f_xs.max())
                        ih_d = iy1_d - iy0_d + 1
                        iw_d = ix1_d - ix0_d + 1
                        if ih_d < 6 or iw_d < 6:
                            return s_keep, None
                        return s_keep, (s_filled, iy0_d, iy1_d, ix0_d, ix1_d, ih_d, iw_d, float(np.mean(f_xs)))

                    def _measure_side_opening_u(disc_info, scl_mask, ef_mask, side_m_cur, img_lab_cur, lash_thr_g, min_ratio=1.04):
                        s_filled, iy0_d, iy1_d, ix0_d, ix1_d, ih_d, iw_d, cx_ir = disc_info
                        by0_o = min(iy1_d, iy0_d + int(round(0.22 * ih_d)))
                        bot_trim = max(1, ih_d // 10) if ih_d >= 10 else 0
                        by1_o = max(by0_o + 1, min(OUT_H, iy1_d + 1 - bot_trim))
                        wx0_o = max(0, ix0_d - max(10, int(round(1.8 * iw_d))))
                        wx1_o = min(OUT_W, ix1_d + max(10, int(round(1.8 * iw_d))) + 1)
                        if by1_o <= by0_o or wx1_o <= wx0_o + 4:
                            return None
                        # Constrain flood strictly inside iris vertical band [iy0_d, iy1_d] so lower-lid gaps never flood onto cheeks
                        ir_vband = s_filled[iy0_d:iy1_d + 1, wx0_o:wx1_o]
                        scl_vband = (scl_mask & shared_open & side_m_cur)[iy0_d:iy1_d + 1, wx0_o:wx1_o]
                        seeds_v = np.argwhere(_dilate_k(ir_vband, 2) & (ir_vband | scl_vband))
                        conn_v = flood_from_seeds(ir_vband | scl_vband, seeds_v) if len(seeds_v) > 0 else ir_vband
                        open_m = (ir_vband | conn_v)[(by0_o - iy0_d):(by1_o - iy0_d), :]
                        ox_rel = np.where(open_m)[1]
                        ox_min = min(float(ix0_d), float(wx0_o) + float(np.percentile(ox_rel, 2))) if len(ox_rel) >= 8 else float(ix0_d)
                        ox_max = max(float(ix1_d), float(wx0_o) + float(np.percentile(ox_rel, 98))) if len(ox_rel) >= 8 else float(ix1_d)
                        if (ox_max - ox_min) < max(8.0, min_ratio * float(iw_d)) and ef_mask is not None:
                            # Dim-sclera fallback: derive opening from this image's own eye-feature interior span,
                            # excluding dark eyelash ink and thin upper-outer lash wing tips via vertical thickness inside [iy0_d, iy1_d].
                            ef_vband = (
                                (ef_mask & side_m_cur)[iy0_d:iy1_d + 1, wx0_o:wx1_o]
                                & ((img_lab_cur[iy0_d:iy1_d + 1, wx0_o:wx1_o, 0] >= lash_thr_g) | ir_vband)
                            )
                            col_thick = ef_vband.sum(axis=0) >= max(3, int(round(0.30 * ih_d)))
                            by0_ef = min(iy1_d, iy0_d + int(round(0.32 * ih_d)))
                            by1_ef = max(by0_ef + 1, by1_o)
                            ir_ef = s_filled[by0_ef:by1_ef, wx0_o:wx1_o]
                            cand_ef = ef_vband[(by0_ef - iy0_d):(by1_ef - iy0_d), :] & col_thick[None, :]
                            seeds_ef = np.argwhere(_dilate_k(ir_ef, 2) & (ir_ef | cand_ef))
                            conn_ef = flood_from_seeds(ir_ef | cand_ef, seeds_ef) if len(seeds_ef) > 0 else ir_ef
                            ef_rel = np.where(ir_ef | conn_ef)[1]
                            if len(ef_rel) >= 8:
                                cand_min = min(float(ix0_d), float(wx0_o) + float(np.percentile(ef_rel, 3)))
                                cand_max = max(float(ix1_d), float(wx0_o) + float(np.percentile(ef_rel, 97)))
                                if (cand_max - cand_min) > (ox_max - ox_min):
                                    ox_min, ox_max = cand_min, cand_max
                        if (ox_max - ox_min) < max(8.0, min_ratio * float(iw_d)):
                            return None
                        return ox_min, ox_max, cx_ir, float(iw_d)

                    def _detect_side_catchlight(s_clean, disc_info, img_lab_cur, img_ch_cur, scl_mask, side_m_cur, exp_lift_L=0.0):
                        s_filled, iy0_d, iy1_d, ix0_d, ix1_d, ih_d, iw_d, _ = disc_info
                        if ih_d < 7 or iw_d < 7:
                            return None
                        iris_med_L = float(np.median(img_lab_cur[s_clean, 0]))
                        base_cl_thr = min(92.5, max(82.0, iris_med_L + 18.0))
                        cl_L_thr = max(76.0, iris_med_L + 4.5, base_cl_thr - max(0.0, float(exp_lift_L)))
                        wy0_c = max(0, iy0_d - 4)
                        wy1_c = min(OUT_H, iy1_d + 5)
                        wx0_c = max(0, ix0_d - 4)
                        wx1_c = min(OUT_W, ix1_d + 5)
                        cx_e = 0.5 * float(ix0_d + ix1_d)
                        cy_e = 0.5 * float(iy0_d + iy1_d)
                        rx_e = max(3.0, 0.5 * float(ix1_d - ix0_d) + 1.0)
                        ry_e = max(3.0, 0.5 * float(iy1_d - iy0_d) + 1.0)
                        gy_c, gx_c = np.mgrid[wy0_c:wy1_c, wx0_c:wx1_c]
                        r2_c = ((gx_c - cx_e) / rx_e) ** 2 + ((gy_c - cy_e) / ry_e) ** 2
                        holes_sub = s_filled[wy0_c:wy1_c, wx0_c:wx1_c]
                        disc_in = holes_sub | (r2_c <= 1.04)
                        disc_ext = (r2_c > 1.22) & (~holes_sub)
                        rx_t = max(2.5, 0.5 * float(ix1_d - ix0_d))
                        ry_t = max(2.5, 0.5 * float(iy1_d - iy0_d))
                        r2_t = ((gx_c - cx_e) / rx_t) ** 2 + ((gy_c - cy_e) / ry_t) ** 2
                        disc_tight = holes_sub | (r2_t <= 0.92)
                        inner_core = erode1(holes_sub) | (r2_t <= 0.82)
                        iris_area = max(int(s_clean.sum()), int(holes_sub.sum()), int((r2_c <= 1.0).sum()))
                        L_sub = img_lab_cur[wy0_c:wy1_c, wx0_c:wx1_c, 0]
                        ch_sub = img_ch_cur[wy0_c:wy1_c, wx0_c:wx1_c]
                        dom_sub = (shared_eye & side_m_cur)[wy0_c:wy1_c, wx0_c:wx1_c]
                        scl_sub = scl_mask[wy0_c:wy1_c, wx0_c:wx1_c]
                        cand_c = dom_sub & (L_sub > cl_L_thr) & (ch_sub < 18.0)
                        if not np.any(cand_c):
                            return None
                        lbl_c, cnt_c = label_components(cand_c)
                        keep_cl = np.zeros_like(cand_c)
                        min_comp_px = max(2, int(0.004 * iris_area))
                        max_comp_px = max(min_comp_px + 1, int(0.28 * iris_area))
                        for ci_c in range(1, cnt_c + 1):
                            cm_c = lbl_c == ci_c
                            a_c = int(cm_c.sum())
                            if a_c < min_comp_px:
                                continue
                            in_f = float((cm_c & disc_in).sum()) / float(a_c)
                            ext_f = float((cm_c & disc_ext).sum()) / float(a_c)
                            if a_c <= max_comp_px and in_f >= 0.65 and ext_f <= 0.15:
                                keep_cl |= cm_c
                            elif int((cm_c & inner_core).sum()) >= 1:
                                # Rim-touching catchlight merged with adjacent white sclera: sever exterior sclera
                                trimmed_c = cm_c & disc_tight & (~(scl_sub & (~holes_sub) & (r2_t > 0.85)))
                                if np.any(trimmed_c):
                                    sub_lbl, sub_cnt = label_components(trimmed_c)
                                    for sci in range(1, sub_cnt + 1):
                                        scm = sub_lbl == sci
                                        sa = int(scm.sum())
                                        if min_comp_px <= sa <= max_comp_px and int((scm & inner_core).sum()) >= 1:
                                            keep_cl |= scm
                        cl_px = int(keep_cl.sum())
                        frac_cl = float(cl_px) / float(max(1, iris_area))
                        if cl_px < 2 or frac_cl < 0.005 or frac_cl > 0.25:
                            return None
                        cys_k, cxs_k = np.where(keep_cl)
                        w_cl = np.maximum(1.0, L_sub[keep_cl] - cl_L_thr).astype(np.float64)
                        w_sum = float(w_cl.sum())
                        cl_cx = float(wx0_c) + float(np.dot(cxs_k.astype(np.float64), w_cl) / w_sum)
                        cl_cy = float(wy0_c) + float(np.dot(cys_k.astype(np.float64), w_cl) / w_sum)
                        u_cl = (cl_cx - cx_e) / max(6.0, float(iw_d))
                        v_cl = (cl_cy - cy_e) / max(6.0, float(ih_d))
                        diam_d = 0.5 * (float(iw_d) + float(ih_d))
                        return u_cl, v_cl, diam_d

                    x_grid_g = np.arange(OUT_W)[None, :]
                    side_u_pairs = {}
                    cl_drifts_px = []
                    cl_drifts_ratio = []
                    for s_idx_g, s_mask_g in enumerate((x_grid_g < OUT_W // 2, x_grid_g >= OUT_W // 2)):
                        sr_i = ref_iris & s_mask_g
                        sm_i = ren_iris & s_mask_g
                        if int(sr_i.sum()) < 15 or int(sm_i.sum()) < 15:
                            continue
                        sr_clean, sr_disc = _clean_iris_disc(sr_i, ref_iris_eye_dom & s_mask_g)
                        sm_clean, sm_disc = _clean_iris_disc(sm_i, ren_iris_eye_dom & s_mask_g)
                        if sr_disc is None or sm_disc is None:
                            continue

                        ref_op = _measure_side_opening_u(sr_disc, ref_scl_full, ref_ef, s_mask_g, ref_lab, ref_lash_thr_g, min_ratio=1.08)
                        ren_op = _measure_side_opening_u(sm_disc, ren_scl_full, ren_ef, s_mask_g, ren_lab, ren_lash_thr_g, min_ratio=1.04)
                        if ref_op is not None and ren_op is not None:
                            rx_min, rx_max, r_cx, r_iw = ref_op
                            mx_min, mx_max, m_cx, m_iw = ren_op
                            rw_op = rx_max - rx_min
                            mw_op = mx_max - mx_min
                            if rw_op >= max(8.0, 1.08 * r_iw) and mw_op >= max(8.0, 1.04 * m_iw):
                                r_slack = max(4.0, rw_op - r_iw)
                                m_slack = max(4.0, mw_op - m_iw)
                                u_ref_s = float(np.clip(0.5 + (r_cx - 0.5 * (rx_min + rx_max)) / r_slack, 0.0, 1.0))
                                u_ren_s = float(np.clip(0.5 + (m_cx - 0.5 * (mx_min + mx_max)) / m_slack, 0.0, 1.0))
                                side_u_pairs[s_idx_g] = (u_ref_s, u_ren_s)

                        ref_cl = _detect_side_catchlight(sr_clean, sr_disc, ref_lab, ref_ch, ref_scl_full, s_mask_g, exp_lift_L=0.0)
                        if ref_cl is not None:
                            r_ucl, r_vcl, r_diam = ref_cl
                            ren_cl = _detect_side_catchlight(sm_clean, sm_disc, ren_lab, ren_ch, ren_scl_full, s_mask_g, exp_lift_L=bias_L)
                            if ren_cl is None:
                                _catchlight_missing = True
                                cl_drifts_ratio.append(1.0)
                                cl_drifts_px.append(r_diam)
                            else:
                                m_ucl, m_vcl, _ = ren_cl
                                d_rat = float(np.hypot(m_ucl - r_ucl, m_vcl - r_vcl))
                                cl_drifts_ratio.append(d_rat)
                                cl_drifts_px.append(d_rat * r_diam)

                    if 0 in side_u_pairs and 1 in side_u_pairs:
                        u_ref_L, u_ren_L = side_u_pairs[0]
                        u_ref_R, u_ren_R = side_u_pairs[1]
                        du_L = u_ren_L - u_ref_L
                        du_R = u_ren_R - u_ref_R
                        # Vergence delta |(u_ren_L - u_ren_R) - (u_ref_L - u_ref_R)| = |du_L - du_R|
                        # catches cross-eyed / wall-eyed gaze, combined with max per-eye horizontal gaze shift.
                        iris_vergence_error = round(float(max(abs(du_L - du_R), abs(du_L), abs(du_R))), 4)

                    if cl_drifts_px:
                        catchlight_drift_px = round(float(max(cl_drifts_px)), 2)
                        _catchlight_max_ratio = float(max(cl_drifts_ratio))

                # Dedicated Per-Eye Upper-Lash Silhouette, Weight, Outer-Wing Pitch & Eye Aspect Gates
                # Symmetrically extracts the dark upper eyeliner/lash band (excluding interior iris
                # including dark-brown/black/navy irises and eyebrow bars) inside shared_eye so a decent
                # iris can NEVER mask thick/hooked lashes!
                lash_ious, lash_w = [], []
                lash_ref_tot, lash_ren_tot = 0, 0
                wing_dys = []
                asp_ratios = []
                ref_dark_thr = max(16.0, min(ref_skin_L - 14.0, 56.0)) if ref_skin_L >= 36.0 else max(16.0, min(ref_skin_L - 4.0, 22.0))
                ren_dark_thr = max(16.0, min(ren_skin_L - 14.0, 56.0)) if ren_skin_L >= 36.0 else max(16.0, min(ren_skin_L - 4.0, 22.0))
                x_grid_l = np.arange(OUT_W)[None, :]
                for side_idx, side_m in enumerate((x_grid_l < OUT_W // 2, x_grid_l >= OUT_W // 2)):
                    s_ref_i = ref_iris & side_m
                    s_ref_ef = ref_ef & side_m
                    s_ren_ef = ren_ef & side_m
                    if int(s_ref_i.sum()) < 15 or int(s_ref_ef.sum()) < 45:
                        continue
                    iys_s, ixs_s = np.where(s_ref_i)
                    ef_ys, ef_xs = np.where(s_ref_ef)
                    mef_n = int(s_ren_ef.sum())
                    mef_ys, mef_xs = (np.where(s_ren_ef) if mef_n >= 15 else (None, None))
                    iy_top = int(iys_s.min())
                    iy_bot = int(iys_s.max())
                    ih = max(6, iy_bot - iy_top + 1)
                    # Lash ROI spans tightly from just above upper lid down to mid-iris (strictly below eyebrow!),
                    # including s_ren_ef bbox so wide model outer wings >6 px beyond reference are not cropped out.
                    ef_y_min = int(ef_ys.min())
                    ef_x_min, ef_x_max = int(ef_xs.min()), int(ef_xs.max())
                    if mef_ys is not None:
                        ef_y_min = min(ef_y_min, int(mef_ys.min()))
                        ef_x_min = min(ef_x_min, int(mef_xs.min()))
                        ef_x_max = max(ef_x_max, int(mef_xs.max()))
                    ly1 = min(OUT_H, iy_top + int(round(0.62 * ih)))
                    ly0 = min(ly1, max(ey_lo, min(ef_y_min, iy_top) - max(3, ih // 4)))
                    lx0 = max(ux0, ef_x_min - 6)
                    lx1 = min(ux1, ef_x_max + 6)
                    if ly1 <= ly0 + 3 or lx1 <= lx0 + 6:
                        continue
                    lash_dom_c = shared_eye[ly0:ly1, lx0:lx1] & side_m[:, lx0:lx1]
                    r_lc = lash_dom_c & (ref_lab[ly0:ly1, lx0:lx1, 0] < ref_dark_thr) & (~ref_lash_excl_iris[ly0:ly1, lx0:lx1])
                    m_lc = lash_dom_c & (ren_lab[ly0:ly1, lx0:lx1, 0] < ren_dark_thr) & (~ren_lash_excl_iris[ly0:ly1, lx0:lx1])
                    n_rl = int(r_lc.sum())
                    n_ml = int(m_lc.sum())
                    if n_rl >= 25:
                        bh_l, bw_l = r_lc.shape
                        p_ml = np.pad(m_lc, ((2, 2), (2, 2)), mode="constant", constant_values=False)
                        inter0_l = int(np.sum(r_lc & m_lc))
                        union0_l = n_rl + n_ml - inter0_l
                        best_liou = float(inter0_l) / float(union0_l) if union0_l > 0 else 1.0
                        for dy in (-2, -1, 0, 1, 2):
                            y_st = 2 + dy
                            for dx in (-2, -1, 0, 1, 2):
                                if dy == 0 and dx == 0:
                                    continue
                                x_st = 2 + dx
                                inter_l = int(np.sum(r_lc & p_ml[y_st:y_st + bh_l, x_st:x_st + bw_l]))
                                union_l = n_rl + n_ml - inter_l
                                v_liou = float(inter_l) / float(union_l) if union_l > 0 else 1.0
                                if v_liou > best_liou:
                                    best_liou = v_liou
                        lash_ious.append(best_liou)
                        lash_w.append(float(n_rl))
                        lash_ref_tot += n_rl
                        lash_ren_tot += n_ml

                        # Measure outer-22% wing tip vertical elevation difference (catches upturned fishhooks / prongs!)
                        if n_ml >= 15:
                            rl_ys, rl_xs = np.where(r_lc)
                            ml_ys, ml_xs = np.where(m_lc)
                            if side_idx == 0:  # Left side of image = outer wing on leftmost X
                                r_thr_x = float(np.percentile(rl_xs, 22))
                                m_thr_x = float(np.percentile(ml_xs, 22))
                                r_wy = rl_ys[rl_xs <= r_thr_x]
                                m_wy = ml_ys[ml_xs <= m_thr_x]
                            else:              # Right side of image = outer wing on rightmost X
                                r_thr_x = float(np.percentile(rl_xs, 78))
                                m_thr_x = float(np.percentile(ml_xs, 78))
                                r_wy = rl_ys[rl_xs >= r_thr_x]
                                m_wy = ml_ys[ml_xs >= m_thr_x]
                            if len(r_wy) >= 4 and len(m_wy) >= 4:
                                # Compare wing elevation relative to eye arch top so global eye Y shift doesn't double-count
                                r_rel_y = float(np.median(r_wy)) - float(np.percentile(rl_ys, 15))
                                m_rel_y = float(np.median(m_wy)) - float(np.percentile(ml_ys, 15))
                                wing_dys.append(abs(m_rel_y - r_rel_y) * mm_per_px)

                    # Per-eye visible feature aspect ratio (H / W of eye+lash box)
                    if mef_n >= 35:
                        r_asp = float(np.percentile(ef_ys, 95) - np.percentile(ef_ys, 5) + 1.0) / max(4.0, float(np.percentile(ef_xs, 95) - np.percentile(ef_xs, 5) + 1.0))
                        m_asp = float(np.percentile(mef_ys, 95) - np.percentile(mef_ys, 5) + 1.0) / max(4.0, float(np.percentile(mef_xs, 95) - np.percentile(mef_xs, 5) + 1.0))
                        if r_asp > 0.12:
                            asp_ratios.append(m_asp / r_asp)

                if lash_ious and sum(lash_w) > 0:
                    upper_lash_iou = round(float(sum(v * w for v, w in zip(lash_ious, lash_w)) / sum(lash_w)), 4)
                    upper_lash_area_ratio = round(float(lash_ren_tot) / float(max(1, lash_ref_tot)), 3)
                if wing_dys:
                    upper_lash_wing_dy_mm = round(float(max(wing_dys)), 2)
                if asp_ratios:
                    eye_aspect_ratio = round(float(np.mean(asp_ratios)), 3)

    clay_eye_area_ratio = None
    clay_eye_y_shift_mm = None
    clay_eye_x_span_ratio = None
    view_warnings = []
    if ref_d.get("ref_skin_seg_suspect"):
        view_warnings.append(
            "head_front [Ref_Skin_Seg_Suspect]: unmasked/unanchored reference face segmentation looks suspect "
            "(centroid too low or width > 65% — provide config/face_anchors.json via --anchors or --traits config/traits.json!)"
        )

    ren_mask_front = ren_d.get("mask")
    if ren_mask_front is not None and _is_colored_semantic_mask(ren_mask_front):
        if eboxes:
            s_y0 = max(int(CROWN_Y_DST + 0.40 * HEAD_SPAN_PX), int(min(b[1] for b in eboxes)) - 12)
            s_y1 = min(int(CHIN_Y_DST - 8), int(max(b[3] for b in eboxes)) + 12)
        else:
            s_y0 = int(CROWN_Y_DST + 0.53 * HEAD_SPAN_PX)
            s_y1 = int(CROWN_Y_DST + 0.80 * HEAD_SPAN_PX)
        blue_band = np.zeros((OUT_H, OUT_W), dtype=bool)
        if s_y1 > s_y0:
            blue_band[s_y0:s_y1, ux0:ux1] = True
        cx_m = OUT_W // 2
        x_grid = np.arange(OUT_W)[None, :]

        def _extract_sem_blue_eyes(m_rgb, m_fg):
            mr_c, mg_c, mb_c = m_rgb[..., 0], m_rgb[..., 1], m_rgb[..., 2]
            m_blue = blue_band & m_fg & (mb_c > 130) & (mr_c < 110) & (mg_c < 140)
            out_m = np.zeros((OUT_H, OUT_W), dtype=bool)
            for side_m in (x_grid < cx_m, x_grid >= cx_m):
                lbl, cnt = label_components(m_blue & side_m)
                if cnt == 0:
                    continue
                comps = []
                for ci in range(1, cnt + 1):
                    cm = (lbl == ci)
                    area = int(cm.sum())
                    if area < 20:
                        continue
                    cys, cxs = np.where(cm)
                    cy0, cy1 = int(cys.min()), int(cys.max())
                    cx0, cx1 = int(cxs.min()), int(cxs.max())
                    aspect = float(cx1 - cx0 + 1) / float(max(1, cy1 - cy0 + 1))
                    comps.append((area, cy0, cy1, aspect, cm))
                if not comps:
                    continue
                max_area = max(c[0] for c in comps)
                # Reject thin horizontal eyebrow bars sitting strictly above another substantial eye component
                filtered = []
                for idx_c, (area, cy0, cy1, aspect, cm) in enumerate(comps):
                    is_brow = False
                    if aspect > 2.8:
                        for j_c, (oa, ocy0, ocy1, oasp, _) in enumerate(comps):
                            if j_c != idx_c and ocy0 > cy1 and oa >= int(0.30 * max_area):
                                is_brow = True
                                break
                    if not is_brow:
                        filtered.append((area, cm))
                pick = max(filtered, key=lambda t: t[0])[1] if filtered else max(comps, key=lambda t: t[0])[4]
                out_m |= pick
            return out_m

        ren_eye_mask = _extract_sem_blue_eyes(ren_mask_front, ren_d["fg"])
        ref_mask_front = ref_d.get("mask")
        if ref_mask_front is not None and _is_colored_semantic_mask(ref_mask_front):
            ref_eye_mask = _extract_sem_blue_eyes(ref_mask_front, ref_d["fg"])
        else:
            skin_L_ref = float(ref_d["skin_lab"][0])
            if eboxes:
                ref_eye_roi = np.zeros((OUT_H, OUT_W), dtype=bool)
                for bx0_e, by0_e, bx1_e, by1_e in eboxes:
                    ref_eye_roi[max(0, by0_e - 3):min(OUT_H, by1_e + 3), max(0, bx0_e - 3):min(OUT_W, bx1_e + 3)] = True
            else:
                def _hdilate14(c):
                    out_h = c.copy()
                    for _ in range(14):
                        out_h[:, 1:] |= out_h[:, :-1]
                        out_h[:, :-1] |= out_h[:, 1:]
                    return out_h

                ra_h = _crop_morph(ra, _hdilate14, pad=14)
                ref_eye_roi = np.zeros((OUT_H, OUT_W), dtype=bool)
                ey_lo_c = int(CROWN_Y_DST + 0.54 * HEAD_SPAN_PX)
                ey_hi_c = int(CROWN_Y_DST + 0.78 * HEAD_SPAN_PX)
                ref_eye_roi[ey_lo_c:ey_hi_c, :] = True
                ref_eye_roi &= ra_h

            if not np.any(ref_eye_roi):
                ref_eye_mask = np.zeros((OUT_H, OUT_W), dtype=bool)
            else:
                ry_c, rx_c = np.where(ref_eye_roi)
                cy0_r, cy1_r = int(ry_c.min()), int(ry_c.max()) + 1
                cx0_r, cx1_r = int(rx_c.min()), int(rx_c.max()) + 1
                sub_lab = ref_lab[cy0_r:cy1_r, cx0_r:cx1_r]
                sub_diff = sub_lab - ref_d["skin_lab"][None, None, :]
                d_sk_clay_sub = np.linalg.norm(sub_diff, axis=2)
                d_sk_w_clay_sub = np.linalg.norm(sub_diff * _W_LAB[None, None, :], axis=2)
                not_light_hair_sub = np.ones((cy1_r - cy0_r, cx1_r - cx0_r), dtype=bool)
                in_eye_protect_sub = (
                    (ra[cy0_r:cy1_r, cx0_r:cx1_r] | ref_eye_roi[cy0_r:cy1_r, cx0_r:cx1_r])
                    if eboxes
                    else ra[cy0_r:cy1_r, cx0_r:cx1_r]
                )
                for hl in (ref_d.get("bridge_hair_labs") or [ref_d["hair_lab"]]):
                    hl_L = float(hl[0])
                    hl_C = float(np.hypot(hl[1], hl[2]))
                    if hl_L > 55.0:
                        d_hl_sub = np.linalg.norm((sub_lab - hl[None, None, :]) * _W_LAB[None, None, :], axis=2)
                        is_hl_match = (d_hl_sub < d_sk_w_clay_sub * 0.90) & (d_hl_sub < 16.0)
                        if hl_L > 88.0 and hl_C < 8.0:
                            # Do not let near-white/silver hair prototypes erase bright eye sclera inside eboxes/ra!
                            is_hl_match &= (~in_eye_protect_sub)
                        not_light_hair_sub &= (~is_hl_match)
                if skin_L_ref >= 45.0:
                    scl_cue_sub = (d_sk_w_clay_sub > 13.5) & (sub_lab[..., 0] >= skin_L_ref - 4.0) & not_light_hair_sub
                else:
                    scl_cue_sub = (d_sk_clay_sub > 16.0) & not_light_hair_sub
                roi_sub = ref_eye_roi[cy0_r:cy1_r, cx0_r:cx1_r]
                base_cand_sub = roi_sub & ref_d["fg"][cy0_r:cy1_r, cx0_r:cx1_r] & not_light_hair_sub & ((d_sk_clay_sub > 16.0) | scl_cue_sub)

                if eboxes:
                    ref_eye_cand = np.zeros((OUT_H, OUT_W), dtype=bool)
                    ref_eye_cand[cy0_r:cy1_r, cx0_r:cx1_r] = base_cand_sub
                    ref_eye_mask = _crop_morph(
                        ref_eye_cand,
                        lambda c: keep_significant_components(fill_internal_holes(c), min_rel_frac=0.25, min_px=20),
                        pad=1,
                    )
                else:
                    # Guard outside aperture so solid dark side-hair never leaks into eye area unless adjacent to sclera/aperture
                    scl_in_roi = np.zeros((OUT_H, OUT_W), dtype=bool)
                    scl_in_roi[cy0_r:cy1_r, cx0_r:cx1_r] = scl_cue_sub & roi_sub
                    scl_near = _crop_morph(ra | scl_in_roi, lambda c: _dilate_k(c, 5), pad=5)
                    ref_eye_cand = np.zeros((OUT_H, OUT_W), dtype=bool)
                    ref_eye_cand[cy0_r:cy1_r, cx0_r:cx1_r] = base_cand_sub & scl_near[cy0_r:cy1_r, cx0_r:cx1_r]
                    filled_ref = _crop_morph(ref_eye_cand, fill_internal_holes, pad=1)
                    eye_cores = _crop_morph(filled_ref, erode1, pad=1)
                    ref_eye_mask = np.zeros((OUT_H, OUT_W), dtype=bool)
                    max_eye_h_c = int(0.18 * HEAD_SPAN_PX)
                    for side_m in (x_grid < cx_m, x_grid >= cx_m):
                        side_fill = filled_ref & side_m
                        if not np.any(side_fill):
                            continue
                        half_band_ap = max(1, int((ra & ref_eye_roi & side_m).sum()))
                        sf_ys, sf_xs = np.where(side_fill)
                        cy_lo, cy_hi = int(sf_ys.min()), int(sf_ys.max()) + 1
                        cx_lo, cx_hi = int(sf_xs.min()), int(sf_xs.max()) + 1
                        sub_fill = side_fill[cy_lo:cy_hi, cx_lo:cx_hi]
                        sub_core = (eye_cores & side_m)[cy_lo:cy_hi, cx_lo:cx_hi]
                        lbl_s, cnt_s = label_components(sub_fill)
                        if cnt_s <= 0:
                            continue
                        # Rank components preferring ones backed by an eroded core >= 12 px, while rejecting
                        # oversized eyepatch/mask blobs (>45% of half-face eye-band aperture or spanning brow/nose).
                        cands_core = []
                        cands_raw = []
                        for ci_s in range(1, cnt_s + 1):
                            cm_s = (lbl_s == ci_s)
                            area_s = int(cm_s.sum())
                            if area_s < 20:
                                continue
                            rys_s = np.where(cm_s)[0] + cy_lo
                            ry0_s, ry1_s = int(rys_s.min()), int(rys_s.max())
                            ch_s = ry1_s - ry0_s + 1
                            is_oversized_patch = (
                                (area_s > 0.45 * half_band_ap)
                                or (ry0_s <= ey_lo_c + 1 and ch_s > max_eye_h_c)
                                or (ry1_s >= ey_hi_c - 2 and ch_s > max_eye_h_c)
                                or (ry0_s <= ey_lo_c + 1 and ry1_s >= ey_hi_c - 2)
                            )
                            if is_oversized_patch:
                                continue
                            core_a = int((cm_s & sub_core).sum())
                            if core_a >= 12:
                                cands_core.append((core_a, area_s, cm_s))
                            cands_raw.append((area_s, cm_s))
                        if cands_core:
                            pick_s = max(cands_core, key=lambda t: (t[0], t[1]))[2]
                            ref_eye_mask[cy_lo:cy_hi, cx_lo:cx_hi] |= pick_s
                        elif cands_raw:
                            pick_s = max(cands_raw, key=lambda t: t[0])[1]
                            ref_eye_mask[cy_lo:cy_hi, cx_lo:cx_hi] |= pick_s
        if int(ref_eye_mask.sum()) >= 40 and int(ren_eye_mask.sum()) >= 40:
            clay_eye_area_ratio = round(float(ren_eye_mask.sum()) / float(ref_eye_mask.sum()), 3)
            ref_ey_ys, ref_ey_xs = np.where(ref_eye_mask)
            ren_ey_ys, ren_ey_xs = np.where(ren_eye_mask)
            clay_eye_y_shift_mm = round((float(np.median(ren_ey_ys)) - float(np.median(ref_ey_ys))) * mm_per_px, 2)
            ref_x_span = max(1.0, float(np.percentile(ref_ey_xs, 98) - np.percentile(ref_ey_xs, 2)))
            ren_x_span = float(np.percentile(ren_ey_xs, 98) - np.percentile(ren_ey_xs, 2))
            clay_eye_x_span_ratio = round(ren_x_span / ref_x_span, 3)

    if out_diff:
        save_triptych_diff(ref_d["rgb"], ren_d["rgb"], ra, ma, out_diff)

    stats = {
        "face_aperture_iou": round(ap_iou, 4),
        "bangs_forehead_iou": round(bang_iou, 4),
        "jaw_cheek_mean_mm": round(jaw_mean_mm, 2),
        "jaw_cheek_p95_mm": round(jaw_p95_mm, 2),
        "jaw_cheek_max_mm": round(jaw_max_mm, 2),
        "jaw_width_ratio": round(jaw_width_ratio, 3),
        "is_textured_render": is_textured,
        "eye_feature_ncc": eye_ncc,
        "eye_contrast_ratio": eye_contrast_ratio,
        "eye_feat_iou": eye_feat_iou,
        "iris_iou": iris_iou,
        "iris_lab_de": iris_lab_de,
        "iris_pattern_ncc": iris_pattern_ncc,
        "iris_vergence_error": iris_vergence_error,
        "catchlight_drift_px": catchlight_drift_px,
        "upper_lash_iou": upper_lash_iou,
        "upper_lash_area_ratio": upper_lash_area_ratio,
        "upper_lash_wing_dy_mm": upper_lash_wing_dy_mm,
        "eye_aspect_ratio": eye_aspect_ratio,
        "clay_eye_area_ratio": clay_eye_area_ratio,
        "clay_eye_y_shift_mm": clay_eye_y_shift_mm,
        "clay_eye_x_span_ratio": clay_eye_x_span_ratio,
        "used_semantic_mask": ren_d["used_semantic_mask"],
        "used_anchors": bool(ref_d.get("used_anchors", False)),
        "ref_skin_seg_suspect": bool(ref_d.get("ref_skin_seg_suspect", False)),
    }

    failures = []
    if (not is_textured) and clay_eye_area_ratio is not None:
        if abs(clay_eye_y_shift_mm) > 7.5:
            failures.append(
                f"head_front [Stage3_Clay_Eye_Y]: clay eye/lash vertical shift {clay_eye_y_shift_mm:+.1f} mm "
                "exceeds ±7.5 mm vs reference (misplaced eyes/eyelids!)"
            )
        elif abs(clay_eye_y_shift_mm) > 5.0:
            view_warnings.append(
                f"head_front [Stage3_Clay_Eye_Y]: clay eye/lash vertical shift {clay_eye_y_shift_mm:+.1f} mm (> 5.0 mm)"
            )
        if clay_eye_area_ratio < 0.58 or clay_eye_area_ratio > 1.60:
            failures.append(
                f"head_front [Stage3_Clay_Eye_Area]: clay eye+lash area ratio {clay_eye_area_ratio:.2f}x "
                "outside [0.58, 1.60] (giant bug-eye or undersized eyes vs reference!)"
            )
        elif clay_eye_area_ratio < 0.70 or clay_eye_area_ratio > 1.40:
            view_warnings.append(
                f"head_front [Stage3_Clay_Eye_Area]: clay eye+lash area ratio {clay_eye_area_ratio:.2f}x outside [0.70, 1.40]"
            )
        if clay_eye_x_span_ratio < 0.75 or clay_eye_x_span_ratio > 1.28:
            view_warnings.append(
                f"head_front [Stage3_Clay_Eye_Span]: clay eye horizontal span ratio {clay_eye_x_span_ratio:.2f}x outside [0.75, 1.28]"
            )
    if ap_iou < 0.78:
        failures.append(
            f"head_front [Face_Aperture]: exposed face IoU {ap_iou:.3f} < 0.780 "
            "(face shape, bangs, or side-hair framing deviates strongly from views/head_front.png)"
        )
    if bang_iou < 0.62:
        failures.append(
            f"head_front [Bangs_Forehead]: forehead/bangs aperture IoU {bang_iou:.3f} < 0.620 "
            "(avoid single giant center triangle bang or bald forehead gaps; build layered 3-5 lock bangs!)"
        )
    if jaw_mean_mm > 4.0:
        failures.append(f"head_front [Jaw_Cheek_Contour]: mean facial edge error {jaw_mean_mm:.2f} mm > 4.0 mm")
    if jaw_p95_mm > 8.0:
        failures.append(
            f"head_front [Jaw_Cheek_Contour]: p95 facial edge error {jaw_p95_mm:.2f} mm > 8.0 mm "
            "(cheek/jaw silhouette has protruding angular horns or wrong V-taper vs reference!)"
        )
    if abs(jaw_width_ratio - 1.0) > 0.09:
        failures.append(
            f"head_front [Jaw_Width_Aspect]: jaw width ratio {jaw_width_ratio:.3f} outside [0.91, 1.09]"
        )
    if not allow_clay and not is_textured:
        failures.append(
            "head_front [Untextured_Clay]: Stage 4+ render appears untextured/clay while --allow-clay was not set"
        )
    if is_textured:
        if eye_ncc is not None and eye_ncc < (0.62 if strict_pixel_gates else 0.48):
            failures.append(
                f"head_front [Eyes_Brows_Feature]: textured eye/brow structure NCC {eye_ncc:.3f} < {0.62 if strict_pixel_gates else 0.48:.3f} "
                "(eye opening shape, crisp dark upper lash, lower lash ticks, or brow layout diverges from views/head_front.png!)"
            )
        elif eye_ncc is not None and eye_ncc < 0.68:
            view_warnings.append(f"head_front [Eyes_Brows_Feature]: moderate eye/brow NCC {eye_ncc:.3f} (< 0.680)")
        if eye_contrast_ratio is not None and eye_contrast_ratio < 0.65:
            failures.append(
                f"head_front [Eye_Contrast]: eye dynamic range ratio {eye_contrast_ratio:.2f}x < 0.65x vs reference "
                "(washed-out eyes — preserve crisp dark lash core & reference eye contrast!)"
            )
        if eye_feat_iou is not None and eye_feat_iou < (0.52 if strict_pixel_gates else 0.38):
            failures.append(
                f"head_front [Eye_Lash_Iris_Shape]: eye/lash/iris feature IoU {eye_feat_iou:.3f} < {0.52 if strict_pixel_gates else 0.38:.3f} "
                "(eyelash thickness/darkness or eye aperture shape diverges from views/head_front.png — tune eye_template lashStyle/lashWingPitchDeg/eyeApertureShape!)"
            )
        elif eye_feat_iou is not None and eye_feat_iou < 0.58:
            view_warnings.append(f"head_front [Eye_Lash_Iris_Shape]: moderate eye/lash/iris IoU {eye_feat_iou:.3f} (< 0.580)")
        if upper_lash_iou is not None and upper_lash_iou < (0.44 if strict_pixel_gates else 0.20):
            failures.append(
                f"head_front [Upper_Lash_Shape]: upper lash silhouette IoU {upper_lash_iou:.3f} < {0.44 if strict_pixel_gates else 0.20:.3f} "
                "(upper eyeliner arch, thickness, or outer cat-eye wing mismatches views/head_front.png — adjust lashStyle/lashWingPitchDeg/lashFeatherAngleDeg/lashBladeWedgeProfile!)"
            )
        elif upper_lash_iou is not None and upper_lash_iou < 0.44:
            view_warnings.append(f"head_front [Upper_Lash_Shape]: moderate upper lash IoU {upper_lash_iou:.3f} (< 0.440; advisory)")
        if upper_lash_area_ratio is not None and (upper_lash_area_ratio < 0.58 or upper_lash_area_ratio > 1.58):
            msg_ula = (
                f"head_front [Upper_Lash_Weight]: upper lash dark area ratio {upper_lash_area_ratio:.2f}x outside [0.58, 1.58] "
                "(bloated lash block or overly faint/washed-out lash line vs reference!)"
            )
            if strict_pixel_gates or upper_lash_area_ratio < 0.35 or upper_lash_area_ratio > 2.20:
                failures.append(msg_ula)
            else:
                view_warnings.append(f"[advisory] {msg_ula}")
        if upper_lash_wing_dy_mm is not None and upper_lash_wing_dy_mm > (3.0 if strict_pixel_gates else 5.0):
            failures.append(
                f"head_front [Lash_Outer_Wing_Pitch]: outer lash wing vertical elevation drift {upper_lash_wing_dy_mm:.2f} mm > {3.0 if strict_pixel_gates else 5.0:.1f} mm "
                "(wrong wing angle — e.g. upturned fishhook/vertical prongs vs sleek horizontal wing; tune lashWingPitchDeg & lashFeatherAngleDeg!)"
            )
        elif upper_lash_wing_dy_mm is not None and upper_lash_wing_dy_mm > 2.0:
            view_warnings.append(f"head_front [Lash_Outer_Wing_Pitch]: outer lash wing drift {upper_lash_wing_dy_mm:.2f} mm (> 2.0 mm; advisory)")
        if eye_aspect_ratio is not None and (eye_aspect_ratio < 0.78 or eye_aspect_ratio > 1.28):
            msg_eoa = (
                f"head_front [Eye_Opening_Aspect]: eye height/width aspect ratio {eye_aspect_ratio:.2f}x outside [0.78, 1.28] "
                "(eye opening too narrow/squinty or too tall/round vs views/head_front.png — tune eyeApertureShape/eyeUpperH/eyeLowerH/eyeCornerSharpness!)"
            )
            if strict_pixel_gates or eye_aspect_ratio < 0.70 or eye_aspect_ratio > 1.38:
                failures.append(msg_eoa)
            else:
                view_warnings.append(f"[advisory] {msg_eoa}")
        if iris_iou is not None and iris_iou < 0.42:
            failures.append(
                f"head_front [Iris_Size_Position]: iris IoU {iris_iou:.3f} < 0.420 "
                "(iris diameter, vertical/horizontal placement, or gaze centering diverges from views/head_front.png!)"
            )
        elif iris_iou is not None and iris_iou < 0.50:
            view_warnings.append(
                f"head_front [Iris_Size_Position]: moderate iris IoU {iris_iou:.3f} (< 0.500) — verify iris diameter & gaze centering"
            )
        if iris_lab_de is not None and iris_lab_de > (22.0 if strict_pixel_gates else 26.0):
            failures.append(
                f"head_front [Iris_Color_Fidelity]: iris mean Lab ΔE {iris_lab_de:.1f} > {22.0 if strict_pixel_gates else 26.0:.1f} "
                "(replicate exact reference iris limbal ring, hue gradient & pupil from views/head_front.png instead of generic procedural clouds!)"
            )
        elif iris_lab_de is not None and iris_lab_de > 22.0:
            view_warnings.append(f"head_front [Iris_Color_Fidelity]: moderate iris Lab ΔE {iris_lab_de:.1f} > 22.0 (advisory)")
        if iris_pattern_ncc is not None and iris_pattern_ncc < (0.58 if strict_pixel_gates else 0.30):
            failures.append(
                f"head_front [Iris_Pattern_Fidelity]: local iris pattern L-NCC {iris_pattern_ncc:.3f} < {0.58 if strict_pixel_gates else 0.30:.3f} "
                "(blurry dark ink cloud, missing crisp limbal ring, or unrequested catchlight dots vs reference iris!)"
            )
        elif iris_pattern_ncc is not None and iris_pattern_ncc < 0.58:
            view_warnings.append(f"head_front [Iris_Pattern_Fidelity]: moderate iris pattern L-NCC {iris_pattern_ncc:.3f} < 0.580 (advisory)")
        if not allow_clay and iris_vergence_error is not None:
            vergence_fail_thr = 0.38 if strict_pixel_gates else 0.45
            if iris_vergence_error > vergence_fail_thr:
                failures.append(
                    f"head_front [Iris_Gaze_Vergence]: asymmetric L/R horizontal iris gaze vergence error "
                    f"{iris_vergence_error:.3f} > {vergence_fail_thr:.2f} "
                    "(cross-eyed or wall-eyed gaze mismatch vs views/head_front.png — align irisOffsetXMm & gazeCantFactor!)"
                )
            elif iris_vergence_error > 0.22:
                view_warnings.append(
                    f"head_front [Iris_Gaze_Vergence]: L/R horizontal iris gaze vergence drift "
                    f"{iris_vergence_error:.3f} (> 0.220; advisory)"
                )
        if not allow_clay and catchlight_drift_px is not None and _catchlight_max_ratio is not None:
            cl_mm = catchlight_drift_px * mm_per_px
            if _catchlight_missing:
                msg_cl = (
                    f"head_front [Catchlight_Center_Drift]: reference iris has distinct specular catchlight "
                    f"but render iris catchlight is missing (drift={catchlight_drift_px:.1f} px / {cl_mm:.2f} mm)"
                )
                if strict_pixel_gates:
                    failures.append(msg_cl)
                else:
                    view_warnings.append(f"[advisory] {msg_cl}")
            elif _catchlight_max_ratio > 0.35:
                msg_cl = (
                    f"head_front [Catchlight_Center_Drift]: iris specular catchlight centroid drifted "
                    f"{catchlight_drift_px:.1f} px ({cl_mm:.2f} mm, {_catchlight_max_ratio * 100.0:.0f}% of iris diameter > 35%)"
                )
                if strict_pixel_gates:
                    failures.append(msg_cl)
                else:
                    view_warnings.append(f"[advisory] {msg_cl}")
            elif _catchlight_max_ratio > 0.20 or catchlight_drift_px > 4.0:
                view_warnings.append(
                    f"head_front [Catchlight_Center_Drift]: moderate iris catchlight centroid offset "
                    f"{catchlight_drift_px:.1f} px ({cl_mm:.2f} mm, {_catchlight_max_ratio * 100.0:.0f}% of iris diameter)"
                )
    hw_stats, hw_fails = evaluate_headwear_coverage("head_front", ref_d, ren_d, strict_pixel_gates=strict_pixel_gates)
    if hw_stats is not None:
        view_warnings.extend(hw_stats.pop("_hw_warnings", []))
        stats.update(hw_stats)
        failures.extend(hw_fails)
    if view_warnings:
        stats["_warnings"] = view_warnings
    return stats, failures
