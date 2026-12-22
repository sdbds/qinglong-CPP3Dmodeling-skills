"""Side-profile face aperture, anterior profile curve, side-eye depth, and exposed ear evaluation."""

import numpy as np

from .image_ops import (
    dilate1,
    erode1,
    fill_internal_holes,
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
    _compute_min_dist_to_labs,
    _get_lab,
    _is_colored_semantic_mask,
    evaluate_headwear_coverage,
)
from .face_align import (
    _build_profile_dict,
    _crop_morph,
    _dilate_k,
    calc_iou,
    extract_side_eye_mask,
    measure_side_eye_depth_mm,
    save_triptych_diff,
)


def _slice_shifted(arr, y0, y1, x0, x1, dy, dx, fill_val=False):
    """Slice arr[y0+dy:y1+dy, x0+dx:x1+dx] with zero/fill padding for out-of-bounds pixels; returns (out, in_bounds)."""
    H, W = arr.shape[:2]
    bh = max(0, int(y1) - int(y0))
    bw = max(0, int(x1) - int(x0))
    out = np.full((bh, bw), fill_val, dtype=arr.dtype)
    inb = np.zeros((bh, bw), dtype=bool)
    if bh == 0 or bw == 0:
        return out, inb
    sy0 = int(y0) + int(dy)
    sy1 = int(y1) + int(dy)
    sx0 = int(x0) + int(dx)
    sx1 = int(x1) + int(dx)
    cy0, cy1 = max(0, sy0), min(H, sy1)
    cx0, cx1 = max(0, sx0), min(W, sx1)
    if cy1 > cy0 and cx1 > cx0:
        oy0, ox0 = cy0 - sy0, cx0 - sx0
        oh, ow = cy1 - cy0, cx1 - cx0
        out[oy0:oy0 + oh, ox0:ox0 + ow] = arr[cy0:cy1, cx0:cx1]
        inb[oy0:oy0 + oh, ox0:ox0 + ow] = True
    return out, inb


def evaluate_profile(
    view_name, ref_d, ren_d, head_height_mm,
    ref_skin_lab=None, ref_hair_lab=None, ren_skin_lab=None, ren_hair_lab=None,
    out_diff=None, allow_clay=False, out_aligned=None, strict_pixel_gates=False,
):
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
        ren_d = _build_profile_dict(rp, c_nt, s_nt, y_dst=CROWN_Y_DST)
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
                    ren_d = _build_profile_dict(rp, rp["eye_y_raw"], cand_scale, y_dst=ref_d["eye_y"])
                    aligned_via_eye = True
        if not aligned_via_eye and ref_auth and ren_d.get("_raw_pack"):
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
                        ren_d = _build_profile_dict(rp, ren_ap_y0, cand_scale, y_dst=ref_ap_y0)
                        aligned_via_eye = True
        if not aligned_via_eye and not ref_d.get("crown_y_anchored"):
            rp = dict(ref_d["_raw_pack"])
            rp["trimmed_hw"] = False
            rp["crown_y_anchored"] = False
            c_nt = rp["crown_no_trim_raw"]
            s_nt = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - c_nt)
            ref_d = _build_profile_dict(rp, c_nt, s_nt, y_dst=CROWN_Y_DST)
    if (
        (ref_d.get("trimmed_hw") or ren_d.get("trimmed_hw") or ren_d.get("hw_covers_top") or ref_d.get("hw_covers_top"))
        and ref_d.get("eye_y_measured")
        and ren_d.get("eye_y_measured")
        and ren_d.get("_raw_pack")
    ):
        both_trimmed = bool(ref_d.get("trimmed_hw") and ren_d.get("trimmed_hw"))
        cur_nose_dy = abs(ren_d.get("nose_y", 0) - ref_d.get("nose_y", 0))
        eye_dy = abs(ren_d.get("eye_y", 0.0) - ref_d.get("eye_y", 0.0))
        if both_trimmed and 8.0 < eye_dy <= 96.0:
            rp = dict(ren_d["_raw_pack"])
            ren_span = rp["chin_raw"] - rp["eye_y_raw"]
            dst_span = CHIN_Y_DST - ref_d["eye_y"]
            base_scale = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - rp["crown_no_trim_raw"])
            if ren_span > 20.0 and dst_span > 20.0:
                cand_scale = dst_span / ren_span
                if 0.65 <= (cand_scale / max(base_scale, 1e-6)) <= 2.00:
                    ren_d = _build_profile_dict(rp, rp["eye_y_raw"], cand_scale, y_dst=ref_d["eye_y"])
        elif (not ref_d.get("trimmed_hw")) and (ref_d.get("hw_covers_top") or ren_d.get("trimmed_hw")) and 9.0 < eye_dy <= 48.0 and cur_nose_dy > 8.0:
            rp = ren_d["_raw_pack"]
            clamped_eye_y = ren_d["eye_y"] + float(np.clip(ref_d["eye_y"] - ren_d["eye_y"], -28.0, 28.0))
            ren_span = rp["chin_raw"] - rp["eye_y_raw"]
            dst_span = CHIN_Y_DST - clamped_eye_y
            base_scale = HEAD_SPAN_PX / max(10.0, rp["chin_raw"] - rp["crown_no_trim_raw"])
            if ren_span > 20.0 and dst_span > 20.0:
                cand_scale = dst_span / ren_span
                if 0.85 <= (cand_scale / max(base_scale, 1e-6)) <= 1.18:
                    cand_d = _build_profile_dict(rp, rp["eye_y_raw"], cand_scale, y_dst=clamped_eye_y)
                    if abs(cand_d.get("nose_y", 0) - ref_d.get("nose_y", 0)) < cur_nose_dy:
                        ren_d = cand_d

    if isinstance(out_aligned, dict):
        out_aligned["ref"] = ref_d
        out_aligned["ren"] = ren_d

    mm_per_px = head_height_mm / HEAD_SPAN_PX
    ra, ma = ref_d["aperture"], ren_d["aperture"]
    piou = calc_iou(ra, ma)
    area_ratio = float(ma.sum()) / max(1.0, float(ra.sum()))

    # Fall back to profile-estimated Lab values when invoked in standalone single-view mode
    if ref_skin_lab is None:
        ref_skin_lab = ref_d.get("skin_lab")
    if ref_hair_lab is None:
        ref_hair_lab = ref_d.get("hair_lab")
    if ren_skin_lab is None:
        ren_skin_lab = ren_d.get("skin_lab")
    if ren_hair_lab is None:
        ren_hair_lab = ren_d.get("hair_lab")

    valid = np.isfinite(ref_d["curve"]) & np.isfinite(ren_d["curve"])
    if valid.sum() >= 15:
        raw_err = np.abs(ren_d["curve"][valid] - ref_d["curve"][valid]) * mm_per_px
        dx_nose = ren_d["nose_x"] - ref_d["nose_x"]
        shape_err = np.abs((ren_d["curve"][valid] - dx_nose) - ref_d["curve"][valid]) * mm_per_px
        raw_mean, raw_p95 = float(raw_err.mean()), float(np.percentile(raw_err, 95))
        shape_mean, shape_p95 = float(shape_err.mean()), float(np.percentile(shape_err, 95))
    else:
        raw_mean = raw_p95 = shape_mean = shape_p95 = 99.0

    nose_dy_mm = abs(ren_d["nose_y"] - ref_d["nose_y"]) * mm_per_px

    side_eye_ref_mm = None
    side_eye_ren_mm = None
    side_eye_ratio = None
    side_eye_dy_mm = None
    side_eye_shape_iou = None
    side_eye_ncc = None
    side_eye_height_ratio = None
    side_lash_dark_ratio = None
    if ref_skin_lab is not None and ref_hair_lab is not None:
        ren_sk = ren_skin_lab if ren_skin_lab is not None else ref_skin_lab
        ren_hr = ren_hair_lab if ren_hair_lab is not None else ref_hair_lab
        ref_p_boxes = ref_d.get("eye_boxes_aligned") or []
        ref_y_bounds = (
            (max(0, int(min(b[1] for b in ref_p_boxes)) - 6), min(OUT_H, int(max(b[3] for b in ref_p_boxes)) + 6))
            if ref_p_boxes else None
        )
        r_mm = measure_side_eye_depth_mm(ref_d, ref_skin_lab, ref_hair_lab, head_height_mm)
        m_mm = measure_side_eye_depth_mm(ren_d, ren_sk, ren_hr, head_height_mm, y_bounds=ref_y_bounds)
        if r_mm >= 12.0:
            r_eff = min(r_mm, head_height_mm * 0.135)
            side_eye_ref_mm = round(r_eff, 1)
            side_eye_ren_mm = round(m_mm, 1)
            side_eye_ratio = round(m_mm / r_eff, 3)

        # Symmetric 2D Side-Profile Eye Shape, Structure NCC & Upper-Lash Block Gate (Stage 4+ textured!)
        if not allow_clay:
            ref_se_m = extract_side_eye_mask(ref_d, ref_skin_lab, ref_hair_lab, use_semantic_mask=False)
            ren_se_m = extract_side_eye_mask(ren_d, ren_sk, ren_hr, use_semantic_mask=False, y_bounds=ref_y_bounds)
            n_ref_se = int(ref_se_m.sum())
            n_ren_se = int(ren_se_m.sum())
            if n_ref_se >= 45 and n_ren_se >= 20:
                ry_s, rx_s = np.where(ref_se_m)
                my_s, mx_s = np.where(ren_se_m)
                # Rigidly register ren profile eye centroid onto ref profile eye centroid (+-4 px search,
                # vertical registration clamped to +-12 px so excessive vertical misplacement cannot hide!).
                rcy, rcx = float(np.median(ry_s)), float(np.median(rx_s))
                mcy, mcx = float(np.median(my_s)), float(np.median(mx_s))
                eye_dy_mm = abs(mcy - rcy) * mm_per_px
                side_eye_dy_mm = round(eye_dy_mm, 2)
                shift_y = max(-12, min(12, int(round(mcy - rcy))))
                shift_x = int(round(mcx - rcx))
                ry_min, ry_max = int(ry_s.min()), int(ry_s.max())
                rx_min, rx_max = int(rx_s.min()), int(rx_s.max())
                my_min, my_max = int(my_s.min()), int(my_s.max())
                mx_min, mx_max = int(mx_s.min()), int(mx_s.max())
                y0_e = max(0, ry_min - 5)
                y1_e = min(OUT_H, ry_max + 6)
                x0_e = max(0, rx_min - 5)
                x1_e = min(OUT_W, rx_max + 6)
                bh_e, bw_e = y1_e - y0_e, x1_e - x0_e
                if bh_e >= 8 and bw_e >= 8:
                    ref_tight = ref_se_m[ry_min:ry_max + 1, rx_min:rx_max + 1]
                    ref_lab_p = _get_lab(ref_d)
                    ren_lab_p = _get_lab(ren_d)
                    th_e, tw_e = ref_tight.shape
                    # Pad (shift_y +- 4, shift_x +- 4) subwindow of ren_se_m ONCE; evaluate (0, 0) FIRST so equal-IoU ties keep (shift_y, shift_x)
                    wy0, wy1 = ry_min + shift_y - 4, ry_max + 5 + shift_y
                    wx0, wx1 = rx_min + shift_x - 4, rx_max + 5 + shift_x
                    if wy0 >= 0 and wy1 <= OUT_H and wx0 >= 0 and wx1 <= OUT_W:
                        ren_pad = ren_se_m[wy0:wy1, wx0:wx1]
                    else:
                        cy0, cy1 = max(0, wy0), min(OUT_H, wy1)
                        cx0, cx1 = max(0, wx0), min(OUT_W, wx1)
                        if cy1 > cy0 and cx1 > cx0:
                            ren_pad = np.pad(
                                ren_se_m[cy0:cy1, cx0:cx1],
                                ((cy0 - wy0, wy1 - cy1), (cx0 - wx0, wx1 - cx1)),
                                mode="constant",
                                constant_values=False,
                            )
                        else:
                            ren_pad = np.zeros((th_e + 8, tw_e + 8), dtype=bool)
                    # Exact union IoU over full shifted ren_se_m (zero-padded out-of-bounds; oversized ren pixels counted!)
                    inter0 = int(np.sum(ref_tight & ren_pad[4:4 + th_e, 4:4 + tw_e]))
                    best_se_iou = float(inter0) / float(max(1, n_ref_se + n_ren_se - inter0))
                    best_dy, best_dx = shift_y, shift_x
                    for dy in range(-4, 5):
                        sdy = shift_y + dy
                        y_st = 4 + dy
                        for dx in range(-4, 5):
                            if dy == 0 and dx == 0:
                                continue
                            x_st = 4 + dx
                            m_tight = ren_pad[y_st:y_st + th_e, x_st:x_st + tw_e]
                            inter = int(np.sum(ref_tight & m_tight))
                            union_n = n_ref_se + n_ren_se - inter
                            v_iou = float(inter) / float(max(1, union_n))
                            if v_iou > best_se_iou:
                                best_se_iou = v_iou
                                best_dy, best_dx = sdy, shift_x + dx
                    side_eye_shape_iou = round(best_se_iou, 4)
                    # Build padded union crop covering both ref_se_m (+5 px) and shifted ren_se_m
                    u_y0 = max(0, min(y0_e, my_min - best_dy))
                    u_y1 = min(OUT_H, max(y1_e, my_max - best_dy + 1))
                    u_x0 = max(0, min(x0_e, mx_min - best_dx))
                    u_x1 = min(OUT_W, max(x1_e, mx_max - best_dx + 1))
                    r_crop_m = ref_se_m[u_y0:u_y1, u_x0:u_x1]
                    r_crop_L = ref_lab_p[u_y0:u_y1, u_x0:u_x1, 0]
                    m_crop_m, m_inb = _slice_shifted(ren_se_m, u_y0, u_y1, u_x0, u_x1, best_dy, best_dx, fill_val=False)
                    m_crop_L, _ = _slice_shifted(ren_lab_p[..., 0], u_y0, u_y1, u_x0, u_x1, best_dy, best_dx, fill_val=100.0)
                    union_e = (r_crop_m | m_crop_m) & m_inb
                    if int(union_e.sum()) >= 40:
                        rl_v = r_crop_L[union_e]
                        ml_v = m_crop_L[union_e]
                        if rl_v.std() > 1.5 and ml_v.std() > 1.5:
                            side_eye_ncc = round(float(np.corrcoef(rl_v, ml_v)[0, 1]), 4)
                    # Profile eye vertical height ratio
                    r_eh = float(np.percentile(ry_s, 96) - np.percentile(ry_s, 4) + 1.0)
                    m_eh = float(np.percentile(my_s, 96) - np.percentile(my_s, 4) + 1.0)
                    if r_eh >= 5.0:
                        side_eye_height_ratio = round(m_eh / r_eh, 3)
                    # Dark upper-lash pixel ratio evaluated independently over the top 58% of each eye's own tight bbox
                    # (masked to dilate1(se_m) & ap so hair/background outside aperture never contaminates AND vertical
                    # eye displacement >20 px never falsely zeros out side_lash_dark_ratio!).
                    r_sk_L = float(ref_skin_lab[0])
                    m_sk_L = float(ren_sk[0])
                    r_dark_t = max(16.0, min(r_sk_L - 18.0, 48.0)) if r_sk_L >= 40.0 else max(16.0, min(r_sk_L - 4.0, 22.0))
                    m_dark_t = max(16.0, min(m_sk_L - 18.0, 48.0)) if m_sk_L >= 40.0 else max(16.0, min(m_sk_L - 4.0, 22.0))
                    r_ly0, r_ly1 = max(0, ry_min - 1), min(OUT_H, ry_max + 2)
                    r_lx0, r_lx1 = max(0, rx_min - 1), min(OUT_W, rx_max + 2)
                    r_y_cut = min(r_ly1, ry_min + max(4, int(round(0.58 * (ry_max - ry_min + 1)))))
                    r_uh = max(0, r_y_cut - r_ly0)
                    r_lash_dom = dilate1(ref_se_m[r_ly0:r_ly1, r_lx0:r_lx1]) & ra[r_ly0:r_ly1, r_lx0:r_lx1]
                    r_dark_n = int((r_lash_dom[:r_uh, :] & (ref_lab_p[r_ly0:r_y_cut, r_lx0:r_lx1, 0] < r_dark_t)).sum())

                    m_ly0, m_ly1 = max(0, my_min - 1), min(OUT_H, my_max + 2)
                    m_lx0, m_lx1 = max(0, mx_min - 1), min(OUT_W, mx_max + 2)
                    m_y_cut = min(m_ly1, my_min + max(4, int(round(0.58 * (my_max - my_min + 1)))))
                    m_uh = max(0, m_y_cut - m_ly0)
                    m_lash_dom = dilate1(ren_se_m[m_ly0:m_ly1, m_lx0:m_lx1]) & ma[m_ly0:m_ly1, m_lx0:m_lx1]
                    m_dark_n = int((m_lash_dom[:m_uh, :] & (ren_lab_p[m_ly0:m_y_cut, m_lx0:m_lx1, 0] < m_dark_t)).sum())
                    if r_dark_n >= 16:
                        side_lash_dark_ratio = round(float(m_dark_n) / float(r_dark_n), 3)

    # Universal Side-View Exposed Ear Visibility Gate (with cheek/neck exclusion)
    fl = ref_d.get("facing_left", True)
    nose_band = ref_d["curve"][int(CROWN_Y_DST + 0.62 * HEAD_SPAN_PX):int(CROWN_Y_DST + 0.85 * HEAD_SPAN_PX)]
    valid_nb = nose_band[np.isfinite(nose_band)]
    ear_ref_px = 0
    ear_ren_px = 0
    ear_recall = None
    ear_area_ratio = None
    if len(valid_nb) >= 5 and ref_skin_lab is not None and ref_hair_lab is not None:
        nose_x_ref = float(np.min(valid_nb)) if fl else float(np.max(valid_nb))
        ey0 = int(CROWN_Y_DST + 0.55 * HEAD_SPAN_PX)
        ey1 = min(int(CHIN_Y_DST) - 6, int(CROWN_Y_DST + 0.76 * HEAD_SPAN_PX))
        if fl:
            ex0 = max(0, int(round(nose_x_ref + 0.36 * HEAD_SPAN_PX)))
            ex1 = min(OUT_W, int(round(nose_x_ref + 0.68 * HEAD_SPAN_PX)))
        else:
            ex0 = max(0, int(round(nose_x_ref - 0.68 * HEAD_SPAN_PX)))
            ex1 = min(OUT_W, int(round(nose_x_ref - 0.36 * HEAD_SPAN_PX)))
        if ex1 > ex0 + 10 and ey1 > ey0 + 10:
            ear_roi = np.zeros((OUT_H, OUT_W), dtype=bool)
            ear_roi[ey0:ey1, ex0:ex1] = True
            ref_lab = _get_lab(ref_d)
            gy0, gy1 = max(0, ey0 - 1), min(OUT_H, ey1 + 1)
            gx0, gx1 = max(0, ex0 - 1), min(OUT_W, ex1 + 1)
            ref_grad_roi = sobel_grad(ref_lab[gy0:gy1, gx0:gx1, 0])[ey0 - gy0:ey1 - gy0, ex0 - gx0:ex1 - gx0]
            w_vec = np.array([1.0, 2.0, 2.0], dtype=np.float32)
            ref_hr_list = list(ref_d.get("hair_labs") or [])
            if ref_hair_lab is not None:
                ref_hr_list.append(ref_hair_lab)
            d_sk = np.linalg.norm((ref_lab - ref_skin_lab[None, None, :]) * w_vec[None, None, :], axis=2)
            d_hr = _compute_min_dist_to_labs(ref_lab, ref_hr_list)
            has_distinct_hair = any(float(np.linalg.norm((ref_skin_lab - hl) * w_vec)) > 12.0 for hl in ref_hr_list)
            hair_sep_cond = (d_sk < d_hr - 10.0) if has_distinct_hair else np.ones((OUT_H, OUT_W), dtype=bool)
            ref_skin_unclipped = (
                ref_d["fg"] & (d_sk < 30.0) & hair_sep_cond & (np.abs(ref_lab[..., 0] - ref_skin_lab[0]) < 28.0)
            )
            ref_ear_raw = ref_skin_unclipped & ear_roi & (~ra)
            ref_ear = fill_internal_holes(largest_component(ref_ear_raw)) if ref_ear_raw.any() else ref_ear_raw

            # Verify ref_ear is a real ear (either separated behind hair/sideburn OR shows internal ear helix/concha
            # lineart inside erode1(ref_ear); check anterior skin continuity against unclipped ref_skin_unclipped so
            # bare posterior cheek skin clipped by face_box on bald/short-haired characters isn't mistaken for an ear).
            e_has, e_xmin, e_xmax, _ = row_bounds_vectorized(ref_ear[ey0:ey1, ex0:ex1])
            e_rows = np.flatnonzero(e_has)
            if len(e_rows) > 0:
                rys = e_rows + ey0
                if fl:
                    axs = e_xmin[e_rows] + ex0
                    p_cols = axs[:, None] - np.array([[3, 2, 1]], dtype=np.int32)
                    in_b = p_cols >= 0
                else:
                    axs = e_xmax[e_rows] + ex0
                    p_cols = axs[:, None] + np.array([[1, 2, 3]], dtype=np.int32)
                    in_b = p_cols < OUT_W
                safe_cols = np.clip(p_cols, 0, OUT_W - 1)
                probe_ok = np.where(in_b, ref_skin_unclipped[rys[:, None], safe_cols], True)
                ant_skin_hits = int(np.sum(np.any(in_b, axis=1) & np.all(probe_ok, axis=1)))
                ant_skin_cont_frac = float(ant_skin_hits) / float(len(e_rows))
            else:
                ant_skin_cont_frac = 1.0
            ant_col = ex0 if fl else (ex1 - 1)
            ant_contact_frac = max(float(np.mean(ref_ear[ey0:ey1, ant_col])), ant_skin_cont_frac)
            ear_interior_e1 = erode1(ref_ear)
            ear_interior_e2 = erode1(ear_interior_e1)
            ear_interior = ear_interior_e2 if int(ear_interior_e2.sum()) >= 40 else (ear_interior_e1 if np.any(ear_interior_e1) else ref_ear)
            ear_lineart_px = int(np.sum((ref_grad_roi > 4.0) & ear_interior[ey0:ey1, ex0:ex1]))
            ear_px_raw = int(ref_ear.sum())
            max_ear_no_hair = int(0.42 * (ey1 - ey0) * (ex1 - ex0))
            looks_like_ear = (
                ((ant_contact_frac < 0.45) or (ear_lineart_px >= 12))
                and (has_distinct_hair or (ear_px_raw <= max_ear_no_hair and ear_lineart_px >= 18))
            )

            if looks_like_ear and int(ref_ear.sum()) >= 260:
                # Restrict model ear evaluation to the posterior reference ear zone (~ra & behind ref_ear's anterior edge)
                # so seamlessly welded 3D ears connected to the cheek under clay or flat MToon shading are never erased by ~ma,
                # while hair-buried ears still yield ~0 px in the ear zone.
                ref_ear_xs = np.where(ref_ear)[1]
                ear_post = np.zeros((OUT_H, OUT_W), dtype=bool)
                if fl:
                    ear_post[ey0:ey1, max(ex0, int(ref_ear_xs.min()) - 4):ex1] = True
                else:
                    ear_post[ey0:ey1, ex0:min(ex1, int(ref_ear_xs.max()) + 5)] = True
                ear_eval_zone = ear_roi & (~ra) & ear_post

                m_mask = ren_d.get("mask")
                if m_mask is not None and _is_colored_semantic_mask(m_mask):
                    rm, gm, bm = m_mask[..., 0], m_mask[..., 1], m_mask[..., 2]
                    ren_skin_raw = ren_d["fg"] & (gm > 140) & (rm < 110) & (bm < 110)
                    ren_skin_all = ren_skin_raw & (np.arange(OUT_H)[:, None] <= int(CHIN_Y_DST) - 6)
                else:
                    ren_lab = _get_lab(ren_d)
                    r_sk = ren_skin_lab if ren_skin_lab is not None else ref_skin_lab
                    ren_hr_list = list(ren_d.get("hair_labs") or [])
                    if ren_hair_lab is not None:
                        ren_hr_list.append(ren_hair_lab)
                    elif not ren_hr_list and ref_hair_lab is not None:
                        ren_hr_list.append(ref_hair_lab)
                    d_sk_m = np.linalg.norm((ren_lab - r_sk[None, None, :]) * w_vec[None, None, :], axis=2)
                    d_hr_m = _compute_min_dist_to_labs(ren_lab, ren_hr_list)
                    has_hr_m = any(float(np.linalg.norm((r_sk - hl) * w_vec)) > 12.0 for hl in ren_hr_list)
                    hr_cond_m = (d_sk_m < d_hr_m - 10.0) if has_hr_m else np.ones((OUT_H, OUT_W), dtype=bool)
                    ren_skin_all = ren_d["fg"] & (d_sk_m < 30.0) & hr_cond_m & (np.abs(ren_lab[..., 0] - r_sk[0]) < 28.0) & (np.arange(OUT_H)[:, None] <= int(CHIN_Y_DST) - 6)
                ren_ear = ren_skin_all & ear_eval_zone
                ear_ref_px = int(ref_ear.sum())
                ear_ren_px = int(ren_ear.sum())
                ren_d5 = _crop_morph(ren_ear, lambda c: _dilate_k(c, 5), pad=5)
                ear_recall = round(float((ref_ear & ren_d5).sum()) / float(ear_ref_px), 3)
                ear_area_ratio = round(float(ear_ren_px) / float(ear_ref_px), 3)

    if out_diff:
        save_triptych_diff(ref_d["rgb"], ren_d["rgb"], ra, ma, out_diff)

    stats = {
        "profile_aperture_iou": round(piou, 4),
        "exposed_area_ratio": round(area_ratio, 3),
        "anterior_raw_mean_mm": round(raw_mean, 2),
        "anterior_raw_p95_mm": round(raw_p95, 2),
        "anterior_shape_mean_mm": round(shape_mean, 2),
        "anterior_shape_p95_mm": round(shape_p95, 2),
        "nose_tip_dy_mm": round(nose_dy_mm, 2),
        "side_eye_ref_mm": side_eye_ref_mm,
        "side_eye_ren_mm": side_eye_ren_mm,
        "side_eye_depth_ratio": side_eye_ratio,
        "side_eye_dy_mm": side_eye_dy_mm,
        "side_eye_shape_iou": side_eye_shape_iou,
        "side_eye_ncc": side_eye_ncc,
        "side_eye_height_ratio": side_eye_height_ratio,
        "side_lash_dark_ratio": side_lash_dark_ratio,
        "exposed_ear_ref_px": ear_ref_px,
        "exposed_ear_ren_px": ear_ren_px,
        "exposed_ear_recall": ear_recall,
        "exposed_ear_area_ratio": ear_area_ratio,
        "used_semantic_mask": ren_d["used_semantic_mask"],
        "used_anchors": bool(ref_d.get("used_anchors", False)),
        "ref_skin_seg_suspect": bool(ref_d.get("ref_skin_seg_suspect", False)),
    }
    if ref_d.get("ref_skin_seg_suspect"):
        stats["_warnings"] = [
            f"{view_name} [Ref_Skin_Seg_Suspect]: unmasked/unanchored reference profile segmentation looks suspect "
            "(width > 65% — provide config/face_anchors.json via --anchors or --traits config/traits.json!)"
        ]

    failures = []
    if piou < 0.66:
        failures.append(
            f"{view_name} [Profile_Face_Aperture]: exposed side-face IoU {piou:.3f} < 0.660 "
            f"(area_ratio={area_ratio:.2f}; side hair buries cheek/eye or profile contour mismatches reference!)"
        )
    if area_ratio < 0.70 or area_ratio > 1.38:
        failures.append(
            f"{view_name} [Side_Hair_Framing]: exposed profile face area ratio {area_ratio:.2f} outside [0.70, 1.38]"
        )
    if shape_mean > 3.8 or shape_p95 > 8.5:
        failures.append(
            f"{view_name} [Nose_Lips_Chin_Profile]: anterior profile curve shape error "
            f"mean={shape_mean:.2f} mm / p95={shape_p95:.2f} mm (limits: 3.8 / 8.5 mm)"
        )
    if nose_dy_mm > 9.0:
        failures.append(
            f"{view_name} [Nose_Tip_Height]: nose tip vertical shift {nose_dy_mm:.1f} mm > 9.0 mm"
        )
    if (not allow_clay) and side_eye_ratio is not None and side_eye_ratio < 0.65:
        failures.append(
            f"{view_name} [Side_Eye_Depth]: profile eye Z-depth {side_eye_ren_mm:.1f} mm vs ref {side_eye_ref_mm:.1f} mm "
            f"(ratio {side_eye_ratio:.2f} < 0.65 — cant outer eye corner back around cheek via outerCanthusWrapDeg & lashWingWrapFactor so side-view sclera & lash read fully!)"
        )
    elif (not allow_clay) and side_eye_ratio is not None and side_eye_ratio < 0.74:
        stats.setdefault("_warnings", []).append(
            f"{view_name} [Side_Eye_Depth]: moderate profile eye depth ratio {side_eye_ratio:.2f} (< 0.74)"
        )
    if (not allow_clay) and side_eye_shape_iou is not None and side_eye_shape_iou < (0.48 if strict_pixel_gates else 0.30):
        failures.append(
            f"{view_name} [Side_Eye_Shape]: 2D profile eye+lash IoU {side_eye_shape_iou:.3f} < {0.48 if strict_pixel_gates else 0.30:.3f} "
            "(side-view eye opening silhouette, outer cat-eye wing, or upper lash angle diverges sharply from reference!)"
        )
    elif (not allow_clay) and side_eye_shape_iou is not None and side_eye_shape_iou < 0.58:
        stats.setdefault("_warnings", []).append(
            f"{view_name} [Side_Eye_Shape]: moderate profile eye+lash IoU {side_eye_shape_iou:.3f} (< 0.580; advisory)"
        )
    if (not allow_clay) and side_eye_ncc is not None and side_eye_ncc < (0.52 if strict_pixel_gates else 0.34):
        failures.append(
            f"{view_name} [Side_Eye_Structure]: profile eye luminance NCC {side_eye_ncc:.3f} < {0.52 if strict_pixel_gates else 0.34:.3f} "
            "(thick dark lash block, opaque Eye_Shadow cutting off upper eye, or missing sleek outer wing in 90-deg profile!)"
        )
    elif (not allow_clay) and side_eye_ncc is not None and side_eye_ncc < 0.52:
        stats.setdefault("_warnings", []).append(
            f"{view_name} [Side_Eye_Structure]: moderate profile eye luminance NCC {side_eye_ncc:.3f} (< 0.520; advisory)"
        )
    if (not allow_clay) and side_eye_dy_mm is not None and side_eye_dy_mm > 8.0:
        failures.append(
            f"{view_name} [Side_Eye_Height]: profile eye vertical displacement {side_eye_dy_mm:.1f} mm > 8.0 mm vs reference "
            "(side-view eye sits too high or too low relative to skull crown/chin!)"
        )
    if (not allow_clay) and side_eye_height_ratio is not None and (side_eye_height_ratio < 0.70 or side_eye_height_ratio > 1.35):
        failures.append(
            f"{view_name} [Side_Eye_Height]: profile visible eye height ratio {side_eye_height_ratio:.2f}x outside [0.70, 1.35] "
            "(profile eye vertically crushed by thick upper lash/shadow or overly tall vs reference!)"
        )
    if (not allow_clay) and side_lash_dark_ratio is not None and (side_lash_dark_ratio < 0.45 or side_lash_dark_ratio > 1.75):
        msg_slb = (
            f"{view_name} [Side_Lash_Block]: profile upper-lash dark area ratio {side_lash_dark_ratio:.2f}x outside [0.45, 1.75] "
            "(heavy black lash brick/cornea shadow blocking upper eyeball or washed-out profile lashes — use lashBladeWedgeProfile=true & keep Eye_Shadow translucent <= 0.45!)"
        )
        if strict_pixel_gates or side_lash_dark_ratio < 0.35 or side_lash_dark_ratio > 2.20:
            failures.append(msg_slb)
        else:
            stats.setdefault("_warnings", []).append(f"[advisory] {msg_slb}")
    if ear_recall is not None and (ear_recall < 0.40 or (ear_area_ratio is not None and ear_area_ratio < 0.35)):
        ear_reasons = []
        if ear_recall < 0.40:
            ear_reasons.append(f"recall={ear_recall:.2f} < 0.40")
        if ear_area_ratio is not None and ear_area_ratio < 0.35:
            ear_reasons.append(f"area_ratio={ear_area_ratio:.2f} < 0.35")
        failures.append(
            f"{view_name} [Exposed_Ear_Visibility]: reference exposes the ear ({ear_ref_px} px), "
            f"but model exposes only {ear_ren_px} px ({', '.join(ear_reasons)}; "
            f"recall={ear_recall:.2f}, area_ratio={ear_area_ratio:.2f} — "
            f"part temple hair locks cleanly around/behind the exposed ear instead of burying it!)"
        )
    hw_stats, hw_fails = evaluate_headwear_coverage(view_name, ref_d, ren_d, strict_pixel_gates=strict_pixel_gates)
    if hw_stats is not None:
        hw_warns = hw_stats.pop("_hw_warnings", [])
        if hw_warns:
            stats.setdefault("_warnings", []).extend(hw_warns)
        stats.update(hw_stats)
        failures.extend(hw_fails)
    return stats, failures
