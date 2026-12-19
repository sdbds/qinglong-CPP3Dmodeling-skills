"""Full-body garment & back-hair view alignment and evaluation gates."""

import math

import numpy as np

from .body_hair_color import (
    BODY_BANDS_FRONT_BACK,
    BODY_BANDS_SIDE,
    HEAD_BACK_BANDS,
    _masked_blur,
    check_band_accent_recall,
    extract_crown_back_hair_mask,
    is_monochrome_clay,
    lab_gradient_mag,
    masked_ncc,
    save_back_hair_diff,
    save_body_diff,
)
from .fg_extract import load_rgb_fg
from .image_ops import dilate1, erode, resample_array, rgb_to_lab, row_bounds_vectorized
from .silhouette_bands import _estimate_body_head_frac
from .silhouette_core import compute_side_view_cx


def build_adaptive_likeness_bands(is_front_back, head_frac=0.16, pose="auto"):
    """Scale body likeness bands proportionally for Chibi avatars and extend Arms_Sleeves for A-pose."""
    base = list(BODY_BANDS_FRONT_BACK if is_front_back else BODY_BANDS_SIDE)
    if is_front_back and pose == "apose":
        base = [
            (bn, f0, 0.46 if bn == "Arms_Sleeves" else f1, z)
            for (bn, f0, f1, z) in base
        ]
    hf = float(head_frac)
    if (not math.isfinite(hf)) or hf <= 0.19:
        return base
    hf = min(0.52, max(0.16, hf))
    rem = 1.0 - hf
    out = []
    for bn, f0, f1, z in base:
        nf0 = hf + ((f0 - 0.16) / 0.84) * rem
        nf1 = hf + ((f1 - 0.16) / 0.84) * rem
        out.append((bn, round(max(0.0, nf0), 4), round(min(1.0, nf1), 4), z))
    return out


def _central_row_intervals(mask):
    """Vectorized central-interval width, interval count, and midpoint per row (strips outer T/A-pose arms)."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    out_w = np.zeros(h, dtype=np.float64)
    n_int = np.zeros(h, dtype=np.int32)
    out_mid = np.full(h, 0.5 * float(w), dtype=np.float64)
    if h == 0 or w < 4:
        return out_w, n_int, out_mid
    head_band = m[int(h * 0.04):max(int(h * 0.04) + 1, int(h * 0.15)), :]
    _, hxs = np.where(head_band)
    cx = float(np.median(hxs)) if len(hxs) >= 20 else 0.5 * float(w)

    p = np.pad(m, ((0, 0), (1, 1)), mode="constant", constant_values=False)
    st_r, st_c = np.nonzero((~p[:, :-1]) & p[:, 1:])
    _, en_c = np.nonzero(p[:, :-1] & (~p[:, 1:]))
    en_c = en_c - 1
    valid = (en_c - st_c + 1) >= 4
    if not np.any(valid):
        return out_w, n_int, out_mid
    st_r = st_r[valid]
    st_c = st_c[valid].astype(np.int32)
    en_c = en_c[valid].astype(np.int32)
    n_int = np.bincount(st_r, minlength=h).astype(np.int32)

    has_r = np.zeros(h, dtype=bool)
    cov = (st_c <= cx) & (en_c >= cx)
    if np.any(cov):
        cr = st_r[cov]
        has_r[cr] = True
        out_w[cr] = (en_c[cov] - st_c[cov] + 1).astype(np.float64)
        out_mid[cr] = 0.5 * (st_c[cov] + en_c[cov])

    rem = ~has_r[st_r]
    if np.any(rem):
        rr = st_r[rem]
        rst = st_c[rem]
        ren = en_c[rem]
        mids = 0.5 * (rst + ren)
        dist = np.abs(mids - cx)
        order = np.lexsort((np.arange(len(rr)), dist, rr))
        rr_s = rr[order]
        first = np.empty(len(rr_s), dtype=bool)
        first[0] = True
        first[1:] = rr_s[1:] != rr_s[:-1]
        pick = order[first]
        pr = rr[pick]
        out_w[pr] = (ren[pick] - rst[pick] + 1).astype(np.float64)
        out_mid[pr] = mids[pick]
    return out_w, n_int, out_mid


def _central_row_widths(mask):
    """Return central-interval width per row (strips separated outer T/A-pose arm segments)."""
    out_w, n_int, _ = _central_row_intervals(mask)
    return out_w, n_int


def _estimate_head_frac_body(rm, hint_head_frac=None):
    """Estimate head-to-body vertical fraction via the shared silhouette_bands detector."""
    has_px, x_min, x_max, _ = row_bounds_vectorized(rm)
    ref_widths = np.where(has_px, (x_max - x_min + 1).astype(np.float64), 0.0)
    return _estimate_body_head_frac(ref_widths, hint_head_frac=hint_head_frac, ref_m=rm)


def load_rgb_fg_holefilled(path, bg_tol=18.0):
    rgb, fg, _ = load_rgb_fg(path, bg_tol=bg_tol, detect_interior_pockets=False)
    return rgb, fg


def _thin_preserving_mask(m, m_e2=None):
    """Erode wide regions by 2 px from AA borders while rescuing thin 3-4 px features (heels/straps/wrists)."""
    m_e2 = erode(m, 2) if m_e2 is None else m_e2
    m_e1 = erode(m, 1)
    if not np.any(m_e1):
        return m.copy()
    d2 = dilate1(dilate1(m_e2))
    m_thin1 = m_e1 & (~d2)
    return m_e2 | m_thin1


def align_rgb_mask(rgb, mask, out_h, out_w, is_head=False, is_side_view=False):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("Empty foreground mask (no subject pixels detected)")
    y0, y1 = int(ys.min()), int(ys.max())
    if is_side_view and not is_head:
        cx = compute_side_view_cx(mask, y0, y1)
    else:
        c0 = y0 + int((y1 - y0) * (0.15 if is_head else 0.25))
        c1 = y0 + int((y1 - y0) * (0.65 if is_head else 0.92))
        _, cxs = np.where(mask[c0:c1, :])
        cx = float(np.median(cxs)) if len(cxs) else float(np.median(xs))
    scale = (out_h - 1) / float(max(1, y1 - y0))
    aligned_rgb = resample_array(rgb, float(y0), scale, cx, out_h, out_w, y_dst=0.0, fill_val=238.0, interp="bilinear").astype(np.float32)
    aligned_mask = resample_array(mask, float(y0), scale, cx, out_h, out_w, y_dst=0.0, fill_val=False, interp="nearest").astype(bool)
    return aligned_rgb, aligned_mask


def compute_adaptive_body_width(rmask, mmask, out_h=512, base_w=640, is_head=False, is_side_view=False):
    """Expand normalized canvas when wings/capes/sleeves/twintails (even asymmetric!) exceed base aspect."""
    max_req_aspect = float(base_w) / float(out_h)
    for m in (rmask, mmask):
        ys, xs = np.where(m)
        if len(ys) > 0:
            y0, y1 = int(ys.min()), int(ys.max())
            h_span = max(1, y1 - y0 + 1)
            if is_side_view and not is_head:
                cx = compute_side_view_cx(m, y0, y1)
            else:
                c0 = y0 + int((y1 - y0) * (0.15 if is_head else 0.25))
                c1 = y0 + int((y1 - y0) * (0.65 if is_head else 0.92))
                _, cxs = np.where(m[c0:c1, :])
                cx = float(np.median(cxs)) if len(cxs) else float(np.median(xs))
            half_w = max(cx - float(xs.min()), float(xs.max()) - cx)
            req_aspect = (2.0 * half_w) / float(h_span)
            max_req_aspect = max(max_req_aspect, req_aspect)
    thresh = (float(base_w) / float(out_h)) - 0.10
    if max_req_aspect > thresh:
        w = int(math.ceil((out_h * (max_req_aspect + 0.14)) / 16.0) * 16)
        return min(int(out_h * 3), max(base_w, w))
    return base_w


def evaluate_head_back(ref_path, ren_path, out_diff=None, allow_clay=False, strict_pixel_gates=False):
    rrgb, rmask = load_rgb_fg_holefilled(ref_path)
    mrgb, mmask = load_rgb_fg_holefilled(ren_path)
    canvas_w = compute_adaptive_body_width(rmask, mmask, out_h=512, base_w=512, is_head=True)
    rr, rm = align_rgb_mask(rrgb, rmask, 512, canvas_w, is_head=True)
    mr, mm = align_rgb_mask(mrgb, mmask, 512, canvas_w, is_head=True)
    rlab = rgb_to_lab(rr)
    mlab = rgb_to_lab(mr)
    rm_e = erode(rm, 2)
    mm_e = erode(mm, 2)
    rm_g = rm_e if np.any(rm_e) else rm
    mm_g = mm_e if np.any(mm_e) else mm
    rlab_s = _masked_blur(rlab, rm_g, 1.5)
    mlab_s = _masked_blur(mlab, mm_g, 1.5)
    rg = _masked_blur(lab_gradient_mag(rlab, rm_g), rm_g, 2.0)
    mg = _masked_blur(lab_gradient_mag(mlab, mm_g), mm_g, 2.0)

    shared = erode(rm & mm, 4)
    has_px, x_min, x_max, _ = row_bounds_vectorized(rm)
    widths = np.where(has_px, x_max - x_min + 1, 0)
    mid_slice = widths[110:260]
    mid_w = float(np.median(mid_slice[mid_slice > 0])) if np.any(mid_slice > 0) else 0.0
    if mid_w > 20.0:
        shoulder_start = None
        consec = 0
        for r in range(int(512 * 0.72), 512):
            jump_w = float(widths[r]) - float(widths[max(0, r - 6)])
            is_shoulder_step = (widths[r] > mid_w * 1.48) or (widths[r] > mid_w * 1.25 and jump_w > 0.22 * mid_w)
            if is_shoulder_step:
                consec += 1
                if consec >= 4:
                    shoulder_start = r - 3
                    break
            else:
                consec = 0
        if shoulder_start is not None:
            shared[shoulder_start:, :] = False

    failures = []
    warnings_list = []
    clay_detected = is_monochrome_clay(rlab, mlab, shared)
    if clay_detected and not allow_clay:
        failures.append(
            "head_back: render appears untextured/monochrome clay (check_body_likeness.py requires Stage 4-7 textured renders)"
        )

    bias_L = float(np.clip(np.median(rlab[shared, 0] - mlab[shared, 0]), -10.0, 10.0)) if np.any(shared) else 0.0
    # Gentle bounded white-balance compensation (+-1.5 a*/b*) for studio environment tint
    if np.any(shared):
        bias_ab = np.clip(np.median(rlab[shared, 1:3] - mlab[shared, 1:3], axis=0), -1.5, 1.5)
    else:
        bias_ab = np.zeros(2, dtype=np.float32)

    da_map = (mlab_s[..., 1] + bias_ab[0]) - rlab_s[..., 1]
    db_map = (mlab_s[..., 2] + bias_ab[1]) - rlab_s[..., 2]
    dCab_map = np.hypot(da_map, db_map)
    dL_adj_map = (mlab_s[..., 0] + bias_L) - rlab_s[..., 0]
    dE_adj_map = np.sqrt(dL_adj_map ** 2 + da_map ** 2 + db_map ** 2)

    band_stats = []
    ab_means = {}
    for bname, f0, f1 in HEAD_BACK_BANDS:
        bm = shared.copy()
        bm[:int(512 * f0), :] = False
        bm[int(512 * f1):, :] = False
        npx = int(np.sum(bm))
        if npx < 400:
            continue
        dCab_mean = float(np.mean(dCab_map[bm]))
        dCab_p90 = float(np.percentile(dCab_map[bm], 90))
        dE_mean = float(np.mean(dE_adj_map[bm]))
        dE_p90 = float(np.percentile(dE_adj_map[bm], 90))
        dL_raw_med = float(np.median(mlab[bm, 0] - rlab[bm, 0]))
        rdet = float(np.mean(rg[bm]))
        mdet = float(np.mean(mg[bm]))
        det_ratio = mdet / max(rdet, 1e-4)

        ab_means[bname] = (
            np.mean(rlab[bm, 1:3], axis=0),
            np.mean(mlab[bm, 1:3], axis=0),
        )
        band_stats.append({
            "band": bname,
            "pixels": npx,
            "dCab_mean": round(dCab_mean, 2),
            "dCab_p90": round(dCab_p90, 2),
            "dE_adj_mean": round(dE_mean, 2),
            "dE_adj_p90": round(dE_p90, 2),
            "dL_raw_med": round(dL_raw_med, 2),
            "ref_detail": round(rdet, 2),
            "detail_ratio": round(det_ratio, 3),
        })

        if not allow_clay:
            hb_dcab_fail = 5.8 if strict_pixel_gates else 11.5
            hb_dcab_p90_fail = 9.8 if strict_pixel_gates else 18.0
            hb_de_fail = 18.0 if strict_pixel_gates else 24.0
            if dCab_mean > hb_dcab_fail:
                failures.append(
                    f"head_back [{bname}]: chroma error ΔCab={dCab_mean:.2f} > {hb_dcab_fail:.2f} (wrong back-hair dye/hue vs views/head_back.png)"
                )
            elif dCab_mean > 5.8:
                warnings_list.append(
                    f"head_back [{bname}]: elevated chroma drift ΔCab={dCab_mean:.2f} > 5.80 (3D lighting/hue shift; advisory)"
                )
            if dCab_p90 > hb_dcab_p90_fail:
                failures.append(
                    f"head_back [{bname}]: localized chroma error ΔCab_p90={dCab_p90:.2f} > {hb_dcab_p90_fail:.2f} (spurious dye bleed or missing back accent)"
                )
            elif dCab_p90 > 9.8:
                warnings_list.append(
                    f"head_back [{bname}]: elevated localized chroma ΔCab_p90={dCab_p90:.2f} > 9.80 (advisory)"
                )
            if dE_mean > hb_de_fail:
                failures.append(
                    f"head_back [{bname}]: color error ΔE_adj={dE_mean:.2f} > {hb_de_fail:.1f}"
                )
            elif dE_mean > 18.0:
                warnings_list.append(
                    f"head_back [{bname}]: elevated color error ΔE_adj={dE_mean:.2f} > 18.0 (advisory)"
                )
            if abs(dL_raw_med) > 24.0:
                failures.append(
                    f"head_back [{bname}]: raw lightness drift |ΔL|={abs(dL_raw_med):.1f} > 24.0 (crushed black or washed-out value)"
                )
            if rdet >= 2.0 and det_ratio < 0.35:
                failures.append(
                    f"head_back [{bname}]: interior hair detail ratio {det_ratio:.2f} < 0.35 (flat featureless surface)"
                )

    if len(band_stats) == 0:
        failures.append(
            f"head_back: zero evaluable bands (eroded overlap mask empty or < 400 px per band; shared_px={int(np.sum(shared))})"
        )

    vert_shift = 0.0
    ref_vgrad = 0.0
    ren_vgrad = 0.0
    if "Upper_Back" in ab_means and "Lower_Back" in ab_means:
        v_ref = ab_means["Lower_Back"][0] - ab_means["Upper_Back"][0]
        v_ren = ab_means["Lower_Back"][1] - ab_means["Upper_Back"][1]
        ref_vgrad = float(np.linalg.norm(v_ref))
        ren_vgrad = float(np.linalg.norm(v_ren))
        vert_shift = float(np.linalg.norm(v_ren - v_ref))
        hb_vshift_fail = 4.8 if strict_pixel_gates else 9.5
        if not allow_clay and vert_shift > hb_vshift_fail:
            failures.append(
                f"head_back [Vertical_Chroma_Shift]: Lower-vs-Upper chromaticity shift {vert_shift:.2f} > {hb_vshift_fail:.2f} "
                f"(ref_grad={ref_vgrad:.2f}, model_grad={ren_vgrad:.2f} — spurious outer-back dye gradient or missing ombre)"
            )
        elif not allow_clay and vert_shift > 4.8:
            warnings_list.append(
                f"head_back [Vertical_Chroma_Shift]: elevated vertical chroma shift {vert_shift:.2f} > 4.80 (advisory)"
            )

    if out_diff:
        save_back_hair_diff(rr, mr, shared, dCab_map, out_diff)

    res_hb = {
        "view": "head_back",
        "studio_bias_L": round(bias_L, 2),
        "studio_bias_ab": [round(float(bias_ab[0]), 2), round(float(bias_ab[1]), 2)],
        "vertical_chroma_shift": round(vert_shift, 2),
        "ref_vertical_grad": round(ref_vgrad, 2),
        "model_vertical_grad": round(ren_vgrad, 2),
        "bands": band_stats,
    }
    if warnings_list:
        res_hb["warnings"] = warnings_list
    return res_hb, failures


def evaluate_body_view(ref_path, ren_path, view_name, out_diff=None, allow_clay=False, height_m=1.68, pose="auto", head_frac_hint=None, strict_pixel_gates=False):
    rrgb, rmask = load_rgb_fg_holefilled(ref_path)
    mrgb, mmask = load_rgb_fg_holefilled(ren_path)
    out_h = 512
    is_front_back = any(k in view_name.lower() for k in ("front", "back"))
    is_side_view = not is_front_back
    canvas_w = compute_adaptive_body_width(rmask, mmask, out_h=out_h, is_side_view=is_side_view)

    rr, rm = align_rgb_mask(rrgb, rmask, out_h, canvas_w, is_head=False, is_side_view=is_side_view)
    mr, mm = align_rgb_mask(mrgb, mmask, out_h, canvas_w, is_head=False, is_side_view=is_side_view)
    rlab = rgb_to_lab(rr)
    mlab = rgb_to_lab(mr)
    rm_e = erode(rm, 2)
    mm_e = erode(mm, 2)
    rm_g = _thin_preserving_mask(rm, rm_e)
    mm_g = _thin_preserving_mask(mm, mm_e)
    rlab_s = _masked_blur(rlab, rm_g, 1.5)
    mlab_s = _masked_blur(mlab, mm_g, 1.5)
    rg = _masked_blur(lab_gradient_mag(rlab, rm_g), rm_g, 2.0)
    mg = _masked_blur(lab_gradient_mag(mlab, mm_g), mm_g, 2.0)

    shared_raw = rm & mm
    shared = erode(shared_raw, 4)
    shared_narrow = erode(shared_raw, 2)
    shared_narrow_1 = erode(shared_raw, 1)
    shared_narrow_thin = shared_narrow_1 & (~dilate1(dilate1(shared_narrow)))
    shared_narrow_eff = shared_narrow | shared_narrow_thin
    shared_accent = erode(shared_raw, 3)
    failures = []
    warnings_list = []
    clay_mask = shared if np.sum(shared) >= 200 else shared_narrow_eff
    clay_detected = is_monochrome_clay(rlab, mlab, clay_mask)
    if clay_detected and not allow_clay:
        failures.append(
            f"{view_name}: render appears untextured/monochrome clay (check_body_likeness.py requires Stage 4-7 textured renders)"
        )

    bias_mask = shared if int(np.sum(shared)) >= 200 else shared_narrow_eff
    bias_L = float(np.clip(np.median(rlab[bias_mask, 0] - mlab[bias_mask, 0]), -10.0, 10.0)) if int(np.sum(bias_mask)) >= 200 else 0.0
    da_map = mlab_s[..., 1] - rlab_s[..., 1]
    db_map = mlab_s[..., 2] - rlab_s[..., 2]
    dCab_map = np.hypot(da_map, db_map)
    dL_adj_map = (mlab_s[..., 0] + bias_L) - rlab_s[..., 0]
    dE_adj_map = np.sqrt(dL_adj_map ** 2 + da_map ** 2 + db_map ** 2)

    head_frac = _estimate_head_frac_body(rm, hint_head_frac=head_frac_hint)
    cw_rows, n_int_rows, cmid_rows = _central_row_intervals(rm)
    eff_pose = pose
    if pose == "auto" and is_front_back:
        ap_f0 = head_frac + ((0.30 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.30
        ap_f1 = head_frac + ((0.46 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.46
        if int(np.sum(n_int_rows[int(out_h * ap_f0):int(out_h * ap_f1)] >= 3)) >= 10:
            eff_pose = "apose"
    bands_def = build_adaptive_likeness_bands(is_front_back, head_frac=head_frac, pose=eff_pose)

    t_f0 = head_frac + ((0.28 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.28
    t_f1 = head_frac + ((0.40 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.40
    t_r0, t_r1 = int(out_h * t_f0), int(out_h * t_f1)
    tw_slice = cw_rows[t_r0:t_r1]
    tm_slice = cmid_rows[t_r0:t_r1]
    tw_mask = tw_slice > 0.0
    torso_half_w = 0.55 * float(np.median(tw_slice[tw_mask])) if np.any(tw_mask) else 55.0
    torso_cx = float(np.median(tm_slice[tw_mask])) if np.any(tw_mask) else (canvas_w * 0.5)
    xs_dist = np.abs(np.arange(canvas_w, dtype=np.float64) - torso_cx)[None, :]

    _NARROW_BANDS = {"Footwear", "Calves_Lower_Legs", "Arms_Sleeves"}
    band_stats = []
    for bname, f0, f1, zone in bands_def:
        r0_b, r1_b = int(out_h * f0), int(out_h * f1)
        is_narrow_band = bname in _NARROW_BANDS
        bm = (shared_narrow_eff if is_narrow_band else shared).copy()
        bm[:r0_b, :] = False
        bm[r1_b:, :] = False
        bm_acc = (shared_narrow_eff if is_narrow_band else shared_accent).copy()
        bm_acc[:r0_b, :] = False
        bm_acc[r1_b:, :] = False
        ref_bm = rm.copy()
        ref_bm[:r0_b, :] = False
        ref_bm[r1_b:, :] = False
        if zone == "core":
            zone_mask = xs_dist <= torso_half_w * 1.25
        elif zone == "core_wide":
            zone_mask = xs_dist <= torso_half_w * 1.35
        elif zone == "arms":
            zone_mask = xs_dist > torso_half_w * 1.25
        else:
            zone_mask = None
        if zone_mask is not None:
            bm &= zone_mask
            bm_acc &= zone_mask
            ref_bm &= zone_mask

        npx = int(np.sum(bm))
        min_req = 180 if is_narrow_band else 300
        if is_narrow_band and npx < min_req:
            bm_fb = shared_narrow_1.copy()
            bm_fb[:r0_b, :] = False
            bm_fb[r1_b:, :] = False
            if zone_mask is not None:
                bm_fb &= zone_mask
            fb_px = int(np.sum(bm_fb))
            if fb_px > npx:
                bm = bm_fb
                bm_acc = bm_fb.copy()
                npx = fb_px
        if npx < min_req:
            if int(np.sum(ref_bm)) >= 300:
                warnings_list.append(
                    f"{view_name} [{bname}]: skipped due to low eroded overlap ({npx} px < {min_req}, ref={int(np.sum(ref_bm))} px)"
                )
            continue

        dE_mean = float(np.mean(dE_adj_map[bm]))
        dE_p90 = float(np.percentile(dE_adj_map[bm], 90))
        dCab_mean = float(np.mean(dCab_map[bm]))
        dCab_p90 = float(np.percentile(dCab_map[bm], 90))
        rdet = float(np.mean(rg[bm]))
        mdet = float(np.mean(mg[bm]))
        det_ratio = mdet / max(rdet, 1e-4)
        edge_ncc = masked_ncc(rg, mg, bm)
        l_std = float(np.std(rlab_s[bm, 0]))
        l_ncc = masked_ncc(rlab_s[..., 0], mlab_s[..., 0], bm)

        accents = check_band_accent_recall(rlab, mlab, bm_acc) if not allow_clay else []

        bentry = {
            "band": bname,
            "pixels": npx,
            "dE_adj_mean": round(dE_mean, 2),
            "dE_adj_p90": round(dE_p90, 2),
            "dCab_mean": round(dCab_mean, 2),
            "dCab_p90": round(dCab_p90, 2),
            "ref_detail": round(rdet, 2),
            "detail_ratio": round(det_ratio, 3),
            "pattern_edge_ncc": round(edge_ncc, 3),
            "ref_L_std": round(l_std, 2),
            "value_L_ncc": round(l_ncc, 3),
        }
        if accents:
            bentry["accents"] = accents
        band_stats.append(bentry)

        if not allow_clay:
            b_de_fail = 18.0 if strict_pixel_gates else 24.0
            b_dcab_fail = 6.5 if strict_pixel_gates else 12.0
            b_dcab_p90_fail = 11.0 if strict_pixel_gates else 20.0
            if dE_mean > b_de_fail:
                failures.append(
                    f"{view_name} [{bname}]: color/value error ΔE_adj={dE_mean:.1f} > {b_de_fail:.1f}"
                )
            elif dE_mean > 18.0:
                warnings_list.append(
                    f"{view_name} [{bname}]: elevated color/value error ΔE_adj={dE_mean:.1f} > 18.0 (advisory)"
                )
            if dE_p90 > 36.0:
                failures.append(
                    f"{view_name} [{bname}]: localized color error ΔE_adj_p90={dE_p90:.1f} > 36.0 "
                    f"(missing/shifted trim, ribbon, collar coverage, or lining)"
                )
            if dCab_mean > b_dcab_fail:
                failures.append(
                    f"{view_name} [{bname}]: chroma error ΔCab={dCab_mean:.1f} > {b_dcab_fail:.1f} "
                    f"(wrong garment hue, spurious dye, or reversed lining color)"
                )
            elif dCab_mean > 6.5:
                warnings_list.append(
                    f"{view_name} [{bname}]: elevated chroma drift ΔCab={dCab_mean:.1f} > 6.5 (advisory)"
                )
            if dCab_p90 > b_dcab_p90_fail:
                failures.append(
                    f"{view_name} [{bname}]: localized chroma error ΔCab_p90={dCab_p90:.1f} > {b_dcab_p90_fail:.1f}"
                )
            elif dCab_p90 > 11.0:
                warnings_list.append(
                    f"{view_name} [{bname}]: elevated localized chroma ΔCab_p90={dCab_p90:.1f} > 11.0 (advisory)"
                )
            for acc in accents:
                is_achrom = acc.get("ab_dist", acc["accent_dist"]) < 0.35 * max(acc["accent_dist"], 1e-4)
                err_tol3 = (acc["dE_tol3"] * 0.45) if is_achrom else acc["dCab_tol3"]
                if acc["area_ratio"] < 0.35 and err_tol3 > 4.5:
                    failures.append(
                        f"{view_name} [{bname}] Accent({acc['sector']}): under-exposed contrasting color "
                        f"AreaRatio={acc['area_ratio']:.2f} < 0.35 (ref={acc['ref_px']}px, ren={acc['ren_px']}px, "
                        f"ΔCab_tol3={acc['dCab_tol3']:.1f}, ΔE_tol3={acc['dE_tol3']:.1f} — missing or too-narrow trim/collar/lining/ribbon)"
                    )
                elif acc["accent_dist"] >= 15.0 and acc.get("bleed_de_from_base", 0.0) > 8.0 and (
                    acc["area_ratio"] > 3.0
                    or (
                        acc.get("bleed_band_frac", 0.0) > 0.30
                        and (acc.get("ref_frac", 0.0) <= 0.35 or acc["area_ratio"] > 1.25)
                    )
                ):
                    failures.append(
                        f"{view_name} [{bname}] Accent({acc['sector']}): excessive accent bleed "
                        f"AreaRatio={acc['area_ratio']:.2f}, bleed_band_frac={acc.get('bleed_band_frac', 0.0):.2f} "
                        f"(bleed_frac={acc.get('bleed_frac', 0.0):.2f}, "
                        f"bleed_ΔE_base={acc.get('bleed_de_from_base', 0.0):.1f} — spurious whole-garment tint/dye)"
                    )
                elif acc["accent_dist"] >= 15.0 and err_tol3 > 8.0:
                    failures.append(
                        f"{view_name} [{bname}] Accent({acc['sector']}): misplaced vivid/high-contrast accent "
                        f"ΔCab_tol3={acc['dCab_tol3']:.1f}, ΔE_tol3={acc['dE_tol3']:.1f} (shifted/wrong bow, ribbon, collar, or emblem)"
                    )

        if not allow_clay:
            min_edge_ncc = 0.44 if is_front_back else 0.35
            fail_edge_ncc = min_edge_ncc if strict_pixel_gates else (0.28 if is_front_back else 0.22)
            min_ref_det_for_ncc = 2.45
            min_det_ratio = 0.55 if is_front_back else 0.50
            min_l_ncc = 0.72 if is_front_back else 0.65
            fail_l_ncc = min_l_ncc if strict_pixel_gates else (0.58 if is_front_back else 0.50)

            if rdet >= min_ref_det_for_ncc and npx >= 1200 and edge_ncc < fail_edge_ncc:
                failures.append(
                    f"{view_name} [{bname}]: Pattern_Edge_NCC={edge_ncc:.3f} < {fail_edge_ncc:.2f} "
                    f"(missing or misaligned stripes, pleats, collar trim, ruffles, or seam lines)"
                )
            elif rdet >= min_ref_det_for_ncc and npx >= 1200 and edge_ncc < min_edge_ncc:
                warnings_list.append(
                    f"{view_name} [{bname}]: moderate Pattern_Edge_NCC={edge_ncc:.3f} < {min_edge_ncc:.2f} (3D fold parallax; advisory)"
                )
            if rdet >= 2.20 and det_ratio < min_det_ratio:
                failures.append(
                    f"{view_name} [{bname}]: Detail_Density_Ratio={det_ratio:.2f} < {min_det_ratio:.2f} "
                    f"(flat/under-detailed garment surface vs reference folds/cuffs/stitching)"
                )
            if l_std >= 12.0 and npx >= 1200 and l_ncc < fail_l_ncc:
                failures.append(
                    f"{view_name} [{bname}]: Value_Layout L-NCC={l_ncc:.3f} < {fail_l_ncc:.2f} "
                    f"(major light/dark region mismatch such as hair/collar/garment occlusion)"
                )
            elif l_std >= 12.0 and npx >= 1200 and l_ncc < min_l_ncc:
                warnings_list.append(
                    f"{view_name} [{bname}]: moderate Value_Layout L-NCC={l_ncc:.3f} < {min_l_ncc:.2f} (advisory)"
                )

    if len(band_stats) == 0:
        failures.append(
            f"{view_name}: zero evaluable bands (eroded overlap mask empty or < 300 px per band; shared_px={int(np.sum(shared))})"
        )

    back_hair_hem = None
    overhang_mask = None
    if "back" in view_name.lower():
        r_hcc, r_hok = extract_crown_back_hair_mask(rlab, rm, head_frac=head_frac)
        m_hcc, m_hok = extract_crown_back_hair_mask(mlab, mm, head_frac=head_frac)
        if r_hok and (not m_hok) and (not allow_clay):
            r_px = int(np.sum(r_hcc))
            m_px = int(np.sum(m_hcc))
            if m_px >= int(r_px * 1.45):
                failures.append(
                    f"body_back [Back_Hair_Hem]: model back-hair region bled/merged into coat or extended excessively "
                    f"(model_px={m_px} vs ref_px={r_px})"
                )
            else:
                warnings_list.append(
                    f"body_back [Back_Hair_Hem]: skipped because model back-hair crown extraction did not validate (model_px={m_px}, ref_px={r_px})"
                )
        if r_hok and m_hok:
            mpp = (height_m * 1000.0) / float(out_h)
            r_ys = np.where(r_hcc)[0]
            m_ys = np.where(m_hcc)[0]
            r_p995 = float(np.percentile(r_ys, 99.5))
            m_p995 = float(np.percentile(m_ys, 99.5))
            max_hem_diff_mm = (m_p995 - r_p995) * mpp

            r_col_has, _, r_col_max, r_col_cnt = row_bounds_vectorized(r_hcc.T)
            m_col_has, _, m_col_max, m_col_cnt = row_bounds_vectorized(m_hcc.T)
            ref_bot = np.where(r_col_has & (r_col_cnt >= 4), r_col_max, -1).astype(np.int32)
            ren_bot = np.where(m_col_has & (m_col_cnt >= 4), m_col_max, -1).astype(np.int32)

            tol_over_mm = np.empty(0, dtype=np.float64)
            tol_abs_mm = np.empty(0, dtype=np.float64)
            overhang_mask = np.zeros((out_h, canvas_w), dtype=bool)
            if canvas_w >= 5:
                ref_for_min = np.where(ref_bot >= 0, ref_bot, out_h + 10)
                nbr_max = np.maximum.reduce([ref_bot[k:canvas_w - 4 + k] for k in range(5)])
                nbr_min = np.minimum.reduce([ref_for_min[k:canvas_w - 4 + k] for k in range(5)])
                ref_mid = ref_bot[2:-2]
                ren_mid = ren_bot[2:-2]
                valid_col = (ref_mid >= 0) & (ren_mid >= 0)
                if np.any(valid_col):
                    over_px = ren_mid[valid_col] - nbr_max[valid_col]
                    short_px = nbr_min[valid_col] - ren_mid[valid_col]
                    tol_over_mm = np.maximum(0, over_px).astype(np.float64) * mpp
                    tol_abs_mm = np.maximum(np.maximum(0, over_px), short_px).astype(np.float64) * mpp
                    ov_sel = valid_col & ((ren_mid - nbr_max) > 2)
                    if np.any(ov_sel):
                        ov_xs = np.flatnonzero(ov_sel) + 2
                        y_grid = np.arange(out_h, dtype=np.int32)[:, None]
                        y_lo = (nbr_max[ov_sel] + 1)[None, :]
                        y_hi = ren_mid[ov_sel][None, :]
                        overhang_mask[:, ov_xs] = m_hcc[:, ov_xs] & (y_grid >= y_lo) & (y_grid <= y_hi)

            if tol_abs_mm.size > 0:
                col_p95_mm = float(np.percentile(tol_abs_mm, 95))
                col_max_over_mm = float(np.max(tol_over_mm))
                back_hair_hem = {
                    "max_hem_diff_mm": round(max_hem_diff_mm, 1),
                    "col_hem_p95_mm": round(col_p95_mm, 1),
                    "col_max_overhang_mm": round(col_max_over_mm, 1),
                }
                if abs(max_hem_diff_mm) > 28.0:
                    failures.append(
                        f"body_back [Back_Hair_Hem]: lowest back-hair reach drift {max_hem_diff_mm:+.1f} mm "
                        f"(limit ±28.0 mm — back-hair locks/side curls extend too far below or stop short of reference hem)"
                    )
                if col_p95_mm > 32.0:
                    failures.append(
                        f"body_back [Back_Hair_Hem]: column hem error p95={col_p95_mm:.1f} mm > 32.0 mm"
                    )
                if col_max_over_mm > 44.0:
                    failures.append(
                        f"body_back [Back_Hair_Hem]: localized lock/curl overhang {col_max_over_mm:+.1f} mm > 44.0 mm "
                        f"(trim excess hanging back/side-back curls to match views/body_back.png & views/head_back.png)"
                    )

    if out_diff:
        save_body_diff(rr, mr, bias_mask, dE_adj_map, dCab_map, rg, mg, bands_def, out_diff, overhang_mask=overhang_mask)

    res = {
        "view": view_name,
        "canvas_width_px": canvas_w,
        "studio_bias_L": round(bias_L, 2),
        "bands": band_stats,
    }
    if warnings_list:
        res["warnings"] = warnings_list
    if back_hair_hem is not None:
        res["back_hair_hem"] = back_hair_hem
    return res, failures
