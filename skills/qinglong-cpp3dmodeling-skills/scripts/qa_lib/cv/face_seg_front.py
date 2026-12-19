"""Front-view face aperture & exposed skin segmentation in coarse-normalized space."""

import numpy as np

from .image_ops import (
    dilate1,
    erode1,
    fill_internal_holes,
    flood_from_seeds,
    keep_significant_components,
    label_components,
    rgb_to_lab,
    sobel_grad,
)
from .face_anchors import (
    _W_LAB,
    _compute_min_dist_to_labs,
    _detect_eye_y_prior,
    _filter_sampled_skins,
    _is_colored_semantic_mask,
    _map_anchors_to_coarse,
    _sample_patch_labs,
    compute_feat_map,
    parse_semantic_mask,
)


def segment_front_face(rgb, fg, mask_rgb=None, ref_prior=None, coarse_meta=None):
    H, W = fg.shape
    if not np.any(fg):
        empty = np.zeros((H, W), dtype=bool)
        skin_default = np.array([86.0, 4.0, 4.0], dtype=np.float32)
        hair_default = np.array([25.0, 0.0, 0.0], dtype=np.float32)
        return {
            "exposed_skin": empty.copy(),
            "face_aperture": empty.copy(),
            "feat_map": np.zeros((H, W), dtype=np.float32),
            "eye_mask": None,
            "chin_y": max(0, int(H * 0.68)),
            "face_cx": float(W) * 0.5,
            "skin_lab": skin_default,
            "hair_lab": hair_default,
            "hair_labs": [hair_default],
            "bridge_hair_labs": [hair_default],
            "lab_c": np.zeros((H, W, 3), dtype=np.float32),
            "used_semantic_mask": False,
            "used_anchors": False,
            "ref_skin_seg_suspect": True,
            "crown_y_anchor_c": None,
        }
    lab = rgb_to_lab(rgb)
    L = lab[..., 0]
    grad = sobel_grad(L)
    anc_c = _map_anchors_to_coarse(ref_prior, coarse_meta, H, W)
    non_face_mask = anc_c["non_face_mask"]

    if mask_rgb is not None:
        is_sem_color = _is_colored_semantic_mask(mask_rgb)
        if is_sem_color:
            raw_skin, raw_ap, feat_mask, hair_mask = parse_semantic_mask(mask_rgb, fg)
        else:
            raw_ap = fill_internal_holes(fg & (mask_rgb.mean(axis=2) > 128.0))
            raw_skin = raw_ap
            feat_mask = np.zeros_like(fg)
            hair_mask = fg & (~raw_ap)
        fys, fxs = np.where(raw_ap)
        if len(fys) > 100:
            skin_pix = lab[raw_skin & (grad < 5.0)]
            if len(skin_pix) <= 20:
                skin_pix = lab[raw_skin]
            skin_lab = np.median(skin_pix, axis=0) if len(skin_pix) > 20 else np.array([86.0, 4.0, 4.0], dtype=np.float32)
            if is_sem_color:
                r_m, g_m, b_m = mask_rgb[..., 0], mask_rgb[..., 1], mask_rgb[..., 2]
                pure_hair = fg & (r_m > 140) & (g_m < 110) & (b_m < 110)
            else:
                pure_hair = fg & (~raw_ap)
            hair_pix = lab[pure_hair & (grad < 8.0)]
            if len(hair_pix) <= 20:
                hair_pix = lab[pure_hair]
            hair_lab = np.median(hair_pix, axis=0) if len(hair_pix) > 20 else np.array([30.0, 0.0, 0.0], dtype=np.float32)
            cx_f = float(np.median(fxs))
            if is_sem_color:
                eys = np.where(feat_mask)[0]
                eye_y_est = int(np.median(eys)) if len(eys) > 20 else int(np.percentile(fys, 45))
                ys_fg_sem = np.where(fg)[0]
                y_top_sem = int(ys_fg_sem.min()) if len(ys_fg_sem) else int(fys.min())
                h_span_sem = min(float(H), max(40.0, float(eye_y_est - y_top_sem) / 0.55))
                if anc_c["chin_y"] is not None and anc_c["chin_y"] > y_top_sem + 20:
                    h_span_sem = min(h_span_sem, float(anc_c["chin_y"] - y_top_sem))
                below_eyes = np.arange(H)[:, None] > (eye_y_est + 12)
                chin_barrier = below_eyes & ((grad > 4.2) | ((skin_lab[0] - L) > 16.0) | ((L - skin_lab[0]) > 18.0))
                seed_zone = np.zeros_like(fg)
                dy_seed = min(55, max(14, int(round(0.15 * h_span_sem))))
                dx_seed = min(65, max(18, int(round(0.18 * h_span_sem))))
                seed_zone[max(0, eye_y_est + 4):min(H, eye_y_est + dy_seed), max(0, int(cx_f - dx_seed)):min(W, int(cx_f + dx_seed))] = True
                seeds = np.argwhere(raw_skin & seed_zone & (~chin_barrier))
                if len(seeds) >= 10:
                    lower_flood = flood_from_seeds(raw_skin & (~chin_barrier), seeds)
                    lower_clean = keep_significant_components(lower_flood, min_rel_frac=0.15, min_px=25)
                    lower_clean = lower_clean | (dilate1(lower_clean) & raw_skin)
                    raw_below_cnt = int((raw_skin & below_eyes).sum())
                    lower_below_cnt = int((lower_clean & below_eyes).sum())
                    if anc_c["chin_y"] is None and raw_below_cnt > 50 and lower_below_cnt < int(0.30 * raw_below_cnt):
                        exposed_skin = raw_skin
                    else:
                        exposed_skin = (raw_skin & (~below_eyes)) | lower_clean
                else:
                    exposed_skin = raw_skin
                face_aperture = fill_internal_holes((exposed_skin | feat_mask) & (~hair_mask)) & (~hair_mask)
            else:
                exposed_skin = raw_ap
                face_aperture = raw_ap
            face_aperture &= (~non_face_mask)
            exposed_skin &= (~non_face_mask)
            if anc_c["chin_y"] is not None:
                chin_y = anc_c["chin_y"]
            else:
                mid_ys = np.where(face_aperture[:, max(0, int(cx_f - 20)):min(W, int(cx_f + 20))])[0]
                chin_y = int(mid_ys.max()) if len(mid_ys) else int(fys.max())
            face_aperture[chin_y + 1:, :] = False
            exposed_skin[chin_y + 1:, :] = False
            return {
                "exposed_skin": exposed_skin,
                "face_aperture": face_aperture,
                "feat_map": compute_feat_map(lab, skin_lab, face_aperture),
                "eye_mask": feat_mask if is_sem_color else None,
                "chin_y": chin_y,
                "face_cx": cx_f,
                "skin_lab": skin_lab,
                "hair_lab": hair_lab,
                "lab_c": lab,
                "used_semantic_mask": True,
                "used_anchors": bool(anc_c["has_anchors"]),
                "ref_skin_seg_suspect": False,
                "crown_y_anchor_c": anc_c["crown_y"],
            }

    # 1. Hair prototypes (anchors hair_samples_xy + traits.json hair_* hexes + crown_roi)
    crown_roi = np.zeros_like(fg)
    crown_roi[int(H * 0.04):int(H * 0.22), int(W * 0.30):int(W * 0.70)] = True
    cpix = lab[fg & (~non_face_mask) & crown_roi & (grad < 8.0)]
    if len(cpix) < 50:
        cpix = lab[fg & (~non_face_mask) & crown_roi]
    crown_hair_lab = np.median(cpix, axis=0) if len(cpix) else np.array([25.0, 0.0, 0.0], dtype=np.float32)

    hair_labs = []
    bridge_hair_labs = []
    prior_bridge_labs = []
    if anc_c["hair_samples"]:
        samp_hl = _sample_patch_labs(fg, lab, grad, anc_c["hair_samples"], non_face_mask=non_face_mask, max_grad=8.0)
        hair_labs.extend(samp_hl)
        bridge_hair_labs.extend(samp_hl)
        prior_bridge_labs.extend(samp_hl)
    if ref_prior and ref_prior.get("hair_labs_prior"):
        p_br = ref_prior.get("bridge_hair_labs_prior") or ref_prior["hair_labs_prior"]
        hair_labs.extend(ref_prior["hair_labs_prior"])
        bridge_hair_labs.extend(p_br)
        prior_bridge_labs.extend(p_br)
    if not anc_c["hair_samples"]:
        skip_crown = False
        if ref_prior and ref_prior.get("skin_lab_prior") is not None and hair_labs:
            if float(np.linalg.norm((crown_hair_lab - ref_prior["skin_lab_prior"]) * _W_LAB)) < 9.0:
                skip_crown = True
        if not skip_crown:
            hair_labs.append(crown_hair_lab)
            # Only append crown_hair_lab to bridge_hair_labs when no prior exists OR it matches prior hair (not headwear!)
            crown_matches_prior = (
                (not prior_bridge_labs)
                or min(float(np.linalg.norm((crown_hair_lab - hl) * _W_LAB)) for hl in prior_bridge_labs) < 22.0
            )
            if crown_matches_prior:
                bridge_hair_labs.append(crown_hair_lab)
    if not hair_labs:
        hair_labs = [crown_hair_lab]
    if not bridge_hair_labs:
        bridge_hair_labs = list(hair_labs)
    hair_lab = hair_labs[0]

    # 2. Locate eye band & estimate skin prototype (Tier 2 Anchors / Tier 3 Traits / Tier 4 Eye-First CV)
    ys_fg = np.where(fg)[0]
    y_top = int(ys_fg.min())
    skin_lab_prior = ref_prior.get("skin_lab_prior") if ref_prior else None
    explicit_hair = bool((ref_prior and ref_prior.get("hair_labs_prior")) or anc_c["hair_samples"])

    if anc_c["eye_boxes"]:
        eye_y_prior = float(np.median([0.5 * (b[1] + b[3]) for b in anc_c["eye_boxes"]]))
    elif skin_lab_prior is not None:
        d_sp = np.linalg.norm((lab - skin_lab_prior[None, None, :]) * _W_LAB[None, None, :], axis=2)
        d_hm = _compute_min_dist_to_labs(lab, hair_labs)
        up_zone = np.zeros_like(fg)
        up_zone[int(H * 0.15):int(H * 0.62), int(W * 0.22):int(W * 0.78)] = True
        up_zone &= (~non_face_mask)
        min_sp_sep = min((float(np.linalg.norm((skin_lab_prior - hl) * _W_LAB)) for hl in hair_labs), default=99.0)
        sk_cand = fg & up_zone & (d_sp < 16.0) & (grad < 5.0)
        if explicit_hair and min_sp_sep > 7.5:
            sk_cand &= (d_sp < d_hm * 0.95)
        eye_y_prior = _detect_eye_y_prior(fg, lab, grad, view_mode="front", non_face_mask=non_face_mask)
        if eye_y_prior is None and int(sk_cand.sum()) >= 80:
            sk_ys = np.where(sk_cand)[0]
            eye_y_prior = float(np.percentile(sk_ys, 22))
    else:
        eye_y_prior = _detect_eye_y_prior(fg, lab, grad, view_mode="front", non_face_mask=non_face_mask)

    # Preliminary head height span so bust-cropped portraits never push cheek seeds into neck/collar
    h_span_pre = float(H)
    if anc_c["chin_y"] is not None and anc_c["chin_y"] > y_top + 20:
        h_span_pre = min(h_span_pre, float(anc_c["chin_y"] - y_top))
    elif anc_c["face_box"] is not None:
        fb_h_pre = float(anc_c["face_box"][3] - anc_c["face_box"][1])
        if fb_h_pre >= 20.0:
            h_span_pre = min(h_span_pre, max(fb_h_pre * 1.35, float(anc_c["face_box"][3] - y_top)))
    elif eye_y_prior is not None and eye_y_prior > y_top + 20.0:
        h_span_pre = min(h_span_pre, max(60.0, float(eye_y_prior - y_top) / 0.52))

    if anc_c["face_box"] is not None:
        fb_x0, fb_y0, fb_x1, fb_y1 = anc_c["face_box"]
        fb_cx = 0.5 * (fb_x0 + fb_x1)
        fb_hw = 0.34 * (fb_x1 - fb_x0)
        seed_x0 = max(fb_x0, int(round(fb_cx - fb_hw)))
        seed_x1 = min(fb_x1, int(round(fb_cx + fb_hw)))
        if eye_y_prior is not None:
            seed_y0 = max(fb_y0, int(round(eye_y_prior + 4)))
            seed_y1 = min(fb_y1, max(seed_y0 + 18, int(round(eye_y_prior + 0.18 * h_span_pre))))
            if anc_c["chin_y"] is not None:
                seed_y1 = min(seed_y1, max(seed_y0 + 8, anc_c["chin_y"] - 2))
        else:
            seed_y0 = max(0, int(round(fb_y0 + 0.35 * (fb_y1 - fb_y0))))
            seed_y1 = min(H, int(round(fb_y0 + 0.82 * (fb_y1 - fb_y0))))
    elif eye_y_prior is not None:
        seed_y0 = max(0, int(round(eye_y_prior + 0.042 * h_span_pre)))
        seed_y1 = min(H, max(seed_y0 + 18, int(round(eye_y_prior + 0.135 * h_span_pre))))
        seed_x0, seed_x1 = int(W * 0.36), int(W * 0.64)
    else:
        seed_y0, seed_y1 = int(H * 0.46), int(H * 0.72)
        seed_x0, seed_x1 = int(W * 0.34), int(W * 0.66)

    seed_roi = np.zeros_like(fg)
    seed_roi[seed_y0:max(seed_y0 + 1, seed_y1), seed_x0:max(seed_x0 + 1, seed_x1)] = True
    seed_roi &= (~non_face_mask)

    eye_excl = np.zeros_like(fg)
    for eb in anc_c["eye_boxes"]:
        eye_excl[eb[1]:eb[3], eb[0]:eb[2]] = True

    d_hair_img = _compute_min_dist_to_labs(lab, hair_labs)
    sampled_skins = _sample_patch_labs(fg, lab, grad, anc_c["skin_samples"], non_face_mask=non_face_mask, max_grad=6.0) if anc_c["skin_samples"] else []
    sampled_skins = _filter_sampled_skins(sampled_skins, skin_lab_prior, hair_labs, explicit_hair)
    if sampled_skins:
        skin_lab = np.median(np.vstack(sampled_skins), axis=0).astype(np.float32)
    elif skin_lab_prior is not None:
        d_sp_roi = np.linalg.norm((lab - skin_lab_prior[None, None, :]) * _W_LAB[None, None, :], axis=2)
        ref_pix = lab[fg & seed_roi & (~eye_excl) & (grad < 4.5) & (d_sp_roi < 16.0) & (d_sp_roi < d_hair_img * 0.96)]
        skin_lab = np.median(ref_pix, axis=0).astype(np.float32) if len(ref_pix) >= 30 else skin_lab_prior.copy()
    else:
        cand_mask = fg & seed_roi & (~eye_excl) & (grad < 4.5)
        cand_lab = lab[cand_mask]
        if len(cand_lab) < 40:
            cand_mask = fg & seed_roi & (~eye_excl)
            cand_lab = lab[cand_mask]
        if len(cand_lab) > 40:
            d_hair = d_hair_img[cand_mask]
            if float(np.mean(cand_lab[..., 0] >= 48.0)) > 0.35:
                bright_sel = cand_lab[..., 0] >= 48.0
                # Do not discard dark skin (L<48) when bright pixels are actually blonde/white bangs matching hair_labs
                if int(bright_sel.sum()) >= 30 and float(np.median(d_hair[bright_sel])) > 14.0:
                    cand_lab = cand_lab[bright_sel]
                    d_hair = d_hair[bright_sel]
            if float(np.percentile(d_hair, 70)) > 16.0:
                non_hair = cand_lab[d_hair > 14.0]
                skin_lab = np.median(non_hair if len(non_hair) >= 20 else cand_lab, axis=0).astype(np.float32)
            elif eye_y_prior is not None:
                cy0 = max(seed_y0, int(round(eye_y_prior + 0.045 * h_span_pre)))
                cy1 = min(seed_y1, max(cy0 + 12, int(round(eye_y_prior + 0.125 * h_span_pre))))
                cp = lab[fg & (~eye_excl) & (~non_face_mask) & (grad < 4.0) & (np.arange(H)[:, None] >= cy0) & (np.arange(H)[:, None] < cy1) & (np.arange(W)[None, :] >= int(W * 0.39)) & (np.arange(W)[None, :] < int(W * 0.61))]
                skin_lab = np.median(cp if len(cp) >= 20 else cand_lab, axis=0).astype(np.float32)
            else:
                skin_lab = np.median(cand_lab, axis=0).astype(np.float32)
        else:
            skin_lab = np.array([88.0, 4.0, 5.0], dtype=np.float32)

    sep = min((float(np.linalg.norm((skin_lab - hl) * _W_LAB)) for hl in hair_labs), default=0.0)
    max_sep = max((float(np.linalg.norm((skin_lab - hl) * _W_LAB)) for hl in hair_labs), default=0.0)
    sep_thr = 9.0 if eye_y_prior is not None else 12.0
    has_distinct_hair = (sep > 7.5 and max_sep > 12.0) if explicit_hair else (sep > sep_thr)
    d_skin = np.linalg.norm((lab - skin_lab[None, None, :]) * _W_LAB[None, None, :], axis=2)

    if explicit_hair and sep < 20.0:
        skin_tol = max(12.0, min(26.0, sep * 0.72))
    else:
        skin_tol = max(13.0, min(26.0, sep * 0.48 if has_distinct_hair else 16.0))
    if has_distinct_hair:
        ratio_k = 0.92 if explicit_hair else 0.88
        skin_like = fg & (~non_face_mask) & (d_skin < skin_tol) & (d_skin < d_hair_img * ratio_k)
    else:
        # Bald / buzzcut head: hair_lab ~ skin_lab, do not pit hair against skin
        skin_like = fg & (~non_face_mask) & (d_skin < skin_tol)

    strong_edge = grad > 4.5
    # Contrast stroke detects dark outlines on light skin AND bright/dark strokes on dark skin
    stroke_bar = ((skin_lab[0] - L) > 12.0) if skin_lab[0] >= 45.0 else (np.abs(skin_lab[0] - L) > 18.0)
    barrier = (~skin_like) | strong_edge | stroke_bar

    # Seed across left & right mid-cheeks just below eyes (avoids neck stubs & chest hair)
    strict_seed = np.zeros_like(fg)
    if eye_y_prior is not None:
        st_y0 = max(seed_y0, int(round(eye_y_prior + 8)))
        st_y1 = min(seed_y1, max(st_y0 + 10, int(round(eye_y_prior + 0.13 * h_span_pre))))
        if anc_c["chin_y"] is not None:
            st_y1 = min(st_y1, max(st_y0 + 6, anc_c["chin_y"] - 3))
    else:
        st_y0, st_y1 = int(H * 0.48), int(H * 0.66)
    st_x0 = max(0, seed_x0 - int(0.02 * W))
    st_x1 = min(W, seed_x1 + int(0.02 * W))
    strict_seed[st_y0:max(st_y0 + 1, st_y1), st_x0:max(st_x0 + 1, st_x1)] = True
    strict_seed &= (~non_face_mask)
    seed_pts = np.argwhere(skin_like & strict_seed & (~barrier) & (d_skin < skin_tol * 0.65))
    if len(seed_pts) < 10:
        seed_pts = np.argwhere(skin_like & seed_roi & (~barrier))
    if len(seed_pts) < 10 and anc_c["skin_samples"]:
        for sx, sy in anc_c["skin_samples"]:
            ix, iy = max(0, min(W - 1, int(round(sx)))), max(0, min(H - 1, int(round(sy))))
            if skin_like[iy, ix]:
                seed_pts = np.vstack([seed_pts, np.array([[iy, ix]])]) if len(seed_pts) else np.array([[iy, ix]])

    face_box = np.zeros_like(fg)
    if anc_c["face_box"] is not None:
        fb_x0, fb_y0, fb_x1, fb_y1 = anc_c["face_box"]
        if anc_c["chin_y"] is not None:
            fb_y1 = min(fb_y1, anc_c["chin_y"] + 2)
        face_box[fb_y0:max(fb_y0 + 1, fb_y1), fb_x0:fb_x1] = True
    else:
        if not has_distinct_hair:
            top_box_y = int(H * 0.02)
        elif eye_y_prior is not None:
            top_box_y = max(int(H * 0.04), int(round(eye_y_prior - 0.18 * h_span_pre)))
        else:
            top_box_y = int(H * 0.16)
        bot_box_y = int(H * 0.96)
        if anc_c["chin_y"] is not None:
            bot_box_y = min(bot_box_y, anc_c["chin_y"] + 2)
        face_box[top_box_y:max(top_box_y + 1, bot_box_y), int(W * 0.20):int(W * 0.80)] = True
    face_box &= (~non_face_mask)

    flooded = flood_from_seeds(face_box & (~barrier), seed_pts)
    main_core = keep_significant_components(flooded, min_rel_frac=0.15, min_px=25)
    main_face = main_core | (dilate1(main_core) & skin_like & (~stroke_bar) & face_box)

    fys, fxs = np.where(main_face)
    if len(fys) > 50:
        face_cx = float(np.median(fxs))
        mid_ys = np.where(main_face[:, max(0, int(face_cx - 24)):min(W, int(face_cx + 24))])[0]
        chin_y = anc_c["chin_y"] if anc_c["chin_y"] is not None else (int(mid_ys.max()) if len(mid_ys) > 5 else int(fys.max()))
        main_face[chin_y + 1:, :] = False
        fys, fxs = np.where(main_face)
        if len(fxs):
            fx0, fx1 = int(fxs.min()), int(fxs.max())
        else:
            fx0, fx1 = int(W * 0.30), int(W * 0.70)
    else:
        face_cx = W * 0.5
        chin_y = anc_c["chin_y"] if anc_c["chin_y"] is not None else int(H * 0.68)
        fx0, fx1 = int(W * 0.30), int(W * 0.70)

    # Forehead skin islands above eyes (separated by bangs/brows) within [fx0..fx1] & face_box
    forehead_roi = np.zeros_like(fg)
    fh_top = max(0, y_top + 1) if not has_distinct_hair else int(y_top + 0.18 * (chin_y - y_top))
    if anc_c["face_box"] is not None:
        fh_top = max(fh_top, anc_c["face_box"][1])
    elif eye_y_prior is not None:
        fh_top = max(fh_top, int(round(eye_y_prior - 0.16 * H)))
    fh_bot = int(chin_y - 0.16 * (chin_y - y_top))
    forehead_roi[fh_top:max(fh_top + 1, fh_bot), max(0, fx0 - 4):min(W, fx1 + 4)] = True
    forehead_roi &= face_box
    fh_raw = skin_like & forehead_roi & (~stroke_bar) & (~strong_edge)
    fh_clean = dilate1(erode1(fh_raw)) & skin_like & (~stroke_bar) & face_box
    exposed_skin = main_face | fh_clean

    # Bridge thin horizontal brows/creases (<=10px) AND full eye openings (INCLUDING bright sclera/irises on dark skin!)
    if has_distinct_hair:
        d_hair_bridge = _compute_min_dist_to_labs(lab, bridge_hair_labs)
        hair_like = fg & (d_hair_bridge < d_skin * 0.85) & (d_hair_bridge < max(20.0, sep * 0.55))
    else:
        hair_like = np.zeros_like(fg)

    eye_bridge = np.zeros_like(fg)
    lash_rim_keep = np.zeros_like(fg)
    feat_c = compute_feat_map(lab, skin_lab, fg)
    eye_box_zone = dilate1(dilate1(eye_excl)) if anc_c["eye_boxes"] else None
    skin_L = float(skin_lab[0])
    h_span = max(1, chin_y - y_top)
    max_eye_gap = int(0.32 * h_span)
    max_eye_gap_box = int(0.38 * h_span)
    eye_band_lo = int(y_top + 0.44 * h_span)
    eye_band_hi = int(y_top + 0.86 * h_span)
    if eye_y_prior is not None:
        eb_span = min(float(H), float(h_span) * 1.15)
        eye_band_lo = min(eye_band_lo, max(0, int(round(eye_y_prior - 0.13 * eb_span))))
        eye_band_hi = max(eye_band_hi, min(chin_y, int(round(eye_y_prior + 0.13 * eb_span))))

    # Identify outer/inner crown-connected bangs using bridge_hair_labs (plus crown_hair_lab only when not
    # headwear-contaminated). For dark hair (L < 50), preserve >=2px vertical bangs (height >= 3) while severing
    # 1-2px horizontal eyelashes; for near-white/silver hair (L > 88, C < 8), prevent flood from entering sclera!
    crown_bang_labs = list(bridge_hair_labs)
    if (not prior_bridge_labs) and (crown_hair_lab is not None):
        if not any(float(np.linalg.norm((crown_hair_lab - hl) * _W_LAB)) < 1e-3 for hl in crown_bang_labs):
            crown_bang_labs.append(crown_hair_lab)
    has_near_white_hair = any(
        float(hl[0]) > 88.0 and float(np.hypot(hl[1], hl[2])) < 8.0 for hl in crown_bang_labs
    )
    sclera_guard = np.zeros_like(fg)
    in_eye_y = (np.arange(H)[:, None] >= eye_band_lo) & (np.arange(H)[:, None] <= eye_band_hi)
    if has_distinct_hair and has_near_white_hair:
        C_img = np.hypot(lab[..., 1], lab[..., 2])
        near_white_px = (L > 88.0) & (C_img < 8.0)
        dark_eye_px = fg & in_eye_y & (L < max(22.0, min(45.0, skin_L - 10.0)))
        near_dark_eye = dark_eye_px.copy()
        for _ in range(3):
            near_dark_eye = dilate1(near_dark_eye)
        sclera_guard = near_white_px & in_eye_y & (grad > 4.0) & near_dark_eye
        if eye_box_zone is not None:
            sclera_guard |= near_white_px & eye_box_zone & (
                near_dark_eye | (grad > 4.0) | (L >= max(90.0, skin_L + 10.0))
            )
        if skin_L < 63.0 and np.any(dark_eye_px):
            # On dark skin, protect white sclera sitting below a dark upper eyelash & beside a dark iris
            cs_y = np.pad(np.cumsum(dark_eye_px.astype(np.int32), axis=0), ((1, 0), (0, 0)), mode="constant")
            y_idx = np.arange(H)
            y_prev = np.maximum(0, y_idx - 22)
            has_dark_above = (cs_y[y_idx, :] - cs_y[y_prev, :]) > 0
            cs_x = np.pad(np.cumsum(dark_eye_px.astype(np.int32), axis=1), ((0, 0), (1, 0)), mode="constant")
            x_idx = np.arange(W)
            x_l = np.maximum(0, x_idx - 16)
            x_r = np.minimum(W, x_idx + 17)
            has_dark_row = (cs_x[:, x_r] - cs_x[:, x_l]) > 0
            sclera_guard |= near_white_px & in_eye_y & has_dark_above & has_dark_row

    if has_distinct_hair:
        d_crown_hair = _compute_min_dist_to_labs(lab, crown_bang_labs)
        outer_hair_like = fg & (d_crown_hair < d_skin * 0.88) & (d_crown_hair < max(20.0, sep * 0.58))
        p_oh = np.pad(outer_hair_like, 1, mode="constant", constant_values=False)
        oh_erode_v = p_oh[:-2, 1:-1] & p_oh[1:-1, 1:-1] & p_oh[2:, 1:-1]
        oh_has_h2 = outer_hair_like & (p_oh[1:-1, :-2] | p_oh[1:-1, 2:])
        oh_dark_dom = erode1(outer_hair_like) | (oh_erode_v & oh_has_h2)
        oh_dom = np.where(L < 50.0, oh_dark_dom, outer_hair_like) & (~sclera_guard)

        # Seed above eye_band_lo AND directly below crown headwear (so beret-covered bangs still connect!)
        seed_mask_oh = oh_dom & (np.arange(H)[:, None] < max(1, eye_band_lo))
        hw_lim_y = min(chin_y, eye_band_lo + max(8, int(0.12 * h_span)))
        crown_hw_dom = fg & (~exposed_skin) & (~outer_hair_like) & (np.arange(H)[:, None] < hw_lim_y)
        crown_hw_seeds = np.argwhere(crown_hw_dom & (np.arange(H)[:, None] < max(1, int(y_top + 0.30 * h_span))))
        if len(crown_hw_seeds) >= 20:
            crown_hw_mask = flood_from_seeds(crown_hw_dom, crown_hw_seeds)
            seed_mask_oh |= oh_dom & dilate1(crown_hw_mask) & (np.arange(H)[:, None] < hw_lim_y)
        oh_seeds = np.argwhere(seed_mask_oh)
        if len(oh_seeds) >= 6:
            crown_bang_core = flood_from_seeds(oh_dom, oh_seeds)
            crown_bang_mask = (crown_bang_core | (dilate1(crown_bang_core) & outer_hair_like)) & (~sclera_guard)
        else:
            crown_bang_mask = np.zeros_like(fg)
    else:
        crown_bang_mask = np.zeros_like(fg)

    sclera_L_thr = max(87.0, skin_L + 3.0) if skin_L >= 63.0 else max(60.0, min(84.0, skin_L + 10.0))
    hair_like_h = hair_like & (~sclera_guard)

    def _mark_eye_gap(ya_i, yb_i, col_x, seg_nh):
        eye_bridge[ya_i + 1:yb_i, col_x] |= seg_nh
        if eye_box_zone is not None:
            eb_seg = eye_box_zone[ya_i + 1:yb_i, col_x]
            if np.any(eb_seg):
                rim = seg_nh & eb_seg
                if np.any(rim):
                    for _ in range(3):
                        nxt = rim.copy()
                        nxt[1:] |= rim[:-1]
                        nxt[:-1] |= rim[1:]
                        rim = nxt & eb_seg
                    eye_bridge[ya_i + 1:yb_i, col_x] |= rim
                    lash_rim_keep[ya_i + 1:yb_i, col_x] |= rim

    for x in range(max(0, fx0), min(W, fx1 + 1)):
        col_skin = np.where(exposed_skin[:chin_y, x])[0]
        if len(col_skin) < 4:
            continue
        diffs = np.diff(col_skin)
        gap_idxs = np.where(diffs > 1)[0]
        for gi in gap_idxs:
            ya = int(col_skin[gi])
            yb = int(col_skin[gi + 1])
            gap_h = yb - ya - 1
            if ya < eye_band_lo or yb > eye_band_hi:
                continue
            in_eye_box = bool(eye_box_zone is not None and np.any(eye_box_zone[ya + 1:yb, x]))
            lim_h = max_eye_gap_box if in_eye_box else max_eye_gap
            # Inside explicit eye_boxes, only block crown-connected outer bangs (so colored/pink irises matching
            # inner back-hair dye are never punched out as holes!).
            seg_non_hair = ~(crown_bang_mask[ya + 1:yb, x] if in_eye_box else (hair_like_h[ya + 1:yb, x] & crown_bang_mask[ya + 1:yb, x]))
            if not in_eye_box:
                # For non-box gaps, respect hair_like outside eye dark/sclera contrast, and block tall (> 0.15*h_span)
                # sclera-free hair gaps so enclosed center bang locks cannot bypass hole_hair's max_compact_h cap!
                seg_nh_strict = ~hair_like_h[ya + 1:yb, x]
                seg_L_all = L[ya + 1:yb, x]
                has_dark_iris = bool(np.any(seg_L_all < min(45.0, skin_L - 18.0)))
                has_scl_all = bool(np.any(seg_L_all >= sclera_L_thr))
                if (not (has_dark_iris or has_scl_all)) or ((not has_scl_all) and gap_h > int(0.15 * h_span)):
                    seg_non_hair = seg_nh_strict
            nh_frac = float(np.mean(seg_non_hair))
            if gap_h <= 10:
                if nh_frac > 0.30:
                    _mark_eye_gap(ya, yb, x, seg_non_hair)
            elif gap_h <= lim_h:
                if nh_frac <= 0.18:
                    continue
                if in_eye_box:
                    _mark_eye_gap(ya, yb, x, seg_non_hair)
                    lash_rim_keep[ya + 1:yb, x] |= seg_non_hair
                    continue
                seg_L = L[ya + 1:yb, x]
                seg_nh_L = seg_L[seg_non_hair]
                seg_nh_feat = feat_c[ya + 1:yb, x][seg_non_hair]
                if len(seg_nh_L) > 0:
                    has_sclera = bool(np.any(seg_nh_L >= sclera_L_thr))
                    has_dark = bool(np.any(seg_nh_L < min(45.0, skin_L - 18.0)))
                    nh_l_range = float(seg_nh_L.max() - seg_nh_L.min())
                    nh_max_feat = float(np.max(seg_nh_feat))
                    eye_feat_ok = (nh_max_feat >= 0.25) and (
                        (has_sclera and has_dark and (nh_l_range >= 14.0 or nh_frac > 0.45))
                        or (has_dark and nh_frac > 0.55 and nh_max_feat >= 0.35)
                        or (nh_l_range >= 18.0 and nh_max_feat >= 0.35)
                    )
                    if eye_feat_ok:
                        _mark_eye_gap(ya, yb, x, seg_non_hair)
                        lash_rim_keep[ya + 1:yb, x] |= seg_non_hair

    # Horizontal sclera-flanked eye-cavity bridging: handles dark/colored irises whose upper lashes
    # touch hanging bangs (no forehead skin directly above the iris center, so vertical gaps stay open!).
    cur_ap = exposed_skin | eye_bridge
    face_w_est = max(1, fx1 - fx0)
    max_h_eye_gap = int(0.38 * face_w_est)
    dark_L_thr = min(45.0, skin_L - 18.0)
    for y in range(max(0, eye_band_lo), min(chin_y, eye_band_hi + 1)):
        row_ap = np.where(cur_ap[y, max(0, fx0):min(W, fx1 + 1)])[0]
        if len(row_ap) < 4:
            continue
        row_ap = row_ap + max(0, fx0)
        h_diffs = np.diff(row_ap)
        for gi in np.where(h_diffs > 1)[0]:
            xa = int(row_ap[gi])
            xb = int(row_ap[gi + 1])
            gap_w = xb - xa - 1
            if gap_w > max_h_eye_gap or gap_w < 1:
                continue
            # Require cheek/lower-eyelid exposed_skin beneath the gap (excludes outer cheeks & forehead gaps)
            y_check_end = min(chin_y, y + max_eye_gap)
            if y_check_end <= y + 1:
                continue
            below_ok = np.any(exposed_skin[y + 1:y_check_end, xa + 1:xb], axis=0)
            if float(np.mean(below_ok)) < 0.65:
                continue
            seg_cb = crown_bang_mask[y, xa + 1:xb]
            seg_hl = hair_like_h[y, xa + 1:xb]
            in_eb_h = bool(eye_box_zone is not None and np.any(eye_box_zone[y, xa + 1:xb]))
            if in_eb_h:
                seg_eb = eye_box_zone[y, xa + 1:xb]
                seg_keep_h = (~seg_cb) & ((~seg_hl) | seg_eb)
                if np.any(seg_keep_h) and float(np.mean(seg_cb)) < 0.65:
                    eye_bridge[y, xa + 1:xb] |= seg_keep_h
                    lash_rim_keep[y, xa + 1:xb] |= seg_keep_h
                continue
            # Automatic mode: never bridge outer crown bangs or hair_like locks; require sclera + iris/lash evidence!
            seg_keep_h = (~seg_cb) & (~seg_hl)
            if not np.any(seg_keep_h) or float(np.mean(seg_cb | seg_hl)) >= 0.35:
                continue
            flank_l = L[y, max(0, xa - 4):xa + 1]
            flank_r = L[y, xb:min(W, xb + 5)]
            flanked_sclera = bool(np.any(flank_l >= sclera_L_thr) or np.any(flank_r >= sclera_L_thr))
            seg_L_h = L[y, xa + 1:xb][seg_keep_h]
            seg_ft_h = feat_c[y, xa + 1:xb][seg_keep_h]
            has_dark_h = bool(np.any(seg_L_h < dark_L_thr))
            has_high_feat_h = bool(np.any(seg_ft_h >= 0.30))
            nh_l_range_h = float(seg_L_h.max() - seg_L_h.min()) if len(seg_L_h) > 0 else 0.0
            has_iris_ev = has_dark_h or (nh_l_range_h >= 18.0 and has_high_feat_h)
            dark_skin_white_scl = bool(
                skin_L < 55.0 and has_near_white_hair and np.any(sclera_guard[y, xa + 1:xb] & seg_keep_h)
            )
            if (flanked_sclera and has_iris_ev) or (has_dark_h and has_high_feat_h) or dark_skin_white_scl:
                eye_bridge[y, xa + 1:xb] |= seg_keep_h
                lash_rim_keep[y, xa + 1:xb] |= seg_keep_h

    non_hair_keep = (~hair_like_h) | lash_rim_keep
    pre_ap = (exposed_skin | eye_bridge) & non_hair_keep
    filled_ap = fill_internal_holes(pre_ap)
    hole_hair = filled_ap & (~pre_ap) & (~non_hair_keep)
    if np.any(hole_hair):
        # Mask fill_internal_holes against ~hair_like so wide/tall enclosed bangs are never bridged, while
        # preserving compact enclosed eyebrows/pupils/dark irises inside the brow+eye band bordered by
        # exposed_skin | eye_bridge (or enclosed sclera / 1-px AA rim inside the eye cavity, reserving
        # strict eye_bridge >= 0.55 for wide horizontal bang islands).
        lbl_h, cnt_h = label_components(hole_hair, conn8=False)
        keep_h = np.zeros(cnt_h + 1, dtype=bool)
        brow_band_lo = max(y_top, eye_band_lo - int(0.14 * h_span))
        max_compact_w = 0.36 * max(1, fx1 - fx0)
        max_compact_h = 0.15 * h_span
        sclera_fill = filled_ap & non_hair_keep & (L >= sclera_L_thr)
        skin_or_bridge = exposed_skin | eye_bridge | sclera_fill
        border_valid = skin_or_bridge | (filled_ap & non_hair_keep & dilate1(skin_or_bridge))

        # Precompute per-component bounding boxes in O(nnz) to avoid full-image dilate1 per component
        hh_ys, hh_xs = np.where(hole_hair)
        hh_lbls = lbl_h[hh_ys, hh_xs]
        y0s = np.full(cnt_h + 1, H, dtype=np.int32)
        y1s = np.full(cnt_h + 1, -1, dtype=np.int32)
        x0s = np.full(cnt_h + 1, W, dtype=np.int32)
        x1s = np.full(cnt_h + 1, -1, dtype=np.int32)
        np.minimum.at(y0s, hh_lbls, hh_ys)
        np.maximum.at(y1s, hh_lbls, hh_ys)
        np.minimum.at(x0s, hh_lbls, hh_xs)
        np.maximum.at(x1s, hh_lbls, hh_xs)
        for hi in range(1, cnt_h + 1):
            hy0, hy1 = int(y0s[hi]), int(y1s[hi])
            if hy1 < hy0:
                continue
            hx0, hx1 = int(x0s[hi]), int(x1s[hi])
            hw = hx1 - hx0 + 1
            hh = hy1 - hy0 + 1
            sy0, sy1 = max(0, hy0 - 1), min(H, hy1 + 2)
            sx0, sx1 = max(0, hx0 - 1), min(W, hx1 + 2)
            hm_sub = lbl_h[sy0:sy1, sx0:sx1] == hi
            hb_sub = dilate1(hm_sub) & (~hm_sub)
            if not np.any(hb_sub):
                continue
            is_compact_eye_brow = (
                hy0 >= brow_band_lo
                and hy1 <= eye_band_hi
                and hw <= max_compact_w
                and hh <= max_compact_h
            )
            if (is_compact_eye_brow and float(np.mean(border_valid[sy0:sy1, sx0:sx1][hb_sub])) >= 0.60) or (
                float(np.mean(eye_bridge[sy0:sy1, sx0:sx1][hb_sub])) >= 0.55
            ):
                keep_h[hi] = True
        face_aperture = (filled_ap & non_hair_keep) | keep_h[lbl_h]
    else:
        face_aperture = filled_ap & non_hair_keep
    face_aperture &= (~non_face_mask)
    face_aperture[chin_y + 1:, :] = False
    exposed_skin[chin_y + 1:, :] = False

    ap_ys, ap_xs = np.where(face_aperture)
    suspect = False
    if not anc_c["has_anchors"]:
        if len(ap_ys) < 50:
            suspect = True
        else:
            cent_y = float(np.mean(ap_ys))
            ap_w = float(ap_xs.max() - ap_xs.min())
            suspect = (cent_y > 0.62 * H) or (ap_w > 0.65 * W)

    return {
        "exposed_skin": exposed_skin,
        "face_aperture": face_aperture,
        "feat_map": compute_feat_map(lab, skin_lab, face_aperture),
        "eye_mask": None,
        "chin_y": chin_y,
        "face_cx": face_cx,
        "skin_lab": skin_lab,
        "hair_lab": hair_lab,
        "hair_labs": hair_labs,
        "bridge_hair_labs": bridge_hair_labs,
        "lab_c": lab,
        "used_semantic_mask": False,
        "used_anchors": bool(anc_c["has_anchors"]),
        "ref_skin_seg_suspect": bool(suspect),
        "crown_y_anchor_c": anc_c["crown_y"],
    }
