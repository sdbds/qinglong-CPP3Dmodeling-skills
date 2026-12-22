"""Side-profile face aperture & exposed skin segmentation in coarse-normalized space."""

import numpy as np

from .image_ops import (
    dilate1,
    erode1,
    fill_internal_holes,
    flood_from_seeds,
    keep_significant_components,
    label_components,
    rgb_to_lab,
    row_bounds_vectorized,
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
    parse_semantic_mask,
)


def segment_profile_face(rgb, fg, facing_left=True, ref_skin_lab=None, mask_rgb=None, ref_prior=None, coarse_meta=None):
    H, W = fg.shape
    if not np.any(fg):
        empty = np.zeros((H, W), dtype=bool)
        skin_default = np.array([86.0, 4.0, 4.0], dtype=np.float32)
        hair_default = np.array([25.0, 0.0, 0.0], dtype=np.float32)
        return {
            "prof_skin": empty.copy(),
            "prof_aperture": empty.copy(),
            "chin_y": max(0, int(H * 0.68)),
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

    # Rear-crown hair ROI (used in both semantic and unmasked branches)
    crown_roi = np.zeros_like(fg)
    if facing_left:
        crown_roi[int(H * 0.08):int(H * 0.35), int(W * 0.42):int(W * 0.75)] = True
    else:
        crown_roi[int(H * 0.08):int(H * 0.35), int(W * 0.25):int(W * 0.58)] = True
    cpix = lab[fg & (~non_face_mask) & crown_roi & (grad < 8.0)]
    if len(cpix) < 50:
        cpix = lab[fg & (~non_face_mask) & crown_roi]
    est_hair_lab = np.median(cpix, axis=0) if len(cpix) else np.array([25.0, 0.0, 0.0], dtype=np.float32)

    if mask_rgb is not None:
        is_sem_color = _is_colored_semantic_mask(mask_rgb)
        if is_sem_color:
            raw_skin, raw_ap, feat_mask, hair_mask = parse_semantic_mask(mask_rgb, fg)
        else:
            raw_ap = fill_internal_holes(fg & (mask_rgb.mean(axis=2) > 128.0))
            raw_skin = raw_ap
            feat_mask = np.zeros_like(fg)
            hair_mask = fg & (~raw_ap)
        pys, pxs = np.where(raw_ap)
        if len(pys) > 80:
            skin_pix = lab[raw_skin & (grad < 5.0)]
            if len(skin_pix) <= 20:
                skin_pix = lab[raw_skin]
            skin_lab = np.median(skin_pix, axis=0) if len(skin_pix) > 20 else np.array([86.0, 4.0, 4.0], dtype=np.float32)
            if is_sem_color:
                r, g, b = mask_rgb[..., 0], mask_rgb[..., 1], mask_rgb[..., 2]
                pure_hair = fg & (r > 140) & (g < 110) & (b < 110)
            else:
                pure_hair = fg & (~raw_ap)
            hpix = lab[pure_hair & (grad < 8.0)]
            if len(hpix) <= 20:
                hpix = lab[pure_hair]
            hair_lab = np.median(hpix, axis=0) if len(hpix) > 20 else est_hair_lab

            if not is_sem_color:
                chin_y = anc_c["chin_y"] if anc_c["chin_y"] is not None else int(pys.max())
                raw_ap[chin_y + 1:, :] = False
                return {
                    "prof_skin": raw_ap,
                    "prof_aperture": raw_ap,
                    "chin_y": chin_y,
                    "skin_lab": skin_lab,
                    "hair_lab": hair_lab,
                    "lab_c": lab,
                    "used_semantic_mask": True,
                    "used_anchors": bool(anc_c["has_anchors"]),
                    "ref_skin_seg_suspect": False,
                    "crown_y_anchor_c": anc_c["crown_y"],
                }

            r_m, g_m, b_m = mask_rgb[..., 0], mask_rgb[..., 1], mask_rgb[..., 2]
            eye_only_mask = fg & (b_m > 130) & (r_m < 110) & (g_m < 140)
            eys = np.where(eye_only_mask)[0]
            if len(eys) <= 10:
                eys = np.where(feat_mask)[0]
            eye_y_est = int(np.median(eys)) if len(eys) > 10 else int(np.percentile(pys, 40))
            mid_mask = raw_ap[int(H * 0.40):int(H * 0.68), :]
            _, mid_xs = np.where(mid_mask)
            front_x = int(pxs.min()) if facing_left else int(pxs.max())
            if len(mid_xs) > 10:
                fx_anchor = int(mid_xs.min()) if facing_left else int(mid_xs.max())
            else:
                fx_anchor = front_x
            fg_ys = np.where(fg)[0]
            fg_span = float(fg_ys.max() - fg_ys.min()) if len(fg_ys) else float(H)
            est_span = max(160.0, min(320.0, fg_span, float(W) * 0.85))

            face_box = np.zeros_like(fg)
            if facing_left:
                face_box[:, max(0, fx_anchor - 22):min(W, fx_anchor + int(W * 0.34))] = True
            else:
                face_box[:, max(0, fx_anchor - int(W * 0.34)):min(W, fx_anchor + 22)] = True

            below_eyes = np.arange(H)[:, None] > (eye_y_est + 10)
            temple_off = max(int(W * 0.22), min(int(W * 0.30), int(0.45 * est_span)))
            if facing_left:
                post_temple = np.arange(W)[None, :] >= (fx_anchor + temple_off)
            else:
                post_temple = np.arange(W)[None, :] <= (fx_anchor - temple_off)
            # Keep stricter gradient barrier for below-eye neck separation (4.2), while relaxing
            # cheek/temple barrier (8.5) so subtle MToon cheek cel-shading/blush never severs the cheek.
            neck_barrier = below_eyes & ((grad > 4.2) | (np.abs(skin_lab[0] - L) > 18.0))
            temple_barrier = post_temple & ((grad > 8.5) | (np.abs(skin_lab[0] - L) > 18.0))
            chin_barrier = neck_barrier | temple_barrier

            # Build anterior seed_zone along the face profile curve (never reaching across sideburns/hair onto welded ears)
            seed_zone = np.zeros_like(fg)
            max_ant_off = max(48, int(0.22 * min(W, est_span)))
            sy_lo = max(0, int(pys.min()))
            sy_hi = min(H, eye_y_est + max(75, int(0.36 * est_span)))
            throat_guard_y = eye_y_est + max(72, int(0.28 * est_span))
            ant_track_y = eye_y_est + int(0.18 * est_span)
            cum_thr = max(18, int(0.08 * est_span))
            deep_thr = max(26, int(0.12 * est_span))
            prev_ant_x = None
            best_ant_x = None
            for y in range(sy_lo, sy_hi):
                r_xs = np.where(raw_ap[y])[0]
                if len(r_xs) < 3:
                    continue
                rx = int(r_xs.min()) if facing_left else int(r_xs.max())
                if y >= ant_track_y:
                    if best_ant_x is None:
                        best_ant_x = rx
                    else:
                        best_ant_x = min(best_ant_x, rx) if facing_left else max(best_ant_x, rx)
                if y >= throat_guard_y and prev_ant_x is not None:
                    step_back = (rx - prev_ant_x) if facing_left else (prev_ant_x - rx)
                    cum_back = ((rx - best_ant_x) if facing_left else (best_ant_x - rx)) if best_ant_x is not None else 0
                    has_lip_recovery = False
                    if (step_back > 5 or cum_back > cum_thr) and cum_back <= deep_thr:
                        for fy in range(y + 1, min(sy_hi, y + 28)):
                            f_xs = np.where(raw_ap[fy])[0]
                            if len(f_xs) >= 3:
                                frx = int(f_xs.min()) if facing_left else int(f_xs.max())
                                if (facing_left and frx <= rx - 5) or ((not facing_left) and frx >= rx + 5):
                                    has_lip_recovery = True
                                    break
                    bx0, bx1 = (max(0, rx - 4), min(W, rx + 24)) if facing_left else (max(0, rx - 24), min(W, rx + 4))
                    sharp_throat = (not has_lip_recovery) and (
                        step_back > 10 or (step_back > 5 and np.any(chin_barrier[max(0, y - 3):y + 1, bx0:bx1]))
                    )
                    if (cum_back > cum_thr and not has_lip_recovery) or (cum_back > deep_thr) or sharp_throat:
                        break
                if facing_left:
                    if rx <= front_x + max_ant_off:
                        seed_zone[y, rx:min(W, rx + 44)] = True
                        prev_ant_x = rx
                else:
                    if rx >= front_x - max_ant_off:
                        seed_zone[y, max(0, rx - 44):rx + 1] = True
                        prev_ant_x = rx
            seed_zone &= face_box

            # Allow flood to cross thin horizontal eyebrows/eye features inside face_box so brows never sever the forehead
            flood_domain = (raw_skin | (feat_mask & face_box)) & face_box & (~chin_barrier) & (~non_face_mask)
            seeds = np.argwhere(raw_skin & seed_zone & (~chin_barrier) & (~non_face_mask))
            if len(seeds) >= 10:
                ant_flood = flood_from_seeds(flood_domain, seeds)
                ant_clean = keep_significant_components(ant_flood, min_rel_frac=0.03, min_px=25)
                exposed_skin = (ant_clean & raw_skin) | (dilate1(ant_clean) & raw_skin & face_box)
            else:
                exposed_skin = raw_skin & face_box
            exposed_skin &= (~non_face_mask)
            prof_aperture = fill_internal_holes((exposed_skin | (feat_mask & face_box)) & (~hair_mask)) & (~hair_mask) & (~non_face_mask)
            ap_ys = np.where(prof_aperture)[0]
            if anc_c["chin_y"] is not None:
                chin_y = anc_c["chin_y"]
            elif len(ap_ys) >= 20:
                chin_y = int(ap_ys.max())
                py_min_s, py_max_s = int(ap_ys.min()), int(ap_ys.max())
                _, r_xmin_s, r_xmax_s, r_cnt_s = row_bounds_vectorized(prof_aperture)
                eye_to_jaw_s = max(24.0, min(float(py_max_s - eye_y_est), float(py_max_s - py_min_s) * 0.45))
                scan_y0_s = max(
                    py_min_s,
                    min(
                        int(round(py_min_s + 0.55 * (py_max_s - py_min_s))),
                        int(round(eye_y_est + 0.12 * eye_to_jaw_s)),
                    ),
                )
                pre_ws_s = r_cnt_s[max(py_min_s, scan_y0_s - int(0.06 * H)):scan_y0_s + 1]
                seen_ws_s = [int(v) for v in pre_ws_s.tolist() if v >= 3]
                max_jaw_w_s = max(seen_ws_s) if seen_ws_s else 0
                recent_ants_s = []
                wide_ants_s = []
                for yy in range(scan_y0_s, py_max_s + 1):
                    w_row = int(r_cnt_s[yy])
                    if w_row < 3:
                        continue
                    ant = int(r_xmin_s[yy]) if facing_left else int(r_xmax_s[yy])
                    ref_jaw_w_s = float(np.percentile(seen_ws_s, 90)) if len(seen_ws_s) >= 8 else float(max_jaw_w_s)
                    last_wide_ant_s = float(np.median(wide_ants_s[-8:])) if len(wide_ants_s) >= 4 else None
                    if len(recent_ants_s) >= 3 and ref_jaw_w_s > 20.0:
                        prev_ant = float(np.median(recent_ants_s[-4:]))
                        step_back = (ant - prev_ant) if facing_left else (prev_ant - ant)
                        cum_back = ((ant - last_wide_ant_s) if facing_left else (last_wide_ant_s - ant)) if last_wide_ant_s is not None else 0.0
                        if step_back >= max(12, int(0.024 * H)) or cum_back >= max(26, int(0.055 * H)):
                            tail = [ty for ty in range(yy, min(py_max_s + 1, yy + 30)) if r_cnt_s[ty] >= 3]
                            if tail:
                                tail_w = float(np.median([r_cnt_s[ty] for ty in tail]))
                                tail_ants = [int(r_xmin_s[ty] if facing_left else r_xmax_s[ty]) for ty in tail]
                                anchor_ant = prev_ant if step_back >= max(12, int(0.024 * H)) else float(last_wide_ant_s)
                                has_rec = any(((ta - anchor_ant) < 5.0) if facing_left else ((anchor_ant - ta) < 5.0) for ta in tail_ants[1:])
                                if not has_rec and tail_w < 0.72 * ref_jaw_w_s:
                                    chin_y = max(py_min_s + 10, yy - 1)
                                    break
                    if w_row >= max(18, int(0.55 * max(1.0, ref_jaw_w_s))):
                        wide_ants_s.append(ant)
                    seen_ws_s.append(w_row)
                    max_jaw_w_s = max(max_jaw_w_s, w_row)
                    recent_ants_s.append(ant)
            else:
                chin_y = int(pys.max())
            prof_aperture[chin_y + 1:, :] = False
            exposed_skin[chin_y + 1:, :] = False
            return {
                "prof_skin": exposed_skin,
                "prof_aperture": prof_aperture,
                "chin_y": chin_y,
                "skin_lab": skin_lab,
                "hair_lab": hair_lab,
                "lab_c": lab,
                "used_semantic_mask": True,
                "used_anchors": bool(anc_c["has_anchors"]),
                "ref_skin_seg_suspect": False,
                "crown_y_anchor_c": anc_c["crown_y"],
            }

    hair_labs = []
    bridge_hair_labs = []
    if anc_c["hair_samples"]:
        samp_hl = _sample_patch_labs(fg, lab, grad, anc_c["hair_samples"], non_face_mask=non_face_mask, max_grad=8.0)
        hair_labs.extend(samp_hl)
        bridge_hair_labs.extend(samp_hl)
    if ref_prior and ref_prior.get("hair_labs_prior"):
        hair_labs.extend(ref_prior["hair_labs_prior"])
        bridge_hair_labs.extend(ref_prior.get("bridge_hair_labs_prior") or ref_prior["hair_labs_prior"])
    if not anc_c["hair_samples"]:
        skip_crown = False
        if ref_prior and ref_prior.get("skin_lab_prior") is not None and hair_labs:
            if float(np.linalg.norm((est_hair_lab - ref_prior["skin_lab_prior"]) * _W_LAB)) < 9.0:
                skip_crown = True
        if not skip_crown:
            hair_labs.append(est_hair_lab)
            bridge_hair_labs.append(est_hair_lab)
    if not hair_labs:
        hair_labs = [est_hair_lab]
    if not bridge_hair_labs:
        bridge_hair_labs = list(hair_labs)
    hair_lab = hair_labs[0]

    skin_lab_prior = ref_prior.get("skin_lab_prior") if ref_prior else ref_skin_lab
    explicit_hair = bool((ref_prior and ref_prior.get("hair_labs_prior")) or anc_c["hair_samples"])

    if anc_c["eye_boxes"]:
        eye_y_prior = float(np.median([0.5 * (b[1] + b[3]) for b in anc_c["eye_boxes"]]))
    elif skin_lab_prior is not None:
        eye_y_prior = _detect_eye_y_prior(fg, lab, grad, view_mode="profile", facing_left=facing_left, non_face_mask=non_face_mask)
        if eye_y_prior is None:
            d_sp = np.linalg.norm((lab - skin_lab_prior[None, None, :]) * _W_LAB[None, None, :], axis=2)
            d_hm = _compute_min_dist_to_labs(lab, hair_labs)
            up_zone = np.zeros_like(fg)
            up_zone[int(H * 0.15):int(H * 0.62), :] = True
            up_zone &= (~non_face_mask)
            min_sp_sep = min((float(np.linalg.norm((skin_lab_prior - hl) * _W_LAB)) for hl in hair_labs), default=99.0)
            sk_cand = fg & up_zone & (d_sp < 18.0) & (grad < 6.0)
            if explicit_hair and min_sp_sep > 7.5:
                sk_cand &= (d_sp < d_hm * 0.95)
            if int(sk_cand.sum()) >= 60:
                eye_y_prior = float(np.percentile(np.where(sk_cand)[0], 22))
    else:
        eye_y_prior = _detect_eye_y_prior(fg, lab, grad, view_mode="profile", facing_left=facing_left, non_face_mask=non_face_mask)

    if anc_c["face_box"] is not None:
        fb_x0, fb_y0, fb_x1, fb_y1 = anc_c["face_box"]
        if eye_y_prior is not None:
            fx_y0 = max(fb_y0, int(round(eye_y_prior)))
            fx_y1 = min(fb_y1, max(fx_y0 + 14, int(round(eye_y_prior + 0.14 * H))))
        else:
            fx_y0 = max(fb_y0, int(round(fb_y0 + 0.35 * (fb_y1 - fb_y0))))
            fx_y1 = min(fb_y1, int(round(fb_y0 + 0.85 * (fb_y1 - fb_y0))))
        if anc_c["chin_y"] is not None:
            fx_y1 = min(fx_y1, max(fx_y0 + 8, anc_c["chin_y"] - 2))
        fx_x_lo, fx_x_hi = fb_x0, fb_x1
    elif eye_y_prior is not None:
        fx_y0 = max(0, int(round(eye_y_prior + 2)))
        fx_y1 = min(H, max(fx_y0 + 14, int(round(eye_y_prior + 0.14 * H))))
        fx_x_lo, fx_x_hi = 0, W
    else:
        fx_y0, fx_y1 = int(H * 0.44), int(H * 0.66)
        fx_x_lo, fx_x_hi = 0, W

    fx_y0 = min(H - 1, max(0, fx_y0))
    front_xs = []
    for y in range(fx_y0, min(H, max(fx_y0 + 1, fx_y1))):
        xs = np.where(fg[y, fx_x_lo:fx_x_hi] & (~non_face_mask[y, fx_x_lo:fx_x_hi]))[0]
        if len(xs) > 5:
            front_xs.append(fx_x_lo + (int(xs[0]) if facing_left else int(xs[-1])))
    if front_xs:
        fx_anchor = int(np.median(front_xs))
    elif anc_c["nose_tip"] is not None:
        fx_anchor = int(round(anc_c["nose_tip"][0]))
    else:
        fx_anchor = int(W * 0.22) if facing_left else int(W * 0.78)

    if eye_y_prior is not None:
        sy0 = max(0, int(round(eye_y_prior + 0.035 * H)))
        sy1 = min(H, max(sy0 + 18, int(round(eye_y_prior + 0.15 * H))))
        if anc_c["chin_y"] is not None:
            sy1 = min(sy1, max(sy0 + 8, anc_c["chin_y"] - 2))
    elif anc_c["face_box"] is not None:
        sy0, sy1 = fx_y0, min(H, fx_y1 + 12)
    else:
        sy0, sy1 = int(H * 0.44), int(H * 0.67)

    seed_roi = np.zeros_like(fg)
    if facing_left:
        sx0 = max(0, fx_anchor - 4)
        sx1 = min(W, fx_anchor + int(W * 0.14))
    else:
        sx0 = max(0, fx_anchor - int(W * 0.14))
        sx1 = min(W, fx_anchor + 5)
    if anc_c["face_box"] is not None:
        sx0 = max(sx0, anc_c["face_box"][0])
        sx1 = min(sx1, anc_c["face_box"][2])
    seed_roi[sy0:max(sy0 + 1, sy1), sx0:max(sx0 + 1, sx1)] = True
    seed_roi &= (~non_face_mask)

    eye_excl = np.zeros_like(fg)
    for eb in anc_c["eye_boxes"]:
        eye_excl[eb[1]:eb[3], eb[0]:eb[2]] = True

    d_hair_img = _compute_min_dist_to_labs(lab, hair_labs)
    sampled_skins = _sample_patch_labs(fg, lab, grad, anc_c["skin_samples"], non_face_mask=non_face_mask, max_grad=6.0) if anc_c["skin_samples"] else []
    sampled_skins = _filter_sampled_skins(sampled_skins, skin_lab_prior, hair_labs, explicit_hair)
    if sampled_skins:
        skin_lab = np.median(np.vstack(sampled_skins), axis=0).astype(np.float32)
    else:
        cand_mask = fg & seed_roi & (~eye_excl) & (grad < 6.0)
        cand_lab = lab[cand_mask]
        if len(cand_lab) < 20:
            cand_mask = fg & seed_roi & (~eye_excl)
            cand_lab = lab[cand_mask]
        if skin_lab_prior is not None and len(cand_lab) > 20:
            d_to_ref = np.linalg.norm((cand_lab - skin_lab_prior[None, :]) * np.array([0.7, 2.0, 2.0]), axis=1)
            d_to_hair = d_hair_img[cand_mask]
            hair_sep_est = min((float(np.linalg.norm((skin_lab_prior - hl) * _W_LAB)) for hl in hair_labs), default=0.0)
            if hair_sep_est > (7.5 if explicit_hair else 12.0):
                near = cand_lab[(d_to_ref < 24.0) & (d_to_hair > (8.0 if explicit_hair else 12.0))]
            else:
                near = cand_lab[d_to_ref < 24.0]
            skin_lab = np.median(near, axis=0).astype(np.float32) if len(near) > 20 else skin_lab_prior.copy()
        elif len(cand_lab) > 20:
            d_hair = d_hair_img[cand_mask]
            if float(np.mean(cand_lab[..., 0] >= 48.0)) > 0.35:
                bright_sel = cand_lab[..., 0] >= 48.0
                if int(bright_sel.sum()) >= 20 and float(np.median(d_hair[bright_sel])) > 14.0:
                    cand_lab = cand_lab[bright_sel]
                    d_hair = d_hair[bright_sel]
            non_hair = cand_lab[d_hair > 14.0]
            if len(non_hair) > 20:
                skin_lab = np.median(non_hair, axis=0).astype(np.float32)
            else:
                skin_lab = np.median(cand_lab, axis=0).astype(np.float32)
        else:
            skin_lab = skin_lab_prior.copy() if skin_lab_prior is not None else np.array([86.0, 4.0, 5.0], dtype=np.float32)

    sep = min((float(np.linalg.norm((skin_lab - hl) * _W_LAB)) for hl in hair_labs), default=0.0)
    max_sep = max((float(np.linalg.norm((skin_lab - hl) * _W_LAB)) for hl in hair_labs), default=0.0)
    sep_thr = 9.0 if eye_y_prior is not None else 12.0
    has_distinct_hair = (sep > 7.5 and max_sep > 12.0) if explicit_hair else (sep > sep_thr)
    d_skin = np.linalg.norm((lab - skin_lab[None, None, :]) * _W_LAB[None, None, :], axis=2)
    if explicit_hair and sep < 22.0:
        skin_tol = max(13.0, min(30.0, sep * 0.72))
    else:
        skin_tol = max(16.0, min(30.0, sep * 0.56 if has_distinct_hair else 18.0))
    ratio_k = 0.93 if explicit_hair else 0.90
    skin_like = fg & (~non_face_mask) & (d_skin < skin_tol) & (d_skin < d_hair_img * ratio_k) if has_distinct_hair else (fg & (~non_face_mask) & (d_skin < skin_tol))

    strong_edge = grad > 5.8
    dark_stroke = ((skin_lab[0] - L) > 19.0) if skin_lab[0] >= 45.0 else (np.abs(skin_lab[0] - L) > 22.0)
    barrier = (~skin_like) | strong_edge | dark_stroke

    face_box = np.zeros_like(fg)
    if anc_c["face_box"] is not None:
        fb_x0, fb_y0, fb_x1, fb_y1 = anc_c["face_box"]
        if anc_c["chin_y"] is not None:
            fb_y1 = min(fb_y1, anc_c["chin_y"] + 2)
        face_box[fb_y0:max(fb_y0 + 1, fb_y1), fb_x0:fb_x1] = True
    else:
        if not has_distinct_hair:
            top_box_y = int(H * 0.04)
        elif eye_y_prior is not None:
            top_box_y = max(int(H * 0.04), int(round(eye_y_prior - 0.16 * H)))
        else:
            top_box_y = int(H * 0.22)
        bot_box_y = anc_c["chin_y"] + 2 if anc_c["chin_y"] is not None else H
        if facing_left:
            face_box[top_box_y:max(top_box_y + 1, bot_box_y), max(0, fx_anchor - 22):min(W, fx_anchor + int(W * 0.34))] = True
        else:
            face_box[top_box_y:max(top_box_y + 1, bot_box_y), max(0, fx_anchor - int(W * 0.34)):min(W, fx_anchor + 22)] = True
    face_box &= (~non_face_mask)

    strict_seed_roi = seed_roi.copy()
    if eye_y_prior is not None:
        st_y0 = max(sy0, int(round(eye_y_prior + 6)))
        st_y1 = min(sy1, max(st_y0 + 10, int(round(eye_y_prior + 0.13 * H))))
        if anc_c["chin_y"] is not None:
            st_y1 = min(st_y1, max(st_y0 + 6, anc_c["chin_y"] - 3))
        strict_seed_roi[:st_y0, :] = False
        strict_seed_roi[st_y1:, :] = False
    seed_pts = np.argwhere(skin_like & strict_seed_roi & (~barrier) & (d_skin < skin_tol * 0.78))
    if len(seed_pts) < 10:
        seed_pts = np.argwhere(skin_like & seed_roi & (~dark_stroke))
    if len(seed_pts) < 10 and anc_c["skin_samples"]:
        for sx, sy in anc_c["skin_samples"]:
            ix, iy = max(0, min(W - 1, int(round(sx)))), max(0, min(H - 1, int(round(sy))))
            if skin_like[iy, ix]:
                seed_pts = np.vstack([seed_pts, np.array([[iy, ix]])]) if len(seed_pts) else np.array([[iy, ix]])

    prof_core = keep_significant_components(
        flood_from_seeds(face_box & (~barrier), seed_pts), min_rel_frac=0.08, min_px=30
    )
    prof_skin = prof_core | (dilate1(prof_core) & skin_like & (~dark_stroke) & face_box)

    fh_clean = np.zeros_like(fg)
    pys, pxs = np.where(prof_skin)
    if len(pys) > 30:
        if anc_c["chin_y"] is not None:
            chin_y = anc_c["chin_y"]
        else:
            chin_y = int(pys.max())
            # Trim downward throat/neck stub leakage: neck jumps sharply back posteriorly AND narrows well below jaw width
            _, r_xmin_p, r_xmax_p, r_cnt_p = row_bounds_vectorized(prof_skin)
            py_min_p, py_max_p = int(pys.min()), int(pys.max())
            if eye_y_prior is not None:
                eye_to_jaw_p = max(24.0, min(float(py_max_p - eye_y_prior), 0.25 * H))
                scan_y0 = max(
                    py_min_p,
                    min(
                        int(round(py_min_p + 0.55 * (py_max_p - py_min_p))),
                        int(round(eye_y_prior + 0.12 * eye_to_jaw_p)),
                    ),
                )
            else:
                scan_y0 = max(py_min_p, int(round(py_min_p + 0.45 * (py_max_p - py_min_p))))
            pre_ws = r_cnt_p[max(py_min_p, scan_y0 - int(0.06 * H)):scan_y0 + 1]
            seen_ws = [int(v) for v in pre_ws.tolist() if v >= 3]
            max_jaw_w = max(seen_ws) if seen_ws else 0
            recent_ants = []
            wide_ants = []
            for yy in range(max(py_min_p, scan_y0), py_max_p + 1):
                w_row = int(r_cnt_p[yy])
                if w_row < 3:
                    continue
                ant = int(r_xmin_p[yy]) if facing_left else int(r_xmax_p[yy])
                # Use p90 jaw width & sliding-median wide anterior baseline so a narrow protruding nose row
                # on a receded-chin Chibi profile cannot freeze last_wide_ant and clip chin_y prematurely.
                ref_jaw_w = float(np.percentile(seen_ws, 90)) if len(seen_ws) >= 8 else float(max_jaw_w)
                last_wide_ant = float(np.median(wide_ants[-8:])) if len(wide_ants) >= 4 else None
                if len(recent_ants) >= 3 and ref_jaw_w > 20.0:
                    prev_ant = float(np.median(recent_ants[-4:]))
                    step_back = (ant - prev_ant) if facing_left else (prev_ant - ant)
                    cum_back = ((ant - last_wide_ant) if facing_left else (last_wide_ant - ant)) if last_wide_ant is not None else 0.0
                    if step_back >= max(12, int(0.024 * H)) or cum_back >= max(26, int(0.055 * H)):
                        tail = [ty for ty in range(yy, min(py_max_p + 1, yy + 30)) if r_cnt_p[ty] >= 3]
                        if tail:
                            tail_w = float(np.median([r_cnt_p[ty] for ty in tail]))
                            tail_ants = [int(r_xmin_p[ty] if facing_left else r_xmax_p[ty]) for ty in tail]
                            anchor_ant = prev_ant if step_back >= max(12, int(0.024 * H)) else float(last_wide_ant)
                            has_rec = any(((ta - anchor_ant) < 5.0) if facing_left else ((anchor_ant - ta) < 5.0) for ta in tail_ants[1:])
                            if not has_rec and tail_w < 0.70 * ref_jaw_w:
                                chin_y = max(py_min_p + 10, yy - 1)
                                break
                if w_row >= max(18, int(0.55 * max(1.0, ref_jaw_w))):
                    wide_ants.append(ant)
                seen_ws.append(w_row)
                max_jaw_w = max(max_jaw_w, w_row)
                recent_ants.append(ant)
            prof_skin[chin_y + 1:, :] = False
            pys, pxs = np.where(prof_skin)
        px0, px1 = (int(pxs.min()), int(pxs.max())) if len(pxs) else (0, W - 1)
        fh_box = np.zeros_like(fg)
        fh_dom = np.zeros_like(fg)
        fh_top = int(H * 0.04) if not has_distinct_hair else (max(int(H * 0.04), int(round(eye_y_prior - 0.16 * H))) if eye_y_prior is not None else int(H * 0.24))
        if anc_c["face_box"] is not None:
            fh_top = max(fh_top, anc_c["face_box"][1])
        fh_bot = min(chin_y, int(round(eye_y_prior + 4))) if eye_y_prior is not None else min(chin_y, int(H * 0.48))
        fh_bot = max(fh_top + 1, fh_bot)
        if facing_left:
            # Keep forehead seed box strictly anterior to the posterior ear region (<= fx_anchor + 0.14 W)
            # so disconnected ears behind sideburns are never seeded into fh_clean.
            fh_post_seed = min(W, min(max(px1, fx_anchor + int(W * 0.08)), fx_anchor + int(W * 0.14)))
            fh_post_dom = min(W, max(fh_post_seed, fx_anchor + int(W * 0.20)))
            fh_x0 = max(0, fx_anchor - 18)
            fh_box[fh_top:fh_bot, fh_x0:max(fh_x0 + 1, fh_post_seed)] = True
            fh_dom[fh_top:fh_bot, fh_x0:max(fh_x0 + 1, fh_post_dom)] = True
        else:
            fh_post_seed = max(0, max(min(px0, fx_anchor - int(W * 0.08)), fx_anchor - int(W * 0.14)))
            fh_post_dom = max(0, min(fh_post_seed, fx_anchor - int(W * 0.20)))
            fh_x1 = min(W, fx_anchor + 18)
            fh_box[fh_top:fh_bot, min(fh_post_seed, max(0, fh_x1 - 1)):fh_x1] = True
            fh_dom[fh_top:fh_bot, min(fh_post_dom, max(0, fh_x1 - 1)):fh_x1] = True
        fh_box &= face_box
        fh_dom &= face_box
        fh_raw = skin_like & fh_box & (~dark_stroke) & (~strong_edge)
        fh_seed = dilate1(erode1(fh_raw)) & skin_like & (~dark_stroke) & fh_box
        if np.any(fh_seed):
            fh_seed_pts = np.argwhere(fh_seed & (~barrier))
            if len(fh_seed_pts) > 0:
                fh_core = flood_from_seeds(fh_dom & (~barrier), fh_seed_pts)
                fh_clean = fh_seed | fh_core | (dilate1(fh_core) & skin_like & (~dark_stroke) & fh_dom)
            else:
                fh_clean = fh_seed
        prof_skin = prof_skin | fh_clean
    else:
        chin_y = anc_c["chin_y"] if anc_c["chin_y"] is not None else int(H * 0.68)

    # Bridge horizontal eyebrow/mouth strokes and profile eye openings (matching segment_front_face)
    if has_distinct_hair:
        d_hair_bridge = _compute_min_dist_to_labs(lab, bridge_hair_labs)
        hair_like = fg & (d_hair_bridge < d_skin * 0.85) & (d_hair_bridge < max(20.0, sep * 0.55))
    else:
        hair_like = np.zeros_like(fg)

    ys_fg = np.where(fg)[0]
    y_top = int(ys_fg.min()) if len(ys_fg) else 0
    h_span = max(1, chin_y - y_top)
    max_eye_gap = int(0.22 * h_span)
    eye_band_lo = int(y_top + 0.44 * h_span)
    eye_band_hi = int(y_top + 0.86 * h_span)
    if eye_y_prior is not None:
        eye_band_lo = min(eye_band_lo, max(0, int(round(eye_y_prior - 0.10 * H))))
        eye_band_hi = max(eye_band_hi, min(chin_y, int(round(eye_y_prior + 0.10 * H))))

    # On pitch-black hair (L < 20), distinguish crown-connected black hair from compact anterior upper-eyelash
    # strokes inside the eye-row band so lashes never carve a notch out of prof_aperture!
    prof_lash_keep = np.zeros_like(fg)
    has_pitch_black_hair = has_distinct_hair and any(float(hl[0]) < 20.0 for hl in bridge_hair_labs)
    if has_pitch_black_hair and np.any(hair_like):
        hl_core = erode1(hair_like)
        hl_seeds = np.argwhere(hl_core & (np.arange(H)[:, None] < max(1, eye_band_lo)))
        if len(hl_seeds) >= 10:
            ch_core = flood_from_seeds(hl_core, hl_seeds)
            prof_crown_hair = ch_core | (dilate1(ch_core) & hair_like)
        else:
            prof_crown_hair = np.zeros_like(fg)
    else:
        prof_crown_hair = hair_like

    prof_bridge = np.zeros_like(fg)
    pys_all, pxs_all = np.where(prof_skin)
    if len(pxs_all) > 20:
        b_x0, b_x1 = int(pxs_all.min()), int(pxs_all.max())
        ant_eye_span = max(24, int(0.38 * h_span))
        ant_x0 = b_x0 if facing_left else max(b_x0, b_x1 - ant_eye_span)
        ant_x1 = min(b_x1, b_x0 + ant_eye_span) if facing_left else b_x1
        for x in range(b_x0, b_x1 + 1):
            col_skin = np.where(prof_skin[:chin_y + 1, x])[0]
            if len(col_skin) < 2:
                continue
            diffs = np.diff(col_skin)
            in_ant_x = (ant_x0 <= x <= ant_x1)
            for gi in np.where(diffs > 1)[0]:
                ya = int(col_skin[gi])
                yb = int(col_skin[gi + 1])
                gap_h = yb - ya - 1
                if gap_h <= 8 and ya >= eye_band_lo:
                    seg_ok = (~prof_crown_hair[ya + 1:yb, x]) if (has_pitch_black_hair and in_ant_x) else (~hair_like[ya + 1:yb, x])
                    if np.mean(seg_ok) > 0.30:
                        prof_bridge[ya:yb + 1, x] = True
                        if has_pitch_black_hair and in_ant_x:
                            prof_lash_keep[ya + 1:yb, x] |= (~prof_crown_hair[ya + 1:yb, x]) & hair_like[ya + 1:yb, x]
                elif gap_h <= max_eye_gap and ya >= eye_band_lo and yb <= eye_band_hi:
                    if np.mean(~hair_like[ya + 1:yb, x]) > 0.35:
                        prof_bridge[ya:yb + 1, x] = True
                        if has_pitch_black_hair and in_ant_x:
                            prof_lash_keep[ya + 1:yb, x] |= (~prof_crown_hair[ya + 1:yb, x]) & hair_like[ya + 1:yb, x]

        if has_pitch_black_hair:
            eye_ant_zone = np.zeros_like(fg)
            eye_ant_zone[max(0, eye_band_lo):min(chin_y + 1, eye_band_hi + 1), max(0, ant_x0 - 4):min(W, ant_x1 + 1)] = True
            lash_cand = fg & hair_like & (~prof_crown_hair) & eye_ant_zone & (L < 25.0)
            if np.any(lash_cand):
                touch_ref = dilate1(prof_skin | prof_bridge)
                llbl, lcnt = label_components(lash_cand, conn8=False)
                max_lh = max(10, int(0.06 * h_span))
                max_lw = max(24, int(0.16 * h_span))
                for li in range(1, lcnt + 1):
                    lm = llbl == li
                    if not np.any(lm & touch_ref):
                        continue
                    lys, lxs = np.where(lm)
                    if (int(lys.max()) - int(lys.min()) + 1) <= max_lh and (int(lxs.max()) - int(lxs.min()) + 1) <= max_lw:
                        prof_lash_keep |= lm
                        prof_bridge |= lm

    non_hair_keep = (~hair_like) | prof_lash_keep
    prof_aperture = fill_internal_holes((prof_skin | prof_bridge) & non_hair_keep)
    ap_seed = (prof_core | fh_clean) & prof_aperture
    if np.any(ap_seed):
        # Restrict profile aperture to components connected to anterior prof_core or anterior forehead
        # fh_clean so horizontal bangs never erase exposed forehead skin while disconnected posterior
        # ears behind sideburns remain excluded from prof_aperture (ra).
        prof_aperture = flood_from_seeds(prof_aperture, np.argwhere(ap_seed))
    else:
        prof_aperture = keep_significant_components(prof_aperture, min_rel_frac=0.02, min_px=30)
    prof_aperture &= (~non_face_mask)
    prof_aperture[chin_y + 1:, :] = False
    prof_skin[chin_y + 1:, :] = False

    ap_ys, ap_xs = np.where(prof_aperture)
    suspect = False
    if not anc_c["has_anchors"]:
        if len(ap_ys) < 30:
            suspect = True
        else:
            ap_w = float(ap_xs.max() - ap_xs.min())
            suspect = ap_w > 0.65 * W

    return {
        "prof_skin": prof_skin,
        "prof_aperture": prof_aperture,
        "chin_y": chin_y,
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
