"""Layer C LLM-anchored per-motif garment detail verification (`config/garment_details.json`)."""

import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from qa_lib.cv.body_hair_color import heat_color_map
from qa_lib.cv.image_ops import dilate1, erode, rgb_to_lab
from qa_lib.gltf_io import safe_float_list
from qa_lib.reports import report_path
from qa_lib.mesh_roles import tokenize_set
from qa_lib.textures.highres_diff import (
    align_view_1024,
    evaluate_highres_view,
    hf_edge_match_maps,
    masked_ssim_l,
)
from qa_lib.textures.uv_ops import draw_banner

_METALLIC_MOTIF_TOKENS = {
    "metal", "metallic", "gold", "golden", "gilt", "silver", "brass", "bronze", "chrome",
    "steel", "iron", "copper", "buckle", "buckles", "button", "buttons", "zip", "zipper",
    "zippers", "clasp", "clasps", "badge", "badges", "brooch", "ring", "rings", "chain",
    "chains", "rivet", "rivets", "pin", "pins", "bell", "bells", "armor", "armour",
    "jewel", "jewelry", "gem", "crystal", "pearl", "charm", "hardware", "foil", "stud", "studs",
}

_PAL_RAD = 2
_PAL_OFF_Y = np.array([dy for dy in range(-_PAL_RAD, _PAL_RAD + 1) for _ in range(-_PAL_RAD, _PAL_RAD + 1)], dtype=np.intp)[None, :]
_PAL_OFF_X = np.array([dx for _ in range(-_PAL_RAD, _PAL_RAD + 1) for dx in range(-_PAL_RAD, _PAL_RAD + 1)], dtype=np.intp)[None, :]


def hex_to_lab(hex_str):
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return None
    try:
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None
    return rgb_to_lab(np.array([[[r, g, b]]], dtype=np.float32))[0, 0]


def motif_box_to_canvas_px(box, coord_space, r_meta):
    """Map `[x0, y0, x1, y1]` in `fg_bbox_norm` or `image_norm` to `[px0, py0, px1, py1]` on 1024px canvas."""
    x0, y0, x1, y1 = [float(v) for v in box]
    out_h, out_w = r_meta["out_h"], r_meta["out_w"]
    if coord_space == "image_norm":
        sx0, sx1 = x0 * r_meta["src_w"], x1 * r_meta["src_w"]
        sy0, sy1 = y0 * r_meta["src_h"], y1 * r_meta["src_h"]
        sc, cx, ry0 = r_meta["scale"], r_meta["cx"], float(r_meta["y0"])
        px0 = int(round(out_w * 0.5 + (sx0 - cx) * sc))
        px1 = int(round(out_w * 0.5 + (sx1 - cx) * sc))
        py0 = int(round((sy0 - ry0) * sc))
        py1 = int(round((sy1 - ry0) * sc))
    else:
        ax0, ay0, ax1, ay1 = r_meta["aligned_bbox"]
        aw, ah = max(1, ax1 - ax0), max(1, ay1 - ay0)
        px0 = int(round(ax0 + x0 * aw))
        px1 = int(round(ax0 + x1 * aw))
        py0 = int(round(ay0 + y0 * ah))
        py1 = int(round(ay0 + y1 * ah))

    if px0 > px1:
        px0, px1 = px1, px0
    if py0 > py1:
        py0, py1 = py1, py0
    if px1 - px0 < 24:
        mid = (px0 + px1) // 2
        px0, px1 = mid - 12, mid + 12
    if py1 - py0 < 24:
        mid = (py0 + py1) // 2
        py0, py1 = mid - 12, mid + 12
    px0 = max(0, min(out_w - 24, px0))
    py0 = max(0, min(out_h - 24, py0))
    px1 = max(px0 + 24, min(out_w, px1))
    py1 = max(py0 + 24, min(out_h, py1))
    return px0, py0, px1, py1


def register_roi_shift(
    ref_L_full, ren_L_full, ref_mag_full, ren_mag_full, shared_full,
    px0, py0, px1, py1, max_shift=6, mm_full=None,
):
    """Find small `(dx, dy)` in `[-max_shift..+max_shift]` on full canvas maximizing blended L+grad correlation."""
    H, W = ref_L_full.shape
    bh, bw = py1 - py0, px1 - px0
    r_m = shared_full[py0:py1, px0:px1]
    if int(np.sum(r_m)) < 40:
        return 0, 0
    ref_L_roi = ref_L_full[py0:py1, px0:px1]
    ref_G_roi = ref_mag_full[py0:py1, px0:px1]
    ren_fg_full = mm_full if mm_full is not None else shared_full

    best_sc = -1e9
    best_dx = best_dy = 0

    def _score_at(dx, dy):
        ry0, rx0 = py0 + dy, px0 + dx
        ry1, rx1 = ry0 + bh, rx0 + bw
        if ry0 < 0 or rx0 < 0 or ry1 > H or rx1 > W:
            return -1e9
        ren_m = ren_fg_full[ry0:ry1, rx0:rx1]
        m_use = r_m & ren_m
        n_inter = int(np.sum(m_use))
        if n_inter < 40:
            return -1e9
        n_union = int(np.sum(r_m | ren_m))
        fg_iou = float(n_inter) / float(max(1, n_union))
        aL = ref_L_roi[m_use]
        aL = aL - aL.mean()
        aL_n = float(np.sqrt(np.sum(aL * aL)))
        aG = ref_G_roi[m_use]
        aG = aG - aG.mean()
        aG_n = float(np.sqrt(np.sum(aG * aG)))
        bL = ren_L_full[ry0:ry1, rx0:rx1][m_use]
        bG = ren_mag_full[ry0:ry1, rx0:rx1][m_use]
        bL = bL - bL.mean()
        dL = aL_n * float(np.sqrt(np.sum(bL * bL)))
        ncc_l = float(np.sum(aL * bL) / dL) if dL > 1e-5 else 0.0
        bG = bG - bG.mean()
        dG = aG_n * float(np.sqrt(np.sum(bG * bG)))
        ncc_g = float(np.sum(aG * bG) / dG) if dG > 1e-5 else 0.0
        return 0.55 * ncc_g + 0.45 * ncc_l + 0.35 * fg_iou - 0.008 * math.hypot(dx, dy)

    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            sc = _score_at(dx, dy)
            if sc > best_sc:
                best_sc, best_dx, best_dy = sc, dx, dy
    cx, cy = best_dx, best_dy
    for dy in range(max(-max_shift, cy - 1), min(max_shift, cy + 1) + 1):
        for dx in range(max(-max_shift, cx - 1), min(max_shift, cx + 1) + 1):
            sc = _score_at(dx, dy)
            if sc > best_sc:
                best_sc, best_dx, best_dy = sc, dx, dy
    return best_dx, best_dy


def check_motif_asymmetry(ctx, mid, view_name, px0, py0, px1, py1, ry0, ry1, dx, roi_shared, rlab_roi, mlab_roi, allow_clay):
    """Detect whether an `asymmetric: true` off-center motif was accidentally mirrored onto the opposite L/R side."""
    if not any(k in view_name.lower() for k in ("front", "back")):
        return None, None
    _, W = ctx["rm"].shape
    box_cx = 0.5 * (px0 + px1)
    canvas_cx = 0.5 * W
    fg_w = ctx["r_meta"]["aligned_bbox"][2] - ctx["r_meta"]["aligned_bbox"][0]
    if abs(box_cx - canvas_cx) < 0.04 * fg_w:
        return None, None

    best_ren_mean = 1e9
    best_ren_p90 = 1e9
    best_ref_mean = 0.0
    best_ref_p90 = 0.0
    bw_m = px1 - px0

    # Search small horizontal offset s in [-20..+20] so slight spine shift from tails/capes never hides mirroring
    for s_off in range(-20, 21, 4):
        mx0_ref = max(0, min(W - bw_m, int(round(2.0 * canvas_cx - px1)) + s_off))
        mx1_ref = mx0_ref + bw_m
        mx0_ren = max(0, min(W - bw_m, mx0_ref + dx))
        mx1_ren = mx0_ren + bw_m
        opp_m = roi_shared & np.flip(ctx["rm"][py0:py1, mx0_ref:mx1_ref] & ctx["mm"][ry0:ry1, mx0_ren:mx1_ren], axis=1)
        if int(np.sum(opp_m)) < 40:
            continue
        ren_opp = np.flip(ctx["mlab_s"][ry0:ry1, mx0_ren:mx1_ren].copy(), axis=1)
        ren_opp[..., 0] = np.clip(ren_opp[..., 0] + ctx["bias_L"], 0.0, 100.0)
        ren_opp_d = np.linalg.norm(mlab_roi[opp_m] - ren_opp[opp_m], axis=-1)
        rm_mean = float(np.mean(ren_opp_d))
        if rm_mean < best_ren_mean:
            best_ren_mean = rm_mean
            best_ren_p90 = float(np.percentile(ren_opp_d, 90))
            ref_opp = np.flip(ctx["rlab_s"][py0:py1, mx0_ref:mx1_ref], axis=1)
            ref_opp_d = np.linalg.norm(rlab_roi[opp_m] - ref_opp[opp_m], axis=-1)
            best_ref_mean = float(np.mean(ref_opp_d))
            best_ref_p90 = float(np.percentile(ref_opp_d, 90))

    if best_ren_mean >= 1e8:
        return None, None

    asym_report = {
        "ref_lr_diff_dE": round(best_ref_mean, 2),
        "ren_lr_diff_dE": round(best_ren_mean, 2),
        "ref_lr_diff_p90": round(best_ref_p90, 2),
        "ren_lr_diff_p90": round(best_ren_p90, 2),
    }
    is_ref_asym = (best_ref_mean >= 10.0) or (best_ref_p90 >= 18.0)
    is_ren_mirrored = (
        (best_ref_mean >= 10.0 and best_ren_mean < max(5.5, 0.42 * best_ref_mean))
        or (best_ref_p90 >= 18.0 and best_ren_p90 < max(9.0, 0.42 * best_ref_p90))
    )
    fail_msg = None
    if (not allow_clay) and is_ref_asym and is_ren_mirrored:
        fail_msg = (
            f"Motif [{mid}] ({view_name}): asymmetric detail appears accidentally mirrored L/R "
            f"(ref L/R ΔE={best_ref_mean:.1f}/p90={best_ref_p90:.1f} vs "
            f"ren L/R ΔE={best_ren_mean:.1f}/p90={best_ren_p90:.1f})"
        )
    return asym_report, fail_msg


def _motif_threshold_labels(strict_pixel_gates=False, allow_clay=False, kind="geometry_and_texture"):
    """Return active `(dE_label, hf_rec_label, ssim_label)` strings matching `evaluate_garment_motifs` gates."""
    if allow_clay:
        hf_lbl = ">=.30" if kind == "geometry_and_texture" else "skip clay"
        return "clay", hf_lbl, "clay"
    if strict_pixel_gates:
        return "<=20", ">=.42", ">=.55"
    return "<=28", ">=.28", "advisory"


def render_motif_row(
    mid, view_name, kind, status, dE, hf_rec, ssim, rr_roi, mr_roi, shared, dE_roi, ref_e, hit_e,
    strict_pixel_gates=False, allow_clay=False,
):
    """Render one zoomed diagnostic row for `garment_details_sheet.png`."""
    cell = 192
    card = Image.new("RGB", (220, cell), (28, 30, 38))
    dr = ImageDraw.Draw(card)
    badge_col = (46, 175, 95) if status == "PASS" else ((215, 55, 70) if status == "FAIL" else (110, 120, 145))
    dr.rectangle([8, 8, 92, 28], fill=badge_col)
    dr.text((14, 12), status, fill=(255, 255, 255))
    dr.text((8, 38), mid[:28], fill=(242, 244, 248))
    dr.text((8, 56), f"view: {view_name}", fill=(180, 190, 210))
    dr.text((8, 72), f"kind: {kind[:22]}", fill=(180, 190, 210))
    de_lbl, hf_lbl, ssim_lbl = _motif_threshold_labels(
        strict_pixel_gates=strict_pixel_gates, allow_clay=allow_clay, kind=kind,
    )
    dr.text((8, 98), f"dE:       {dE:.1f} ({de_lbl})", fill=(235, 235, 240))
    dr.text((8, 116), f"HF_Rec:   {hf_rec:.2f} ({hf_lbl})", fill=(235, 235, 240))
    dr.text((8, 134), f"SSIM:     {ssim:.2f} ({ssim_lbl})", fill=(235, 235, 240))
    c0 = np.asarray(card, dtype=np.uint8)

    def _fit_rgb(arr_u8, title):
        im = Image.fromarray(arr_u8, mode="RGB").resize((cell, cell), Image.Resampling.BILINEAR)
        return draw_banner(np.asarray(im, dtype=np.uint8), title)

    c1 = _fit_rgb(np.clip(rr_roi, 0, 255).astype(np.uint8), "Ref ROI")
    c2 = _fit_rgb(np.clip(mr_roi, 0, 255).astype(np.uint8), "Ren ROI")

    heat = np.full(rr_roi.shape, 230, dtype=np.uint8)
    heat[shared] = heat_color_map(dE_roi / 28.0)[shared]
    c3 = _fit_rgb(heat, "Color dE")

    gray = np.clip(0.299 * rr_roi[..., 0] + 0.587 * rr_roi[..., 1] + 0.114 * rr_roi[..., 2], 0, 255) * 0.45
    ed = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
    ed[~shared] = [34, 36, 44]
    ed[dilate1(hit_e)] = [60, 235, 110]
    ed[dilate1(ref_e & (~hit_e))] = [255, 50, 90]
    c4 = _fit_rgb(ed, "Edges (Red=Miss)")

    row = np.concatenate([c0, c1, c2, c3, c4], axis=1)
    row[-2:, :, :] = [16, 18, 24]
    return row


def evaluate_garment_motifs(details_path, view_contexts, out_sheet=None, allow_clay=False, strict_pixel_gates=False):
    """Run Layer C per-motif garment detail verification against `config/garment_details.json`."""
    with open(details_path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    if not isinstance(spec, dict) or not isinstance(spec.get("motifs"), list) or not spec["motifs"]:
        raise ValueError("garment_details.json requires a nonempty 'motifs' list")

    coord_space = str(spec.get("coord_space", "fg_bbox_norm"))
    if coord_space not in ("fg_bbox_norm", "image_norm"):
        raise ValueError(f"Unsupported motif coordinate space: {coord_space}")
    results = []
    failures = []
    warnings_list = []
    sheet_rows = []

    # Cache 3px-eroded foreground masks per view so interior edge checks stay fast across motifs
    eroded_fg_cache = {}

    for idx_m, m in enumerate(spec["motifs"]):
        if not isinstance(m, dict):
            raise ValueError(f"Motif {idx_m}: expected an object")
        mid = str(m.get("id") or f"motif_{idx_m}")
        view_name = str(m.get("view") or "body_front")
        kind = str(m.get("kind") or "geometry_and_texture")
        asymmetric = bool(m.get("asymmetric", False)) or (kind == "asymmetric_mark")
        desc = str(m.get("description") or "")
        box = safe_float_list(m.get("box"), 4)
        if box is None or min(box) < 0 or max(box) > 1 or box[0] == box[2] or box[1] == box[3]:
            raise ValueError(f"Motif [{mid}]: expected a nonempty normalized box [x0,y0,x1,y1]")
        if view_name not in view_contexts:
            raise ValueError(f"Motif [{mid}]: view '{view_name}' not present in renders/views")

        ctx = view_contexts[view_name]
        px0, py0, px1, py1 = motif_box_to_canvas_px(box, coord_space, ctx["r_meta"])
        H, W = ctx["rm"].shape

        rr_roi = ctx["rr"][py0:py1, px0:px1]
        rm_roi = ctx["rm"][py0:py1, px0:px1]
        rlab_roi = ctx["rlab_s"][py0:py1, px0:px1]
        rmag_roi = ctx["rmag"][py0:py1, px0:px1]
        rc2_roi = ctx["rc2"][py0:py1, px0:px1]
        rs2_roi = ctx["rs2"][py0:py1, px0:px1]

        pad = 6
        ren_L_full = np.clip(ctx["mlab_s"][..., 0] + ctx["bias_L"], 0.0, 100.0)
        dx, dy = register_roi_shift(
            ctx["rlab_s"][..., 0], ren_L_full, ctx["rmag"], ctx["mmag"], ctx["rm"],
            px0, py0, px1, py1, max_shift=pad, mm_full=ctx["mm"],
        )

        ry0 = max(0, min(H - (py1 - py0), py0 + dy))
        rx0 = max(0, min(W - (px1 - px0), px0 + dx))
        ry1, rx1 = ry0 + (py1 - py0), rx0 + (px1 - px0)

        mr_roi = ctx["mr"][ry0:ry1, rx0:rx1]
        mm_roi = ctx["mm"][ry0:ry1, rx0:rx1]
        mlab_roi = ctx["mlab_s"][ry0:ry1, rx0:rx1].copy()
        mlab_roi[..., 0] = np.clip(mlab_roi[..., 0] + ctx["bias_L"], 0.0, 100.0)
        mmag_roi = ctx["mmag"][ry0:ry1, rx0:rx1]
        mc2_roi = ctx["mc2"][ry0:ry1, rx0:rx1]
        ms2_roi = ctx["ms2"][ry0:ry1, rx0:rx1]

        roi_shared = rm_roi & mm_roi
        npx = int(np.sum(roi_shared))
        if npx < 40:
            failures.append(f"Motif [{mid}] ({view_name}): render silhouette missing motif region (shared={npx} px)")
            results.append({"id": mid, "view": view_name, "kind": kind, "status": "FAIL", "reason": "missing_silhouette"})
            continue

        if view_name not in eroded_fg_cache:
            eroded_fg_cache[view_name] = (erode(ctx["rm"], 3), erode(ctx["mm"], 3))
        rm_e3, mm_e3 = eroded_fg_cache[view_name]
        roi_interior = roi_shared & rm_e3[py0:py1, px0:px1] & mm_e3[ry0:ry1, rx0:rx1]
        if int(np.sum(roi_interior)) >= 64:
            edge_mask = roi_interior
        else:
            roi_e1 = erode(roi_shared, 1)
            edge_mask = roi_e1 if int(np.sum(roi_e1)) >= 40 else roi_shared

        dE_roi = np.linalg.norm(mlab_roi - rlab_roi, axis=-1).astype(np.float32)
        motif_de = float(np.mean(dE_roi[roi_shared]))
        motif_ssim = masked_ssim_l(rlab_roi[..., 0], mlab_roi[..., 0], edge_mask, sigma=1.6)
        ref_l_std = float(np.std(rlab_roi[..., 0][edge_mask]))

        best_m_mag, _ = hf_edge_match_maps(
            rmag_roi, rc2_roi, rs2_roi, mmag_roi, mc2_roi, ms2_roi, edge_mask, shift_rad=3
        )
        roi_med_l = float(np.median(rlab_roi[edge_mask, 0]))
        min_e_floor = 3.8 if roi_med_l < 35.0 else 5.2
        e_thr = max(min_e_floor, min(11.0, float(np.percentile(rmag_roi[edge_mask], 76))))
        ref_e = edge_mask & (rmag_roi >= e_thr)
        hit_e = ref_e & (best_m_mag >= 0.40 * e_thr)
        n_ref_e = int(np.sum(ref_e))
        motif_hf_recall = (float(np.sum(hit_e)) / float(n_ref_e)) if n_ref_e > 0 else 1.0

        pal_reports = []
        pal_failed = []
        is_metallic_motif = bool(tokenize_set(f"{mid} {kind} {desc}") & _METALLIC_MOTIF_TOKENS)
        raw_exp_hexes = m.get("expected_colors_hex")
        if raw_exp_hexes is None:
            exp_hexes = []
        elif isinstance(raw_exp_hexes, (list, tuple)):
            exp_hexes = raw_exp_hexes
        else:
            raise ValueError(
                f"expected_colors_hex for motif '{mid}' must be a list or tuple of hex strings, got {type(raw_exp_hexes).__name__}"
            )
        if exp_hexes:
            mlab_pad = np.pad(mlab_roi, ((_PAL_RAD, _PAL_RAD), (_PAL_RAD, _PAL_RAD), (0, 0)), mode="constant", constant_values=0.0)
            mm_pad = np.pad(mm_roi, ((_PAL_RAD, _PAL_RAD), (_PAL_RAD, _PAL_RAD)), mode="constant", constant_values=False)
        for hx in exp_hexes:
            target_lab = hex_to_lab(hx)
            if target_lab is None:
                continue
            ref_match_2d = roi_shared & (np.linalg.norm(rlab_roi - target_lab[None, None, :], axis=-1) <= 22.0)
            rys, rxs = np.where(ref_match_2d)
            n_ref_match = len(rys)
            r_frac = float(n_ref_match) / float(npx)
            if n_ref_match > 0:
                ref_sel = rlab_roi[rys, rxs]
                is_dark = (float(target_lab[0]) < 25.0) or (float(np.mean(ref_sel[:, 0])) < 25.0)
                p_ry = rys + _PAL_RAD
                p_rx = rxs + _PAL_RAD
                matched_cnt = 0
                for c0 in range(0, n_ref_match, 16384):
                    c1 = min(n_ref_match, c0 + 16384)
                    gy = p_ry[c0:c1, None] + _PAL_OFF_Y
                    gx = p_rx[c0:c1, None] + _PAL_OFF_X
                    in_fg = mm_pad[gy, gx]
                    ren_v = mlab_pad[gy, gx]
                    ref_v = ref_sel[c0:c1, None, :]
                    dL = ren_v[..., 0] - ref_v[..., 0]
                    da = ren_v[..., 1] - ref_v[..., 1]
                    db = ren_v[..., 2] - ref_v[..., 2]
                    if is_metallic_motif:
                        w_dist = np.sqrt((0.45 * dL) ** 2 + (0.80 * da) ** 2 + (0.80 * db) ** 2)
                        hit = (w_dist <= 26.0) & (np.abs(dL) <= 45.0)
                    elif is_dark:
                        w_dist = np.sqrt((0.45 * dL) ** 2 + da ** 2 + db ** 2)
                        hit = (w_dist <= 24.0) & (np.abs(dL) <= 38.0)
                    else:
                        w_dist = np.sqrt(dL ** 2 + da ** 2 + db ** 2)
                        hit = w_dist <= 24.0
                    matched_cnt += int(np.sum(np.any(in_fg & hit, axis=1)))
                m_frac = float(matched_cnt) / float(npx)
                ratio = (float(matched_cnt) / float(n_ref_match)) if r_frac >= 0.025 else 1.0
            else:
                m_frac = 0.0
                ratio = 1.0
            pal_reports.append({
                "hex": str(hx), "ref_frac": round(r_frac, 3),
                "ren_frac": round(m_frac, 3), "area_ratio": round(ratio, 3),
            })
            if (not allow_clay) and r_frac >= 0.025 and ratio < 0.30:
                pal_failed.append(f"{hx} (ratio={ratio:.2f} < 0.30)")

        asym_report = asym_fail_msg = None
        if asymmetric:
            asym_report, asym_fail_msg = check_motif_asymmetry(
                ctx, mid, view_name, px0, py0, px1, py1, ry0, ry1, dx,
                roi_shared, rlab_roi, mlab_roi, allow_clay,
            )

        motif_fails = []
        status = "PASS"
        if allow_clay:
            if kind == "geometry_and_texture":
                if n_ref_e >= 30 and motif_hf_recall < 0.30:
                    motif_fails.append(
                        f"Motif [{mid}] ({view_name}, Stage 3 clay geometry): HF_Edge_Recall={motif_hf_recall:.2f} < 0.30 "
                        f"(3D geometry missing or misaligned: {desc})"
                    )
            else:
                status = "SKIP_CLAY"
        else:
            fail_m_de = 20.0 if strict_pixel_gates else 28.0
            fail_m_hf = 0.42 if strict_pixel_gates else 0.28
            if motif_de > fail_m_de:
                motif_fails.append(f"Motif [{mid}] ({view_name}): Motif_dE={motif_de:.1f} > {fail_m_de:.1f} ({desc})")
            elif motif_de > 20.0:
                warnings_list.append(f"Motif [{mid}] ({view_name}): elevated Motif_dE={motif_de:.1f} > 20.0 ({desc}; advisory)")
            if n_ref_e >= 25 and motif_hf_recall < fail_m_hf:
                motif_fails.append(f"Motif [{mid}] ({view_name}): Motif_HF_Recall={motif_hf_recall:.2f} < {fail_m_hf:.2f} ({desc})")
            elif n_ref_e >= 25 and motif_hf_recall < 0.42:
                warnings_list.append(f"Motif [{mid}] ({view_name}): moderate Motif_HF_Recall={motif_hf_recall:.2f} < 0.42 ({desc}; advisory)")
            if ref_l_std >= 6.0 and motif_ssim < 0.55:
                msg_ms = f"Motif [{mid}] ({view_name}): Motif_SSIM={motif_ssim:.2f} < 0.55 ({desc})"
                if strict_pixel_gates:
                    motif_fails.append(msg_ms)
                else:
                    warnings_list.append(f"[advisory] {msg_ms}")
            if pal_failed:
                motif_fails.append(f"Motif [{mid}] ({view_name}): missing expected palette color(s) {', '.join(pal_failed)}")
            if asym_fail_msg:
                motif_fails.append(asym_fail_msg)

        if motif_fails:
            status = "FAIL"
            failures.extend(motif_fails)

        rec = {
            "id": mid, "view": view_name, "kind": kind, "asymmetric": asymmetric, "status": status,
            "shift_px": [dx, dy], "motif_dE": round(motif_de, 2),
            "motif_hf_recall": round(motif_hf_recall, 3), "motif_ssim": round(motif_ssim, 3),
            "ref_edges": n_ref_e, "palette": pal_reports,
        }
        if asym_report is not None:
            rec["asymmetry"] = asym_report
        results.append(rec)

        if out_sheet:
            sheet_rows.append(render_motif_row(
                mid, view_name, kind, status, motif_de, motif_hf_recall, motif_ssim,
                rr_roi, mr_roi, roi_shared, dE_roi, ref_e, hit_e,
                strict_pixel_gates=strict_pixel_gates, allow_clay=allow_clay,
            ))

    if out_sheet and sheet_rows:
        os.makedirs(os.path.dirname(os.path.abspath(out_sheet)), exist_ok=True)
        Image.fromarray(np.concatenate(sheet_rows, axis=0), mode="RGB").save(out_sheet)

    return {
        "details_manifest": report_path(details_path),
        "coord_space": coord_space,
        "motif_count": len(results),
        "motifs": results,
        "sheet": report_path(out_sheet) if sheet_rows else None,
        "warnings": warnings_list,
    }, failures


def evaluate_views_and_motifs(
    views_dir, renders_dir, out_dir=None, details_path=None, allow_clay=False, pose="auto", head_frac_hint=None, strict_pixel_gates=False,
):
    """Run Layer B (1024px sub-band diff) across all body_* views and optional Layer C motifs."""
    if details_path is not None and not os.path.isfile(details_path):
        raise ValueError(f"Cannot read requested garment details: {report_path(details_path)}")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    view_contexts = {}
    view_reports = {}
    failures = []
    warnings_list = []

    for side in ("front", "back", "left", "right"):
        vname = f"body_{side}"
        rp = os.path.join(views_dir, f"{vname}.png")
        mp = os.path.join(renders_dir, f"{vname}.png")
        ctx = align_view_1024(rp, mp, is_side_view=(side in ("left", "right")))
        view_contexts[vname] = ctx
        out_diff = os.path.join(out_dir, f"texture_detail_diff_{side}.png") if out_dir else None
        st, fails = evaluate_highres_view(
            ctx, vname,
            out_diff=out_diff,
            allow_clay=allow_clay, pose=pose, head_frac_hint=head_frac_hint,
            strict_pixel_gates=strict_pixel_gates,
        )
        view_reports[vname] = st
        failures.extend(fails)
        warnings_list.extend(st.get("warnings", []))

    motif_report = None
    eff_details = details_path
    if eff_details is None:
        auto_cand = os.path.normpath(os.path.join(views_dir, "..", "config", "garment_details.json"))
        if os.path.isfile(auto_cand):
            eff_details = auto_cand
    if eff_details is not None:
        out_sheet = os.path.join(out_dir, "garment_details_sheet.png") if out_dir else None
        motif_report, m_fails = evaluate_garment_motifs(
            eff_details, view_contexts, out_sheet=out_sheet, allow_clay=allow_clay,
            strict_pixel_gates=strict_pixel_gates,
        )
        failures.extend(m_fails)
        warnings_list.extend(motif_report.get("warnings", []))

    return {
        "views": view_reports,
        "motifs": motif_report,
        "warnings": warnings_list,
    }, failures
