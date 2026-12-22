"""Layer B full-resolution 1024px view alignment, high-frequency edge matching, and sub-band garment diffing."""

import math
import os

import numpy as np
from PIL import Image

from qa_lib.cv.body_eval import (
    _central_row_widths,
    _estimate_head_frac_body,
    build_adaptive_likeness_bands,
    compute_adaptive_body_width,
    load_rgb_fg_holefilled,
)
from qa_lib.cv.body_hair_color import _masked_blur, heat_color_map, is_monochrome_clay
from qa_lib.cv.image_ops import dilate1, erode, gaussian_blur, resample_array, rgb_to_lab, row_bounds_vectorized
from qa_lib.textures.uv_ops import draw_banner


def lab_structure_grad(lab, mask):
    """High-frequency Lab gradient magnitude + 180-deg-invariant orientation `(c2, s2)`."""
    lab_s = _masked_blur(lab, mask, 0.85)
    m = np.asarray(mask, dtype=bool)
    gx = np.zeros_like(lab_s)
    gy = np.zeros_like(lab_s)

    ml, mc, mr = m[:, :-2], m[:, 1:-1], m[:, 2:]
    gx[:, 1:-1] = np.where(
        (mc & ml & mr)[..., None],
        0.5 * (lab_s[:, 2:] - lab_s[:, :-2]),
        np.where((mc & mr)[..., None], lab_s[:, 2:] - lab_s[:, 1:-1],
                 np.where((mc & ml)[..., None], lab_s[:, 1:-1] - lab_s[:, :-2], 0.0)),
    )
    mu, mcy, md = m[:-2, :], m[1:-1, :], m[2:, :]
    gy[1:-1, :] = np.where(
        (mcy & mu & md)[..., None],
        0.5 * (lab_s[2:, :] - lab_s[:-2, :]),
        np.where((mcy & md)[..., None], lab_s[2:, :] - lab_s[1:-1, :],
                 np.where((mcy & mu)[..., None], lab_s[1:-1, :] - lab_s[:-2, :], 0.0)),
    )

    Jxx = gx[..., 0] ** 2 + 1.5 * (gx[..., 1] ** 2 + gx[..., 2] ** 2)
    Jyy = gy[..., 0] ** 2 + 1.5 * (gy[..., 1] ** 2 + gy[..., 2] ** 2)
    Jxy = gx[..., 0] * gy[..., 0] + 1.5 * (gx[..., 1] * gy[..., 1] + gx[..., 2] * gy[..., 2])
    mag = np.sqrt(np.maximum(Jxx + Jyy, 0.0)).astype(np.float32)
    denom = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy * Jxy + 1e-8)
    c2 = ((Jxx - Jyy) / denom).astype(np.float32)
    s2 = ((2.0 * Jxy) / denom).astype(np.float32)
    return mag, c2, s2, lab_s


def hf_edge_match_maps(ref_mag, ref_c2, ref_s2, ren_mag, ren_c2, ren_s2, shared, shift_rad=3):
    """Compute shift-tolerant `(best_ren_mag, best_dir_score)` over full `+-shift_rad` px masked by `shared`."""
    H, W = ref_mag.shape
    r = max(0, int(shift_rad))
    best_ren_mag = np.zeros((H, W), dtype=np.float32)
    best_dir = np.zeros((H, W), dtype=np.float32)
    sm = np.asarray(shared, dtype=bool)
    if not np.any(sm):
        return best_ren_mag, best_dir

    ys, xs = np.where(sm)
    y0 = max(0, int(ys.min()) - r)
    y1 = min(H, int(ys.max()) + 1 + r)
    x0 = max(0, int(xs.min()) - r)
    x1 = min(W, int(xs.max()) + 1 + r)
    ch, cw = y1 - y0, x1 - x0

    sm_c = sm[y0:y1, x0:x1]
    ren_mag_m = np.where(sm_c, ren_mag[y0:y1, x0:x1], 0.0).astype(np.float32)
    ren_c2_m = np.where(sm_c, ren_c2[y0:y1, x0:x1], 0.0).astype(np.float32)
    ren_s2_m = np.where(sm_c, ren_s2[y0:y1, x0:x1], 0.0).astype(np.float32)

    ref_c2_c = np.asarray(ref_c2[y0:y1, x0:x1], dtype=np.float32)
    ref_s2_c = np.asarray(ref_s2[y0:y1, x0:x1], dtype=np.float32)
    safe_ref_mag = np.maximum(0.35 * ref_mag[y0:y1, x0:x1], 1.0).astype(np.float32)

    p_mag = np.pad(ren_mag_m, r, mode="constant", constant_values=0.0)
    p_c2 = np.pad(ren_c2_m, r, mode="constant", constant_values=0.0)
    p_s2 = np.pad(ren_s2_m, r, mode="constant", constant_values=0.0)

    b_mag = np.zeros((ch, cw), dtype=np.float32)
    b_dir = np.zeros((ch, cw), dtype=np.float32)
    buf_cos = np.empty((ch, cw), dtype=np.float32)
    buf_tmp = np.empty((ch, cw), dtype=np.float32)
    buf_str = np.empty((ch, cw), dtype=np.float32)
    zero_f32 = np.float32(0.0)
    one_f32 = np.float32(1.0)
    offs = tuple(range(-r, r + 1))

    for dy in offs:
        sy = r + dy
        for dx in offs:
            sx = r + dx
            mm = p_mag[sy:sy + ch, sx:sx + cw]
            mc2 = p_c2[sy:sy + ch, sx:sx + cw]
            ms2 = p_s2[sy:sy + ch, sx:sx + cw]
            np.maximum(b_mag, mm, out=b_mag)
            np.multiply(ref_c2_c, mc2, out=buf_cos)
            np.multiply(ref_s2_c, ms2, out=buf_tmp)
            np.add(buf_cos, buf_tmp, out=buf_cos)
            np.maximum(buf_cos, zero_f32, out=buf_cos)
            np.divide(mm, safe_ref_mag, out=buf_str)
            np.minimum(buf_str, one_f32, out=buf_str)
            np.multiply(buf_cos, buf_str, out=buf_cos)
            np.maximum(b_dir, buf_cos, out=b_dir)

    best_ren_mag[y0:y1, x0:x1] = b_mag
    best_dir[y0:y1, x0:x1] = b_dir
    return best_ren_mag, best_dir


def compute_shift_tolerant_de(rlab_s, mlab_s, shared, bias_L, base_dE=None, shift_rad=2):
    """Return per-pixel min Lab dE over `+-shift_rad` px shifts restricted to `shared`."""
    H, W = shared.shape
    if base_dE is not None:
        out = base_dE.astype(np.float32, copy=True)
    else:
        dL0 = (mlab_s[..., 0] + bias_L) - rlab_s[..., 0]
        da0 = mlab_s[..., 1] - rlab_s[..., 1]
        db0 = mlab_s[..., 2] - rlab_s[..., 2]
        out = np.sqrt(dL0 * dL0 + da0 * da0 + db0 * db0).astype(np.float32)
    r = max(0, int(shift_rad))
    if r == 0 or not np.any(shared):
        return out

    ys, xs = np.where(shared)
    y0 = max(0, int(ys.min()) - r)
    y1 = min(H, int(ys.max()) + 1 + r)
    x0 = max(0, int(xs.min()) - r)
    x1 = min(W, int(xs.max()) + 1 + r)
    ch, cw = y1 - y0, x1 - x0

    rL = rlab_s[y0:y1, x0:x1, 0]
    ra = rlab_s[y0:y1, x0:x1, 1]
    rb = rlab_s[y0:y1, x0:x1, 2]
    mL = mlab_s[y0:y1, x0:x1, 0] + float(bias_L)
    ma = mlab_s[y0:y1, x0:x1, 1]
    mb = mlab_s[y0:y1, x0:x1, 2]
    sm = shared[y0:y1, x0:x1]

    p_mL = np.pad(mL, r, mode="constant", constant_values=0.0)
    p_ma = np.pad(ma, r, mode="constant", constant_values=0.0)
    p_mb = np.pad(mb, r, mode="constant", constant_values=0.0)
    p_sm = np.pad(sm, r, mode="constant", constant_values=False)

    calc_dtype = np.result_type(rL.dtype, mL.dtype, np.float32)
    best_d2 = out[y0:y1, x0:x1].astype(calc_dtype, copy=True)
    np.multiply(best_d2, best_d2, out=best_d2)
    buf_d = np.empty((ch, cw), dtype=calc_dtype)
    buf_d2 = np.empty((ch, cw), dtype=calc_dtype)
    buf_valid = np.empty((ch, cw), dtype=bool)
    for dy in range(-r, r + 1):
        sy = r + dy
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            sx = r + dx
            np.logical_and(sm, p_sm[sy:sy + ch, sx:sx + cw], out=buf_valid)
            np.subtract(p_mL[sy:sy + ch, sx:sx + cw], rL, out=buf_d)
            np.multiply(buf_d, buf_d, out=buf_d2)
            np.subtract(p_ma[sy:sy + ch, sx:sx + cw], ra, out=buf_d)
            np.multiply(buf_d, buf_d, out=buf_d)
            np.add(buf_d2, buf_d, out=buf_d2)
            np.subtract(p_mb[sy:sy + ch, sx:sx + cw], rb, out=buf_d)
            np.multiply(buf_d, buf_d, out=buf_d)
            np.add(buf_d2, buf_d, out=buf_d2)
            np.minimum(best_d2, buf_d2, out=best_d2, where=buf_valid)

    out[y0:y1, x0:x1] = np.sqrt(np.maximum(best_d2, 0.0)).astype(np.float32)
    return out


def masked_ssim_l(ref_L, ren_L, mask, sigma=2.0):
    """Masked luminance SSIM on L* in [0..100] (exposure already aligned)."""
    if int(np.sum(mask)) < 64:
        return 1.0
    m = mask.astype(np.float32)
    w = gaussian_blur(m, sigma)
    inv_w = 1.0 / np.maximum(w, 1e-4)
    mu_x = gaussian_blur(ref_L * m, sigma) * inv_w
    mu_y = gaussian_blur(ren_L * m, sigma) * inv_w
    var_x = np.maximum(0.0, gaussian_blur((ref_L * ref_L) * m, sigma) * inv_w - mu_x * mu_x)
    var_y = np.maximum(0.0, gaussian_blur((ren_L * ren_L) * m, sigma) * inv_w - mu_y * mu_y)
    cov_xy = gaussian_blur((ref_L * ren_L) * m, sigma) * inv_w - mu_x * mu_y

    C1 = (0.01 * 100.0) ** 2
    C2 = (0.03 * 100.0) ** 2
    ssim_map = ((2.0 * mu_x * mu_y + C1) * (2.0 * cov_xy + C2)) / (
        (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2) + 1e-6
    )
    return float(np.mean(np.clip(ssim_map[mask], -1.0, 1.0)))


def _compute_center_x(mask, y0, y1, xs, is_side_view=False):
    """Compute vertical alignment centerline `cx`; anchor side views to head/neck + lower-ankle core."""
    h_span = max(1, y1 - y0)
    if is_side_view:
        has_r, r_xmin, r_xmax, r_cnt = row_bounds_vectorized(mask)
        rows = np.arange(mask.shape[0])
        in_head = (rows >= y0 + int(h_span * 0.04)) & (rows < y0 + int(h_span * 0.18))
        in_ankle = (rows >= y0 + int(h_span * 0.80)) & (rows < y0 + int(h_span * 0.95))
        in_body = (rows >= y0 + int(h_span * 0.04)) & (rows < y0 + int(h_span * 0.95))
        valid = has_r & (r_cnt >= 4)

        anchor_r = valid & (in_head | in_ankle)
        body_r = valid & in_body
        if np.any(body_r):
            bw = (r_xmax[body_r] - r_xmin[body_r] + 1).astype(np.float64)
            bmid = 0.5 * (r_xmin[body_r] + r_xmax[body_r]).astype(np.float64)
            w_p20 = float(np.percentile(bw, 20))
            narrow_mids = bmid[bw <= (w_p20 + 1e-6)]
        else:
            narrow_mids = np.empty(0, dtype=np.float64)

        if int(np.sum(anchor_r)) >= 8:
            aw = (r_xmax[anchor_r] - r_xmin[anchor_r] + 1).astype(np.float64)
            amid = 0.5 * (r_xmin[anchor_r] + r_xmax[anchor_r]).astype(np.float64)
            w_cut = min(float(np.percentile(aw, 50)), float(np.percentile(aw, 20)) * 1.45)
            a_core = amid[aw <= (w_cut + 1e-6)]
            comb = np.concatenate([a_core, narrow_mids]) if len(narrow_mids) else a_core
            if len(comb) >= 5:
                return float(np.median(comb))
            return float(np.median(amid))
        if len(narrow_mids) >= 5:
            return float(np.median(narrow_mids))

    c0 = y0 + int(h_span * 0.25)
    c1 = y0 + int(h_span * 0.92)
    _, cxs = np.where(mask[c0:max(c0 + 1, c1), :])
    return float(np.median(cxs)) if len(cxs) else float(np.median(xs))


def align_view_1024(ref_path, ren_path, is_side_view=None):
    """Load and align `(ref, ren)` orthographic body views at native `1024px` height."""
    rrgb, rmask = load_rgb_fg_holefilled(ref_path)
    mrgb, mmask = load_rgb_fg_holefilled(ren_path)
    if is_side_view is None:
        is_side_view = any(
            k in os.path.basename(str(p)).lower()
            for p in (ref_path, ren_path)
            for k in ("left", "right", "side")
        )
    out_h = 1024
    canvas_w = compute_adaptive_body_width(rmask, mmask, out_h=out_h, base_w=1280)

    def _mask_bounds(mask):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            raise ValueError("Empty foreground mask")
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        cx = _compute_center_x(mask, y0, y1, xs, is_side_view=bool(is_side_view))
        return y0, y1, x0, x1, cx

    r_bounds = _mask_bounds(rmask)
    m_bounds = _mask_bounds(mmask)
    if is_side_view:
        max_req_aspect = float(canvas_w) / float(out_h)
        for y0, y1, x0, x1, cx in (r_bounds, m_bounds):
            h_span = max(1, y1 - y0 + 1)
            half_w = max(cx - float(x0), float(x1) - cx)
            max_req_aspect = max(max_req_aspect, (2.0 * half_w) / float(h_span))
        if max_req_aspect > (float(canvas_w) / float(out_h) - 0.10):
            w_need = int(math.ceil((out_h * (max_req_aspect + 0.14)) / 16.0) * 16)
            canvas_w = min(3072, max(canvas_w, w_need))

    def _align_with_meta(rgb, mask, bounds, is_side_view=False):
        y0, y1, x0, x1, cx = bounds
        scale = (out_h - 1) / float(max(1, y1 - y0))
        ar = resample_array(rgb, float(y0), scale, cx, out_h, canvas_w, y_dst=0.0, fill_val=238.0, interp="bilinear").astype(np.float32)
        am = resample_array(mask, float(y0), scale, cx, out_h, canvas_w, y_dst=0.0, fill_val=False, interp="nearest").astype(bool)
        meta = {
            "src_h": int(rgb.shape[0]), "src_w": int(rgb.shape[1]),
            "y0": y0, "y1": y1, "x0": x0, "x1": x1,
            "cx": cx, "scale": scale, "out_h": out_h, "out_w": canvas_w,
            "is_side_view": bool(is_side_view),
        }
        return ar, am, meta

    rr, rm, r_meta = _align_with_meta(rrgb, rmask, r_bounds, is_side_view=bool(is_side_view))
    mr, mm, m_meta = _align_with_meta(mrgb, mmask, m_bounds, is_side_view=bool(is_side_view))
    ays, axs = np.where(rm)
    if len(ays) == 0:
        raise ValueError("Empty foreground mask after 1024px alignment")
    r_meta["aligned_bbox"] = [int(axs.min()), int(ays.min()), int(axs.max()), int(ays.max())]

    rlab = rgb_to_lab(rr)
    mlab = rgb_to_lab(mr)
    rm_grad_m = erode(rm, 1)
    mm_grad_m = erode(mm, 1)
    if int(np.sum(rm_grad_m)) < 64:
        rm_grad_m = rm
    if int(np.sum(mm_grad_m)) < 64:
        mm_grad_m = mm
    shared = erode(rm & mm, 1)
    shared_edge = erode(rm & mm, 3)

    rmag, rc2, rs2, rlab_s = lab_structure_grad(rlab, rm_grad_m)
    mmag, mc2, ms2, mlab_s = lab_structure_grad(mlab, mm_grad_m)

    bias_L = float(np.clip(np.median(rlab[shared, 0] - mlab[shared, 0]), -10.0, 10.0)) if int(np.sum(shared)) >= 200 else 0.0
    dL = (mlab_s[..., 0] + bias_L) - rlab_s[..., 0]
    da = mlab_s[..., 1] - rlab_s[..., 1]
    db = mlab_s[..., 2] - rlab_s[..., 2]
    dE_map = np.sqrt(dL * dL + da * da + db * db).astype(np.float32)

    return {
        "rr": rr, "rm": rm, "mr": mr, "mm": mm,
        "rlab": rlab, "mlab": mlab, "rlab_s": rlab_s, "mlab_s": mlab_s,
        "rmag": rmag, "rc2": rc2, "rs2": rs2,
        "mmag": mmag, "mc2": mc2, "ms2": ms2,
        "shared": shared, "shared_edge": shared_edge,
        "bias_L": bias_L, "dE_map": dE_map,
        "r_meta": r_meta, "m_meta": m_meta,
    }


def save_highres_detail_diff(rr, mr, shared, dE_map, missing_e, matched_e, extra_e, tile_boxes, out_path, view_name):
    """Save 4-panel 1024px garment diff sheet: Ref | Render | HF Missing/Match/Extra Edges | Sub-Tile dE."""
    H, W, _ = rr.shape
    _, xs = np.where(shared)
    if len(xs) > 0:
        x0 = max(0, int(xs.min()) - 48)
        x1 = min(W, int(xs.max()) + 48)
        if x1 - x0 < 520:
            mid = (x0 + x1) // 2
            x0 = max(0, mid - 260)
            x1 = min(W, x0 + 520)
    else:
        x0, x1 = 0, W

    p1 = np.clip(rr[:, x0:x1], 0, 255).astype(np.uint8)
    p2 = np.clip(mr[:, x0:x1], 0, 255).astype(np.uint8)

    gray = np.clip(0.299 * rr[..., 0] + 0.587 * rr[..., 1] + 0.114 * rr[..., 2], 0, 255) * 0.42
    e_vis = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
    e_vis[~shared] = [32, 34, 40]
    e_vis[dilate1(extra_e)] = [40, 210, 245]
    e_vis[dilate1(matched_e)] = [60, 235, 110]
    e_vis[dilate1(missing_e)] = [255, 50, 90]
    p3 = e_vis[:, x0:x1]

    heat = np.full((H, W, 3), 236, dtype=np.uint8)
    heat[shared] = heat_color_map(dE_map / 28.0)[shared]
    for tx0, ty0, tx1, ty1 in tile_boxes:
        for yy in (ty0, min(H - 1, ty1 - 1)):
            heat[yy, max(0, tx0):min(W, tx1):3] = [40, 40, 48]
        for xx in (tx0, min(W - 1, tx1 - 1)):
            heat[max(0, ty0):min(H, ty1):3, xx] = [40, 40, 48]
    p4 = heat[:, x0:x1]

    sheet = np.concatenate([
        draw_banner(p1, f"{view_name}: Reference (1024px)"),
        draw_banner(p2, f"{view_name}: Render (1024px)"),
        draw_banner(p3, "HF Edges: RED=Missing | GRN=Match | CYN=Extra"),
        draw_banner(p4, "Sub-Tile dE Heatmap (0..28 Lab)"),
    ], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(sheet, mode="RGB").save(out_path)


def evaluate_highres_view(ctx, view_name, out_diff=None, allow_clay=False, pose="auto", head_frac_hint=None, strict_pixel_gates=False):
    """Run Layer B 1024px localized sub-band garment detail verification on one aligned view."""
    rr, rm, mr = ctx["rr"], ctx["rm"], ctx["mr"]
    rlab, mlab = ctx["rlab"], ctx["mlab"]
    rlab_s, mlab_s = ctx["rlab_s"], ctx["mlab_s"]
    rmag, rc2, rs2 = ctx["rmag"], ctx["rc2"], ctx["rs2"]
    mmag, mc2, ms2 = ctx["mmag"], ctx["mc2"], ctx["ms2"]
    shared, bias_L, dE_map = ctx["shared"], ctx["bias_L"], ctx["dE_map"]
    shared_edge = ctx.get("shared_edge")
    if shared_edge is None:
        shared_edge = erode(rm & ctx["mm"], 3)
    edge_eval_mask = shared_edge if int(np.sum(shared_edge)) >= 200 else shared

    out_h, canvas_w = rm.shape
    failures = []
    warnings_list = []

    if is_monochrome_clay(rlab, mlab, shared) and not allow_clay:
        failures.append(f"{view_name}: render appears untextured monochrome clay (Layer B requires Stage 4+ textured renders)")

    best_ren_mag, best_dir = hf_edge_match_maps(rmag, rc2, rs2, mmag, mc2, ms2, edge_eval_mask, shift_rad=3)
    dE_shift = compute_shift_tolerant_de(rlab_s, mlab_s, shared, bias_L, base_dE=dE_map, shift_rad=2)

    is_front_back = any(k in view_name.lower() for k in ("front", "back"))
    head_frac = _estimate_head_frac_body(rm, hint_head_frac=head_frac_hint)
    cw_rows, n_int_rows = _central_row_widths(rm)
    eff_pose = pose
    if pose == "auto" and is_front_back:
        ap_f0 = head_frac + ((0.30 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.30
        ap_f1 = head_frac + ((0.46 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.46
        if int(np.sum(n_int_rows[int(out_h * ap_f0):int(out_h * ap_f1)] >= 3)) >= 20:
            eff_pose = "apose"
    bands_def = build_adaptive_likeness_bands(is_front_back, head_frac=head_frac, pose=eff_pose)

    t_f0 = head_frac + ((0.28 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.28
    t_f1 = head_frac + ((0.40 - 0.16) / 0.84) * (1.0 - head_frac) if head_frac > 0.19 else 0.40
    tw_slice = cw_rows[int(out_h * t_f0):int(out_h * t_f1)]
    tw_valid = tw_slice[tw_slice > 0.0]
    torso_half_w = 0.55 * float(np.median(tw_valid)) if len(tw_valid) else 110.0
    xs_dist = np.abs(np.arange(canvas_w) - canvas_w * 0.5)[None, :]

    thr_mask = edge_eval_mask if int(np.sum(edge_eval_mask)) >= 500 else shared
    global_edge_thr = (
        max(6.5, min(14.0, float(np.percentile(rmag[thr_mask], 78))))
        if int(np.sum(thr_mask)) >= 500 else 8.0
    )

    missing_edge_vis = np.zeros((out_h, canvas_w), dtype=bool)
    matched_edge_vis = np.zeros((out_h, canvas_w), dtype=bool)
    extra_edge_vis = np.zeros((out_h, canvas_w), dtype=bool)
    tile_boxes_vis = []

    ren_L_adj = np.clip(mlab_s[..., 0] + bias_L, 0.0, 100.0)
    band_reports = []

    min_hf_recall = 0.45 if is_front_back else 0.38
    min_grad_cos = 0.30 if is_front_back else 0.22
    min_ssim = 0.62 if is_front_back else 0.55
    max_patch_de = 24.0

    for bname, f0, f1, zone in bands_def:
        r0_b = max(0, min(out_h, int(out_h * f0)))
        r1_b = max(r0_b, min(out_h, int(out_h * f1)))
        if r1_b <= r0_b:
            continue

        bm_s = shared[r0_b:r1_b, :].copy()
        if zone == "core":
            bm_s &= (xs_dist <= torso_half_w * 1.25)
        elif zone == "core_wide":
            bm_s &= (xs_dist <= torso_half_w * 1.35)
        elif zone == "arms":
            bm_s &= (xs_dist > torso_half_w * 1.25)

        npx = int(np.sum(bm_s))
        if npx < 500:
            continue

        bm_edge_s = bm_s & edge_eval_mask[r0_b:r1_b, :]
        rmag_s = rmag[r0_b:r1_b, :]
        mmag_s = mmag[r0_b:r1_b, :]
        best_ren_mag_s = best_ren_mag[r0_b:r1_b, :]
        best_dir_s = best_dir[r0_b:r1_b, :]

        if int(np.sum(bm_edge_s)) >= 64:
            b_edge_thr = max(6.0, min(global_edge_thr, float(np.percentile(rmag_s[bm_edge_s], 80))))
            ref_edges_s = bm_edge_s & (rmag_s >= b_edge_thr)
            ren_edges_s = bm_edge_s & (mmag_s >= b_edge_thr)
            pr0 = max(0, r0_b - 2)
            pr1 = min(out_h, r1_b + 2)
            pad_ref_e = edge_eval_mask[pr0:pr1, :] & (rmag[pr0:pr1, :] >= b_edge_thr)
            ref_dil2 = dilate1(dilate1(pad_ref_e))[r0_b - pr0:r1_b - pr0, :]
        else:
            b_edge_thr = max(6.0, min(global_edge_thr, float(np.percentile(rmag_s[bm_s], 80))))
            ref_edges_s = np.zeros_like(bm_s)
            ren_edges_s = np.zeros_like(bm_s)
            ref_dil2 = np.zeros_like(bm_s)
        hit_edges_s = ref_edges_s & (best_ren_mag_s >= 0.40 * b_edge_thr)

        missing_edge_vis[r0_b:r1_b, :] |= (ref_edges_s & (~hit_edges_s))
        matched_edge_vis[r0_b:r1_b, :] |= hit_edges_s
        extra_edge_vis[r0_b:r1_b, :] |= (ren_edges_s & (~ref_dil2))

        n_ref_e = int(np.sum(ref_edges_s))
        hf_recall = float(np.sum(hit_edges_s)) / float(max(1, n_ref_e))
        grad_cos = float(np.mean(best_dir_s[ref_edges_s])) if n_ref_e >= 20 else 1.0

        bys, bxs = np.where(bm_s)
        bx0, bx1 = int(bxs.min()), int(bxs.max()) + 1
        by0, by1 = r0_b + int(bys.min()), r0_b + int(bys.max()) + 1
        n_cols = 3 if (is_front_back and bname in ("Mid_Torso_Waist", "Hips_Upper_Bottoms", "Thighs_Mid_Legs")) else 2
        n_rows = 2

        tile_ssims = []
        tile_des = []
        worst_tile_de = 0.0
        worst_tile_idx = None

        for ri in range(n_rows):
            ty0 = by0 + int((by1 - by0) * ri / n_rows)
            ty1 = by0 + int((by1 - by0) * (ri + 1) / n_rows)
            for ci in range(n_cols):
                tx0 = bx0 + int((bx1 - bx0) * ci / n_cols)
                tx1 = bx0 + int((bx1 - bx0) * (ci + 1) / n_cols)
                tm = bm_s[ty0 - r0_b:ty1 - r0_b, tx0:tx1]
                if int(np.sum(tm)) < 600:
                    continue
                tile_boxes_vis.append((tx0, ty0, tx1, ty1))
                t_de = float(np.mean(dE_shift[ty0:ty1, tx0:tx1][tm]))
                tile_des.append(t_de)
                if t_de > worst_tile_de:
                    worst_tile_de = t_de
                    worst_tile_idx = f"r{ri}c{ci}"
                if float(np.std(rlab_s[ty0:ty1, tx0:tx1, 0][tm])) >= 6.0:
                    tile_ssims.append(masked_ssim_l(
                        rlab_s[ty0:ty1, tx0:tx1, 0], ren_L_adj[ty0:ty1, tx0:tx1], tm, sigma=2.0
                    ))

        band_ssim = float(np.mean(tile_ssims)) if tile_ssims else masked_ssim_l(
            rlab_s[by0:by1, bx0:bx1, 0], ren_L_adj[by0:by1, bx0:bx1], bm_s[by0 - r0_b:by1 - r0_b, bx0:bx1], sigma=2.0
        )
        if not tile_des:
            worst_tile_de = float(np.mean(dE_shift[r0_b:r1_b, :][bm_s]))

        band_reports.append({
            "band": bname, "pixels": npx, "ref_hf_edges": n_ref_e,
            "hf_edge_recall": round(hf_recall, 3), "grad_dir_cos": round(grad_cos, 3),
            "local_ssim": round(band_ssim, 3), "worst_patch_dE": round(worst_tile_de, 2),
            "worst_patch": worst_tile_idx,
        })

        if not allow_clay:
            fail_hf = min_hf_recall if strict_pixel_gates else (0.30 if is_front_back else 0.25)
            fail_patch_de = max_patch_de if strict_pixel_gates else 32.0
            if n_ref_e >= 180 and hf_recall < fail_hf:
                failures.append(
                    f"{view_name} [{bname}]: HF_Edge_Recall={hf_recall:.3f} < {fail_hf:.2f} "
                    f"(missing crisp garment seams, stitches, buttons, straps, or trim edges)"
                )
            elif n_ref_e >= 180 and hf_recall < min_hf_recall:
                warnings_list.append(
                    f"{view_name} [{bname}]: moderate HF_Edge_Recall={hf_recall:.3f} (< {min_hf_recall:.2f}; advisory)"
                )
            if n_ref_e >= 180 and grad_cos < min_grad_cos:
                msg_gc = (
                    f"{view_name} [{bname}]: GradDir_Cos={grad_cos:.3f} < {min_grad_cos:.2f} "
                    f"(directional cloth pattern/fold/trim line divergence)"
                )
                if strict_pixel_gates:
                    failures.append(msg_gc)
                else:
                    warnings_list.append(f"[advisory] {msg_gc}")
            if len(tile_ssims) >= 2 and n_ref_e >= 180 and band_ssim < min_ssim:
                msg_ss = (
                    f"{view_name} [{bname}]: Local_SSIM={band_ssim:.3f} < {min_ssim:.2f} "
                    f"(3D MToon lighting vs 2D drawing structural luminance divergence)"
                )
                if strict_pixel_gates:
                    failures.append(msg_ss)
                else:
                    warnings_list.append(f"[advisory] {msg_ss}")
            if worst_tile_de > fail_patch_de:
                patch_desc = f"patch {worst_tile_idx}" if worst_tile_idx else "band average"
                failures.append(
                    f"{view_name} [{bname}]: Worst_Patch_dE={worst_tile_de:.1f} > {fail_patch_de:.1f} "
                    f"({patch_desc} — localized missing emblem, wrong color patch, or shifted trim)"
                )
            elif worst_tile_de > max_patch_de:
                patch_desc = f"patch {worst_tile_idx}" if worst_tile_idx else "band average"
                warnings_list.append(
                    f"{view_name} [{bname}]: elevated Worst_Patch_dE={worst_tile_de:.1f} > {max_patch_de:.1f} ({patch_desc}; advisory)"
                )

    if len(band_reports) == 0:
        failures.append(
            f"{view_name}: 0 valid garment sub-bands evaluated "
            f"(insufficient shared foreground overlap between reference and render)"
        )

    if out_diff:
        save_highres_detail_diff(
            rr, mr, shared, dE_shift,
            missing_edge_vis, matched_edge_vis, extra_edge_vis,
            tile_boxes_vis, out_diff, view_name,
        )

    return {
        "view": view_name,
        "resolution_h": out_h,
        "studio_bias_L": round(bias_L, 2),
        "bands": band_reports,
        "warnings": warnings_list,
    }, failures
