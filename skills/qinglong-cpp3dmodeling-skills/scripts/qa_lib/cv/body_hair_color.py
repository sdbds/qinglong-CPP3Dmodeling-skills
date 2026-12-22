"""Back-hair extraction, CIELAB gradient/accent analysis, and diagnostic diff heatmap rendering."""

import math
import os

import numpy as np
from PIL import Image

from .image_ops import dilate1, flood_from_seeds, gaussian_blur, row_bounds_vectorized

HEAD_BACK_BANDS = [
    ("Upper_Back", 0.08, 0.34),
    ("Mid_Back", 0.34, 0.58),
    ("Lower_Back", 0.58, 0.84),
]

BODY_BANDS_FRONT_BACK = [
    ("Upper_Neck_Chest", 0.16, 0.27, "core"),
    ("Arms_Sleeves", 0.16, 0.30, "arms"),
    ("Mid_Torso_Waist", 0.27, 0.43, "core_wide"),
    ("Hips_Upper_Bottoms", 0.43, 0.56, "all"),
    ("Thighs_Mid_Legs", 0.56, 0.76, "all"),
    ("Calves_Lower_Legs", 0.76, 0.91, "all"),
    ("Footwear", 0.91, 0.99, "all"),
]

# Side T-pose views omit 0.16..0.27 because the foreshortened outstretched arm/hand overlaps the shoulder.
BODY_BANDS_SIDE = [
    ("Mid_Torso_Waist", 0.27, 0.43, "all"),
    ("Hips_Upper_Bottoms", 0.43, 0.56, "all"),
    ("Thighs_Mid_Legs", 0.56, 0.76, "all"),
    ("Calves_Lower_Legs", 0.76, 0.91, "all"),
    ("Footwear", 0.91, 0.99, "all"),
]


def _masked_blur(arr, mask, sigma):
    """Normalized-convolution Gaussian blur strictly within `mask` so background fill_val never bleeds inward."""
    w = mask.astype(np.float32)
    w_b = gaussian_blur(w, sigma)
    src = arr.astype(np.float32, copy=False)
    if src.ndim == 2:
        num = gaussian_blur(src * w, sigma)
        return np.where(w_b > 1e-4, num / np.maximum(w_b, 1e-4), src)
    num = gaussian_blur(src * w[..., None], sigma)
    return np.where(w_b[..., None] > 1e-4, num / np.maximum(w_b[..., None], 1e-4), src)


def lab_gradient_mag(lab, mask=None):
    gx = np.zeros_like(lab)
    gy = np.zeros_like(lab)
    if mask is None:
        gx[:, 1:-1] = 0.5 * (lab[:, 2:] - lab[:, :-2])
        gy[1:-1, :] = 0.5 * (lab[2:, :] - lab[:-2, :])
    else:
        m = np.asarray(mask, dtype=bool)
        ml = m[:, :-2]
        mc = m[:, 1:-1]
        mr = m[:, 2:]
        dl = lab[:, 1:-1] - lab[:, :-2]
        dr = lab[:, 2:] - lab[:, 1:-1]
        gx[:, 1:-1] = np.where(
            (mc & ml & mr)[..., None],
            0.5 * (lab[:, 2:] - lab[:, :-2]),
            np.where((mc & mr)[..., None], dr, np.where((mc & ml)[..., None], dl, 0.0)),
        )
        mu = m[:-2, :]
        mcy = m[1:-1, :]
        md = m[2:, :]
        du = lab[1:-1, :] - lab[:-2, :]
        dd = lab[2:, :] - lab[1:-1, :]
        gy[1:-1, :] = np.where(
            (mcy & mu & md)[..., None],
            0.5 * (lab[2:, :] - lab[:-2, :]),
            np.where((mcy & md)[..., None], dd, np.where((mcy & mu)[..., None], du, 0.0)),
        )
    d2 = (
        gx[..., 0] ** 2 + gy[..., 0] ** 2
        + 1.5 * (gx[..., 1] ** 2 + gy[..., 1] ** 2 + gx[..., 2] ** 2 + gy[..., 2] ** 2)
    )
    return np.sqrt(d2 + 1e-8)


def masked_ncc(a, b, mask):
    if int(np.sum(mask)) < 30:
        return 0.0
    av = a[mask] - np.mean(a[mask])
    bv = b[mask] - np.mean(b[mask])
    den = float(np.sqrt(np.sum(av * av) * np.sum(bv * bv)))
    return float(np.sum(av * bv) / den) if den > 1e-6 else 0.0


def is_monochrome_clay(ref_lab, ren_lab, shared):
    if int(np.sum(shared)) < 200:
        return False
    ref_c = np.hypot(ref_lab[shared, 1], ref_lab[shared, 2])
    ren_c = np.hypot(ren_lab[shared, 1], ren_lab[shared, 2])
    return float(np.percentile(ref_c, 95)) >= 14.0 and float(np.percentile(ren_c, 98)) < 2.5


def extract_crown_back_hair_mask(lab, fg_mask, tol=22.0, head_frac=0.16):
    """Extract downward-connected back-hair silhouette seeded from the crown in body_back.

    Supports floor-length hair (down to 0.92 H), flared curls/twintails, Chibi proportions, and hats/hoods
    on the upper crown by detecting sharp horizontal headwear transitions and shifting the seed band.
    """
    H, W = fg_mask.shape
    hf = max(0.16, min(0.52, float(head_frac)))
    hf_scale = max(1.0, hf / 0.16)
    seed_y0 = int(H * 0.02)
    seed_y1 = int(H * min(0.24, 0.10 * hf_scale))
    seed_band = fg_mask.copy()
    seed_band[:seed_y0, :] = False
    seed_band[seed_y1:, :] = False
    if int(np.sum(seed_band)) < 30:
        return np.zeros((H, W), dtype=bool), False

    _, xs_s = np.where(seed_band)
    head_x0, head_x1 = int(np.percentile(xs_s, 2)), int(np.percentile(xs_s, 98))
    head_w_top = max(20, head_x1 - head_x0)
    cx = 0.5 * (head_x0 + head_x1)

    _, _, _, fg_cnts = row_bounds_vectorized(fg_mask)
    s10, s125 = int(H * min(0.26, 0.10 * hf_scale)), int(H * min(0.32, 0.125 * hf_scale))
    w_10_125 = fg_cnts[s10:max(s10 + 1, s125)]
    w_10_125_skull = w_10_125[(w_10_125 >= 20) & (w_10_125 <= H * min(0.42, 0.185 * hf_scale))]
    if len(w_10_125_skull) == 0:
        w_10_125_skull = w_10_125[w_10_125 >= 20]
    p50_w_10_125 = float(np.median(w_10_125_skull)) if len(w_10_125_skull) else float(head_w_top)

    skull_w = float(head_w_top)
    if head_w_top > H * min(0.38, 0.16 * hf_scale):
        skull_w = min(float(head_w_top), p50_w_10_125)
        _, sk_xs = np.where(fg_mask[s10:max(s10 + 1, s125), :])
        if len(sk_xs) >= 20:
            cx = float(np.median(sk_xs))
    elif head_w_top < H * 0.10:
        skull_w = max(float(head_w_top), min(p50_w_10_125, H * 0.15))
    skull_w = max(20.0, float(np.clip(skull_w, H * 0.075, H * min(0.38, 0.165 * hf_scale))))
    xs_grid = np.abs(np.arange(W) - cx)[None, :]

    grad_y = np.zeros((H, W), dtype=np.float32)
    grad_y[1:, :] = np.linalg.norm(lab[1:, :] - lab[:-1, :], axis=-1)
    grad_x_step = np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1) if W > 1 else np.zeros((H, 0), dtype=np.float32)

    # Guard against hats/berets/hoods covering 0.02..0.10 H:
    # Cap sub_band / low_sub by anatomical head height estimated from skull_w so 8-head realistic
    # high turtlenecks/sailor collars at 0.120..0.150 H cannot hijack seed_band.
    est_head_h = min(int(H * min(0.48, 0.148 * hf_scale)), max(int(H * 0.112), int(round(skull_w * 1.18))))
    sub_lo = int(H * 0.09)
    sub_hi = max(sub_lo + 4, est_head_h)
    low_lo = min(int(H * 0.120), max(int(H * 0.095), sub_hi - max(6, int(H * 0.028))))
    sub_band = fg_mask & (xs_grid <= skull_w * 0.48)
    sub_band[:sub_lo, :] = False
    sub_band[sub_hi:, :] = False
    low_sub = fg_mask & (xs_grid <= skull_w * 0.48)
    low_sub[:low_lo, :] = False
    low_sub[sub_hi:, :] = False
    if int(np.sum(sub_band)) >= 30:
        top_med = np.median(lab[seed_band], axis=0)
        sub_med = np.median(lab[sub_band], axis=0)
        shift_needed = float(np.linalg.norm(top_med - sub_med)) >= 18.0
        if not shift_needed and int(np.sum(low_sub)) >= 20:
            _, _, _, low_cnts = row_bounds_vectorized(low_sub)
            low_valid = low_cnts[low_lo:sub_hi]
            low_w = float(np.median(low_valid[low_valid > 0])) if np.any(low_valid > 0) else 0.0
            if low_w >= skull_w * 0.70:
                low_med = np.median(lab[low_sub], axis=0)
                shift_needed = float(np.linalg.norm(top_med - low_med)) >= 18.0
        if shift_needed:
            brim_y = None
            best_jump = 0.0
            core_x = fg_mask & (xs_grid <= skull_w * 0.35)
            brim_hi = min(int(H * 0.135), sub_hi - 2)
            for y in range(int(H * 0.03), max(int(H * 0.03) + 1, brim_hi)):
                row_m = core_x[y]
                if int(np.sum(row_m)) >= 10:
                    rj = float(np.median(grad_y[y, row_m]))
                    if rj > best_jump:
                        below_slice = fg_cnts[y + 1:min(H, y + max(5, int(H * 0.018)))]
                        if len(below_slice) and float(np.max(below_slice)) > max(skull_w * 1.35, H * 0.19):
                            continue
                        best_jump = rj
                        brim_y = y
            if brim_y is not None and best_jump >= 12.0:
                ny0 = brim_y + 2
                max_ny1 = int(H * 0.155) if est_head_h >= int(H * 0.138) else min(int(H * 0.155), est_head_h + max(2, int(H * 0.008)))
                ny1 = min(max_ny1, ny0 + max(8, int(H * 0.05)))
                cand_seed = fg_mask & (xs_grid <= skull_w * 0.55)
                cand_seed[:ny0, :] = False
                cand_seed[ny1:, :] = False
                if int(np.sum(cand_seed)) >= 30:
                    seed_band = cand_seed
                    seed_y0, seed_y1 = ny0, ny1

    hair_lab_top = np.median(lab[seed_band], axis=0)
    # Keep tighter horizontal corridor at shoulder/arm level, expand below for wide curls/twintails
    sh_y = int(H * (hf + 0.06 * (1.0 - hf) / 0.84)) if hf > 0.19 else int(H * 0.22)
    top_corridor = (np.arange(H)[:, None] < sh_y) & (xs_grid <= skull_w * 1.30)
    lower_corridor = (np.arange(H)[:, None] >= sh_y) & (xs_grid <= skull_w * 2.15)
    max_y = int(H * 0.92)
    search_dom = fg_mask & (top_corridor | lower_corridor)
    search_dom[max_y:, :] = False

    dist_top = np.linalg.norm(lab - hair_lab_top[None, None, :], axis=-1)
    near_top = search_dom & (dist_top <= tol)
    # Continuous downward ombre propagation capped to a generous envelope (<= 62 Lab, or <= 78 Lab
    # for smooth <= 4.5/px navy->silver ombre) so long ombre hair tracks cleanly without flooding garments.
    smooth_ombre_mat = search_dom & (
        ((grad_y <= 7.5) & (dist_top <= 62.0))
        | ((grad_y <= 4.5) & (dist_top <= 78.0))
    )
    valid_mat = near_top | smooth_ombre_mat

    crown_limit = max(seed_y1 + 1, int(H * 0.11))
    crown_allowed = near_top.copy()
    crown_allowed[crown_limit + 1:, :] = False
    seeds = np.argwhere(seed_band & near_top)
    vis = flood_from_seeds(crown_allowed, seeds)

    def _spread_row_horiz(y_idx, seed_row):
        valid_row = valid_mat[y_idx]
        sr = seed_row & valid_row
        if W <= 1 or not np.any(sr):
            return sr
        conn_r = valid_row[:-1] & valid_row[1:] & (grad_x_step[y_idx] < 9.0)
        seg_id = np.empty(W, dtype=np.int32)
        seg_id[0] = 0
        seg_id[1:] = np.cumsum(~conn_r)
        lut = np.zeros(int(seg_id[-1]) + 1, dtype=bool)
        lut[seg_id[sr]] = True
        return valid_row & lut[seg_id]

    # Propagate downward up to 0.92 H with horizontal 4-connected curl spreading,
    # a vertical color-step barrier (<9.0) below 0.15 H, and thin (<=5px) cel-shadow/ribbon bridging
    # that verifies identical hair color resumes below without jumping onto a wider garment.
    barrier_y = int(H * 0.15)
    if W > 1:
        _idx_w1 = np.arange(W - 1)
        _dr_x0 = np.maximum(0, _idx_w1 - 1)
        _dr_x1 = np.minimum(W - 1, _idx_w1 + 2)
        _dl_x0 = np.minimum(W - 1, _idx_w1 + 2)
        _dl_x1 = np.maximum(0, _idx_w1 - 1)
    for y in range(crown_limit, max_y - 1):
        if not np.any(vis[y]):
            if not np.any(vis[y + 1:min(max_y, y + 7)]):
                break
            continue
        vis[y] = _spread_row_horiz(y, vis[y])
        prev = vis[y]
        if (y + 1) >= barrier_y:
            # Combine 1-px vertical/diagonal barrier (<9.0) with directional 3-px step barriers (<20.0)
            # so soft cel-shadow bands (<= 6 Lab/px, step3 <= 18) and thin diagonal hair locks propagate
            # cleanly while crisp >= 20 Lab 2-px AA garment hems remain blocked.
            y0_s3 = max(0, y - 1)
            y1_s3 = min(H - 1, y + 2)
            step3_diff = np.linalg.norm(lab[y1_s3] - lab[y0_s3], axis=-1)
            step3_ok = step3_diff < 20.0
            step_down = (grad_y[y + 1] < 9.0) & (step3_ok | (grad_y[y + 1] < 1.5))
            reach = prev & step_down
            if W > 1:
                d_dr = np.linalg.norm(lab[y + 1, 1:] - lab[y, :-1], axis=-1)
                d_dl = np.linalg.norm(lab[y + 1, :-1] - lab[y, 1:], axis=-1)
                step3_dr_ok = np.linalg.norm(lab[y1_s3, _dr_x1] - lab[y0_s3, _dr_x0], axis=-1) < 20.0
                step3_dl_ok = np.linalg.norm(lab[y1_s3, _dl_x1] - lab[y0_s3, _dl_x0], axis=-1) < 20.0
                step_dr = (d_dr < 9.0) & (step3_dr_ok | (d_dr < 1.5))
                step_dl = (d_dl < 9.0) & (step3_dl_ok | (d_dl < 1.5))
                reach[1:] |= prev[:-1] & step_dr
                reach[:-1] |= prev[1:] & step_dl
        else:
            reach = prev.copy()
            reach[:-1] |= prev[1:]
            reach[1:] |= prev[:-1]
            # Above barrier_y, only expand into non-near_top ombre pixels when vertically continuous
            reach &= (near_top[y + 1] | (grad_y[y + 1] <= 7.5))
        vis[y + 1] |= _spread_row_horiz(y + 1, reach)

        # Bridge across thin (<=5px) horizontal cel-shadow stripes / hair ties when identical hair resumes cleanly
        lost = prev & (~vis[y + 1])
        if np.any(lost) and (y + 1) >= barrier_y:
            lxs = np.where(lost)[0]
            vis_xs = np.where(prev)[0]
            vis_span = int(vis_xs.max() - vis_xs.min() + 1) if len(vis_xs) else 0
            prev_cnt = int(np.sum(prev))
            # Use clean pre-AA row above if current row y sits on an AA/soft-gradient edge
            if y > 0 and np.any(vis[y - 1]):
                use_prev = vis[y - 1] & (grad_y[y] >= 1.8)
                ref_abv = np.where(use_prev[:, None], lab[y - 1], lab[y])
            else:
                ref_abv = lab[y]
            for skip in range(2, 7):
                ty = y + skip
                if ty >= max_y:
                    break
                # Only bridge across rows where step-down was actually interrupted (not already reached)
                need_cols = lxs[~vis[ty, lxs]]
                if len(need_cols) == 0:
                    continue
                d_across = np.linalg.norm(lab[ty, need_cols] - ref_abv[need_cols], axis=-1)
                settled = (
                    near_top[ty, need_cols]
                    & (grad_y[ty, need_cols] < 4.5)
                    & (grad_y[min(max_y - 1, ty + 1), need_cols] < 4.5)
                    & (d_across < 2.6)
                )
                if np.any(settled):
                    bseed = np.zeros(W, dtype=bool)
                    bseed[need_cols[settled]] = True
                    b_spread = _spread_row_horiz(ty, bseed)
                    bxs = np.where(b_spread)[0]
                    b_cnt = int(np.sum(b_spread))
                    if len(bxs) > 0:
                        b_span = int(bxs.max() - bxs.min() + 1)
                        if (
                            b_span <= max(vis_span + 6, int(vis_span * 1.18) + 4)
                            and b_cnt <= max(prev_cnt + 10, int(prev_cnt * 1.25) + 6)
                        ):
                            vis[ty] |= b_spread
                            break
    if max_y - 1 >= crown_limit and np.any(vis[max_y - 1]):
        vis[max_y - 1] = _spread_row_horiz(max_y - 1, vis[max_y - 1])

    # Sanity guard: disable if hair merged into a solid full-width cloak OR achromatic black hair bled onto black coat
    lower_hair = vis[int(H * 0.24):, :]
    _, lower_xs = np.where(lower_hair)
    merged_cloak = False
    if len(lower_xs) > 400:
        span_w = int(lower_xs.max()) - int(lower_xs.min()) + 1
        if span_w > skull_w * 2.25:
            _, r_xmin, r_xmax, r_cnt = row_bounds_vectorized(lower_hair)
            valid_rows = r_cnt >= 10
            if np.any(valid_rows):
                fills = r_cnt[valid_rows] / np.maximum(1.0, (r_xmax[valid_rows] - r_xmin[valid_rows] + 1).astype(np.float32))
                if float(np.median(fills)) >= 0.68:
                    merged_cloak = True
    if not merged_cloak and float(hair_lab_top[0]) < 24.0 and float(np.hypot(hair_lab_top[1], hair_lab_top[2])) < 8.0:
        coat_y0 = int(H * (hf + 0.29 * (1.0 - hf) / 0.84)) if hf > 0.19 else int(H * 0.45)
        coat_hair = vis[coat_y0:max_y, :]
        coat_fg = fg_mask[coat_y0:max_y, :]
        _, _, _, ch_cnt = row_bounds_vectorized(coat_hair)
        _, _, _, cf_cnt = row_bounds_vectorized(coat_fg)
        # Only reject when black hair expands wider than hair-sheet proportions onto a wide coat/cloak;
        # slim knee/calf-length straight black hair (ch_cnt <= skull_w * 1.40) stays active!
        full_cov = (cf_cnt >= 20) & (ch_cnt >= cf_cnt * 0.90) & (ch_cnt > skull_w * 1.55)
        deep_coat_cov = (
            (cf_cnt >= 20)
            & (ch_cnt >= cf_cnt * 0.90)
            & (ch_cnt > skull_w * 1.40)
            & (np.arange(coat_y0, max_y) >= int(H * 0.72))
        )
        if int(np.sum(full_cov)) >= 18 or int(np.sum(deep_coat_cov)) >= 18:
            merged_cloak = True
    if not merged_cloak:
        # Generalized full-width garment rejection below 0.62 H for ANY hair color when vis fills >= 88%
        # of fg_mask width with color drifted > 30 Lab from crown AND showing a genuine color discontinuity
        # (> 22 Lab) from mid-back hair [0.30..0.52 H] (preserving wide waist-length ombre back hair).
        gen_y0 = max(
            crown_limit + 18,
            int(H * (hf + 0.46 * (1.0 - hf) / 0.84)) if hf > 0.19 else int(H * 0.62),
        )
        if gen_y0 < max_y:
            mid_y0 = int(H * (hf + 0.14 * (1.0 - hf) / 0.84)) if hf > 0.19 else int(H * 0.30)
            mid_y1 = int(H * (hf + 0.36 * (1.0 - hf) / 0.84)) if hf > 0.19 else int(H * 0.52)
            mid_y1 = max(mid_y0 + 1, min(gen_y0, mid_y1))
            mid_hair = vis[mid_y0:mid_y1, :]
            if int(np.sum(mid_hair)) >= 40:
                hair_lab_mid = np.median(lab[mid_y0:mid_y1, :][mid_hair], axis=0)
            else:
                hair_lab_mid = hair_lab_top
            g_hair = vis[gen_y0:max_y, :]
            g_fg = fg_mask[gen_y0:max_y, :]
            _, _, _, gh_cnt = row_bounds_vectorized(g_hair)
            _, _, _, gf_cnt = row_bounds_vectorized(g_fg)
            far_cnt = (g_hair & (dist_top[gen_y0:max_y, :] > 30.0)).sum(axis=1)
            far_frac = far_cnt / np.maximum(1, gh_cnt).astype(np.float32)
            dist_hair_mid = np.linalg.norm(lab[gen_y0:max_y, :] - hair_lab_mid[None, None, :], axis=-1)
            far_mid_cnt = (g_hair & (dist_hair_mid > 22.0)).sum(axis=1)
            far_mid_frac = far_mid_cnt / np.maximum(1, gh_cnt).astype(np.float32)
            g_rows = np.arange(gen_y0, max_y)
            gen_coat_cov = (
                (gf_cnt >= 20)
                & (gh_cnt >= gf_cnt * 0.88)
                & (far_frac >= 0.50)
                & (far_mid_frac >= 0.50)
                & ((gh_cnt > skull_w * 1.40) | (g_rows >= int(H * 0.65)))
            )
            if int(np.sum(gen_coat_cov)) >= 18:
                merged_cloak = True
    return vis, (not merged_cloak) and (int(np.sum(vis)) >= 200)


def _hue_label(ab_vec):
    c = float(np.hypot(ab_vec[0], ab_vec[1]))
    if c < 9.0:
        return "achromatic"
    ang = math.degrees(math.atan2(float(ab_vec[1]), float(ab_vec[0])))
    if -20.0 <= ang < 70.0:
        return "warm"
    if 70.0 <= ang < 160.0:
        return "green"
    if ang >= 160.0 or ang < -110.0:
        return "cyan_blue"
    return "blue_violet"


def _cluster_lab_points(pts, max_k=3, min_sep=12.0):
    """Lightweight deterministic k-means (up to max_k clusters, default max_k=3) in full Lab space (L*, a*, b*)."""
    n = len(pts)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    step = max(1, n // 4000)
    sub = pts[::step].astype(np.float32)

    c0 = np.median(sub, axis=0)
    d0 = np.linalg.norm(sub - c0[None, :], axis=1)
    c0 = sub[int(np.argmin(d0))]
    centers = [c0]

    for _ in range(max_k - 1):
        dists = np.min(np.stack([np.linalg.norm(sub - c[None, :], axis=1) for c in centers], axis=1), axis=1)
        order = np.argsort(dists)
        if float(dists[order[-1]]) < min_sep:
            break
        # Use quantile / support-verified farthest-point seeding so 1-2% AA/noise outliers cannot steal a cluster
        q_idx = int(order[int(0.985 * (len(order) - 1))])
        best_i = q_idx
        pool_start = max(0, int(0.95 * (len(order) - 1)))
        min_sup = max(8, int(0.015 * len(sub)))
        tail_desc = order[pool_start:][::-1]
        if len(tail_desc) > 32:
            pick = np.linspace(0, len(tail_desc) - 1, 32, dtype=np.int64)
            tail_desc = tail_desc[pick]
        for idx in tail_desc.tolist():
            if float(dists[idx]) < min_sep:
                break
            if int(np.sum(np.linalg.norm(sub - sub[idx][None, :], axis=1) <= 18.0)) >= min_sup:
                best_i = idx
                break
        if float(dists[best_i]) < min_sep:
            break
        centers.append(sub[best_i])

    C = np.stack(centers, axis=0).astype(np.float32)
    if len(C) == 1:
        return C

    assign = np.zeros(len(sub), dtype=np.int64)
    for _ in range(8):
        dists = np.linalg.norm(sub[:, None, :] - C[None, :, :], axis=2)
        assign = np.argmin(dists, axis=1)
        new_C = []
        for k in range(len(C)):
            m = assign == k
            if np.any(m):
                new_C.append(np.mean(sub[m], axis=0))
        if not new_C:
            break
        C = np.stack(new_C, axis=0).astype(np.float32)

    dists = np.linalg.norm(sub[:, None, :] - C[None, :, :], axis=2)
    assign = np.argmin(dists, axis=1)
    weights = np.bincount(assign, minlength=len(C)).astype(np.float32)

    # Merge any clusters closer than min_sep using weighted centroids (largest cluster first)
    order_c = np.argsort(-weights)
    merged = []
    merged_w = []
    for ci in order_c.tolist():
        w = float(weights[ci])
        if w <= 0.0:
            continue
        c = C[ci]
        merged_into = False
        for mi in range(len(merged)):
            if float(np.linalg.norm(c - merged[mi])) < min_sep:
                tot_w = merged_w[mi] + w
                merged[mi] = (merged[mi] * merged_w[mi] + c * w) / tot_w
                merged_w[mi] = tot_w
                merged_into = True
                break
        if not merged_into:
            merged.append(c.copy())
            merged_w.append(w)
    if not merged:
        return C[:1]
    return np.stack(merged, axis=0).astype(np.float32)


def check_band_accent_recall(rlab, mlab, band_mask):
    """Full-Lab 2-to-4 cluster accent recall (handles chromatic ribbons, white/black trims, and 50/50 split garments)."""
    npx = int(np.sum(band_mask))
    if npx < 400:
        return []

    r_pts = rlab[band_mask]
    C = _cluster_lab_points(r_pts, max_k=4, min_sep=12.0)
    if len(C) < 2:
        return []

    # Assign all reference pixels in band_mask to nearest cluster
    r_dists = np.linalg.norm(r_pts[:, None, :] - C[None, :, :], axis=2)
    r_assign = np.argmin(r_dists, axis=1)
    counts = np.bincount(r_assign, minlength=len(C))
    # Recompute exact full-band centroids
    for k in range(len(C)):
        if counts[k] > 0:
            C[k] = np.mean(r_pts[r_assign == k], axis=0)

    base_idx = int(np.argmax(counts))
    c_base = C[base_idx]

    # Exposure-compensated model Lab in this band
    m_pts = mlab[band_mask].copy()
    bias_L = float(np.clip(np.median(r_pts[:, 0] - m_pts[:, 0]), -10.0, 10.0))
    m_pts[:, 0] = np.clip(m_pts[:, 0] + bias_L, 0.0, 100.0)
    m_dists = np.linalg.norm(m_pts[:, None, :] - C[None, :, :], axis=2)
    m_assign = np.argmin(m_dists, axis=1)
    m_min_dist = np.min(m_dists, axis=1)

    H, W = band_mask.shape
    out = []
    bys, bxs = np.where(band_mask)

    for k in range(len(C)):
        if k == base_idx:
            continue
        n_ref = int(counts[k])
        frac = n_ref / float(npx)
        c_acc = C[k]
        acc_vec = c_acc - c_base
        acc_dist = float(np.linalg.norm(acc_vec))
        ab_dist = float(np.hypot(acc_vec[1], acc_vec[2]))

        qualifies = (
            (frac >= 0.04 and n_ref >= 100 and ab_dist >= 10.0)
            or (frac >= 0.03 and n_ref >= 80 and acc_dist >= 22.0)
            or (frac >= 0.18 and n_ref >= 200 and acc_dist >= 15.0)
        )
        if not qualifies:
            continue

        # Model pixels classified to cluster k (within reasonable tolerance of c_acc)
        max_rad = max(28.0, acc_dist * 0.78)
        m_match = (m_assign == k) & (m_min_dist <= max_rad)
        n_ren = int(np.sum(m_match))
        area_ratio = n_ren / float(n_ref)

        sel = r_assign == k
        # Dilate reference cluster footprint by 3 px in 2D before counting bleed so slightly shifted
        # boundaries on 50/50 split garments do not false-FAIL excessive accent bleed.
        cys = bys[sel]
        cxs = bxs[sel]
        y0, y1 = int(cys.min()), int(cys.max())
        x0, x1 = int(cxs.min()), int(cxs.max())
        pad_d = 3
        dy0, dy1 = max(0, y0 - pad_d), min(H, y1 + pad_d + 1)
        dx0, dx1 = max(0, x0 - pad_d), min(W, x1 + pad_d + 1)
        sel_box = np.zeros((dy1 - dy0, dx1 - dx0), dtype=bool)
        sel_box[cys - dy0, cxs - dx0] = True
        for _ in range(pad_d):
            sel_box = dilate1(sel_box)
        in_dbox = (bys >= dy0) & (bys < dy1) & (bxs >= dx0) & (bxs < dx1)
        dilate_sel3 = np.zeros(len(sel), dtype=bool)
        if np.any(in_dbox):
            dilate_sel3[in_dbox] = sel_box[bys[in_dbox] - dy0, bxs[in_dbox] - dx0]

        bleed_sel = m_match & (~dilate_sel3)
        bleed_px = int(np.sum(bleed_sel))
        bleed_frac = bleed_px / float(max(1, n_ref))
        bleed_band_frac = bleed_px / float(max(1, npx))
        if bleed_px > 0:
            bleed_de_from_base = float(np.mean(np.linalg.norm(m_pts[bleed_sel] - c_base[None, :], axis=-1)))
        else:
            bleed_de_from_base = 0.0

        # Slice tight bounding box [y0-3:y1+4, x0-3:x1+4] of cm with exact edge-padding parity
        bh, bw = y1 - y0 + 1, x1 - x0 + 1
        cm_box = np.zeros((bh, bw), dtype=bool)
        cm_box[cys - y0, cxs - x0] = True
        rlab_box = rlab[y0:y1 + 1, x0:x1 + 1]

        sy0, sy1 = max(0, y0 - 3), min(H, y1 + 4)
        sx0, sx1 = max(0, x0 - 3), min(W, x1 + 4)
        pad_top = max(0, 3 - y0)
        pad_bot = max(0, (y1 + 4) - H)
        pad_left = max(0, 3 - x0)
        pad_right = max(0, (x1 + 4) - W)
        m_win = mlab[sy0:sy1, sx0:sx1].copy()
        m_win[..., 0] = np.clip(m_win[..., 0] + bias_L, 0.0, 100.0)
        if pad_top or pad_bot or pad_left or pad_right:
            m_win = np.pad(m_win, ((pad_top, pad_bot), (pad_left, pad_right), (0, 0)), mode="edge")

        min_dc2 = np.full((bh, bw), 1e12, dtype=np.float32)
        min_de2 = np.full((bh, bw), 1e12, dtype=np.float32)
        for dy in (-3, -1, 0, 1, 3):
            ys_w = 3 + dy
            for dx in (-3, -1, 0, 1, 3):
                xs_w = 3 + dx
                d_full = m_win[ys_w:ys_w + bh, xs_w:xs_w + bw] - rlab_box
                dc2 = d_full[..., 1] * d_full[..., 1] + d_full[..., 2] * d_full[..., 2]
                de2 = d_full[..., 0] * d_full[..., 0] + dc2
                min_dc2 = np.minimum(min_dc2, dc2)
                min_de2 = np.minimum(min_de2, de2)
        dc_tol = float(np.mean(np.sqrt(min_dc2[cm_box])))
        de_tol = float(np.mean(np.sqrt(min_de2[cm_box])))

        tag = _hue_label(c_acc[1:3])
        if tag == "achromatic":
            tag = "achromatic_light" if c_acc[0] > c_base[0] else "achromatic_dark"

        out.append({
            "sector": tag,
            "band_px": int(npx),
            "ref_px": n_ref,
            "ref_frac": round(frac, 3),
            "ren_px": n_ren,
            "area_ratio": round(area_ratio, 3),
            "bleed_px": bleed_px,
            "bleed_frac": round(bleed_frac, 3),
            "bleed_band_frac": round(bleed_band_frac, 3),
            "bleed_de_from_base": round(bleed_de_from_base, 2),
            "dCab_tol3": round(dc_tol, 2),
            "dE_tol3": round(de_tol, 2),
            "accent_dist": round(acc_dist, 2),
            "ab_dist": round(ab_dist, 2),
        })
    return out


def heat_color_map(val_norm):
    """Map [0..1] scalar to a clean blue -> cyan -> yellow -> red perceptual heatmap."""
    v = np.clip(val_norm, 0.0, 1.0)
    r = np.clip(np.where(v < 0.5, 0.0, (v - 0.5) * 2.0), 0.0, 1.0)
    g = np.clip(np.where(v < 0.35, v / 0.35, np.where(v < 0.70, 1.0, (1.0 - v) / 0.30)), 0.0, 1.0)
    b = np.clip(np.where(v < 0.35, 0.55 + 0.45 * (v / 0.35), np.where(v < 0.65, (0.65 - v) / 0.30, 0.0)), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def save_back_hair_diff(ref_rgb, ren_rgb, shared, dCab_map, out_path):
    H, W, _ = ref_rgb.shape
    heat = np.full((H, W, 3), 236, dtype=np.uint8)
    hc = heat_color_map(dCab_map / 14.0)
    heat[shared] = hc[shared]
    p1 = np.clip(ref_rgb, 0, 255).astype(np.uint8)
    p2 = np.clip(ren_rgb, 0, 255).astype(np.uint8)
    for _, f0, f1 in HEAD_BACK_BANDS:
        for fy in (f0, f1):
            y = min(H - 1, max(0, int(H * fy)))
            heat[y, ::4] = [40, 40, 45]
    sheet = np.concatenate([p1, p2, heat], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(sheet).save(out_path)


def save_body_diff(ref_rgb, ren_rgb, shared, dE_map, dCab_map, rg, mg, bands, out_path, overhang_mask=None):
    H, W, _ = ref_rgb.shape
    _, xs = np.where(shared)
    if len(xs) > 0:
        x0 = max(0, int(xs.min()) - 28)
        x1 = min(W, int(xs.max()) + 28)
        if x1 - x0 < 300:
            mid = (x0 + x1) // 2
            x0 = max(0, mid - 150)
            x1 = min(W, x0 + 300)
    else:
        x0, x1 = 0, W

    col_heat = np.full((H, W, 3), 236, dtype=np.uint8)
    err_norm = np.maximum(dE_map / 30.0, dCab_map / 12.0)
    col_heat[shared] = heat_color_map(err_norm)[shared]
    if overhang_mask is not None and np.any(overhang_mask):
        col_heat[overhang_mask] = [235, 30, 210]

    det_map = np.full((H, W, 3), 236, dtype=np.uint8)
    ref_norm = np.clip(rg / 10.0, 0.0, 1.0)
    ren_norm = np.clip(mg / 10.0, 0.0, 1.0)
    missing = np.clip(ref_norm - ren_norm * 1.15, 0.0, 1.0)
    matched = np.minimum(ref_norm, ren_norm)
    extra = np.clip(ren_norm - ref_norm * 1.35, 0.0, 1.0)
    dm = np.zeros((H, W, 3), dtype=np.float32)
    dm[..., 0] = 0.18 + 0.82 * extra
    dm[..., 1] = 0.20 + 0.72 * np.clip(missing + matched, 0.0, 1.0)
    dm[..., 2] = 0.24 + 0.76 * missing
    det_map[shared] = np.clip(dm[shared] * 255.0, 0, 255).astype(np.uint8)

    for b in bands:
        for fy in (b[1], b[2]):
            y = min(H - 1, max(0, int(H * fy)))
            col_heat[y, x0:x1:4] = [45, 45, 50]
            det_map[y, x0:x1:4] = [215, 215, 220]

    p1 = np.clip(ref_rgb[:, x0:x1], 0, 255).astype(np.uint8)
    p2 = np.clip(ren_rgb[:, x0:x1], 0, 255).astype(np.uint8)
    p3 = col_heat[:, x0:x1]
    p4 = det_map[:, x0:x1]
    sheet = np.concatenate([p1, p2, p3, p4], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(sheet).save(out_path)
