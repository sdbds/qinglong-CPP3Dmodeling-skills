"""Hair_Base / Hair_Dynamic / Hair_Inner / Hair_Cards / TieCuff geometric & anchorage auditing."""

import math

import numpy as np

from qa_lib.mesh_geom import (
    _HAS_SCIPY_KDTREE,
    _cKDTree,
    detect_anterior_chin_y,
    detect_body_head_neck_y,
    hair_strand_terminal_caps,
    has_body_torso_stack,
    mesh_components,
    point_to_tris_min_mm,
    welded_mesh_components,
)
from qa_lib.mesh_roles import (
    _NON_SKIN_MAT_EXCLUDE,
    _VOL_CORE_ANAT_QUALIFIERS,
    _VOL_CORE_HEAD_ACC_PAIR,
    _VOL_CORE_NON_HAIR_EXCLUDE,
    _VOL_CORE_STRICT_EXCLUDE,
    _VOL_CORE_TOKENS,
    is_facial_skin_mesh_name,
    is_hair_base_mesh_name,
    is_hair_base_vol_name,
    is_hair_card_mesh_name,
    is_hair_cuff_anchor_name,
    is_hair_dynamic_mesh_name,
    is_hair_volume_core_name,
    is_vol_core_non_hair_mesh_name,
    tokenize_name,
)


def _max_pairwise_span_mm(pts):
    n_p = len(pts)
    if n_p < 2:
        return 0.0
    if n_p <= 256:
        max_d2 = 0.0
        for st_a in range(0, n_p, 128):
            ca = pts[st_a:st_a + 128]
            for st_b in range(st_a, n_p, 256):
                cb = pts[st_b:st_b + 256]
                d2 = float(np.max(np.sum((ca[:, None, :] - cb[None, :, :]) ** 2, axis=-1)))
                if d2 > max_d2:
                    max_d2 = d2
        return math.sqrt(max_d2) * 1000.0
    # O(N) memory & time exact-extremal diameter via AABB extrema + farthest-point iterations
    seeds = set()
    for ax in range(pts.shape[1]):
        seeds.add(int(np.argmin(pts[:, ax])))
        seeds.add(int(np.argmax(pts[:, ax])))
    max_d2 = 0.0
    cur = None
    for si in seeds:
        d2_arr = np.sum((pts - pts[si][None, :]) ** 2, axis=1)
        idx_m = int(np.argmax(d2_arr))
        if float(d2_arr[idx_m]) > max_d2:
            max_d2 = float(d2_arr[idx_m])
            cur = idx_m
    for _ in range(3):
        if cur is None:
            break
        d2_arr = np.sum((pts - pts[cur][None, :]) ** 2, axis=1)
        idx_m = int(np.argmax(d2_arr))
        if float(d2_arr[idx_m]) > max_d2 + 1e-12:
            max_d2 = float(d2_arr[idx_m])
            cur = idx_m
        else:
            break
    return math.sqrt(max_d2) * 1000.0


def _pts_close_mm(pts_a, bmin_a, bmax_a, pts_b, bmin_b, bmax_b, thresh_m):
    if len(pts_a) == 0 or len(pts_b) == 0:
        return False
    if np.any(bmin_a > bmax_b + thresh_m) or np.any(bmin_b > bmax_a + thresh_m):
        return False
    mb = np.all((pts_b >= bmin_a - thresh_m) & (pts_b <= bmax_a + thresh_m), axis=1)
    if not np.any(mb):
        return False
    pb = pts_b[mb]
    ma = np.all((pts_a >= bmin_b - thresh_m) & (pts_a <= bmax_b + thresh_m), axis=1)
    if not np.any(ma):
        return False
    pa = pts_a[ma]
    if _HAS_SCIPY_KDTREE and _cKDTree is not None and (len(pa) * len(pb) > 4096):
        tree_b = _cKDTree(pb)
        dists, _ = tree_b.query(pa, k=1, distance_upper_bound=thresh_m + 1e-12)
        return bool(np.any(dists <= thresh_m))
    t2 = thresh_m * thresh_m
    for st in range(0, len(pa), 128):
        ca = pa[st:st + 128]
        for stb in range(0, len(pb), 512):
            cb = pb[stb:stb + 512]
            d2_min = float(np.min(np.sum((ca[:, None, :] - cb[None, :, :]) ** 2, axis=2)))
            if d2_min <= t2:
                return True
    return False


def _build_cloud_matcher(clouds):
    """Build an O(log N) cKDTree point-cloud proximity tester with a clean pure-NumPy fallback.

    `clouds` is a list of `(pts, bmin, bmax)` tuples. Returns a callable `is_close(query_pts, thresh_m) -> bool`.
    """
    valid_clouds = [c for c in clouds if len(c[0]) > 0]
    if not valid_clouds:
        return lambda _pts, _thresh: False
    if _HAS_SCIPY_KDTREE and _cKDTree is not None:
        all_pts = np.vstack([c[0] for c in valid_clouds])
        if len(all_pts) == 0:
            return lambda _pts, _thresh: False
        tree = _cKDTree(all_pts)
        g_min = all_pts.min(axis=0)
        g_max = all_pts.max(axis=0)

        def _match_kd(query_pts, thresh_m):
            if query_pts is None or len(query_pts) == 0:
                return False
            qmin = query_pts.min(axis=0)
            qmax = query_pts.max(axis=0)
            if np.any(qmin > g_max + thresh_m) or np.any(g_min > qmax + thresh_m):
                return False
            dists, _ = tree.query(query_pts, k=1, distance_upper_bound=thresh_m + 1e-12)
            return bool(np.any(dists <= thresh_m))

        return _match_kd

    def _match_np(query_pts, thresh_m):
        if query_pts is None or len(query_pts) == 0:
            return False
        qmin = query_pts.min(axis=0)
        qmax = query_pts.max(axis=0)
        return any(
            _pts_close_mm(query_pts, qmin, qmax, c_pts, c_min, c_max, thresh_m)
            for c_pts, c_min, c_max in valid_clouds
        )

    return _match_np


def _collect_hair_primitives(world_prims):
    """Extract Hair_Base, Hair_Dynamic/Hair_Cards, and TieCuff geometry from world primitives."""
    hair_comp_count = 0
    hair_outer_comp_count = 0
    hair_card_comp_count = 0
    hair_cards_mat_warnings = []
    hair_cards_mat_warn_seen = set()
    hair_oversized_mesh_warnings = []
    hair_has_volume_core = False
    hair_dyn_total_tris = 0
    hair_dyn_max_comp_tris = 0
    hair_dyn_uv_degenerate = False
    all_hair_tips = []
    hair_dyn_min_y = 1e9
    hair_dyn_max_y = -1e9
    hair_base_pts = []
    hair_base_tris = []
    head_fallback_pts = []
    head_fallback_has_body = False
    hair_dyn_data = []
    separate_cuff_data = []

    for wp in world_prims:
        pos = wp["pos"]
        idx = wp["idx"]
        if len(pos) == 0 or len(idx) == 0:
            continue
        mname = wp["mname"]
        mat_name = wp["mat_name"]
        is_out = wp["is_out"]

        is_hb_mesh = is_hair_base_vol_name(mname)
        is_vol_core = (not is_out) and is_hair_volume_core_name(mname, mat_name)
        if is_vol_core:
            hair_has_volume_core = True

        if (is_hair_base_mesh_name(mname) or is_hair_base_mesh_name(mat_name)) and not is_out:
            fin_hb = np.all(np.isfinite(pos), axis=1)
            if np.any(fin_hb):
                hair_base_pts.append(pos[fin_hb])
                if len(idx) > 0 and np.all(fin_hb):
                    hair_base_tris.append((pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]))
        mat_toks_f = set(tokenize_name(mat_name or ""))
        is_face_m = is_facial_skin_mesh_name(mname)
        is_body_face_m = bool(wp.get("m_is_body")) and (not is_face_m) and bool(mat_toks_f & {"face", "head"})
        if (is_face_m or is_body_face_m) and not is_out:
            is_body_only_mat = bool(wp.get("m_is_body")) and ("body" in mat_toks_f) and not (mat_toks_f & {"face", "head"})
            if not (mat_toks_f & _NON_SKIN_MAT_EXCLUDE) and not is_body_only_mat:
                fin_fs = np.all(np.isfinite(pos), axis=1)
                if np.any(fin_fs):
                    head_fallback_pts.append(pos[fin_fs])
                    if wp.get("m_is_body"):
                        head_fallback_has_body = True
        if ((is_hair_dynamic_mesh_name(mname) and not is_hb_mesh) or is_vol_core) and not is_out:
            is_card = is_hair_card_mesh_name(mname)
            if is_card:
                am = wp.get("mat_alpha_mode", "OPAQUE")
                ds = bool(wp.get("mat_double_sided", False))
                if (not ds) or (am not in ("MASK", "BLEND")):
                    warn_key = (mname, mat_name)
                    if warn_key not in hair_cards_mat_warn_seen:
                        hair_cards_mat_warn_seen.add(warn_key)
                        hair_cards_mat_warnings.append((mname, mat_name, f"doubleSided={ds},alphaMode={am}"))
            if wp.get("uv_degenerate"):
                hair_dyn_uv_degenerate = True
            if np.all(np.isfinite(pos)):
                comps = welded_mesh_components(pos, idx, seam_edges_only=True)
                comp_tris = {}
                if len(idx) > 0 and comps:
                    v2c = np.full(len(pos), -1, dtype=np.int32)
                    v2l = np.full(len(pos), -1, dtype=np.int32) if len(pos) < 120000 else None
                    for ci_h, c_h in enumerate(comps):
                        ca = np.asarray(c_h, dtype=np.int64)
                        v2c[ca] = ci_h
                        if v2l is not None:
                            v2l[ca] = np.arange(len(ca), dtype=np.int32)
                    tc_h = v2c[idx[:, 0]]
                    if v2l is not None:
                        valid_t = (tc_h >= 0) & (tc_h == v2c[idx[:, 1]]) & (tc_h == v2c[idx[:, 2]])
                        if np.any(valid_t):
                            vt_idx = idx[valid_t]
                            vt_c = tc_h[valid_t]
                            order_t = np.argsort(vt_c, kind="mergesort")
                            sc = vt_c[order_t]
                            st_idx = vt_idx[order_t]
                            uniq_c, st_pos, cnt_c = np.unique(sc, return_index=True, return_counts=True)
                            for uc, sp_i, cc_i in zip(uniq_c.tolist(), st_pos.tolist(), cnt_c.tolist()):
                                comp_tris[uc] = v2l[st_idx[sp_i:sp_i + cc_i]]
                            if not is_card:
                                hair_dyn_max_comp_tris = max(hair_dyn_max_comp_tris, int(cnt_c.max()))
                    elif not is_card:
                        valid_tc = tc_h >= 0
                        if np.any(valid_tc):
                            comp_tcnts = np.bincount(tc_h[valid_tc], minlength=len(comps))
                            hair_dyn_max_comp_tris = max(hair_dyn_max_comp_tris, int(comp_tcnts.max()))
                if is_card:
                    hair_card_comp_count += len(comps)
                else:
                    n_non_frag = sum(1 for c in comps if len(c) >= 20)
                    hair_comp_count += n_non_frag
                    if not is_vol_core:
                        hair_outer_comp_count += n_non_frag
                    hair_dyn_total_tris += len(idx)
                    hair_dyn_min_y = min(hair_dyn_min_y, float(pos[:, 1].min()))
                    hair_dyn_max_y = max(hair_dyn_max_y, float(pos[:, 1].max()))
                    tips = [float(pos[c][:, 1].min()) * 1000.0 for c in comps if len(c) >= 20]
                    all_hair_tips.extend(tips)
                if len(pos) < 120000:
                    hair_dyn_data.append((pos, idx, comps, is_card, mname, comp_tris, is_vol_core))
                else:
                    hair_oversized_mesh_warnings.append(f"{mname} ({len(pos):,} verts, {len(idx):,} tris)")
        elif (
            not is_out
            and not is_hair_base_mesh_name(mname)
            and is_hair_cuff_anchor_name(mname)
            and len(pos) < 30000
            and np.all(np.isfinite(pos))
        ):
            c_comps = mesh_components(pos, idx) if len(idx) > 0 else [list(range(len(pos)))]
            for cc_idx in c_comps:
                if len(cc_idx) >= 4:
                    ccp = pos[cc_idx]
                    separate_cuff_data.append((ccp, ccp.min(axis=0), ccp.max(axis=0)))

    return {
        "hair_comp_count": hair_comp_count,
        "hair_outer_comp_count": hair_outer_comp_count,
        "hair_card_comp_count": hair_card_comp_count,
        "hair_cards_mat_warnings": hair_cards_mat_warnings,
        "hair_oversized_mesh_warnings": hair_oversized_mesh_warnings,
        "hair_has_volume_core": hair_has_volume_core,
        "hair_dyn_total_tris": hair_dyn_total_tris,
        "hair_dyn_max_comp_tris": hair_dyn_max_comp_tris,
        "hair_dyn_uv_degenerate": hair_dyn_uv_degenerate,
        "all_hair_tips": all_hair_tips,
        "hair_dyn_min_y": hair_dyn_min_y,
        "hair_dyn_max_y": hair_dyn_max_y,
        "hair_base_pts": hair_base_pts,
        "hair_base_tris": hair_base_tris,
        "head_fallback_pts": head_fallback_pts,
        "head_fallback_has_body": head_fallback_has_body,
        "hair_dyn_data": hair_dyn_data,
        "separate_cuff_data": separate_cuff_data,
    }


def _make_hair_base_dist_fn(bp, hair_base_tris):
    if hair_base_tris:
        hb_v0 = np.vstack([t[0] for t in hair_base_tris])
        hb_v1 = np.vstack([t[1] for t in hair_base_tris])
        hb_v2 = np.vstack([t[2] for t in hair_base_tris])
        hb_tmin = np.minimum(np.minimum(hb_v0, hb_v1), hb_v2)
        hb_tmax = np.maximum(np.maximum(hb_v0, hb_v1), hb_v2)
        hb_v0_tree = _cKDTree(hb_v0) if (_HAS_SCIPY_KDTREE and _cKDTree is not None and len(hb_v0) >= 256 and np.all(np.isfinite(hb_v0))) else None
    else:
        hb_v0 = hb_v1 = hb_v2 = hb_tmin = hb_tmax = hb_v0_tree = None

    hb_aabb_min = bp.min(axis=0)
    hb_aabb_max = bp.max(axis=0)

    def _hair_base_dist_mm(pts_arr):
        if len(pts_arr) == 0:
            return np.zeros(0, dtype=np.float64)
        d_box = np.maximum(0.0, np.maximum(hb_aabb_min[None, :] - pts_arr, pts_arr - hb_aabb_max[None, :]))
        lb_mm = np.linalg.norm(d_box, axis=1) * 1000.0
        near_mask = lb_mm <= 26.0
        if not np.any(near_mask):
            return lb_mm
        near_pts = pts_arr[near_mask]
        out_d = lb_mm.copy()
        if hb_v0 is not None and len(hb_v0) > 0:
            out_d[near_mask] = point_to_tris_min_mm(
                near_pts, hb_v0, hb_v1, hb_v2,
                prebuilt_tree=hb_v0_tree,
                prebuilt_bounds=(hb_tmin, hb_tmax),
            )
            return out_d
        sub_d = np.empty(len(near_pts), dtype=np.float64)
        for st in range(0, len(near_pts), 128):
            chunk_p = near_pts[st:st + 128]
            d2 = np.sum((bp[None, :, :] - chunk_p[:, None, :]) ** 2, axis=2)
            sub_d[st:st + 128] = np.sqrt(np.min(d2, axis=1)) * 1000.0
        out_d[near_mask] = sub_d
        return out_d

    return _hair_base_dist_mm


def _detect_canopy_sheet(cp, span_y, ymin, base_cx, base_cz, mname="", head_scale=1.0):
    """Detect continuous wrap-around hair volume canopies purely by geometry (>=30 deg thin curved sheets or >=65 deg C-arcs).

    Measures true local perpendicular wall thickness across 4 height slices with circular-mean azimuth alignment
    and per-azimuth-bin linear slope detrending. Mesh names never soften geometric thresholds (prevents
    rename-to-bypass exploits).
    """
    _ = mname
    if len(cp) < 64 or span_y < 0.050:
        return False, 0.0
    dx_hb = cp[:, 0] - base_cx
    dz_hb = cp[:, 2] - base_cz
    az_c = np.degrees(np.arctan2(dx_hb, dz_hb))
    az_sorted = np.sort(az_c)
    az_gaps = np.diff(np.concatenate([az_sorted, [az_sorted[0] + 360.0]]))
    az_span_deg = 360.0 - float(az_gaps.max())
    if az_span_deg < 30.0:
        return False, 0.0

    # Shift azimuth relative to circular mean so -Z back canopies never split across +/-180 deg bin boundaries
    az_rad = np.radians(az_c)
    s_mean = float(np.mean(np.sin(az_rad)))
    c_mean = float(np.mean(np.cos(az_rad)))
    if math.hypot(s_mean, c_mean) > 1e-4:
        az_mean = math.degrees(math.atan2(s_mean, c_mean))
    else:
        gap_idx = int(np.argmax(az_gaps))
        gap_mid = float(az_sorted[gap_idx]) + 0.5 * float(az_gaps[gap_idx])
        az_mean = ((gap_mid + 360.0) % 360.0) - 180.0
    az_rel = ((az_c - az_mean + 180.0) % 360.0) - 180.0

    r_all = np.hypot(dx_hb, dz_hb)
    if float(np.median(r_all)) < 0.052:
        return False, 0.0
    if az_span_deg >= 300.0:
        span_xz_min = min(float(cp[:, 0].max() - cp[:, 0].min()), float(cp[:, 2].max() - cp[:, 2].min()))
        if span_xz_min < 0.11:
            return False, 0.0
    bin_deg = 12.0 if az_span_deg >= 45.0 else max(5.0, az_span_deg / 4.0)
    min_mid_pts = 10 if len(cp) < 160 else 14
    min_bins = 2 if (az_span_deg < 45.0 or len(cp) < 160) else 3
    half_slab = min(0.014, max(0.007, 0.16 * span_y))

    slice_stats = []
    ridge_eye3 = 1e-9 * np.eye(3, dtype=np.float64)
    for frac_y in (0.28, 0.42, 0.56, 0.68):
        y_c = ymin + frac_y * span_y
        slab_m = np.abs(cp[:, 1] - y_c) <= half_slab
        if int(np.sum(slab_m)) < 24:
            slab_m = np.abs(cp[:, 1] - y_c) <= max(0.024, 0.18 * span_y)
        if int(np.sum(slab_m)) < min_mid_pts:
            slab_m = np.abs(cp[:, 1] - y_c) <= max(0.036, 0.24 * span_y)
        if int(np.sum(slab_m)) < min_mid_pts:
            continue
        rm = r_all[slab_m]
        ym = cp[slab_m, 1]
        azm = az_rel[slab_m]
        az_bins = np.floor((azm + 180.0 + 0.5 * bin_deg) / bin_deg).astype(np.int32)
        bin_thicks = []
        for ub in np.unique(az_bins):
            bm = (az_bins == ub)
            n_b = int(np.sum(bm))
            if n_b < 3:
                continue
            rb = rm[bm]
            yb = ym[bm]
            azb = azm[bm]
            y_std = float(np.std(yb))
            az_std = float(np.std(azb))
            r_mean_b = max(0.05, float(rb.mean()))
            sb = r_mean_b * np.radians(azb - azb.mean())
            s_std = float(np.std(sb))
            if n_b >= 5 and y_std > 0.002 and az_std > 0.5 and s_std > 0.002:
                yc_b = yb - yb.mean()
                X = np.column_stack([np.ones(n_b), yc_b, sb])
                try:
                    coef = np.linalg.solve(X.T @ X + ridge_eye3, X.T @ rb)
                    if not np.all(np.isfinite(coef)):
                        raise np.linalg.LinAlgError("non-finite ridge solve")
                except np.linalg.LinAlgError:
                    coef, *_ = np.linalg.lstsq(X, rb, rcond=None)
                slope_y = float(np.clip(coef[1], -2.5, 2.5))
                slope_s = float(np.clip(coef[2], -0.8, 0.8))
                res = rb - (coef[0] + slope_y * yc_b + slope_s * sb)
                t_mm = float(np.percentile(res, 98) - np.percentile(res, 2)) / math.sqrt(1.0 + slope_y * slope_y + slope_s * slope_s) * 1000.0
            elif n_b >= 3 and y_std > 0.002:
                yc_b = yb - yb.mean()
                slope_y = float(np.clip(np.dot(yc_b, rb - rb.mean()) / max(1e-9, float(np.dot(yc_b, yc_b))), -2.5, 2.5))
                res = (rb - rb.mean()) - slope_y * yc_b
                t_mm = float(np.percentile(res, 98) - np.percentile(res, 2)) / float(np.hypot(1.0, slope_y)) * 1000.0
            else:
                t_mm = float(np.percentile(rb, 98) - np.percentile(rb, 2)) * 1000.0
            bin_thicks.append(t_mm)
        if len(bin_thicks) >= min_bins:
            agg_t = float(np.median(bin_thicks)) if az_span_deg >= 65.0 else float(np.percentile(bin_thicks, 75))
            slice_stats.append((agg_t, len(bin_thicks)))

    if not slice_stats:
        return False, 0.0

    # Prefer full unfolded wrap slices (>=72% of peak azimuth-bin coverage), then pick upper-median
    # (len // 2: max when len == 2, median when len == 3..4) so a thin hem cannot mask a bloated upper wall.
    max_bins = max(nb for _, nb in slice_stats)
    wide_thicks = sorted(t for t, nb in slice_stats if nb >= max(min_bins, int(np.ceil(0.72 * max_bins))))
    cand_thicks = wide_thicks if wide_thicks else sorted(t for t, _ in slice_stats)
    pick_idx = len(cand_thicks) // 2
    canopy_wall_thick_mm = float(cand_thicks[pick_idx])
    # Wide wrap canopies (>=65 deg) accept up to 65 mm wall so bloated 36..65 mm canopies are flagged by local wall
    # thickness; narrower 30..65 deg sheets require thin walls (<=14.5 mm) so thick wide banana planks are caught.
    max_wall_mm = (65.0 if az_span_deg >= 65.0 else 14.5) * head_scale
    return (canopy_wall_thick_mm <= max_wall_mm), canopy_wall_thick_mm


def _audit_strand_profile(
    cp, d_prox, d_is_card, is_canopy_sheet, canopy_wall_thick_mm,
    span_y, arc_len, is_compact_cuff_pre, dist_cap_base_d, ymax, stats,
    is_odango_bun=False, head_scale=1.0, is_vol_core=False,
):
    """Audit distal hanging tips (blunt square-plank) and bloated sausage / wide banana cross-sections."""
    if is_odango_bun:
        return
    if (
        not d_is_card
        and not is_canopy_sheet
        and d_prox is not None
        and span_y >= 0.045
        and arc_len >= 0.045
        and not is_compact_cuff_pre
        and dist_cap_base_d > 12.0
    ):
        fin_p = np.isfinite(d_prox)
        if int(np.sum(fin_p)) >= 12:
            d_max = float(np.max(d_prox[fin_p]))
            thr_tip = min(0.028, 0.25 * d_max)
            tip_zone = cp[fin_p & (d_prox >= d_max - thr_tip)]
            pre_zone = cp[fin_p & (d_prox >= d_max - thr_tip - 0.030) & (d_prox < d_max - thr_tip)]
            if len(tip_zone) >= 2 and len(pre_zone) >= 2:
                t_vec_tip = tip_zone.mean(axis=0) - pre_zone.mean(axis=0)
                tn_tip = float(np.linalg.norm(t_vec_tip))
                if tn_tip > 1e-5:
                    t_dir_tip = t_vec_tip / tn_tip
                    proj_t_tip = tip_zone @ t_dir_tip
                    end_slice = tip_zone[proj_t_tip >= float(proj_t_tip.max()) - 0.005]
                    if len(end_slice) >= 2:
                        rel_e = end_slice - end_slice.mean(axis=0)[None, :]
                        perp_e = rel_e - (rel_e @ t_dir_tip)[:, None] * t_dir_tip[None, :]
                        far_span_mm = _max_pairwise_span_mm(perp_e)
                        mid_mask = fin_p & (np.abs(d_prox - 0.50 * d_max) <= 0.015)
                        mid_span_mm = _max_pairwise_span_mm(cp[mid_mask]) if int(np.sum(mid_mask)) >= 2 else 0.0
                        if far_span_mm >= 22.0 * head_scale and (mid_span_mm <= 1e-3 or far_span_mm >= 0.55 * mid_span_mm):
                            stats["hair_blunt_tip_count"] += 1
                            stats["hair_blunt_tip_max_mm"] = max(stats["hair_blunt_tip_max_mm"], far_span_mm)

    if d_is_card:
        return
    if is_canopy_sheet:
        if canopy_wall_thick_mm >= 36.0 * head_scale:
            stats["hair_bloated_strand_count"] += 1
            stats["hair_bloated_max_thick_mm"] = max(stats["hair_bloated_max_thick_mm"], canopy_wall_thick_mm)
            stats["hair_bloated_canopy_count"] += 1
            stats["hair_bloated_canopy_max_mm"] = max(stats["hair_bloated_canopy_max_mm"], canopy_wall_thick_mm)
            if not is_vol_core:
                stats["hair_bloated_non_core_count"] += 1
                stats["hair_bloated_non_core_max_mm"] = max(stats["hair_bloated_non_core_max_mm"], canopy_wall_thick_mm)
                stats["hair_bloated_non_core_canopy_count"] = stats.get("hair_bloated_non_core_canopy_count", 0) + 1
                stats["hair_bloated_non_core_canopy_max_mm"] = max(
                    stats.get("hair_bloated_non_core_canopy_max_mm", 0.0), canopy_wall_thick_mm
                )
        return
    if not (len(cp) >= 24 and span_y >= 0.060 and not is_compact_cuff_pre):
        return
    coord_s = d_prox if (d_prox is not None and np.all(np.isfinite(d_prox))) else (ymax - cp[:, 1])
    s_min = float(coord_s.min())
    s_max = float(coord_s.max())
    s_span = s_max - s_min
    if s_span < 0.055:
        return
    max_strand_thick_mm = 0.0
    max_strand_width_mm = 0.0
    for frac_s in (0.35, 0.50, 0.65):
        sc_mid = s_min + frac_s * s_span
        slab_m = np.abs(coord_s - sc_mid) <= 0.015
        if int(np.sum(slab_m)) < 6:
            continue
        slab_p = cp[slab_m]
        win_hi = cp[(coord_s > sc_mid) & (coord_s <= sc_mid + 0.028)]
        win_lo = cp[(coord_s < sc_mid) & (coord_s >= sc_mid - 0.028)]
        if len(win_hi) >= 2 and len(win_lo) >= 2:
            t_vec = win_hi.mean(axis=0) - win_lo.mean(axis=0)
        else:
            t_vec = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        t_norm = float(np.linalg.norm(t_vec))
        t_dir = (t_vec / t_norm) if t_norm > 1e-5 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        rel_p = slab_p - slab_p.mean(axis=0)[None, :]
        proj_p = rel_p - (rel_p @ t_dir)[:, None] * t_dir[None, :]
        p_max = float(np.max(np.abs(proj_p))) if len(proj_p) > 0 else 0.0
        proj_s = (proj_p / p_max) if (np.isfinite(p_max) and p_max > 1e6) else proj_p
        cov_p = (proj_s.T @ proj_s) / max(1, len(proj_s) - 1)
        if not np.all(np.isfinite(cov_p)):
            continue
        try:
            _, evecs_p = np.linalg.eigh(cov_p)
        except np.linalg.LinAlgError:
            continue
        minor_proj = proj_p @ evecs_p[:, 1]
        major_proj = proj_p @ evecs_p[:, 2]
        thick_mm = float(np.percentile(minor_proj, 98) - np.percentile(minor_proj, 2)) * 1000.0
        width_mm = float(np.percentile(major_proj, 98) - np.percentile(major_proj, 2)) * 1000.0
        if thick_mm > max_strand_thick_mm:
            max_strand_thick_mm = thick_mm
        if width_mm > max_strand_width_mm:
            max_strand_width_mm = width_mm
    if max_strand_thick_mm >= 44.0 * head_scale:
        stats["hair_bloated_strand_count"] += 1
        stats["hair_bloated_max_thick_mm"] = max(stats["hair_bloated_max_thick_mm"], max_strand_thick_mm)
        if not is_vol_core:
            stats["hair_bloated_non_core_count"] += 1
            stats["hair_bloated_non_core_max_mm"] = max(stats["hair_bloated_non_core_max_mm"], max_strand_thick_mm)
            stats["hair_bloated_non_core_strand_max_mm"] = max(
                stats.get("hair_bloated_non_core_strand_max_mm", 0.0), max_strand_thick_mm
            )
    elif span_y >= 0.080 and max_strand_width_mm >= 68.0 * head_scale and max_strand_thick_mm >= 14.5 * head_scale:
        stats["hair_wide_banana_count"] += 1
        stats["hair_wide_banana_max_w_mm"] = max(stats["hair_wide_banana_max_w_mm"], max_strand_width_mm)
        stats["hair_wide_banana_max_t_mm"] = max(stats["hair_wide_banana_max_t_mm"], max_strand_thick_mm)


def audit_hair_geometry(world_prims, fwd_sign=1.0):
    """Run complete Hair_Base / Hair_Dynamic / Hair_Inner / Hair_Cards / TieCuff structural & anchorage audit."""
    col = _collect_hair_primitives(world_prims)
    all_hair_tips = col["all_hair_tips"]
    hair_tip_std_mm = round(float(np.std(all_hair_tips)), 1) if len(all_hair_tips) >= 4 else None
    hair_span_y = (col["hair_dyn_max_y"] - col["hair_dyn_min_y"]) if col["hair_dyn_max_y"] > col["hair_dyn_min_y"] else 0.0

    hair_blunt_exposed_roots = 0
    hair_max_comp_is_clean_canopy = False
    profile_stats = {
        "hair_blunt_tip_count": 0,
        "hair_blunt_tip_max_mm": 0.0,
        "hair_bloated_strand_count": 0,
        "hair_bloated_max_thick_mm": 0.0,
        "hair_bloated_non_core_count": 0,
        "hair_bloated_non_core_max_mm": 0.0,
        "hair_bloated_non_core_canopy_count": 0,
        "hair_bloated_non_core_canopy_max_mm": 0.0,
        "hair_bloated_non_core_strand_max_mm": 0.0,
        "hair_bloated_canopy_count": 0,
        "hair_bloated_canopy_max_mm": 0.0,
        "hair_wide_banana_count": 0,
        "hair_wide_banana_max_w_mm": 0.0,
        "hair_wide_banana_max_t_mm": 0.0,
    }

    hair_base_pts = col["hair_base_pts"]
    hair_dyn_data = col["hair_dyn_data"]

    head_scale = 1.0
    head_h_m = None
    head_crop_pts = None
    if col["head_fallback_pts"]:
        fp_all = np.vstack(col["head_fallback_pts"])
        fp_crop = fp_all
        if len(fp_all) >= 12:
            fp_ymin = float(fp_all[:, 1].min())
            fp_ymax = float(fp_all[:, 1].max())
            raw_h = fp_ymax - fp_ymin
            if raw_h > 0.45:
                neck_y = detect_body_head_neck_y(fp_all, fp_ymin, raw_h)
                if neck_y is None and (col.get("head_fallback_has_body") or has_body_torso_stack(fp_all, fp_ymin, raw_h)):
                    neck_y = min(max(fp_ymin + 0.78 * raw_h, fp_ymax - 0.33), fp_ymax - 0.28)
                if neck_y is not None:
                    head_m = fp_all[:, 1] > neck_y
                    fp_crop = fp_all[head_m] if int(np.sum(head_m)) >= 12 else fp_all[:0]
        if len(fp_crop) > 0:
            head_crop_pts = fp_crop
        fp_for_chin = fp_crop
        if float(fwd_sign) < 0.0 and len(fp_crop) > 0:
            fp_for_chin = fp_crop.copy()
            fp_for_chin[:, 2] = -fp_for_chin[:, 2]
        det_ant = detect_anterior_chin_y(fp_for_chin) if len(fp_for_chin) >= 12 else None
        if det_ant is not None:
            cand_h = float(det_ant[1] - det_ant[0])
            if math.isfinite(cand_h) and 0.05 < cand_h <= 0.50:
                head_h_m = cand_h
        if head_h_m is None and len(fp_crop) >= 4:
            cand_h = float(fp_crop[:, 1].max() - fp_crop[:, 1].min())
            if math.isfinite(cand_h) and 0.05 < cand_h <= 0.50:
                head_h_m = cand_h
    if head_h_m is None and hair_base_pts:
        bp_h = np.vstack(hair_base_pts)
        if len(bp_h) >= 4:
            span_hb_y = float(bp_h[:, 1].max() - bp_h[:, 1].min())
            span_hb_z = float(bp_h[:, 2].max() - bp_h[:, 2].min())
            cand_h = max(span_hb_y, span_hb_z)
            if math.isfinite(cand_h) and cand_h > 0.05:
                head_h_m = cand_h
    if head_h_m is not None:
        head_scale = max(0.75, min(1.35, head_h_m / 0.218))

    if hair_dyn_data:
        has_hair_base = bool(hair_base_pts)
        if has_hair_base:
            bp = np.vstack(hair_base_pts)
            base_top_y = float(bp[:, 1].max())
            base_cx = float(bp[:, 0].mean())
            base_cz = float(bp[:, 2].mean())
            _hair_base_dist_mm = _make_hair_base_dist_fn(bp, col["hair_base_tris"])
        else:
            fb_pts = (
                head_crop_pts
                if (head_crop_pts is not None and len(head_crop_pts) > 0)
                else (
                    np.vstack(col["head_fallback_pts"])
                    if col["head_fallback_pts"]
                    else np.vstack([d[0] for d in hair_dyn_data])
                )
            )
            base_top_y = float(fb_pts[:, 1].max())
            base_cx = 0.5 * float(fb_pts[:, 0].min() + fb_pts[:, 0].max())
            base_cz = 0.5 * float(fb_pts[:, 2].min() + fb_pts[:, 2].max())
            _hair_base_dist_mm = None

        max_non_card_tris = 0
        max_non_card_clean_canopy = False
        cand_comps = []
        for dpos, didx, dcomps, d_is_card, d_mname, comp_tris, d_is_vol_core in hair_dyn_data:
            is_named_bun = bool(set(tokenize_name(d_mname)) & {"odango", "bun", "buns", "chignon"})
            for c_i, c in enumerate(dcomps):
                if len(c) < 20:
                    continue
                cp = dpos[c]
                ymax = float(cp[:, 1].max())
                ymin = float(cp[:, 1].min())
                span_y = ymax - ymin
                if span_y < 0.025:
                    continue
                span_x = float(cp[:, 0].max() - cp[:, 0].min())
                span_z = float(cp[:, 2].max() - cp[:, 2].min())
                top_v_mask = cp[:, 1] >= ymax - 0.004
                top_v = cp[top_v_mask]
                top_span_mm = _max_pairwise_span_mm(top_v[:, [0, 2]]) if len(top_v) >= 2 else 0.0
                bot25_mask = cp[:, 1] <= ymin + 0.25 * span_y

                if has_hair_base:
                    cd = _hair_base_dist_mm(cp)
                    min_base_d_mm = float(cd.min())
                    top_rim_mask = cp[:, 1] >= ymax - 0.006
                    if int(np.sum(top_rim_mask)) < 2:
                        top_rim_mask = cp[:, 1] >= ymax - 0.012
                    top_rim_d = cd[top_rim_mask]
                    top_rim_min_d_mm = float(top_rim_d.min())
                    top_rim_p50_d_mm = float(np.percentile(top_rim_d, 50))
                    top_rim_p75_d_mm = float(np.percentile(top_rim_d, 75))
                    top12_d_mm = float(cd[cp[:, 1] >= ymax - 0.012].min())
                    top25_d_mm = float(cd[cp[:, 1] >= ymax - 0.025].min())
                    upper15_d_mm = float(cd[cp[:, 1] >= ymin + 0.85 * span_y].min())
                    bot25_d_mm = float(cd[bot25_mask].min())
                    top_v_min_d_mm = float(cd[top_v_mask].min()) if len(top_v) >= 1 else top_rim_min_d_mm
                else:
                    cd = None
                    min_base_d_mm = top_rim_min_d_mm = top_rim_p50_d_mm = top_rim_p75_d_mm = 999.0
                    top12_d_mm = top25_d_mm = upper15_d_mm = bot25_d_mm = top_v_min_d_mm = 999.0

                sub_idx = comp_tris.get(c_i)
                cap_a, cap_b, arc_len, da_orig, db_orig = hair_strand_terminal_caps(
                    cp, sub_idx if sub_idx is not None else np.zeros((0, 3), dtype=np.int64)
                )
                cap_a_pts = cp[cap_a] if cap_a is not None else None
                cap_b_pts = cp[cap_b] if cap_b is not None else None
                top_is_cap_a = bool(np.any(top_v_mask & cap_a)) if cap_a is not None else True
                top_is_cap_b = bool(np.any(top_v_mask & cap_b)) if cap_b is not None else False
                cap_a_mean_y = float(cap_a_pts[:, 1].mean()) if cap_a_pts is not None and len(cap_a_pts) > 0 else ymax
                cap_b_mean_y = float(cap_b_pts[:, 1].mean()) if cap_b_pts is not None and len(cap_b_pts) > 0 else ymax
                if has_hair_base:
                    if top_is_cap_a and (ymax - cap_a_mean_y) >= 0.004 and float(cd[cap_a].min()) <= 5.5:
                        top_is_cap_a = False
                    if top_is_cap_b and (ymax - cap_b_mean_y) >= 0.004 and float(cd[cap_b].min()) <= 5.5:
                        top_is_cap_b = False
                top_is_midshaft_crest = (cap_a is not None) and (not top_is_cap_a) and (not top_is_cap_b)
                cap_a_base_d = float(cd[cap_a].min()) if (has_hair_base and cap_a is not None) else top_v_min_d_mm
                cap_b_base_d = float(cd[cap_b].min()) if (has_hair_base and cap_b is not None) else bot25_d_mm
                cap_a_span = _max_pairwise_span_mm(cap_a_pts) if (cap_a_pts is not None and len(cap_a_pts) >= 2) else 0.0
                cap_b_span = _max_pairwise_span_mm(cap_b_pts) if (cap_b_pts is not None and len(cap_b_pts) >= 2) else 0.0
                prox_is_a = True
                dist_cap_base_d = bot25_d_mm
                dist_cap_span = 0.0
                prox_cap_p50_d = top_rim_p50_d_mm
                prox_cap_mean_y = ymax
                dist_cap_mean_y = ymin
                if cap_a_pts is not None and cap_b_pts is not None:
                    if has_hair_base and abs(cap_a_base_d - cap_b_base_d) > 2.0:
                        prox_is_a = cap_a_base_d < cap_b_base_d
                    else:
                        prox_is_a = cap_a_mean_y >= cap_b_mean_y
                    prox_cap_base_d = cap_a_base_d if prox_is_a else cap_b_base_d
                    prox_cap_span = cap_a_span if prox_is_a else cap_b_span
                    dist_cap_base_d = cap_b_base_d if prox_is_a else cap_a_base_d
                    dist_cap_span = cap_b_span if prox_is_a else cap_a_span
                    prox_cap_mean_y = cap_a_mean_y if prox_is_a else cap_b_mean_y
                    dist_cap_mean_y = cap_b_mean_y if prox_is_a else cap_a_mean_y
                    if has_hair_base:
                        prox_cap_p50_d = float(np.percentile(cd[cap_a if prox_is_a else cap_b], 50))
                else:
                    prox_cap_base_d = top_v_min_d_mm
                    prox_cap_span = top_span_mm

                is_canopy_sheet, canopy_wall_thick_mm = _detect_canopy_sheet(
                    cp, span_y, ymin, base_cx, base_cz, mname=d_mname, head_scale=head_scale
                )
                if not d_is_card:
                    c_tris = len(sub_idx) if sub_idx is not None else 0
                    c_clean_canopy = bool(is_canopy_sheet and canopy_wall_thick_mm < 36.0 * head_scale)
                    if c_tris > max_non_card_tris:
                        max_non_card_tris = c_tris
                        max_non_card_clean_canopy = c_clean_canopy
                    elif c_tris == max_non_card_tris and c_clean_canopy:
                        max_non_card_clean_canopy = True

                pca_ext = sorted((span_x, span_y, span_z))
                if len(cp) >= 6:
                    cp_rel = cp - cp.mean(axis=0)[None, :]
                    cp_max = float(np.max(np.abs(cp_rel))) if len(cp_rel) > 0 else 0.0
                    cp_s = (cp_rel / cp_max) if (np.isfinite(cp_max) and cp_max > 1e6) else cp_rel
                    cov_cp = (cp_s.T @ cp_s) / max(1, len(cp_s) - 1)
                    if np.all(np.isfinite(cov_cp)):
                        try:
                            _, evecs_cp = np.linalg.eigh(cov_cp)
                            proj_cp = cp_rel @ evecs_cp
                            pca_ext = sorted(float(proj_cp[:, ax].max() - proj_cp[:, ax].min()) for ax in range(3))
                        except np.linalg.LinAlgError:
                            pass
                e_min, _e_mid, e_max = pca_ext
                is_odango_bun = (
                    has_hair_base
                    and (not d_is_card)
                    and (bot25_d_mm <= 4.8)
                    and (e_min >= 0.024 * head_scale)
                    and (e_max <= 0.115 * head_scale)
                    and ((e_max / max(1e-6, e_min)) <= 1.85)
                    and ((ymax >= base_top_y - 0.12 * head_scale) or is_named_bun)
                )
                is_compact_cuff_pre = (
                    (span_y < 0.042)
                    and (max(span_x, span_z) < 0.048)
                    and (max(span_x, span_z) >= 0.55 * span_y)
                )
                d_prox = (da_orig if prox_is_a else db_orig) if (da_orig is not None and db_orig is not None) else None
                _audit_strand_profile(
                    cp, d_prox, d_is_card, is_canopy_sheet, canopy_wall_thick_mm,
                    span_y, arc_len, is_compact_cuff_pre, dist_cap_base_d, ymax, profile_stats,
                    is_odango_bun=is_odango_bun, head_scale=head_scale, is_vol_core=d_is_vol_core,
                )

                if not has_hair_base:
                    continue

                is_upward_ahoge = False
                if (
                    bot25_d_mm <= 4.8
                    and ymin >= base_top_y - 0.030
                    and ymax > base_top_y + 0.010
                    and min(span_x, span_z) < 0.025
                ):
                    bot25_v = cp[bot25_mask]
                    base_span_mm = _max_pairwise_span_mm(bot25_v[:, [0, 2]]) if len(bot25_v) >= 2 else 0.0
                    if base_span_mm < 35.0:
                        tip_v = cp[cp[:, 1] >= ymax - 0.0025]
                        if len(tip_v) < 2:
                            tip_v = top_v
                        tip_span_mm = _max_pairwise_span_mm(tip_v[:, [0, 2]]) if len(tip_v) >= 2 else 0.0
                        root_c = bot25_v.mean(axis=0)
                        d_from_root = np.linalg.norm(cp - root_c[None, :], axis=1)
                        far_shell = cp[d_from_root >= float(d_from_root.max()) - 0.005]
                        far_span_mm = _max_pairwise_span_mm(far_shell) if len(far_shell) >= 2 else tip_span_mm
                        is_upward_ahoge = (tip_span_mm < 10.0) or (far_span_mm < 12.0)

                is_upward_cap_rooted = (
                    (cap_a_pts is not None and cap_b_pts is not None)
                    and (prox_cap_mean_y < dist_cap_mean_y)
                    and (prox_cap_base_d <= 4.8)
                    and (prox_cap_p50_d <= 11.0)
                    and (
                        (dist_cap_span < 12.0)
                        or (prox_cap_span >= 0.60 * dist_cap_span and prox_cap_span >= 6.0)
                    )
                )

                arch_cap_rooted = top_is_midshaft_crest and ((cap_a_base_d <= 5.5) or (cap_b_base_d <= 5.5))
                is_directly_rooted = (
                    (top_v_min_d_mm <= 4.8 and top_rim_p50_d_mm <= 11.0)
                    or arch_cap_rooted
                    or is_upward_ahoge
                    or is_upward_cap_rooted
                    or is_odango_bun
                )
                is_compact_cuff = is_compact_cuff_pre
                cand_comps.append({
                    "cp": cp, "bmin": cp.min(axis=0), "bmax": cp.max(axis=0),
                    "ymax": ymax, "ymin": ymin, "span_y": span_y,
                    "min_base_d_mm": min_base_d_mm, "top_v_min_d_mm": top_v_min_d_mm,
                    "top_rim_min_d_mm": top_rim_min_d_mm, "top_rim_p50_d_mm": top_rim_p50_d_mm,
                    "top_rim_p75_d_mm": top_rim_p75_d_mm, "top12_d_mm": top12_d_mm,
                    "top25_d_mm": top25_d_mm, "upper15_d_mm": upper15_d_mm,
                    "top_span_mm": top_span_mm, "has_top_v": len(top_v) >= 2,
                    "cap_a_pts": cap_a_pts, "cap_b_pts": cap_b_pts,
                    "top_is_cap_a": top_is_cap_a, "top_is_cap_b": top_is_cap_b,
                    "top_is_midshaft_crest": top_is_midshaft_crest,
                    "prox_cap_base_d": prox_cap_base_d, "prox_cap_span": prox_cap_span,
                    "directly_rooted": is_directly_rooted, "compact_cuff": is_compact_cuff,
                    "is_card": d_is_card, "is_vol_core": d_is_vol_core, "anchored": is_directly_rooted,
                })

        if max_non_card_tris > 0 and max_non_card_tris >= col["hair_dyn_max_comp_tris"]:
            hair_max_comp_is_clean_canopy = max_non_card_clean_canopy

        if has_hair_base and cand_comps:
            rooted_clouds = [(cc["cp"], cc["bmin"], cc["bmax"]) for cc in cand_comps if cc["directly_rooted"]]
            rooted_match = _build_cloud_matcher(rooted_clouds)

            valid_cuff_anchors = []
            for cc in cand_comps:
                if not cc["compact_cuff"]:
                    continue
                cuff_near_base = cc["min_base_d_mm"] <= 6.0
                cuff_touches_rooted = (not cuff_near_base) and rooted_match(cc["cp"], 0.010)
                if cuff_near_base or cuff_touches_rooted:
                    cc["anchored"] = True
                    valid_cuff_anchors.append((cc["cp"], cc["bmin"], cc["bmax"]))

            for c_cp, c_bmin, c_bmax in col["separate_cuff_data"]:
                c_cd = _hair_base_dist_mm(c_cp)
                sep_near_base = float(c_cd.min()) <= 25.0
                sep_touches_rooted = (not sep_near_base) and rooted_match(c_cp, 0.010)
                if sep_near_base or sep_touches_rooted:
                    valid_cuff_anchors.append((c_cp, c_bmin, c_bmax))

            cuff_match = _build_cloud_matcher(valid_cuff_anchors)
            for cc in cand_comps:
                if cc["anchored"]:
                    continue
                cap_anchored_in_cuff = False
                if valid_cuff_anchors:
                    for cap_pts, opp_is_top in ((cc["cap_a_pts"], cc["top_is_cap_b"]), (cc["cap_b_pts"], cc["top_is_cap_a"])):
                        if cap_pts is not None and len(cap_pts) > 0 and (not opp_is_top):
                            if cuff_match(cap_pts, 0.008):
                                cap_anchored_in_cuff = True
                                break
                up_h = min(0.035, max(0.012, 0.55 * cc["span_y"]))
                up_m = (cc["cp"][:, 1] >= cc["ymax"] - up_h) | (cc["cp"][:, 1] >= cc["ymin"] + 0.85 * cc["span_y"])
                up_pts = cc["cp"][up_m]
                near_cuff = cap_anchored_in_cuff or (bool(valid_cuff_anchors) and cuff_match(up_pts, 0.006))
                if near_cuff or (
                    cc["span_y"] >= 0.15
                    and cc["top_v_min_d_mm"] <= 4.8
                    and cc["top_rim_p50_d_mm"] <= 13.0
                    and cc["upper15_d_mm"] <= 4.8
                    and cc["top25_d_mm"] <= 4.8
                    and cc["ymax"] <= base_top_y + 0.006
                ):
                    cc["anchored"] = True

            solid_anchored_clouds = [
                (cc["cp"], cc["bmin"], cc["bmax"])
                for cc in cand_comps
                if cc["anchored"] and not cc.get("is_card")
            ]
            solid_match = _build_cloud_matcher(solid_anchored_clouds)
            for cc in cand_comps:
                if cc["anchored"]:
                    continue
                up_h = min(0.035, max(0.012, 0.45 * cc["span_y"]))
                up_pts = cc["cp"][cc["cp"][:, 1] >= cc["ymax"] - up_h]
                probes = [up_pts] if len(up_pts) > 0 else []
                for cap_pts in (cc.get("cap_a_pts"), cc.get("cap_b_pts")):
                    if cap_pts is not None and len(cap_pts) > 0:
                        probes.append(cap_pts)
                thresh_m = 0.0085 if cc.get("is_card") else 0.0060
                for pr in probes:
                    if solid_match(pr, thresh_m):
                        cc["anchored"] = True
                        break

            for cc in cand_comps:
                if cc["anchored"] or cc.get("is_card") or cc.get("is_vol_core"):
                    continue
                blunt_top = (
                    cc["has_top_v"]
                    and cc["top_span_mm"] >= 10.0
                    and (cc["top_v_min_d_mm"] >= 6.0 or cc["top_rim_p50_d_mm"] >= 15.5 or cc["ymax"] > base_top_y + 0.006)
                )
                blunt_prox_cap = (cc["prox_cap_span"] >= 10.0 and cc["prox_cap_base_d"] >= 6.0)
                if blunt_top or blunt_prox_cap:
                    hair_blunt_exposed_roots += 1

    hair_dyn_total_tris = col["hair_dyn_total_tris"]
    hair_dyn_max_comp_frac = round(float(col["hair_dyn_max_comp_tris"]) / float(hair_dyn_total_tris), 4) if hair_dyn_total_tris > 0 else 0.0

    return {
        "hair_comp_count": col["hair_comp_count"],
        "hair_outer_comp_count": col["hair_outer_comp_count"],
        "hair_card_comp_count": col["hair_card_comp_count"],
        "hair_cards_mat_warnings": col["hair_cards_mat_warnings"],
        "hair_oversized_mesh_warnings": col["hair_oversized_mesh_warnings"],
        "hair_dyn_total_tris": hair_dyn_total_tris,
        "hair_dyn_max_comp_frac": hair_dyn_max_comp_frac,
        "hair_max_comp_is_clean_canopy": hair_max_comp_is_clean_canopy,
        "hair_has_volume_core": col["hair_has_volume_core"],
        "hair_dyn_uv_degenerate": col["hair_dyn_uv_degenerate"],
        "hair_tip_std_mm": hair_tip_std_mm,
        "hair_span_y": hair_span_y,
        "hair_blunt_exposed_roots": hair_blunt_exposed_roots,
        "hair_head_scale": round(head_scale, 4),
        **profile_stats,
    }
