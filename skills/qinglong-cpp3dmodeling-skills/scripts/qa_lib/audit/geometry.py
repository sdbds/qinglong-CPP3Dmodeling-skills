"""Pass 2 non-hair geometry audits: footwear trims, garment spikes, face jaw/cheek, lashes, and neck seam."""

import math

import numpy as np

from qa_lib.mesh_geom import (
    _HAS_SCIPY_KDTREE,
    _cKDTree,
    detect_body_head_neck_y,
    detect_face_chin_y,
    extract_open_boundary_loops,
    point_to_tris_min_mm,
    welded_mesh_components,
)

_detect_body_head_neck_y = detect_body_head_neck_y
from qa_lib.mesh_roles import (
    _NON_SKIN_MAT_EXCLUDE,
    is_animal_ear_name,
    is_face_mesh_name,
    is_facial_skin_mesh_name,
    is_footwear_mesh_name,
    is_hair_base_mesh_name,
    is_hair_cuff_anchor_name,
    is_hair_dynamic_mesh_name,
    is_lash_mesh_name,
    tokenize_name,
)

_CLIFF_SPIKE_EXCLUDE_TOKENS = {
    "beret", "hat", "cap", "helmet", "hair",
    "glasses", "sunglasses", "eyewear", "goggles", "visor", "eyepatch",
    "belt", "belts", "buckle", "buckles",
    "ribbon", "ribbons", "bow", "bows", "necktie", "choker",
    "strap", "straps", "ring", "rings", "earring", "earrings",
    "pin", "pins", "brooch", "brooches", "button", "buttons",
    "prop", "props", "weapon", "weapons", "halo", "halos",
    "horn", "horns", "antler", "antlers", "wing", "wings",
    "tail", "tails", "accessory", "accessories", "acs", "hardware",
    "headband", "headphone", "headphones", "headset",
    "jewelry", "necklace", "bracelet", "charm", "badge", "zipper", "clasp", "chain",
}


def _audit_footwear_trims(mname, pos, idx, detached_trims):
    """Detect detached/floating footwear trims, laces, or panels clustered per foot."""
    comps = welded_mesh_components(pos, idx)
    comp_cxs = sorted(float(pos[c, 0].mean()) for c in comps if len(c) > 0)
    split_x = None
    if len(comp_cxs) >= 2:
        gaps = [comp_cxs[i + 1] - comp_cxs[i] for i in range(len(comp_cxs) - 1)]
        gi = int(np.argmax(gaps))
        if gaps[gi] > 0.04:
            split_x = 0.5 * (comp_cxs[gi] + comp_cxs[gi + 1])
    side_buckets = [[], []]
    for c_idx, c_verts in enumerate(comps):
        if len(c_verts) == 0:
            continue
        if split_x is None:
            side_buckets[0].append((c_idx, c_verts))
        else:
            cx_c = float(pos[c_verts, 0].mean())
            side_buckets[0 if cx_c >= split_x else 1].append((c_idx, c_verts))
    for bucket in side_buckets:
        if len(bucket) < 2:
            continue
        bucket.sort(key=lambda item: len(item[1]), reverse=True)
        max_len = len(bucket[0][1])
        if max_len < 100:
            continue
        b_all_pts = np.vstack([pos[cv] for _, cv in bucket])
        b_min_y = float(b_all_pts[:, 1].min())
        b_span_y = max(0.02, float(b_all_pts[:, 1].max()) - b_min_y)
        b_span_z = max(0.05, float(b_all_pts[:, 2].max()) - float(b_all_pts[:, 2].min()))
        in_main = np.zeros(len(pos), dtype=bool)
        trim_items = []
        for orig_ci, c_verts in bucket:
            c_pts = pos[c_verts]
            c_min_y = float(c_pts[:, 1].min())
            c_max_y = float(c_pts[:, 1].max())
            c_span_y = float(c_max_y - c_min_y)
            c_span_z = float(c_pts[:, 2].max() - c_pts[:, 2].min())
            is_sole_or_upper = (
                len(c_verts) > max_len * 0.45
                or (c_max_y <= b_min_y + 0.032 and c_span_z >= 0.08)
                or (c_min_y <= b_min_y + 0.008 and c_span_z >= 0.55 * b_span_z)
                or (len(c_verts) >= max(80, int(max_len * 0.15)) and c_span_y >= 0.45 * b_span_y and c_span_z >= 0.55 * b_span_z)
            )
            if is_sole_or_upper:
                in_main[c_verts] = True
            else:
                trim_items.append((orig_ci, c_verts))
        if not trim_items:
            continue
        main_mask = in_main[idx[:, 0]]
        if not np.any(main_mask):
            continue
        main_tris = idx[main_mask]
        v0, v1, v2 = pos[main_tris[:, 0]], pos[main_tris[:, 1]], pos[main_tris[:, 2]]
        for orig_ci, c_verts in trim_items:
            ds = point_to_tris_min_mm(pos[c_verts], v0, v1, v2)
            min_d_mm = float(ds.min())
            max_d_mm = float(ds.max())
            if min_d_mm > 1.5 or max_d_mm > 5.5:
                detached_trims.append((mname, orig_ci, f"min={min_d_mm:.2f}mm,max={max_d_mm:.2f}mm"))


def _audit_garment_cliff_spikes(mname, pos, idx, garment_cliff_spikes):
    """Detect localized horizontal garment cliff-fin / band-aid stretch spikes."""
    if len(pos) == 0 or len(idx) == 0:
        return
    fin_v = np.all(np.isfinite(pos) & (np.abs(pos) < 1e12), axis=1)
    if not np.all(fin_v):
        valid_t = fin_v[idx[:, 0]] & fin_v[idx[:, 1]] & fin_v[idx[:, 2]]
        if not np.any(valid_t):
            return
        idx = idx[valid_t]
    d01 = (pos[idx[:, 1]] - pos[idx[:, 0]]) * 1000.0
    d12 = (pos[idx[:, 2]] - pos[idx[:, 1]]) * 1000.0
    d20 = (pos[idx[:, 0]] - pos[idx[:, 2]]) * 1000.0
    es = np.stack([np.linalg.norm(d01, axis=1), np.linalg.norm(d12, axis=1), np.linalg.norm(d20, axis=1)], axis=1)
    hzs = np.stack([np.hypot(d01[:, 0], d01[:, 2]), np.hypot(d12[:, 0], d12[:, 2]), np.hypot(d20[:, 0], d20[:, 2])], axis=1)
    dys = np.stack([np.abs(d01[:, 1]), np.abs(d12[:, 1]), np.abs(d20[:, 1])], axis=1)
    fin_e = np.all(np.isfinite(es), axis=1) & np.all(np.isfinite(hzs), axis=1) & np.all(np.isfinite(dys), axis=1)
    if not np.any(fin_e):
        return
    if not np.all(fin_e):
        es = es[fin_e]
        hzs = hzs[fin_e]
        dys = dys[fin_e]
    el = np.sort(es, axis=1)
    l_idx = np.argmax(es, axis=1)
    rows_i = np.arange(len(es))
    l_hz = hzs[rows_i, l_idx]
    l_dy = dys[rows_i, l_idx]
    sp = (el[:, 0] < 8.0) & (l_hz > 45.0) & (l_hz > 1.0 * l_dy) & ((l_hz / np.maximum(el[:, 0], 0.1)) > 5.5)
    n_sp = int(sp.sum())
    if n_sp >= 4:
        max_hz = float(l_hz[sp].max())
        if math.isfinite(max_hz):
            garment_cliff_spikes.append((mname, n_sp, round(max_hz, 1)))


def _crop_head_submesh(pos, nrm, idx):
    """If a facial-skin primitive spans > 0.45 m (e.g. integrated Body_Head), crop vertices/faces strictly above neck_y."""
    fin = np.all(np.isfinite(pos), axis=1)
    if int(np.sum(fin)) < 12:
        return pos, nrm, idx
    p_fin = pos[fin]
    ymin = float(p_fin[:, 1].min())
    ymax = float(p_fin[:, 1].max())
    raw_h = ymax - ymin
    if raw_h <= 0.45:
        return pos, nrm, idx
    neck_y = detect_body_head_neck_y(p_fin, ymin, raw_h)
    if neck_y is None:
        neck_y = min(max(ymin + 0.78 * raw_h, ymax - 0.33), ymax - 0.28)
    keep_v = fin & (pos[:, 1] > neck_y)
    n_keep = int(np.sum(keep_v))
    if n_keep < 30:
        return pos[:0], (nrm[:0] if nrm is not None else None), idx[:0]
    remap = np.full(len(pos), -1, dtype=np.int64)
    remap[keep_v] = np.arange(n_keep, dtype=np.int64)
    pos_c = pos[keep_v]
    nrm_c = nrm[keep_v] if nrm is not None else None
    if len(idx) > 0:
        in_b = np.all((idx >= 0) & (idx < len(pos)), axis=1)
        idx_b = idx[in_b]
        tri_keep = keep_v[idx_b[:, 0]] & keep_v[idx_b[:, 1]] & keep_v[idx_b[:, 2]]
        idx_c = remap[idx_b[tri_keep]]
    else:
        idx_c = idx
    return pos_c, nrm_c, idx_c


def _audit_face_jaw_and_cheek(pos, nrm, idx, fwd_sign, stats):
    """Audit lower-cheek/jaw concave pinch and welded cheek split-normal / geometric dihedral continuity."""
    pos, nrm, idx = _crop_head_submesh(pos, nrm, idx)
    det_face = detect_face_chin_y(pos, nrm, fwd_sign=fwd_sign)
    if det_face is None:
        return
    chin_y, head_top_y, h_span, face_hw, x_mid, z_min, z_span, z_jaw_cut, ant = det_face
    # Cap jaw-pinch scan at 0.27*h_span & within 0.88*face_hw so wide chibi ear rims don't false-trigger
    ant_jaw = ant[np.abs(ant[:, 0] - x_mid) <= 0.88 * max(face_hw, 0.03)]
    ys = np.linspace(chin_y + h_span * 0.05, chin_y + h_span * 0.27, 10)
    band_tol = max(0.0018, 0.019 * h_span)
    for side_sign in (1.0, -1.0):
        pts_yx = []
        for yc in ys:
            band = ant_jaw[np.abs(ant_jaw[:, 1] - yc) < band_tol]
            if len(band) > 0:
                pts_yx.append((yc, float(((band[:, 0] - x_mid) * side_sign).max())))
        if len(pts_yx) >= 5:
            arr = np.array(pts_yx)
            hull = []
            for yv, xv in arr:
                while len(hull) >= 2:
                    y1, x1 = hull[-2]
                    y2, x2 = hull[-1]
                    if (y2 - y1) * (xv - x1) - (x2 - x1) * (yv - y1) >= 0:
                        hull.pop()
                    else:
                        break
                hull.append((yv, xv))
            hy = np.array([h[0] for h in hull])
            hx = np.array([h[1] for h in hull])
            xh = np.interp(arr[:, 0], hy, hx)
            stats["face_jaw_pinch_mm"] = max(stats["face_jaw_pinch_mm"], float(np.max((xh - arr[:, 1]) * 1000.0)))

    fin_v = np.all(np.isfinite(pos), axis=1) & np.all(np.isfinite(nrm), axis=1)
    if not (np.all(fin_v) and len(idx) > 0):
        return
    z_cheek_cut = (z_jaw_cut + 0.12 * max(0.0, (z_min + z_span) - z_jaw_cut)) if z_jaw_cut > z_min + 0.30 * z_span else z_jaw_cut
    # Pre-filter triangles to the cheek ROI AABB (with 1 mm padding >> 1 um quantization)
    # before vertex welding and 64-bit edge grouping (exact bit-for-bit parity, ~6-10x faster on dense heads).
    pad = 1e-3
    y_lo = chin_y + 0.07 * h_span - pad
    y_hi = chin_y + 0.23 * h_span + pad
    x_lo = max(0.0, 0.30 * face_hw - pad)
    x_hi = 0.72 * face_hw + pad
    z_cut = z_cheek_cut - pad

    py_all = pos[:, 1]
    ty_min = np.minimum(np.minimum(py_all[idx[:, 0]], py_all[idx[:, 1]]), py_all[idx[:, 2]])
    ty_max = np.maximum(np.maximum(py_all[idx[:, 0]], py_all[idx[:, 1]]), py_all[idx[:, 2]])
    y_mask = (ty_max >= y_lo) & (ty_min <= y_hi)
    if not np.any(y_mask):
        return
    cand_idx = idx[y_mask]
    pzf_all = pos[:, 2] * fwd_sign
    tz_max = np.maximum(np.maximum(pzf_all[cand_idx[:, 0]], pzf_all[cand_idx[:, 1]]), pzf_all[cand_idx[:, 2]])
    z_mask = tz_max > z_cut
    if not np.any(z_mask):
        return
    cand_idx = cand_idx[z_mask]
    px_all = pos[:, 0] - x_mid
    tx_min = np.minimum(np.minimum(px_all[cand_idx[:, 0]], px_all[cand_idx[:, 1]]), px_all[cand_idx[:, 2]])
    tx_max = np.maximum(np.maximum(px_all[cand_idx[:, 0]], px_all[cand_idx[:, 1]]), px_all[cand_idx[:, 2]])
    x_mask = ((tx_max >= -x_hi) & (tx_min <= -x_lo)) | ((tx_max >= x_lo) & (tx_min <= x_hi))
    if not np.any(x_mask):
        return
    idx_sub = cand_idx[x_mask]
    use_qpos = float(np.max(np.abs(pos))) < 1e12
    uniq_v, idx_inv = np.unique(idx_sub, return_inverse=True)
    idx_l = idx_inv.reshape(-1, 3)
    pos_l = pos[uniq_v]
    nrm_l = nrm[uniq_v]

    M_f = len(idx_l)
    tv0, tv1, tv2 = pos_l[idx_l[:, 0]], pos_l[idx_l[:, 1]], pos_l[idx_l[:, 2]]
    fnorm = np.cross(tv1 - tv0, tv2 - tv0)
    fn_len = np.linalg.norm(fnorm, axis=1, keepdims=True)
    fnorm = fnorm / np.maximum(fn_len, 1e-12)

    if use_qpos:
        qpos = np.round(pos_l * 1e6).astype(np.int64)
        _, inv = np.unique(qpos, axis=0, return_inverse=True)
    else:
        _, inv = np.unique(pos_l, axis=0, return_inverse=True)

    u_raw = np.concatenate([idx_l[:, 0], idx_l[:, 1], idx_l[:, 2]])
    v_raw = np.concatenate([idx_l[:, 1], idx_l[:, 2], idx_l[:, 0]])
    t_raw = np.tile(np.arange(M_f, dtype=np.int32), 3)
    qu_a = inv[u_raw]
    qv_a = inv[v_raw]
    nz_e = qu_a != qv_a
    if not np.any(nz_e):
        return
    u_raw, v_raw, t_raw = u_raw[nz_e], v_raw[nz_e], t_raw[nz_e]
    qu_a, qv_a = qu_a[nz_e], qv_a[nz_e]
    sw = qu_a > qv_a
    ek0 = np.where(sw, qv_a, qu_a)
    ek1 = np.where(sw, qu_a, qv_a)
    eu = np.where(sw, v_raw, u_raw)
    ev = np.where(sw, u_raw, v_raw)

    if int(inv.max()) < (1 << 31):
        k64 = (ek0.astype(np.uint64) << 32) | ek1.astype(np.uint64)
        ord_e = np.argsort(k64)
        ks = k64[ord_e]
        is_new = np.empty(len(ks), dtype=bool)
        is_new[0] = True
        is_new[1:] = ks[1:] != ks[:-1]
    else:
        ord_e = np.lexsort((ek1, ek0))
        e0s, e1s = ek0[ord_e], ek1[ord_e]
        is_new = np.empty(len(e0s), dtype=bool)
        is_new[0] = True
        is_new[1:] = (e0s[1:] != e0s[:-1]) | (e1s[1:] != e1s[:-1])
    eu_s = eu[ord_e]
    ev_s = ev[ord_e]
    t_s = t_raw[ord_e]
    g_st = np.flatnonzero(is_new)
    g_en = np.empty_like(g_st)
    g_en[:-1] = g_st[1:]
    g_en[-1] = len(eu_s)
    m2 = np.flatnonzero((g_en - g_st) == 2)
    if len(m2) == 0:
        return
    s2 = g_st[m2]
    u1, v1, t1 = eu_s[s2], ev_s[s2], t_s[s2]
    u2, v2, t2 = eu_s[s2 + 1], ev_s[s2 + 1], t_s[s2 + 1]
    em = 0.5 * (pos_l[u1] + pos_l[v1])
    yrel = (em[:, 1] - chin_y) / h_span
    ax_c = np.abs(em[:, 0] - x_mid)
    roi = (
        (yrel >= 0.07) & (yrel <= 0.23)
        & (ax_c >= 0.30 * face_hw) & (ax_c <= 0.72 * face_hw)
        & ((em[:, 2] * fwd_sign) > z_cheek_cut)
        & ((np.maximum(nrm_l[u1, 2] * fwd_sign, nrm_l[u2, 2] * fwd_sign) >= 0.45) | (np.maximum(nrm_l[v1, 2] * fwd_sign, nrm_l[v2, 2] * fwd_sign) >= 0.45))
    )
    if int(np.sum(roi)) < 6:
        return
    u1, v1, t1 = u1[roi], v1[roi], t1[roi]
    u2, v2, t2 = u2[roi], v2[roi], t2[roi]
    dt_arr = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fnorm[t1], fnorm[t2]), -1.0, 1.0)))
    sp_u = np.where(u1 == u2, 0.0, np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", nrm_l[u1], nrm_l[u2]), -1.0, 1.0))))
    sp_v = np.where(v1 == v2, 0.0, np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", nrm_l[v1], nrm_l[v2]), -1.0, 1.0))))
    cheek_sp_vals = np.concatenate([sp_u, sp_v])
    cheek_edge_sps = np.maximum(sp_u, sp_v)
    cheek_geom_dts = dt_arr[cheek_edge_sps <= 5.0]
    sp_max_cur = float(np.max(cheek_sp_vals))
    sp_p95_cur = float(np.percentile(cheek_sp_vals, 95))
    sp_edges_cur = int(np.sum(cheek_edge_sps > 42.0))
    stats["face_cheek_split_max_deg"] = max(stats["face_cheek_split_max_deg"], sp_max_cur)
    stats["face_cheek_split_p95_deg"] = max(stats["face_cheek_split_p95_deg"], sp_p95_cur)
    stats["face_cheek_split_edges"] = max(stats["face_cheek_split_edges"], sp_edges_cur)
    dt_max_cur = 0.0
    kink_cur = 0
    if len(cheek_geom_dts) > 0:
        dt_p95_cur = float(np.percentile(cheek_geom_dts, 95))
        dt_max_cur = float(np.max(cheek_geom_dts))
        kink_cur = int(np.sum(cheek_geom_dts > 70.0))
        stats["face_cheek_geom_dt_p95_deg"] = max(stats["face_cheek_geom_dt_p95_deg"], dt_p95_cur)
        stats["face_cheek_geom_dt_max_deg"] = max(stats["face_cheek_geom_dt_max_deg"], dt_max_cur)
        stats["face_cheek_kink_edges"] = max(stats["face_cheek_kink_edges"], kink_cur)
    stats["face_cheek_norm_max_deg"] = max(
        stats["face_cheek_norm_max_deg"],
        sp_max_cur,
        dt_max_cur if kink_cur >= 4 else 0.0,
    )
    stats["face_cheek_norm_p95_deg"] = max(stats["face_cheek_norm_p95_deg"], sp_p95_cur)
    stats["face_cheek_crease_edges"] = max(
        stats["face_cheek_crease_edges"],
        sp_edges_cur,
        kink_cur if kink_cur >= 4 else 0,
    )


def _audit_lash_proximity(lash_pts, face_skin_pts, face_skin_tris):
    """Measure min & median distance (mm) from lash meshes to facial skin."""
    if not (lash_pts and face_skin_pts):
        return None, None
    lp_all = np.vstack(lash_pts)
    lash_dists_mm = None
    if face_skin_tris:
        fv0 = np.vstack([t[0] for t in face_skin_tris])
        fv1 = np.vstack([t[1] for t in face_skin_tris])
        fv2 = np.vstack([t[2] for t in face_skin_tris])
        ftmin = np.minimum(np.minimum(fv0, fv1), fv2)
        ftmax = np.maximum(np.maximum(fv0, fv1), fv2)
        lmin = lp_all.min(axis=0) - 0.020
        lmax = lp_all.max(axis=0) + 0.020
        f_mask = np.all((ftmax >= lmin[None, :]) & (ftmin <= lmax[None, :]), axis=1)
        if np.any(f_mask):
            lash_dists_mm = point_to_tris_min_mm(lp_all, fv0[f_mask], fv1[f_mask], fv2[f_mask])
    if lash_dists_mm is None:
        fp_all = np.vstack(face_skin_pts)
        if _HAS_SCIPY_KDTREE and _cKDTree is not None:
            dists_l, _ = _cKDTree(fp_all).query(lp_all, k=1)
            lash_dists_mm = np.asarray(dists_l, dtype=np.float64) * 1000.0
        else:
            min_d2 = np.full(len(lp_all), np.inf, dtype=np.float64)
            for st_l in range(0, len(lp_all), 128):
                cl = lp_all[st_l:st_l + 128]
                best_c = np.full(len(cl), np.inf, dtype=np.float64)
                for st_f in range(0, len(fp_all), 4096):
                    cf = fp_all[st_f:st_f + 4096]
                    d2 = np.sum((cl[:, None, :] - cf[None, :, :]) ** 2, axis=2).min(axis=1)
                    best_c = np.minimum(best_c, d2)
                min_d2[st_l:st_l + 128] = best_c
            lash_dists_mm = np.sqrt(min_d2) * 1000.0
    return round(float(lash_dists_mm.min()), 2), round(float(np.median(lash_dists_mm)), 2)


def _audit_neck_seam(face_skin_meshes_raw, body_skin_meshes_raw, face_skin_pts):
    """Audit Face <-> Body open neck seam loop match (connected 1-manifold boundary loops)."""
    face_loops = extract_open_boundary_loops(face_skin_meshes_raw)
    body_loops = extract_open_boundary_loops(body_skin_meshes_raw)
    if not (face_loops and body_loops and face_skin_pts):
        return None, None
    all_f_y = np.concatenate([fp[:, 1] for fp in face_skin_pts])
    f_ymin = float(all_f_y.min())
    f_h = max(0.05, float(all_f_y.max()) - f_ymin)
    neck_cands = [lp for lp in face_loops if float(np.median(lp[:, 1])) <= f_ymin + 0.30 * f_h]
    if not neck_cands:
        return None, None
    f_neck = min(neck_cands, key=lambda lp: float(np.median(lp[:, 1])))
    f_ctr = f_neck.mean(axis=0)
    f_rad = float(np.max(np.hypot(f_neck[:, 0] - f_ctr[0], f_neck[:, 2] - f_ctr[2])))
    best_b_loop = None
    best_b_dist = 1e9
    for blp in body_loops:
        b_ctr = blp.mean(axis=0)
        c_dist = float(np.linalg.norm(b_ctr - f_ctr))
        if c_dist <= max(0.14, f_rad * 3.0) and c_dist < best_b_dist:
            best_b_dist = c_dist
            best_b_loop = blp
    if best_b_loop is None:
        return None, None
    if _HAS_SCIPY_KDTREE and _cKDTree is not None:
        d_fb, _ = _cKDTree(best_b_loop).query(f_neck, k=1)
        d_bf, _ = _cKDTree(f_neck).query(best_b_loop, k=1)
        d_both = np.concatenate([d_fb, d_bf]) * 1000.0
    else:
        d2_mat = np.sum((f_neck[:, None, :] - best_b_loop[None, :, :]) ** 2, axis=2)
        d_both = np.sqrt(np.concatenate([d2_mat.min(axis=1), d2_mat.min(axis=0)])) * 1000.0
    return round(float(d_both.max()), 3), round(float(np.percentile(d_both, 95)), 3)


def _convex_hull_area_2d(pts_xy):
    """Pure-NumPy 2D Monotone Chain convex hull area (no scipy required)."""
    if len(pts_xy) < 3:
        return 0.0
    # Deduplicate & sort lexicographically by (x, y)
    pts = np.unique(np.round(pts_xy, 7), axis=0)
    if len(pts) < 3:
        return 0.0

    def _cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        return 0.0
    x = hull[:, 0]
    y = hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _audit_body_bust_roundness(body_skin_meshes_raw, height_m, fwd_sign, has_separate_face=None, has_head_bone=None):
    """Audit bare-body anterior chest dome circularity to catch boxy/rectangular pyramid lumps.

    Calibrated to commercial high-poly bare bodies (Eve w_body_001 & Char01 o_upper_type04:
    L70 r_p95 ~ 1.02-1.04, r_max ~ 1.07-1.15, hull/box ~ 0.75-0.79; rectangular lump > 1.13 / 1.26 / 0.865).
    Skips flat/male/petite torsos with projection < 18 mm (scaled) or non-full-body meshes.
    """
    out = {
        "body_bust_proj_mm": None,
        "body_bust_l70_r_p95": None,
        "body_bust_l70_r_max": None,
        "body_bust_l70_fill": None,
        "body_bust_l85_fill": None,
        "body_bust_sternum_gap_mm": None,
    }
    if not body_skin_meshes_raw:
        return out
    all_pts = []
    for pos, _ in body_skin_meshes_raw:
        fin = np.all(np.isfinite(pos), axis=1)
        if np.any(fin):
            all_pts.append(pos[fin])
    if not all_pts:
        return out
    P = np.vstack(all_pts).astype(np.float64, copy=True)
    ymin, ymax = float(P[:, 1].min()), float(P[:, 1].max())
    body_h = ymax - ymin
    eff_h = max(0.5, float(height_m))
    s_h = eff_h / 1.60
    s_scale = min(1.0, s_h)
    if body_h < 0.90 * s_h:
        return out

    P[:, 2] *= fwd_sign
    x_mid = float(np.median(P[:, 0]))
    P[:, 0] -= x_mid

    # Detect geometrically whether P includes an integrated head (rather than comparing body_h to height_m,
    # which misclassifies Stage 3 headless body-only GLBs where body_h == height_m).
    if has_separate_face is True:
        includes_head = False
        neck_y = None
    else:
        neck_y = _detect_body_head_neck_y(P, ymin, body_h)
        includes_head = (neck_y is not None) or (has_head_bone is True)

    if includes_head:
        if neck_y is not None:
            y_lo = min(ymin + 0.65 * body_h, ymin + 0.77 * (neck_y - ymin))
            y_hi = min(ymin + 0.79 * body_h, neck_y - 0.02 * s_h)
        else:
            y_lo = ymin + 0.65 * body_h
            y_hi = ymin + 0.79 * body_h
    else:
        y_lo = ymin + 0.72 * body_h
        y_hi = ymin + 0.92 * body_h
    if y_hi <= y_lo:
        return out
    band_hw = 0.14 * eff_h
    band = P[(P[:, 1] > y_lo) & (P[:, 1] < y_hi) & (np.abs(P[:, 0]) < band_hw)]
    if len(band) < 80:
        return out
    z_med = float(np.median(band[:, 2]))

    proj_min_mm = 18.0 * s_scale
    proj_fail_mm = 20.0 * s_scale
    mid_tol = 0.001 * s_scale
    side_metrics = []
    l70_min_abs_xs = []
    sx_hi = (0.105 if includes_head else 0.115) * s_h
    for side in (1.0, -1.0):
        sx = band[:, 0] * side
        bx = band[(sx > 0.015 * s_h) & (sx < sx_hi)]
        if len(bx) < 16:
            continue
        apex = bx[int(np.argmax(bx[:, 2]))]
        ax_s = float(apex[0] * side)
        ay = float(apex[1])
        az = float(apex[2])

        up = P[
            (np.abs(P[:, 0] * side - ax_s) < 0.025 * s_h)
            & (P[:, 1] > ay + 0.060 * s_h)
            & (P[:, 1] < ay + 0.095 * s_h)
            & (P[:, 2] > z_med - 0.020 * s_h)
        ]
        lo = P[
            (np.abs(P[:, 0] * side - ax_s) < 0.025 * s_h)
            & (P[:, 1] > ay - 0.085 * s_h)
            & (P[:, 1] < ay - 0.052 * s_h)
            & (P[:, 2] > z_med - 0.020 * s_h)
        ]
        if len(up) < 3 or len(lo) < 3:
            continue
        z_base = 0.5 * (float(np.percentile(up[:, 2], 70)) + float(np.percentile(lo[:, 2], 70)))
        proj_m = az - z_base
        proj_mm = proj_m * 1000.0
        if proj_mm < proj_min_mm:
            continue

        def _level_stats(frac):
            zc = z_base + frac * proj_m
            pts = P[
                (P[:, 0] * side >= -mid_tol)
                & (P[:, 0] * side < ax_s + 0.065 * s_h)
                & (np.abs(P[:, 1] - ay) < 0.065 * s_h)
                & (P[:, 2] >= zc)
            ]
            if len(pts) < 8:
                return None
            xs = pts[:, 0] * side
            ys = pts[:, 1]
            hx = 0.5 * float(xs.max() - xs.min())
            hy = 0.5 * float(ys.max() - ys.min())
            if hx < 0.009 * s_h or hy < 0.009 * s_h:
                return None
            cx = 0.5 * float(xs.min() + xs.max())
            cy = 0.5 * float(ys.min() + ys.max())
            rn = np.hypot((xs - cx) / hx, (ys - cy) / hy)
            area = _convex_hull_area_2d(np.column_stack([xs, ys]))
            fill = area / max(1e-9, (2.0 * hx) * (2.0 * hy))
            return float(np.percentile(rn, 95)), float(rn.max()), float(fill), float(xs.min())

        st70 = _level_stats(0.70)
        st85 = _level_stats(0.85)
        if st70 is None or st85 is None:
            continue
        r95_70, rmax_70, fill_70, min_x_70 = st70
        _, _, fill_85, _ = st85
        side_metrics.append((proj_mm, r95_70, rmax_70, fill_70, fill_85))
        l70_min_abs_xs.append(min_x_70)

    if not side_metrics:
        return out

    def _side_severity(m):
        p_mm, r95, rmax, _f70, f85 = m
        p_r = round(p_mm, 1)
        r95_r = round(r95, 3)
        rmax_r = round(rmax, 3)
        f85_r = round(f85, 3)
        is_boxy_fail = (r95_r > 1.13 and rmax_r > 1.26) or (f85_r > 0.865 and r95_r > 1.11)
        is_boxy_warn = (r95_r > 1.09) or (f85_r > 0.845)
        gate_fail = 1 if (p_r >= proj_fail_mm and is_boxy_fail) else 0
        gate_warn = 1 if (p_r >= proj_fail_mm and is_boxy_warn) else 0
        return (gate_fail, gate_warn, 1 if p_r >= proj_fail_mm else 0, 1 if is_boxy_fail else 0, r95, f85, p_mm)

    worst = max(side_metrics, key=_side_severity)
    out["body_bust_proj_mm"] = round(worst[0], 1)
    out["body_bust_l70_r_p95"] = round(worst[1], 3)
    out["body_bust_l70_r_max"] = round(worst[2], 3)
    out["body_bust_l70_fill"] = round(worst[3], 3)
    out["body_bust_l85_fill"] = round(worst[4], 3)
    if len(l70_min_abs_xs) == 2:
        out["body_bust_sternum_gap_mm"] = round(max(0.0, l70_min_abs_xs[0] + l70_min_abs_xs[1]) * 1000.0, 1)
    return out


def audit_world_geometry(world_prims, height_m, global_min, fwd_sign, has_head_bone=None):
    """Run Pass 2 non-hair geometry heuristics scaled proportionally to model world height."""
    sole_y_limit = global_min[1] + 0.085 * max(0.5, height_m)
    shoe_z_min, shoe_z_max = 1e9, -1e9
    detached_trims = []
    garment_cliff_spikes = []
    face_stats = {
        "face_jaw_pinch_mm": 0.0,
        "face_cheek_norm_max_deg": 0.0,
        "face_cheek_norm_p95_deg": 0.0,
        "face_cheek_crease_edges": 0,
        "face_cheek_split_max_deg": 0.0,
        "face_cheek_split_p95_deg": 0.0,
        "face_cheek_split_edges": 0,
        "face_cheek_geom_dt_p95_deg": 0.0,
        "face_cheek_geom_dt_max_deg": 0.0,
        "face_cheek_kink_edges": 0,
    }
    lash_pts = []
    face_skin_pts = []
    sep_face_skin_pts = []
    face_skin_tris = []
    face_skin_meshes_raw = []
    body_skin_meshes_raw = []

    for wp in world_prims:
        mname = wp["mname"]
        mat_name = wp["mat_name"]
        pos = wp["pos"]
        nrm = wp["nrm"]
        idx = wp["idx"]
        is_out = wp["is_out"]
        if len(pos) == 0:
            continue

        m_tokens = set(tokenize_name(mname))
        is_foot = is_footwear_mesh_name(mname)
        is_body_foot = wp["m_is_body"] or ("foot" in m_tokens or "feet" in m_tokens)

        if (is_foot or is_body_foot) and not is_out:
            fin_p = np.all(np.isfinite(pos), axis=1)
            low_pts = pos[fin_p & (pos[:, 1] < sole_y_limit)]
            if len(low_pts) > 0:
                shoe_z_min = min(shoe_z_min, float(low_pts[:, 2].min()))
                shoe_z_max = max(shoe_z_max, float(low_pts[:, 2].max()))

        if len(idx) == 0:
            continue

        if is_foot and not is_out and len(pos) < 60000 and np.all(np.isfinite(pos)):
            _audit_footwear_trims(mname, pos, idx, detached_trims)

        if not (
            is_face_mesh_name(mname)
            or wp["m_is_body"]
            or is_foot
            or is_animal_ear_name(mname)
            or is_lash_mesh_name(mname)
            or is_hair_cuff_anchor_name(mname)
            or is_hair_base_mesh_name(mname)
            or is_hair_base_mesh_name(mat_name)
            or is_hair_dynamic_mesh_name(mname)
            or (m_tokens & _CLIFF_SPIKE_EXCLUDE_TOKENS)
        ):
            _audit_garment_cliff_spikes(mname, pos, idx, garment_cliff_spikes)

        if is_facial_skin_mesh_name(mname) and not is_out:
            mat_toks_f = set(tokenize_name(mat_name or ""))
            is_body_only_mat = wp["m_is_body"] and ("body" in mat_toks_f) and not (mat_toks_f & {"face", "head"})
            if not (mat_toks_f & _NON_SKIN_MAT_EXCLUDE) and not is_body_only_mat:
                if nrm is not None:
                    _audit_face_jaw_and_cheek(pos, nrm, idx, fwd_sign, face_stats)
                fin_fs = np.all(np.isfinite(pos), axis=1)
                if np.any(fin_fs):
                    face_skin_pts.append(pos[fin_fs])
                    if not wp["m_is_body"]:
                        sep_face_skin_pts.append(pos[fin_fs])
                    if len(idx) > 0 and np.all(fin_fs):
                        face_skin_tris.append((pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]))
                        if not wp["m_is_body"]:
                            face_skin_meshes_raw.append((pos, idx))
        if wp["m_is_body"] and not is_out and len(idx) > 0:
            mat_toks_b = set(tokenize_name(mat_name or ""))
            if not (mat_toks_b & _NON_SKIN_MAT_EXCLUDE):
                body_skin_meshes_raw.append((pos, idx))
        if is_lash_mesh_name(mname) and not is_out:
            fin_ls = np.all(np.isfinite(pos), axis=1)
            if np.any(fin_ls):
                lash_pts.append(pos[fin_ls])

    lash_face_min_mm, lash_face_median_mm = _audit_lash_proximity(lash_pts, face_skin_pts, face_skin_tris)
    neck_seam_max_mm, neck_seam_p95_mm = _audit_neck_seam(face_skin_meshes_raw, body_skin_meshes_raw, sep_face_skin_pts)
    bust_stats = _audit_body_bust_roundness(
        body_skin_meshes_raw, height_m, fwd_sign,
        has_separate_face=bool(face_skin_meshes_raw),
        has_head_bone=has_head_bone,
    )
    shoe_len_m = round(shoe_z_max - shoe_z_min, 4) if (shoe_z_max > shoe_z_min and math.isfinite(shoe_z_max - shoe_z_min)) else 0.0

    return {
        "shoe_len_m": shoe_len_m,
        "detached_trims": detached_trims,
        "garment_cliff_spikes": garment_cliff_spikes,
        "lash_face_min_mm": lash_face_min_mm,
        "lash_face_median_mm": lash_face_median_mm,
        "neck_seam_max_mm": neck_seam_max_mm,
        "neck_seam_p95_mm": neck_seam_p95_mm,
        **face_stats,
        **bust_stats,
    }
