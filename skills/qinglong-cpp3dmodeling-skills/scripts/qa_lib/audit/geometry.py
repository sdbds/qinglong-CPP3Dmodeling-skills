"""Pass 2 non-hair geometry audits: footwear trims, garment spikes, face jaw/cheek, lashes, and neck seam."""

import math

import numpy as np

from qa_lib.mesh_geom import (
    _HAS_SCIPY_KDTREE,
    _cKDTree,
    detect_body_head_neck_y,
    detect_face_chin_y,
    extract_open_boundary_loops,
    has_body_torso_stack,
    point_to_tris_min_mm,
    welded_mesh_components,
)

_detect_body_head_neck_y = detect_body_head_neck_y
from qa_lib.mesh_roles import (
    _NON_SKIN_MAT_EXCLUDE,
    is_animal_ear_name,
    is_face_jaw_subpart_only,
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


def _crop_head_submesh_with_mask(pos, nrm, idx, is_body_mesh=False):
    """Crop facial-skin primitives spanning > 0.45 m strictly above neck_y, also returning the vertex mask."""
    fin = np.all(np.isfinite(pos), axis=1)
    if int(np.sum(fin)) < 12:
        return pos, nrm, idx, None
    p_fin = pos[fin]
    ymin = float(p_fin[:, 1].min())
    ymax = float(p_fin[:, 1].max())
    raw_h = ymax - ymin
    if raw_h <= 0.45:
        return pos, nrm, idx, None
    neck_y = detect_body_head_neck_y(p_fin, ymin, raw_h)
    if neck_y is None:
        if not is_body_mesh and not has_body_torso_stack(p_fin, ymin, raw_h):
            return pos, nrm, idx, None
        neck_y = min(max(ymin + 0.78 * raw_h, ymax - 0.33), ymax - 0.28)
    keep_v = fin & (pos[:, 1] > neck_y)
    n_keep = int(np.sum(keep_v))
    if n_keep < 30:
        empty_mask = np.zeros(len(pos), dtype=bool)
        return pos[:0], (nrm[:0] if nrm is not None else None), idx[:0], empty_mask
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
    return pos_c, nrm_c, idx_c, keep_v


def _crop_head_submesh(pos, nrm, idx, is_body_mesh=False):
    """If a facial-skin primitive spans > 0.45 m (e.g. integrated Body_Head), crop vertices/faces strictly above neck_y."""
    pos_c, nrm_c, idx_c, _ = _crop_head_submesh_with_mask(pos, nrm, idx, is_body_mesh=is_body_mesh)
    return pos_c, nrm_c, idx_c


def _hull_concavity_1d_mm(pts_vu):
    """Max inward concavity (mm) of a 1D outer silhouette profile (v, u_outer) relative to its upper convex hull."""
    arr = np.asarray(pts_vu, dtype=np.float64)
    hull = []
    for vv, uv in arr:
        while len(hull) >= 2:
            y1, u1 = hull[-2]
            y2, u2 = hull[-1]
            if (y2 - y1) * (uv - u1) - (u2 - u1) * (vv - y1) >= 0.0:
                hull.pop()
            else:
                break
        hull.append((vv, uv))
    hy = np.array([h[0] for h in hull], dtype=np.float64)
    hu = np.array([h[1] for h in hull], dtype=np.float64)
    uh = np.interp(arr[:, 0], hy, hu)
    return float(np.max((uh - arr[:, 1]) * 1000.0))


def _measure_face_jaw_and_oblique_cheek(pos, nrm, fwd_sign, fixed_det_face=None):
    """Measure frontal lower-jaw pinch (mm) and 3D high-angle oblique cheek hollow (mm)."""
    if fixed_det_face is None:
        det_face = detect_face_chin_y(pos, nrm, fwd_sign=fwd_sign)
        if det_face is None:
            return None
        chin_y, head_top_y, h_span, face_hw, x_mid, z_min, z_span, z_jaw_cut, ant = det_face
    else:
        chin_y, head_top_y, h_span, face_hw, x_mid, z_min, z_span, z_jaw_cut, _ = fixed_det_face
        fin_m = np.all(np.isfinite(pos), axis=1) & np.all(np.isfinite(nrm), axis=1)
        if int(np.sum(fin_m)) < 12:
            return None
        p_m = pos[fin_m]
        n_m = nrm[fin_m]
        fs_m = 1.0 if float(fwd_sign) >= 0.0 else -1.0
        pz_m = p_m[:, 2] * fs_m
        nz_m = n_m[:, 2] * fs_m
        ant = p_m[(nz_m > 0.15) & (pz_m > z_jaw_cut)]
        if len(ant) < 12:
            ant = p_m[nz_m > 0.2]
        if len(ant) < 12:
            return None
        det_face = (chin_y, head_top_y, h_span, face_hw, x_mid, z_min, z_span, z_jaw_cut, ant)
    hw_eff = max(face_hw, 0.03)
    # Cap jaw-pinch scan at 0.27*h_span & within 0.88*face_hw so wide chibi ear rims don't false-trigger
    ant_jaw = ant[np.abs(ant[:, 0] - x_mid) <= 0.88 * hw_eff]
    ys = np.linspace(chin_y + h_span * 0.05, chin_y + h_span * 0.27, 10)
    band_tol = max(0.0018, 0.019 * h_span)
    jaw_pinch_mm = 0.0
    for side_sign in (1.0, -1.0):
        pts_yx = []
        for yc in ys:
            band = ant_jaw[np.abs(ant_jaw[:, 1] - yc) < band_tol]
            if len(band) > 0:
                pts_yx.append((yc, float(((band[:, 0] - x_mid) * side_sign).max())))
        if len(pts_yx) >= 5:
            jaw_pinch_mm = max(jaw_pinch_mm, _hull_concavity_1d_mm(pts_yx))

    # High-angle 3D oblique cheek hollow across 4 downward oblique views:
    # yaw_deg in (-45, -35, +35, +45) combined with pitch_deg = +35 deg (looking down from 35 deg above).
    oblique_hollow_mm = 0.0
    fin = np.all(np.isfinite(pos), axis=1) & np.all(np.isfinite(nrm), axis=1)
    if int(np.sum(fin)) >= 24:
        p = pos[fin]
        n = nrm[fin]
        fs = 1.0 if float(fwd_sign) >= 0.0 else -1.0
        px = p[:, 0] - x_mid
        py = p[:, 1] - chin_y
        pz_f = p[:, 2] * fs
        pz = pz_f - (z_min + 0.5 * z_span)
        nx, ny, nz = n[:, 0], n[:, 1], n[:, 2] * fs
        # Exclude inner mouth/oral cavity back-faces (nz <= 0.15 or behind z_jaw_cut) and extreme ear rims (> 0.88*hw_eff)
        base_ant = (
            (nz > 0.15)
            & (pz_f > z_jaw_cut)
            & (np.abs(px) <= 0.88 * hw_eff)
            & (py >= 0.02 * h_span)
            & (py <= 0.52 * h_span)
        )
        if int(np.sum(base_ant)) >= 24:
            px_b, py_b, pz_b = px[base_ant], py[base_ant], pz[base_ant]
            nx_b, ny_b, nz_b = nx[base_ant], ny[base_ant], nz[base_ant]
            y_rel_b = py_b / h_span
            # Smooth sagittal nose exclusion ramp across y_rel_b = 0.16..0.23 (avoids hard step at 0.19 while
            # excluding nose tip/wings out to 0.26*hw_eff, strictly medial to the 0.30*hw_eff cheek ROI)
            nose_t = np.clip((y_rel_b - 0.16) / (0.23 - 0.16), 0.0, 1.0)
            x_distal_min = (0.04 + (0.26 - 0.04) * nose_t) * hw_eff
            pitch_rad = math.radians(35.0)
            cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
            for yaw_deg in (-45.0, -35.0, 35.0, 45.0):
                # Camera at yaw_deg (>0 on +X side -> distal outer cheek silhouette is -X; <0 on -X -> distal is +X)
                distal_sign = -1.0 if yaw_deg > 0.0 else 1.0
                ca = math.cos(math.radians(abs(yaw_deg)))
                sa = math.sin(math.radians(abs(yaw_deg)))
                # Orthonormal 2D screen basis (u_horiz pointing outward toward distal cheek, v_vert pointing screen-up)
                ux, uz = distal_sign * ca, sa
                vx, vy, vz = distal_sign * sa * sp, cp, -ca * sp
                vcx, vcy, vcz = -distal_sign * sa * cp, sp, ca * cp

                x_distal = px_b * distal_sign
                n_dot_cam = nx_b * vcx + ny_b * vcy + nz_b * vcz
                m_view = (x_distal >= x_distal_min) & (n_dot_cam >= -0.15)
                if int(np.sum(m_view)) < 16:
                    continue
                u_scr = px_b[m_view] * ux + pz_b[m_view] * uz
                v_scr = px_b[m_view] * vx + py_b[m_view] * vy + pz_b[m_view] * vz
                yw_v = py_b[m_view]

                # Anchor 12 screen-v bands from lower jaw (0.06*h_span) up to sub-orbital/malar (0.42*h_span),
                # strictly below eye socket depressions so orbital cavities are not mistaken for sunken cheeks.
                in_cheek_y = (yw_v >= 0.06 * h_span) & (yw_v <= 0.42 * h_span)
                if int(np.sum(in_cheek_y)) < 12:
                    continue
                low_m = (yw_v >= 0.05 * h_span) & (yw_v <= 0.12 * h_span)
                high_m = (yw_v >= 0.36 * h_span) & (yw_v <= 0.43 * h_span)
                if np.any(low_m) and np.any(high_m):
                    u_low_top = float(np.percentile(u_scr[low_m], 85))
                    u_high_top = float(np.percentile(u_scr[high_m], 85))
                    v_lo = float(np.median(v_scr[low_m][u_scr[low_m] >= u_low_top]))
                    v_hi = float(np.median(v_scr[high_m][u_scr[high_m] >= u_high_top]))
                else:
                    v_lo = float(np.percentile(v_scr[in_cheek_y], 4))
                    v_hi = float(np.percentile(v_scr[in_cheek_y], 96))
                if v_hi - v_lo < 0.12 * h_span:
                    continue

                v_bands = np.linspace(v_lo, v_hi, 12)
                v_tol = max(0.0018, (v_hi - v_lo) / 15.0)
                sub_orb = yw_v <= 0.44 * h_span
                u_sub = u_scr[sub_orb]
                v_sub = v_scr[sub_orb]
                pts_vu = []
                for vc in v_bands:
                    bm = np.abs(v_sub - vc) < v_tol
                    if np.any(bm):
                        pts_vu.append((float(vc), float(u_sub[bm].max())))
                if len(pts_vu) >= 6:
                    oblique_hollow_mm = max(oblique_hollow_mm, _hull_concavity_1d_mm(pts_vu))

    return jaw_pinch_mm, oblique_hollow_mm, det_face


def _collect_smile_speech_morph_candidates(expr_deltas, n_verts):
    """Extract valid world-space position deltas (shape (n_verts, 3)) for smile (EA_happy*) and speech (EA_aa) morphs."""
    if not isinstance(expr_deltas, dict) or not expr_deltas or n_verts <= 0:
        return []
    valid = {}
    for k, arr in expr_deltas.items():
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if a.shape == (n_verts, 3) and np.all(np.isfinite(a)) and float(np.max(np.abs(a))) >= 1e-7:
            valid[str(k)] = a
    if not valid:
        return []
    cands = []
    for k in ("EA_happy", "happy", "EA_happy_mouth", "EA_aa", "aa"):
        if k in valid:
            cands.append(valid[k])
    if "EA_happy_mouth" in valid and "EA_happy_eye" in valid:
        comb = valid["EA_happy_mouth"] + valid["EA_happy_eye"]
        if "EA_brow_happy" in valid:
            comb = comb + valid["EA_brow_happy"]
        cands.append(comb)
    return cands


def _recompute_morphed_normals(pos_rest, nrm_rest, pos_morphed, idx):
    """Recompute welded morphed vertex normals while preserving authored rest normal orientation on unmoved regions."""
    if nrm_rest is None or idx is None or len(idx) == 0 or len(pos_rest) < 3:
        return nrm_rest
    in_b = np.all((idx >= 0) & (idx < len(pos_rest)), axis=1)
    ia = idx[in_b]
    if len(ia) == 0:
        return nrm_rest
    fin_v = (
        np.all(np.isfinite(pos_rest), axis=1)
        & np.all(np.isfinite(pos_morphed), axis=1)
        & np.all(np.isfinite(nrm_rest), axis=1)
    )
    ia = ia[fin_v[ia[:, 0]] & fin_v[ia[:, 1]] & fin_v[ia[:, 2]]]
    if len(ia) == 0:
        return nrm_rest

    fn_r = np.cross(pos_rest[ia[:, 1]] - pos_rest[ia[:, 0]], pos_rest[ia[:, 2]] - pos_rest[ia[:, 0]])
    nr_sum = nrm_rest[ia[:, 0]] + nrm_rest[ia[:, 1]] + nrm_rest[ia[:, 2]]
    tri_sign = np.where(np.einsum("ij,ij->i", fn_r, nr_sum) < 0.0, -1.0, 1.0)[:, None]
    fn_r = fn_r * tri_sign
    fn_m = np.cross(pos_morphed[ia[:, 1]] - pos_morphed[ia[:, 0]], pos_morphed[ia[:, 2]] - pos_morphed[ia[:, 0]]) * tri_sign

    p_fin = pos_rest[fin_v]
    if len(p_fin) > 0 and float(np.max(np.abs(p_fin))) < 1e12:
        q = np.zeros((len(pos_rest), 3), dtype=np.int64)
        q[fin_v] = np.round(p_fin * 1e6).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
    else:
        inv = np.arange(len(pos_rest), dtype=np.int64)
    nw = int(inv.max()) + 1
    acc_r = np.zeros((nw, 3), dtype=np.float64)
    acc_m = np.zeros((nw, 3), dtype=np.float64)
    for corner in range(3):
        wi = inv[ia[:, corner]]
        np.add.at(acc_r, wi, fn_r)
        np.add.at(acc_m, wi, fn_m)
    vn_r = acc_r[inv]
    vn_m = acc_m[inv]
    len_r = np.linalg.norm(vn_r, axis=1, keepdims=True)
    len_m = np.linalg.norm(vn_m, axis=1, keepdims=True)
    valid = (len_r[:, 0] > 1e-12) & (len_m[:, 0] > 1e-12) & fin_v
    if not np.any(valid):
        return nrm_rest

    out = nrm_rest.copy()
    a = vn_r[valid] / len_r[valid]
    b = vn_m[valid] / len_m[valid]
    v = nrm_rest[valid]
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    c = np.einsum("ij,ij->i", a, b)
    k = np.cross(a, b)
    k_dot_v = np.einsum("ij,ij->i", k, v)
    safe = c > -0.9999
    denom = np.where(safe, 1.0 + c, 1.0)
    rot_v = c[:, None] * v + np.cross(k, v) + (k_dot_v / denom)[:, None] * k
    rot_v = np.where(safe[:, None], rot_v, b)
    out[valid] = rot_v / np.maximum(np.linalg.norm(rot_v, axis=1, keepdims=True), 1e-12)
    return out


def _audit_face_jaw_and_cheek(pos, nrm, idx, fwd_sign, stats, expr_deltas=None, is_body_mesh=False):
    """Audit lower-cheek/jaw concave pinch, 3D oblique cheek hollow, expression collapse, and cheek normal continuity."""
    orig_n = len(pos)
    pos, nrm, idx, keep_v = _crop_head_submesh_with_mask(pos, nrm, idx, is_body_mesh=is_body_mesh)
    meas = _measure_face_jaw_and_oblique_cheek(pos, nrm, fwd_sign)
    if meas is None:
        return
    base_jaw_mm, base_oblique_mm, det_face = meas
    chin_y, head_top_y, h_span, face_hw, x_mid, z_min, z_span, z_jaw_cut, ant = det_face
    stats["face_jaw_pinch_mm"] = max(stats.get("face_jaw_pinch_mm", 0.0), base_jaw_mm)
    stats["face_oblique_cheek_hollow_mm"] = max(stats.get("face_oblique_cheek_hollow_mm", 0.0), base_oblique_mm)

    for delta_full in _collect_smile_speech_morph_candidates(expr_deltas, orig_n):
        delta_c = delta_full[keep_v] if keep_v is not None else delta_full
        if len(delta_c) != len(pos) or len(pos) < 30:
            continue
        pos_m = pos + delta_c
        nrm_m = _recompute_morphed_normals(pos, nrm, pos_m, idx)
        expr_meas = _measure_face_jaw_and_oblique_cheek(pos_m, nrm_m, fwd_sign, fixed_det_face=det_face)
        if expr_meas is None:
            continue
        expr_jaw_mm, expr_oblique_mm, _ = expr_meas
        worsen_mm = max(0.0, expr_oblique_mm - base_oblique_mm, expr_jaw_mm - base_jaw_mm)
        stats["face_expr_cheek_hollow_delta_mm"] = max(
            stats.get("face_expr_cheek_hollow_delta_mm", 0.0),
            worsen_mm,
        )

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
        "face_oblique_cheek_hollow_mm": 0.0,
        "face_expr_cheek_hollow_delta_mm": 0.0,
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
    face_jaw_groups = {}
    face_jaw_excluded_groups = {}
    body_jaw_fallback_groups = {}
    body_jaw_excluded_groups = {}

    def _mesh_group_key(wp_item):
        if "inst_id" in wp_item and wp_item["inst_id"] is not None:
            return ("inst", wp_item["inst_id"])
        if "mi" in wp_item and wp_item["mi"] is not None:
            return ("mi", wp_item["mi"])
        return ("mname", wp_item["mname"])

    def _collect_wp_expr_deltas(wp_item):
        wp_expr = {}
        for dkey in ("blink_deltas", "expr_deltas", "morph_deltas", "face_morph_deltas"):
            sub_d = wp_item.get(dkey)
            if isinstance(sub_d, dict):
                wp_expr.update(sub_d)
        return wp_expr

    def _merge_prim_group(items):
        if len(items) == 1:
            it = items[0]
            return it["pos"], it["nrm"], it["idx"], (it["expr_deltas"] or None), it["is_body"]
        m_pos = np.vstack([it["pos"] for it in items])
        m_nrm = np.vstack([it["nrm"] for it in items])
        idx_parts = []
        v_off = 0
        all_dkeys = set()
        for it in items:
            idx_parts.append(it["idx"] + v_off)
            v_off += len(it["pos"])
            all_dkeys.update(it["expr_deltas"].keys())
        m_idx = np.vstack(idx_parts)
        m_deltas = {}
        for dk in all_dkeys:
            d_parts = []
            any_nz = False
            for it in items:
                arr = it["expr_deltas"].get(dk)
                if arr is not None and arr.shape == it["pos"].shape:
                    d_parts.append(arr)
                    any_nz = True
                else:
                    d_parts.append(np.zeros_like(it["pos"]))
            if any_nz:
                m_deltas[dk] = np.vstack(d_parts)
        return m_pos, m_nrm, m_idx, (m_deltas or None), any(it["is_body"] for it in items)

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

        mat_toks = set(tokenize_name(mat_name or ""))
        is_face_mesh = is_facial_skin_mesh_name(mname)
        is_body_face_mat = (
            bool(wp["m_is_body"])
            and (not is_face_mesh)
            and bool(mat_toks & {"face", "head"})
            and not (mat_toks & _NON_SKIN_MAT_EXCLUDE)
        )
        if (is_face_mesh or is_body_face_mat) and not is_out:
            is_body_only_mat = wp["m_is_body"] and ("body" in mat_toks) and not (mat_toks & {"face", "head"})
            is_decal_sub = bool((m_tokens | mat_toks) & {"blush", "decal", "decals", "sticker", "stickers"})
            if not (mat_toks & _NON_SKIN_MAT_EXCLUDE) and not is_body_only_mat and not is_decal_sub:
                if nrm is not None:
                    gkey = _mesh_group_key(wp)
                    prim_entry = {
                        "pos": pos,
                        "nrm": nrm,
                        "idx": idx,
                        "expr_deltas": _collect_wp_expr_deltas(wp),
                        "is_body": bool(wp["m_is_body"]),
                    }
                    if not is_face_jaw_subpart_only(mname if is_face_mesh else "", mat_name):
                        face_jaw_groups.setdefault(gkey, []).append(prim_entry)
                    else:
                        face_jaw_excluded_groups.setdefault(gkey, []).append(prim_entry)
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
            if not (mat_toks & _NON_SKIN_MAT_EXCLUDE):
                if not is_body_face_mat:
                    body_skin_meshes_raw.append((pos, idx))
                is_body_decal = bool((m_tokens | mat_toks) & {"blush", "decal", "decals", "sticker", "stickers"})
                if nrm is not None and not is_body_decal:
                    gkey = _mesh_group_key(wp)
                    prim_entry_b = {
                        "pos": pos,
                        "nrm": nrm,
                        "idx": idx,
                        "expr_deltas": _collect_wp_expr_deltas(wp),
                        "is_body": True,
                    }
                    if not is_face_jaw_subpart_only("", mat_name):
                        body_jaw_fallback_groups.setdefault(gkey, []).append(prim_entry_b)
                    else:
                        body_jaw_excluded_groups.setdefault(gkey, []).append(prim_entry_b)
        if is_lash_mesh_name(mname) and not is_out:
            fin_ls = np.all(np.isfinite(pos), axis=1)
            if np.any(fin_ls):
                lash_pts.append(pos[fin_ls])

    for gkey, fb_grp in face_jaw_excluded_groups.items():
        if gkey not in face_jaw_groups:
            face_jaw_groups[gkey] = fb_grp
    for gkey, fb_grp in body_jaw_excluded_groups.items():
        if gkey not in body_jaw_fallback_groups:
            body_jaw_fallback_groups[gkey] = fb_grp

    for grp in face_jaw_groups.values():
        g_pos, g_nrm, g_idx, g_deltas, g_is_body = _merge_prim_group(grp)
        _audit_face_jaw_and_cheek(
            g_pos, g_nrm, g_idx, fwd_sign, face_stats,
            expr_deltas=g_deltas, is_body_mesh=g_is_body,
        )

    if not face_jaw_groups and not sep_face_skin_pts and body_jaw_fallback_groups:
        for grp in body_jaw_fallback_groups.values():
            g_pos, g_nrm, g_idx, g_deltas, _ = _merge_prim_group(grp)
            fin_b = np.all(np.isfinite(g_pos), axis=1)
            if int(np.sum(fin_b)) < 30:
                continue
            p_fb = g_pos[fin_b]
            ymin_b, ymax_b = float(p_fb[:, 1].min()), float(p_fb[:, 1].max())
            raw_h_b = ymax_b - ymin_b
            if raw_h_b <= 0.45:
                continue
            neck_y_b = detect_body_head_neck_y(p_fb, ymin_b, raw_h_b)
            extends_to_top = (
                has_head_bone is True
                and height_m > 0.45
                and ymax_b >= float(global_min[1]) + 0.92 * float(height_m)
            )
            if neck_y_b is not None or extends_to_top:
                _audit_face_jaw_and_cheek(
                    g_pos, g_nrm, g_idx, fwd_sign, face_stats,
                    expr_deltas=g_deltas, is_body_mesh=True,
                )
                if not face_skin_pts:
                    pos_hc, _, idx_hc = _crop_head_submesh(g_pos, g_nrm, g_idx, is_body_mesh=True)
                    if len(pos_hc) > 0 and np.all(np.isfinite(pos_hc)):
                        face_skin_pts.append(pos_hc)
                        if len(idx_hc) > 0:
                            face_skin_tris.append((pos_hc[idx_hc[:, 0]], pos_hc[idx_hc[:, 1]], pos_hc[idx_hc[:, 2]]))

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
