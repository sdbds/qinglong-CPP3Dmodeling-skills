"""Anatomical loop-flow & joint ring analyzers for face and body topology gates (T3 & T5)."""

from collections import defaultdict
import math

import numpy as np

from ..mesh_geom import detect_anterior_chin_y


def analyze_face_topology(wpos, qedges, forward_sign=1.0):
    """Evaluate anatomical jawline & nasolabial/mask loop alignment on anterior face skin."""
    if len(qedges) == 0 or len(wpos) < 120:
        return {}
    p = wpos.copy()
    p[:, 0] *= forward_sign
    p[:, 2] *= forward_sign
    p[:, 0] -= float(np.median(p[:, 0]))

    det = detect_anterior_chin_y(p)
    if det is None:
        return {}
    chin_y, top_y, half_w, z0, z_depth, _ = det
    h_span = max(1e-3, top_y - chin_y)

    p0, p1 = p[qedges[:, 0]], p[qedges[:, 1]]
    em = 0.5 * (p0 + p1)
    dv = p1 - p0
    dlen = np.linalg.norm(dv, axis=1)
    dv_u = dv / np.maximum(dlen[:, None], 1e-12)
    yrel = (em[:, 1] - chin_y) / h_span
    ax = np.abs(em[:, 0])

    # 1. Nasolabial / mid-cheek oblique redirect flow: yRel [0.14..0.34], |x| [0.16..0.58]*hw
    nl_mask = (
        (yrel >= 0.14) & (yrel <= 0.34)
        & (ax >= 0.16 * half_w) & (ax <= 0.58 * half_w)
        & (em[:, 2] > z0 + 0.22 * z_depth)
    )
    nl_oblique = None
    if int(np.sum(nl_mask)) >= 12:
        xy = dv_u[nl_mask, :2]
        xyn = np.linalg.norm(xy, axis=1, keepdims=True)
        vld = xyn[:, 0] > 0.35
        if int(np.sum(vld)) >= 10:
            xyu = xy[vld] / xyn[vld]
            ang_from_vert = np.degrees(np.arccos(np.clip(np.abs(xyu[:, 1]), 0.0, 1.0)))
            nl_oblique = round(float(np.mean((ang_from_vert >= 18.0) & (ang_from_vert <= 68.0))), 3)

    # 2. Jawline contour loop alignment: yRel [0.02..0.24], |x| [0.18..0.90]*hw
    jaw_mask = (yrel >= 0.02) & (yrel <= 0.24) & (ax >= 0.18 * half_w) & (ax <= 0.90 * half_w) & (em[:, 2] > z0)
    jaw_align = None
    if int(np.sum(jaw_mask)) >= 12:
        jxy = dv_u[jaw_mask, :2]
        jsx = np.sign(em[jaw_mask, 0])
        jn = np.linalg.norm(jxy, axis=1, keepdims=True)
        vld = jn[:, 0] > 0.35
        if int(np.sum(vld)) >= 10:
            jxyu = jxy[vld] / jn[vld]
            sx = jsx[vld]
            flip = (jxyu[:, 0] * sx) < 0
            jxyu[flip] *= -1.0
            ang_h = np.degrees(np.arctan2(jxyu[:, 1], np.abs(jxyu[:, 0])))
            jaw_align = round(float(np.mean((ang_h >= 15.0) & (ang_h <= 65.0))), 3)

    # 3. Crown dome pole check (upper 15% of head height)
    deg = np.bincount(qedges.ravel(), minlength=len(p))
    crown_mask = (p[:, 1] - chin_y) / h_span >= 0.85
    crown_max_deg = int(deg[crown_mask].max()) if np.any(crown_mask) else int(deg.max())

    return {
        "crown_max_quad_deg": crown_max_deg,
        "nasolabial_oblique": nl_oblique,
        "jawline_align": jaw_align,
    }


def count_cross_section_rings(pts_1d, lo, hi, min_sep_m=0.0045):
    """Count distinct axial ring clusters along a limb axis inside [lo, hi]."""
    vals = np.sort(pts_1d[(pts_1d >= lo) & (pts_1d <= hi)])
    if len(vals) < 6:
        return 0
    last_anchor = vals[0]
    count_in_cluster = 1
    valid_rings = 0
    for v in vals[1:]:
        if v - last_anchor >= min_sep_m:
            if count_in_cluster >= 4:
                valid_rings += 1
            last_anchor = v
            count_in_cluster = 1
        else:
            count_in_cluster += 1
    if count_in_cluster >= 4:
        valid_rings += 1
    return valid_rings


def _count_topological_joint_rings(p, qedges, center, axis, s_lo, s_hi, max_r, h_ratio=1.0, vert_mask=None):
    """Count circumferential ring loops on qedges inside a cylindrical band around a limb joint."""
    d = p - center[None, :]
    s_ax = d @ axis
    r_perp = np.linalg.norm(d - s_ax[:, None] * axis[None, :], axis=1)
    band_v = (s_ax >= s_lo) & (s_ax <= s_hi) & (r_perp <= max_r)
    if vert_mask is not None:
        band_v = band_v & vert_mask
    if int(np.sum(band_v)) < 4:
        return 0

    if len(qedges) > 0:
        in_b = band_v[qedges[:, 0]] & band_v[qedges[:, 1]]
        be = qedges[in_b]
        if len(be) > 0:
            ev = p[be[:, 1]] - p[be[:, 0]]
            elen = np.linalg.norm(ev, axis=1)
            good_e = elen > 1e-8
            if np.any(good_e):
                be = be[good_e]
                ev_u = ev[good_e] / elen[good_e, None]

                ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                b1 = np.cross(axis, ref)
                b1 /= max(float(np.linalg.norm(b1)), 1e-12)
                b2 = np.cross(axis, b1)
                b2 /= max(float(np.linalg.norm(b2)), 1e-12)

                def _bbox_mid(pts):
                    u_p = pts @ b1
                    v_p = pts @ b2
                    s_p = pts @ axis
                    return (
                        0.5 * (float(u_p.min()) + float(u_p.max())) * b1
                        + 0.5 * (float(v_p.min()) + float(v_p.max())) * b2
                        + 0.5 * (float(s_p.min()) + float(s_p.max())) * axis
                    )

                s_mid = 0.5 * (s_lo + s_hi)
                core_v = band_v & (np.abs(s_ax - s_mid) <= 0.35 * max(1e-4, 0.5 * (s_hi - s_lo)))
                c_band = np.median(p[core_v], axis=0) if int(np.sum(core_v)) >= 8 else _bbox_mid(p[band_v])
                d_band = p[band_v] - c_band[None, :]
                band_rn = np.hypot(d_band @ b1, d_band @ b2)
                r_band = max(1e-6, float(np.percentile(band_rn, 95)))

                # Normalize elliptical cross-section axes (PCA) so 2:1 flat wrists/ankles pass tangent alignment cleanly
                d_pca = (p[core_v] - c_band[None, :]) if int(np.sum(core_v)) >= 8 else d_band
                q2 = np.column_stack([d_pca @ b1, d_pca @ b2])
                if len(q2) >= 4:
                    q2_max = float(np.max(np.abs(q2)))
                    q2_n = (q2 / q2_max) if q2_max > 1e6 else q2
                    cov2 = (q2_n.T @ q2_n) / max(1, len(q2_n) - 1)
                    if np.all(np.isfinite(cov2)):
                        _, evecs2 = np.linalg.eigh(cov2)
                        e1 = evecs2[0, 1] * b1 + evecs2[1, 1] * b2
                        e2 = evecs2[0, 0] * b1 + evecs2[1, 0] * b2
                        if float(np.dot(np.cross(e1, e2), axis)) < 0.0:
                            e2 = -e2
                    else:
                        e1, e2 = b1, b2
                else:
                    e1, e2 = b1, b2
                u_band = d_band @ e1
                v_band = d_band @ e2
                rx = max(1e-6, 0.5 * float(np.percentile(u_band, 95) - np.percentile(u_band, 5)))
                ry = max(1e-6, 0.5 * float(np.percentile(v_band, 95) - np.percentile(v_band, 5)))
                if rx > 4.0 * ry:
                    ry = rx / 4.0
                elif ry > 4.0 * rx:
                    rx = ry / 4.0
                r_geo = max(1e-6, math.sqrt(rx * ry))

                em = 0.5 * (p[be[:, 0]] + p[be[:, 1]])
                d_em = em - c_band[None, :]
                em_u = (d_em @ e1) / rx
                em_v = (d_em @ e2) / ry
                em_rn = np.hypot(em_u, em_v)
                valid_t = em_rn > 1e-6
                tu = np.divide(-em_v, em_rn, out=np.zeros_like(em_u), where=valid_t)
                tv = np.divide(em_u, em_rn, out=np.zeros_like(em_v), where=valid_t)
                du_e = (ev[good_e] @ e1) / rx
                dv_e = (ev[good_e] @ e2) / ry
                ds_e = (ev[good_e] @ axis) / r_geo
                en_norm = np.sqrt(du_e * du_e + dv_e * dv_e + ds_e * ds_e)
                cos_theta = np.where(
                    valid_t & (en_norm > 1e-12),
                    np.abs(du_e * tu + dv_e * tv) / np.maximum(en_norm, 1e-12),
                    0.0,
                )

                half_band = max(1e-4, 0.5 * (s_hi - s_lo))
                axial_jump = np.abs(s_ax[be[:, 1]] - s_ax[be[:, 0]])
                em_s = 0.5 * (s_ax[be[:, 0]] + s_ax[be[:, 1]])
                is_ax_e = (cos_theta < 0.45) & (axial_jump > 1e-4)
                near_ax_ds = axial_jump[is_ax_e & (np.abs(em_s - s_mid) <= 0.5 * half_band)]
                ax_ds = near_ax_ds if len(near_ax_ds) >= 4 else axial_jump[is_ax_e]
                est_spacing = float(np.percentile(ax_ds, 15)) if len(ax_ds) >= 4 else None
                base_max_ds = max(0.004 * h_ratio, 0.20 * half_band)
                max_ring_ds = (
                    min(base_max_ds, max(0.0028 * h_ratio, 0.55 * est_spacing))
                    if est_spacing is not None
                    else base_max_ds
                )
                e_perp = np.hypot(ev[good_e] @ e1, ev[good_e] @ e2)
                edge_ds_lim = np.minimum(base_max_ds, np.maximum(max_ring_ds, 0.28 * e_perp))
                circ_mask = valid_t & (cos_theta >= 0.72) & (axial_jump <= edge_ds_lim)
                circ = be[circ_mask]
                if len(circ) > 0:
                    circ_ds = axial_jump[circ_mask]
                    circ = circ[np.argsort(circ_ds, kind="mergesort")]
                    band_list = np.flatnonzero(band_v).tolist()
                    parent = {vi: vi for vi in band_list}
                    # Per-azimuth-sector axial spread guard prevents adjacent flex rings from merging into 1;
                    # 24 sectors (15 deg) with intra-sector tilt slack keep tilted high-poly rings intact.
                    n_sec = 24
                    d_v_all = p[band_list] - c_band[None, :]
                    th_v = np.arctan2((d_v_all @ e2) / ry, (d_v_all @ e1) / rx)
                    sec_ids = (np.floor(((th_v + math.pi) / (2.0 * math.pi)) * n_sec).astype(np.int32)) % n_sec
                    comp_sec = {
                        vi: {int(sec_ids[idx_l]): [float(s_ax[vi]), float(s_ax[vi])]}
                        for idx_l, vi in enumerate(band_list)
                    }
                    max_sector_chord = 2.0 * max(rx, ry) * math.sin(math.pi / n_sec)
                    if est_spacing is not None:
                        sector_ds_cap = min(0.80 * est_spacing, max(0.0018 * h_ratio, 0.65 * est_spacing))
                        sector_tol = min(0.80 * est_spacing, max(sector_ds_cap, 0.28 * max_sector_chord))
                    else:
                        sector_ds_cap = min(base_max_ds, 0.005 * h_ratio)
                        sector_tol = max(sector_ds_cap, min(base_max_ds, 0.25 * max_sector_chord))

                    def _find(x):
                        while parent[x] != x:
                            parent[x] = parent[parent[x]]
                            x = parent[x]
                        return x

                    seen_ce = set()
                    kept_ce = []
                    for u, v in circ.tolist():
                        ek = (u, v) if u < v else (v, u)
                        if ek in seen_ce:
                            continue
                        seen_ce.add(ek)
                        ru, rv = _find(u), _find(v)
                        if ru == rv:
                            kept_ce.append((u, v))
                            continue
                        su_map, sv_map = comp_sec[ru], comp_sec[rv]
                        if len(su_map) < len(sv_map):
                            ru, rv = rv, ru
                            su_map, sv_map = sv_map, su_map
                        conflict = False
                        for sc_k, (lo_b, hi_b) in sv_map.items():
                            if sc_k in su_map:
                                lo_a, hi_a = su_map[sc_k]
                                if (max(hi_a, hi_b) - min(lo_a, lo_b)) > sector_tol:
                                    conflict = True
                                    break
                        if conflict:
                            continue
                        parent[rv] = ru
                        for sc_k, (lo_b, hi_b) in sv_map.items():
                            if sc_k in su_map:
                                lo_a, hi_a = su_map[sc_k]
                                su_map[sc_k] = [min(lo_a, lo_b), max(hi_a, hi_b)]
                            else:
                                su_map[sc_k] = [lo_b, hi_b]
                        del comp_sec[rv]
                        kept_ce.append((u, v))
                    comps = defaultdict(list)
                    for vi in parent:
                        comps[_find(vi)].append(vi)
                    comp_edges = defaultdict(int)
                    for u, _ in kept_ce:
                        comp_edges[_find(u)] += 1

                    rings = 0
                    for root, comp_verts in comps.items():
                        if len(comp_verts) < 4:
                            continue
                        cp = p[comp_verts]
                        c_comp = _bbox_mid(cp)
                        d_shift = c_comp - c_band
                        shift_perp = float(np.linalg.norm(d_shift - (d_shift @ axis) * axis))
                        c_use = c_comp if shift_perp <= 0.35 * r_band else c_band
                        dc = cp - c_use[None, :]
                        v_perp = dc - (dc @ axis)[:, None] * axis[None, :]
                        rn = np.linalg.norm(v_perp, axis=1)
                        v_perp = v_perp[rn > 1e-8]
                        if len(v_perp) < 4:
                            continue
                        theta = np.sort(np.arctan2((v_perp @ e2) / ry, (v_perp @ e1) / rx))
                        gaps = np.diff(theta)
                        wrap_gap = (2.0 * math.pi) - float(theta[-1] - theta[0])
                        max_gap = max(float(gaps.max()), wrap_gap)
                        span = (2.0 * math.pi) - max_gap
                        if span >= 4.1888 or (comp_edges[root] >= len(comp_verts) and span >= math.pi):
                            rings += 1
                    return rings
        return 0

    return count_cross_section_rings(s_ax[band_v], s_lo, s_hi, min_sep_m=0.0045 * h_ratio)


def _estimate_torso_bands_via_edges(p, qedges, ymin, eff_bh):
    """Estimate torso/hip/mid/chest half-widths via thin horizontal slices (dy<=0.025*eff_bh) and ring-bridged X-intervals."""
    py_a = p[qedges[:, 0], 1]
    py_b = p[qedges[:, 1], 1]
    t_band = (np.maximum(py_a, py_b) >= ymin + 0.35 * eff_bh) & (np.minimum(py_a, py_b) <= ymin + 0.92 * eff_bh)
    qedges = qedges[t_band]
    if len(qedges) == 0:
        return None
    p0 = p[qedges[:, 0]]
    p1 = p[qedges[:, 1]]
    y_lo = np.minimum(p0[:, 1], p1[:, 1])
    y_hi = np.maximum(p0[:, 1], p1[:, 1])

    horiz = np.abs(p1[:, 1] - p0[:, 1]) <= 0.035 * eff_bh
    adj_h = defaultdict(list)
    for u, v in qedges[horiz].tolist():
        adj_h[u].append(v)
        adj_h[v].append(u)

    def _slice_hw(f0, f1, min_x, gap_min, xlim):
        y0 = ymin + f0 * eff_bh
        y1 = ymin + f1 * eff_bh
        m = (y_hi >= y0) & (y_lo <= y1) & ((np.abs(p0[:, 0]) < xlim) | (np.abs(p1[:, 0]) < xlim))
        ei = np.flatnonzero(m)
        if len(ei) == 0:
            return None
        q0 = p0[ei]
        q1 = p1[ei]
        dy = q1[:, 1] - q0[:, 1]
        t0 = np.zeros(len(q0), dtype=np.float64)
        t1 = np.ones(len(q0), dtype=np.float64)
        nz = np.abs(dy) > 1e-9
        ta = np.clip((y0 - q0[nz, 1]) / dy[nz], 0.0, 1.0)
        tb = np.clip((y1 - q0[nz, 1]) / dy[nz], 0.0, 1.0)
        t0[nz] = np.minimum(ta, tb)
        t1[nz] = np.maximum(ta, tb)
        xa = q0[:, 0] + t0 * (q1[:, 0] - q0[:, 0])
        xb = q0[:, 0] + t1 * (q1[:, 0] - q0[:, 0])
        xm = 0.5 * (xa + xb)

        cross0 = (xa * xb) <= 0.0
        lo_l = np.where(cross0, 0.0, np.minimum(np.abs(xa), np.abs(xb))).tolist()
        hi_l = np.maximum(np.abs(xa), np.abs(xb)).tolist()

        v_to_xm = defaultdict(list)
        e_verts = qedges[ei].tolist()
        for idx_k, (u, v) in enumerate(e_verts):
            x_val = float(xm[idx_k])
            v_to_xm[u].append(x_val)
            v_to_xm[v].append(x_val)
        for idx_k, (u, v) in enumerate(e_verts):
            x_cur = float(xm[idx_k])
            for ep in (u, v):
                for nb in adj_h.get(ep, ()):
                    if nb in v_to_xm:
                        for x_nb in v_to_xm[nb]:
                            if (x_cur * x_nb) <= 0.0:
                                lo_l.append(0.0)
                                hi_l.append(max(abs(x_cur), abs(x_nb)))
                            else:
                                lo_l.append(min(abs(x_cur), abs(x_nb)))
                                hi_l.append(max(abs(x_cur), abs(x_nb)))

        lo = np.asarray(lo_l, dtype=np.float64)
        hi = np.asarray(hi_l, dtype=np.float64)
        keep = lo < xlim
        if not np.any(keep):
            return None
        lo = lo[keep]
        hi = np.minimum(hi[keep], xlim)
        ord_i = np.argsort(lo)
        lo = lo[ord_i]
        hi = hi[ord_i]
        cur_hi = float(hi[0])
        had_gap = False
        for a, b in zip(lo[1:].tolist(), hi[1:].tolist()):
            if (cur_hi >= min_x or (cur_hi - float(lo[0])) >= 0.025 * eff_bh) and (a - cur_hi) > gap_min:
                had_gap = True
                break
            if b > cur_hi:
                cur_hi = b
        return cur_hi, had_gap

    def _gather(f_start, f_end, n_slices, xlim_f):
        step = (f_end - f_start) / n_slices
        wh = max(step, 0.024)
        vals = []
        for i in range(n_slices):
            c = f_start + (i + 0.5) * step
            r = _slice_hw(
                max(f_start, c - 0.5 * wh),
                min(f_end, c + 0.5 * wh),
                0.035 * eff_bh,
                0.018 * eff_bh,
                xlim_f * eff_bh,
            )
            if r is not None:
                vals.append(r)
        return vals

    def _agg(vals, default_hw, mode):
        if not vals:
            return default_hw, False
        seps = [w for w, g in vals if g]
        if seps:
            ref = float(np.median(seps))
            kept = [w for w, g in vals if g or w <= 1.35 * ref]
        else:
            ws = [w for w, _ in vals]
            kept = []
            for i, w in enumerate(ws):
                nbrs = []
                if i > 0:
                    nbrs.append(ws[i - 1])
                if i + 1 < len(ws):
                    nbrs.append(ws[i + 1])
                if nbrs and w > 1.35 * max(nbrs):
                    continue
                kept.append(w)
            if not kept:
                kept = ws
        if mode == "p50":
            return float(np.median(kept)), bool(seps)
        return max(default_hw, float(max(kept))), bool(seps)

    core_vals = _gather(0.62, 0.78, 7, 0.24)
    torso_hw, _ = _agg(core_vals, 0.12 * eff_bh, "p50")
    hip_vals = _gather(0.42, 0.64, 9, 0.34)
    mid_vals = _gather(0.64, 0.75, 5, 0.28)
    ch_vals = _gather(0.74, 0.82, 4, 0.26)
    hip_hw, _ = _agg(hip_vals, torso_hw, "max")
    mid_hw, _ = _agg(mid_vals, torso_hw, "max")
    chest_hw, ch_has_sep = _agg(ch_vals, torso_hw, "p50")
    if not ch_has_sep:
        chest_hw = min(chest_hw, 1.30 * torso_hw)
    return torso_hw, hip_hw, mid_hw, chest_hw


def _unit_vec(v, fallback):
    n = float(np.linalg.norm(v))
    if n > 1e-8:
        return v / n
    return np.asarray(fallback, dtype=np.float64)


def _safe_pca_primary_axis(pts, fallback):
    """Compute centered 3D PCA primary axis safely even on extreme (>=1e160) finite coordinates."""
    pts_a = np.asarray(pts, dtype=np.float64)
    fb = np.asarray(fallback, dtype=np.float64)
    if len(pts_a) < 2:
        return None, fb
    pts_max = float(np.max(np.abs(pts_a)))
    if not math.isfinite(pts_max):
        return None, fb
    if pts_max > 1e100:
        pts_s = pts_a / pts_max
        ctr_s = pts_s.mean(axis=0)
        rel_n = pts_s - ctr_s
        ctr = ctr_s * pts_max
    else:
        ctr = pts_a.mean(axis=0)
        rel = pts_a - ctr
        max_abs = float(np.max(np.abs(rel)))
        rel_n = (rel / max_abs) if max_abs > 1e6 else rel
    cov = np.cov(rel_n.T)
    if cov.ndim == 2 and np.all(np.isfinite(cov)):
        evals, evecs = np.linalg.eigh(cov)
        ax = evecs[:, int(np.argmax(evals))]
        if np.all(np.isfinite(ax)):
            return ctr, ax
    return (ctr if np.all(np.isfinite(ctr)) else None), fb


def analyze_body_topology(wpos, qedges, bone_pos_map, forward_sign=1.0, has_separate_face=None,
                          is_headless_hint=None, joint_positions=None):
    """Evaluate joint ring counts, shoulder/pelvis oblique redirect flow, and sagittal S-curve telemetry."""
    if len(wpos) < 300 or len(qedges) == 0:
        return {}
    p = wpos.copy()
    p[:, 0] *= forward_sign
    p[:, 2] *= forward_sign
    x_mid = float(np.median(p[:, 0]))
    p[:, 0] -= x_mid

    def body_space(positions):
        return {k: np.array([float(v[0]) * forward_sign - x_mid, float(v[1]), float(v[2]) * forward_sign])
                for k, v in positions.items()}

    bmap = body_space(bone_pos_map or {})

    ymin, ymax = float(p[:, 1].min()), float(p[:, 1].max())
    bh = ymax - ymin
    if bh < 0.30:
        return {}

    # Detect whether Body mesh includes the head so yrel maps consistently onto torso/shoulders/hips.
    # Requires a true neck constriction strictly ABOVE shoulders with a distinct cranial bulge ABOVE the neck
    # and a non-neck cranial dome at [0.91..0.97] so headless Stage 3 Body meshes (shoulders + narrow waist) never false-flip.
    includes_head = False
    detected_neck_frac = None
    if is_headless_hint is True:
        includes_head = False
    elif has_separate_face is False or has_separate_face is None:
        if "head" in bmap and ymax > bmap["head"][1] + 0.04 * bh:
            includes_head = True
        elif "head" not in bmap:
            bands = []
            for k_s in range(28):
                f_lo = 0.44 + k_s * 0.02
                f_hi = min(1.00, f_lo + 0.03)
                bm_all = (p[:, 1] >= ymin + f_lo * bh) & (p[:, 1] <= ymin + f_hi * bh)
                if int(np.sum(bm_all)) < 6:
                    continue
                ax_all = np.abs(p[bm_all, 0])
                w_all_k = float(np.percentile(ax_all, 98))
                ax_core = ax_all[ax_all < 0.28 * bh]
                w_core_k = float(np.percentile(ax_core, 95)) if len(ax_core) >= 6 else w_all_k
                bands.append((0.5 * (f_lo + f_hi), w_all_k, w_core_k))
            sh_cands = [b for b in bands if 0.44 <= b[0] <= 0.92]
            max_sh_w = max((b[1] for b in sh_cands), default=0.0)
            sh_top_f = max((b[0] for b in sh_cands if b[1] >= 0.80 * max_sh_w and b[1] > 0.125 * bh), default=0.44)
            best_cand = None
            for f_n, w_all_n, w_core_n in bands:
                if not (0.54 <= f_n <= 0.89):
                    continue
                if w_core_n >= 0.12 * bh or w_all_n >= 0.15 * bh:
                    continue
                above = [b for b in bands if f_n + 0.04 <= b[0] <= 0.98]
                below = [b for b in bands if max(0.38, f_n - 0.20) <= b[0] <= f_n - 0.02]
                if len(above) < 2 or not below:
                    continue
                sw_c = max(b[2] for b in above)
                above_max_x = max(b[1] for b in above)
                sh_below = max(b[1] for b in below)
                if not (
                    sw_c > w_core_n * 1.18
                    and sw_c <= 0.27 * bh
                    and above_max_x <= 0.29 * bh
                    and sh_below > w_core_n * 1.25
                ):
                    continue
                head_h = 1.0 - f_n
                mid_cran_m = (
                    (p[:, 1] >= ymin + (f_n + 0.50 * head_h) * bh)
                    & (p[:, 1] <= ymin + (f_n + 0.85 * head_h) * bh)
                    & (np.abs(p[:, 0]) < 0.28 * bh)
                )
                if int(np.sum(mid_cran_m)) < 6:
                    continue
                mid_cran_w = float(np.percentile(np.abs(p[mid_cran_m, 0]), 95))
                if mid_cran_w < max(w_core_n * 1.12, 0.62 * sw_c):
                    continue
                hi_cran_m = (
                    (p[:, 1] >= ymin + (f_n + 0.84 * head_h) * bh)
                    & (p[:, 1] <= ymin + (f_n + 0.96 * head_h) * bh)
                    & (np.abs(p[:, 0]) < 0.28 * bh)
                )
                if int(np.sum(hi_cran_m)) >= 4:
                    hi_cran_w = float(np.percentile(np.abs(p[hi_cran_m, 0]), 75))
                    if hi_cran_w < 0.42 * sw_c:
                        continue
                crown_m = (
                    (p[:, 1] >= ymin + (f_n + 0.94 * head_h) * bh)
                    & (np.abs(p[:, 0]) < 0.28 * bh)
                )
                if int(np.sum(crown_m)) >= 1:
                    crown_w = float(np.percentile(np.abs(p[crown_m, 0]), 95))
                    if crown_w >= 0.90 * sw_c:
                        continue
                # Prefer a neck sitting strictly above the widest shoulder row; allow chibi heads below sh_top_f
                # only when upper cranium clearly stays bulbous rather than tapering into a headless neck stub.
                above_sh_prio = 0 if f_n > sh_top_f else 1
                cand_score = (above_sh_prio, w_core_n, -f_n)
                if best_cand is None or cand_score < best_cand[0]:
                    best_cand = (cand_score, f_n)
            if best_cand is not None:
                includes_head = True
                detected_neck_frac = best_cand[1]

    if includes_head:
        if "neck" in bmap:
            eff_bh = max(0.25, (bmap["neck"][1] - ymin) / 0.93)
        elif "leftUpperArm" in bmap and "rightUpperArm" in bmap:
            sh_y = 0.5 * (bmap["leftUpperArm"][1] + bmap["rightUpperArm"][1])
            eff_bh = max(0.25, (sh_y - ymin) / 0.875)
        elif detected_neck_frac is not None:
            eff_bh = max(0.25, bh * float(np.clip(detected_neck_frac / 0.93, 0.65, 0.92)))
        else:
            eff_bh = bh * 0.8485
    else:
        eff_bh = bh

    h_ratio = eff_bh / 1.40
    torso_bands = _estimate_torso_bands_via_edges(p, qedges, ymin, eff_bh)
    if torso_bands is None:
        torso_hw, hip_hw, mid_hw, chest_hw = (0.12 * h_ratio, 0.14 * h_ratio, 0.10 * h_ratio, 0.13 * h_ratio)
    else:
        torso_hw, hip_hw, mid_hw, chest_hw = torso_bands
    w_scale = max(0.35, torso_hw / 0.12)

    p0, p1 = p[qedges[:, 0]], p[qedges[:, 1]]
    em = 0.5 * (p0 + p1)
    dv = p1 - p0
    dlen = np.linalg.norm(dv, axis=1)
    dv_u = dv / np.maximum(dlen[:, None], 1e-12)
    yrel = (em[:, 1] - ymin) / eff_bh

    res = {"includes_head": includes_head}

    # 1. Shoulder-deltoid spiral redirect flow (anterior/posterior shoulder junction)
    sh_x_lo, sh_x_hi = 0.06 * w_scale, 0.22 * w_scale
    sh_m = (yrel >= 0.80) & (yrel <= 0.94) & (np.abs(em[:, 0]) >= sh_x_lo) & (np.abs(em[:, 0]) <= sh_x_hi)
    if int(np.sum(sh_m)) >= 20:
        sxy = dv_u[sh_m, :2]
        sn = np.linalg.norm(sxy, axis=1)
        sv = sn > 0.35
        if int(np.sum(sv)) >= 12:
            ang = np.degrees(np.arccos(np.clip(np.abs(sxy[sv, 1]) / sn[sv], 0.0, 1.0)))
            res["shoulder_oblique"] = round(float(np.mean((ang >= 18.0) & (ang <= 72.0))), 3)

    # 2. Pelvis/hip briefs & gluteal redirect flow
    hip_m = (yrel >= 0.52) & (yrel <= 0.66) & (np.abs(em[:, 0]) < 0.17 * w_scale)
    if int(np.sum(hip_m)) >= 20:
        hxy = dv_u[hip_m, :2]
        hn = np.linalg.norm(hxy, axis=1)
        hv = hn > 0.35
        if int(np.sum(hv)) >= 12:
            ang = np.degrees(np.arccos(np.clip(np.abs(hxy[hv, 1]) / hn[hv], 0.0, 1.0)))
            res["hip_oblique"] = round(float(np.mean((ang >= 18.0) & (ang <= 72.0))), 3)

    # 3. Joint loop density at Elbows, Wrists, Knees, Ankles along true bone/PCA axes
    if joint_positions:
        bmap = body_space(joint_positions)
    joint_rings = {}
    band_half_base = 0.042 * max(h_ratio, 0.70 * w_scale)
    chest_hw_safe = min(chest_hw, 1.35 * torso_hw)
    mid_hw_safe = min(mid_hw, 1.35 * torso_hw)
    hip_hw_safe = min(hip_hw, 1.55 * torso_hw)
    arm_x_min = (
        max(0.03 * eff_bh, 0.55 * abs(bmap["leftUpperArm"][0]))
        if "leftUpperArm" in bmap
        else max(0.075 * eff_bh, min(chest_hw_safe * 1.02, torso_hw * 1.15))
    )
    arm_r_max = 0.125 * max(h_ratio, 0.55 * w_scale)
    leg_r_max = 0.155 * max(h_ratio, 0.55 * w_scale)

    def _pt_seg_dist2(pts, a_pt, b_pt):
        ab = b_pt - a_pt
        ab2 = float(np.dot(ab, ab))
        if ab2 <= 1e-12:
            return np.sum((pts - a_pt[None, :]) ** 2, axis=1)
        t_p = np.clip(((pts - a_pt[None, :]) @ ab) / ab2, 0.0, 1.0)
        proj = a_pt[None, :] + t_p[:, None] * ab[None, :]
        return np.sum((pts - proj) ** 2, axis=1)

    torso_seg_a = bmap.get("hips")
    torso_seg_b = bmap.get("upperChest") if "upperChest" in bmap else bmap.get("chest")
    if torso_seg_a is None:
        torso_seg_a = np.array([0.0, ymin + 0.54 * eff_bh, 0.0], dtype=np.float64)
    if torso_seg_b is None:
        torso_seg_b = np.array([0.0, ymin + 0.88 * eff_bh, 0.0], dtype=np.float64)

    for side, sx in (("L", 1.0), ("R", -1.0)):
        up_arm_k = "leftUpperArm" if sx > 0 else "rightUpperArm"
        elb_k = "leftLowerArm" if sx > 0 else "rightLowerArm"
        wri_k = "leftHand" if sx > 0 else "rightHand"
        if elb_k in bmap and wri_k in bmap:
            fore_len = max(0.03, float(np.linalg.norm(bmap[wri_k] - bmap[elb_k])))
            band_half_arm = min(band_half_base, max(0.014, 0.32 * fore_len))
            arm_y_floor = min(ymin + 0.34 * eff_bh, float(bmap[wri_k][1]) - 2.5 * band_half_arm)
            d2_fore = _pt_seg_dist2(p, bmap[elb_k], bmap[wri_k])
            if up_arm_k in bmap:
                d2_arm = np.minimum(d2_fore, _pt_seg_dist2(p, bmap[up_arm_k], bmap[elb_k]))
            else:
                d2_arm = d2_fore
            d2_torso = _pt_seg_dist2(p, torso_seg_a, torso_seg_b)
            arm_mask = (p[:, 0] * sx > 0.015 * eff_bh) & (p[:, 1] >= arm_y_floor) & (d2_arm < d2_torso * 0.85) & (d2_arm <= (arm_r_max * 1.15) ** 2)
        else:
            band_half_arm = band_half_base
            arm_mask = (
                (p[:, 0] * sx > arm_x_min)
                & (p[:, 1] >= ymin + 0.30 * eff_bh)
                & (
                    (p[:, 1] >= ymin + 0.76 * eff_bh)
                    | ((p[:, 1] >= ymin + 0.64 * eff_bh) & (np.abs(p[:, 0]) > mid_hw_safe * 1.02))
                    | (np.abs(p[:, 0]) > hip_hw_safe * 1.015)
                )
            )
            if int(np.sum(arm_mask)) >= 20 and len(qedges) > 0:
                sh_seeds = arm_mask & (p[:, 1] >= ymin + 0.72 * eff_bh)
                if np.any(sh_seeds):
                    ae = qedges[arm_mask[qedges[:, 0]] & arm_mask[qedges[:, 1]]]
                    if len(ae) > 0:
                        arm_adj = defaultdict(list)
                        for u_a, v_a in ae.tolist():
                            arm_adj[u_a].append(v_a)
                            arm_adj[v_a].append(u_a)
                        stack_a = np.flatnonzero(sh_seeds).tolist()
                        vis_a = set(stack_a)
                        while stack_a:
                            cur_a = stack_a.pop()
                            for nb_a in arm_adj.get(cur_a, ()):
                                if nb_a not in vis_a:
                                    vis_a.add(nb_a)
                                    stack_a.append(nb_a)
                        if len(vis_a) >= 20:
                            arm_mask = np.zeros(len(p), dtype=bool)
                            arm_mask[list(vis_a)] = True

        if elb_k in bmap and wri_k in bmap:
            b_elb, b_wri = bmap[elb_k], bmap[wri_k]
            ax_wri = _unit_vec(b_wri - b_elb, [sx, 0.0, 0.0])
            if up_arm_k in bmap:
                ax_up = _unit_vec(b_elb - bmap[up_arm_k], ax_wri)
                ax_elb = _unit_vec(ax_up + ax_wri, ax_wri)
            else:
                ax_elb = ax_wri
        else:
            arm_pts = p[arm_mask]
            b_elb = b_wri = None
            ax_elb = ax_wri = np.array([sx, 0.0, 0.0], dtype=np.float64)
            if len(arm_pts) >= 20:
                ctr, pca_ax = _safe_pca_primary_axis(arm_pts, ax_elb)
                if ctr is None:
                    ctr = arm_pts.mean(axis=0)
                if (pca_ax[0] * sx - 0.5 * pca_ax[1]) < 0.0:
                    pca_ax = -pca_ax
                s_proj = (arm_pts - ctr) @ pca_ax
                s_min, s_max = float(s_proj.min()), float(s_proj.max())
                raw_span = max(1e-3, s_max - s_min)

                # Detect wrist constriction before distal palm/finger flare so 5-finger hands are excluded from s_span
                n_ab = 20
                a_edges = np.linspace(s_min, s_max, n_ab + 1)
                bin_r = []
                for bi in range(n_ab):
                    bm = (s_proj >= a_edges[bi]) & (s_proj <= a_edges[bi + 1])
                    if int(np.sum(bm)) >= 4:
                        bp_s = arm_pts[bm]
                        bc_s = bp_s.mean(axis=0)
                        rel_s = bp_s - bc_s[None, :]
                        perp_s = rel_s - (rel_s @ pca_ax)[:, None] * pca_ax[None, :]
                        r_s = float(np.percentile(np.linalg.norm(perp_s, axis=1), 95))
                        bin_r.append((0.5 * (a_edges[bi] + a_edges[bi + 1]), r_s))
                s_wrist_det = None
                wri_cands = [item for item in bin_r if (s_min + 0.58 * raw_span) <= item[0] <= (s_min + 0.86 * raw_span)]
                if wri_cands:
                    s_w_min, r_w_min = min(wri_cands, key=lambda x: x[1])
                    distal_bins = [item[1] for item in bin_r if item[0] > s_w_min + 0.025 * raw_span]
                    if distal_bins and max(distal_bins) >= 1.18 * max(r_w_min, 1e-6):
                        s_wrist_det = s_w_min
                if s_wrist_det is not None:
                    shaft_pts = arm_pts[s_proj <= s_wrist_det + 0.015 * raw_span]
                    if len(shaft_pts) >= 16:
                        ctr_sh, ax_sh = _safe_pca_primary_axis(shaft_pts, pca_ax)
                        if ctr_sh is None:
                            ctr_sh = shaft_pts.mean(axis=0)
                        if float(np.dot(ax_sh, pca_ax)) < 0.0:
                            ax_sh = -ax_sh
                        sp_sh = (shaft_pts - ctr_sh) @ ax_sh
                        sh_min, sh_max = float(sp_sh.min()), float(sp_sh.max())
                        s_span = max(1e-3, sh_max - sh_min)
                        b_elb = ctr_sh + (sh_min + 0.50 * s_span) * ax_sh
                        b_wri = ctr_sh + sh_max * ax_sh
                        ax_elb = ax_wri = ax_sh
                    else:
                        s_span = max(1e-3, s_wrist_det - s_min)
                        b_elb = ctr + (s_min + 0.50 * s_span) * pca_ax
                        b_wri = ctr + s_wrist_det * pca_ax
                        ax_elb = ax_wri = pca_ax
                    band_half_arm = min(band_half_base, max(0.014, 0.32 * (0.50 * s_span)))
                else:
                    s_span = raw_span
                    b_elb = ctr + (s_min + 0.42 * s_span) * pca_ax
                    b_wri = ctr + (s_min + 0.78 * s_span) * pca_ax
                    ax_elb = ax_wri = pca_ax
                    band_half_arm = min(band_half_base, max(0.014, 0.32 * (0.36 * s_span)))

        if b_elb is not None and b_wri is not None and int(np.sum(arm_mask)) >= 20:
            c_elb = _count_topological_joint_rings(
                p, qedges, b_elb, ax_elb, -band_half_arm, band_half_arm, arm_r_max, h_ratio=h_ratio, vert_mask=arm_mask
            )
            c_wri = _count_topological_joint_rings(
                p, qedges, b_wri, ax_wri, -band_half_arm * 0.85, band_half_arm * 0.75, arm_r_max * 0.85, h_ratio=h_ratio, vert_mask=arm_mask
            )
            if c_elb > 0 or int(np.sum(np.linalg.norm(p[arm_mask] - b_elb[None, :], axis=1) <= band_half_arm * 2.0)) >= 8:
                joint_rings[f"elbow_{side}"] = c_elb
            if c_wri > 0 or int(np.sum(np.linalg.norm(p[arm_mask] - b_wri[None, :], axis=1) <= band_half_arm * 2.0)) >= 8:
                joint_rings[f"wrist_{side}"] = c_wri

        up_leg_k = "leftUpperLeg" if sx > 0 else "rightUpperLeg"
        kne_k = "leftLowerLeg" if sx > 0 else "rightLowerLeg"
        ank_k = "leftFoot" if sx > 0 else "rightFoot"
        opp_kne_k = "rightLowerLeg" if sx > 0 else "leftLowerLeg"
        opp_ank_k = "rightFoot" if sx > 0 else "leftFoot"
        if kne_k in bmap and ank_k in bmap:
            shin_len = max(0.04, float(np.linalg.norm(bmap[ank_k] - bmap[kne_k])))
            band_half_leg = min(band_half_base, max(0.016, 0.30 * shin_len))
            leg_y_ceil = max(ymin + 0.56 * eff_bh, float(bmap[kne_k][1]) + 2.5 * band_half_leg)
            if opp_kne_k in bmap and opp_ank_k in bmap:
                d2_own = _pt_seg_dist2(p, bmap[kne_k], bmap[ank_k])
                d2_opp = _pt_seg_dist2(p, bmap[opp_kne_k], bmap[opp_ank_k])
                if up_leg_k in bmap:
                    opp_up_k = "rightUpperLeg" if sx > 0 else "leftUpperLeg"
                    d2_own = np.minimum(d2_own, _pt_seg_dist2(p, bmap[up_leg_k], bmap[kne_k]))
                    if opp_up_k in bmap:
                        d2_opp = np.minimum(d2_opp, _pt_seg_dist2(p, bmap[opp_up_k], bmap[opp_kne_k]))
                leg_mask = (d2_own <= d2_opp) & (p[:, 1] < leg_y_ceil)
            else:
                leg_mask = (p[:, 0] * sx >= -0.002 * w_scale) & (p[:, 1] < leg_y_ceil)
        else:
            band_half_leg = band_half_base
            leg_mask = (p[:, 0] * sx > 0.002 * w_scale) & (p[:, 1] < ymin + 0.56 * eff_bh)

        if kne_k in bmap and ank_k in bmap:
            b_kne, b_ank = bmap[kne_k], bmap[ank_k]
            ax_ank = _unit_vec(b_ank - b_kne, [0.0, -1.0, 0.0])
            if up_leg_k in bmap:
                ax_th = _unit_vec(b_kne - bmap[up_leg_k], ax_ank)
                ax_kne = _unit_vec(ax_th + ax_ank, ax_ank)
            else:
                ax_kne = ax_ank
        else:
            leg_pts = p[leg_mask]
            b_kne = b_ank = None
            ax_kne = ax_ank = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            if len(leg_pts) >= 20:
                ctr, pca_ax = _safe_pca_primary_axis(leg_pts, ax_kne)
                if ctr is None:
                    ctr = leg_pts.mean(axis=0)
                if pca_ax[1] > 0:
                    pca_ax = -pca_ax
                s_proj = (leg_pts - ctr) @ pca_ax
                s_min, s_max = float(s_proj.min()), float(s_proj.max())
                s_span = max(1e-3, s_max - s_min)
                b_kne = ctr + (s_min + 0.44 * s_span) * pca_ax
                b_ank = ctr + (s_min + 0.88 * s_span) * pca_ax
                ax_kne = ax_ank = pca_ax
                band_half_leg = min(band_half_base, max(0.016, 0.30 * (0.44 * s_span)))

        if b_kne is not None and b_ank is not None and int(np.sum(leg_mask)) >= 20:
            c_kne = _count_topological_joint_rings(
                p, qedges, b_kne, ax_kne, -band_half_leg, band_half_leg, leg_r_max, h_ratio=h_ratio, vert_mask=leg_mask
            )
            c_ank = _count_topological_joint_rings(
                p, qedges, b_ank, ax_ank, -band_half_leg * 0.85, band_half_leg * 0.75, leg_r_max * 0.85, h_ratio=h_ratio, vert_mask=leg_mask
            )
            if c_kne > 0 or int(np.sum(np.linalg.norm(p[leg_mask] - b_kne[None, :], axis=1) <= band_half_leg * 2.0)) >= 8:
                joint_rings[f"knee_{side}"] = c_kne
            if c_ank > 0 or int(np.sum(np.linalg.norm(p[leg_mask] - b_ank[None, :], axis=1) <= band_half_leg * 2.0)) >= 8:
                joint_rings[f"ankle_{side}"] = c_ank

    res["joint_rings"] = joint_rings

    # 4. Sagittal S-curve telemetry (back profile: upper chest, lumbar waist, glute)
    def back_z(f_lo, f_hi):
        m = (p[:, 1] >= ymin + f_lo * eff_bh) & (p[:, 1] <= ymin + f_hi * eff_bh) & (np.abs(p[:, 0]) < 0.18 * w_scale)
        return float(np.min(p[m, 2])) * 1000.0 if int(np.sum(m)) >= 8 else None

    z_thorax = back_z(0.83, 0.89)
    z_lumbar = back_z(0.71, 0.77)
    z_glute = back_z(0.58, 0.65)
    if None not in (z_thorax, z_lumbar, z_glute):
        lumbar_arch = z_lumbar - 0.5 * (z_thorax + z_glute)
        res["sagittal_lumbar_arch_mm"] = round(lumbar_arch, 1)
        res["sagittal_glute_curve_mm"] = round(z_lumbar - z_glute, 1)

    return res
