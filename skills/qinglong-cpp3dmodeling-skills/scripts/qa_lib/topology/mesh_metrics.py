"""Low-level mesh topology metrics: quad-edge reconstruction, closed-shell winding/volume, and triangle quality."""

import math

import numpy as np

from ..mesh_geom import _HAS_SCIPY_CSGRAPH, _csgraph_cc, _csr_matrix


def extract_quad_edges(pos, idx):
    """Weld finite vertex positions at 1 um and reconstruct quad edges via vectorized greedy dual-graph matching."""
    pos_arr = np.asarray(pos, dtype=np.float64)
    idx_arr = np.asarray(idx, dtype=np.int64)
    if len(pos_arr) == 0 or len(idx_arr) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), 0

    finite_v = np.all(np.isfinite(pos_arr), axis=1)
    if not np.any(finite_v):
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), 0

    if np.all(finite_v):
        pos_f = pos_arr
        if int(idx_arr.min()) >= 0 and int(idx_arr.max()) < len(pos_arr):
            idx_c = idx_arr
        else:
            idx_c = idx_arr[np.all((idx_arr >= 0) & (idx_arr < len(pos_arr)), axis=1)]
    else:
        in_bounds = np.all((idx_arr >= 0) & (idx_arr < len(pos_arr)), axis=1)
        idx_b = idx_arr[in_bounds]
        idx_f = idx_b[np.all(finite_v[idx_b], axis=1)] if len(idx_b) else idx_b
        if len(idx_f) == 0:
            return pos_arr[finite_v], np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), 0
        v_remap = np.full(len(pos_arr), -1, dtype=np.int64)
        v_remap[finite_v] = np.arange(int(np.sum(finite_v)), dtype=np.int64)
        pos_f = pos_arr[finite_v]
        idx_c = v_remap[idx_f]

    if len(idx_c) == 0:
        return pos_f, np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), 0

    # Weld positions at 1 um (1e6) via 63-bit packed sort or lexsort fallback (guarded against >=1e12 int64 / >1e100 float64 overflow)
    if len(pos_f) == 1:
        uniq_i = np.array([0], dtype=np.int64)
        inv = np.zeros(1, dtype=np.int32)
    else:
        max_abs = float(np.max(np.abs(pos_f)))
        if max_abs > 1e100:
            qo = np.lexsort((pos_f[:, 2], pos_f[:, 1], pos_f[:, 0]))
            qs = pos_f[qo]
            qd = np.empty(len(qs), dtype=bool)
            qd[0] = True
            qd[1:] = (qs[1:, 0] != qs[:-1, 0]) | (qs[1:, 1] != qs[:-1, 1]) | (qs[1:, 2] != qs[:-1, 2])
        else:
            pmin = pos_f.min(axis=0)
            pspan = float(np.max(pos_f.max(axis=0) - pmin))
            if max_abs < 1e12:
                q = np.round(pos_f * 1e6).astype(np.int64)
                qmin = q.min(axis=0)
                qspan_f = float(np.max(q.max(axis=0).astype(np.float64) - qmin.astype(np.float64)))
                if qspan_f < float(1 << 21):
                    qr = (q - qmin).astype(np.uint64)
                    q64 = (qr[:, 0] << 42) | (qr[:, 1] << 21) | qr[:, 2]
                    qo = np.argsort(q64)
                    qs = q64[qo]
                    qd = np.empty(len(qs), dtype=bool)
                    qd[0] = True
                    qd[1:] = qs[1:] != qs[:-1]
                else:
                    qo = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
                    qs = q[qo]
                    qd = np.empty(len(qs), dtype=bool)
                    qd[0] = True
                    qd[1:] = (qs[1:, 0] != qs[:-1, 0]) | (qs[1:, 1] != qs[:-1, 1]) | (qs[1:, 2] != qs[:-1, 2])
            elif math.isfinite(pspan) and pspan < 1e12:
                q = np.round((pos_f - pmin[None, :]) * 1e6).astype(np.int64)
                qo = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
                qs = q[qo]
                qd = np.empty(len(qs), dtype=bool)
                qd[0] = True
                qd[1:] = (qs[1:, 0] != qs[:-1, 0]) | (qs[1:, 1] != qs[:-1, 1]) | (qs[1:, 2] != qs[:-1, 2])
            else:
                qo = np.lexsort((pos_f[:, 2], pos_f[:, 1], pos_f[:, 0]))
                qs = pos_f[qo]
                qd = np.empty(len(qs), dtype=bool)
                qd[0] = True
                qd[1:] = (qs[1:, 0] != qs[:-1, 0]) | (qs[1:, 1] != qs[:-1, 1]) | (qs[1:, 2] != qs[:-1, 2])
        uniq_i = qo[qd]
        inv = np.empty(len(pos_f), dtype=np.int32)
        inv[qo] = np.cumsum(qd, dtype=np.int32) - 1

    wpos = pos_f[uniq_i]
    qt = inv[idx_c]
    valid = (qt[:, 0] != qt[:, 1]) & (qt[:, 1] != qt[:, 2]) & (qt[:, 2] != qt[:, 0])
    qt = qt[valid]
    M = len(qt)
    if M == 0:
        return wpos, np.zeros((0, 2), dtype=np.int64), qt.astype(np.int64), 0

    # Center & scale coordinates before float32 normal/angle evaluation to avoid overflow on >=1e12 / ~1e308 meshes
    w_max_abs = float(np.max(np.abs(wpos))) if len(wpos) else 0.0
    w_base = (wpos / w_max_abs) if w_max_abs > 1e100 else wpos
    w_shift = w_base - w_base.mean(axis=0)
    w_scale = float(np.max(np.abs(w_shift))) if len(w_shift) else 0.0
    if w_scale > 1e6 or (0.0 < w_scale < 1e-6):
        w32 = (w_shift / w_scale).astype(np.float32)
    else:
        w32 = w_shift.astype(np.float32)
    tv0 = w32[qt[:, 0]]
    tv1 = w32[qt[:, 1]]
    tv2 = w32[qt[:, 2]]
    e1 = tv1 - tv0
    e2 = tv2 - tv0
    fn = np.empty_like(e1)
    fn[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    fn[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    fn[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    fn_len = np.sqrt(fn[:, 0] * fn[:, 0] + fn[:, 1] * fn[:, 1] + fn[:, 2] * fn[:, 2])
    fn = np.divide(fn, fn_len[:, None], out=np.zeros_like(fn), where=(fn_len[:, None] > 1e-12))

    # Build (3*M, 2) undirected edge list with opposite vertex and triangle id
    c0, c1, c2 = qt[:, 0], qt[:, 1], qt[:, 2]
    a_v = np.empty(3 * M, dtype=np.int64 if len(wpos) >= (1 << 31) else np.int32)
    b_v = np.empty_like(a_v)
    opp_v = np.empty_like(a_v)
    tri_id = np.empty(3 * M, dtype=np.int32)
    a_v[:M], b_v[:M], opp_v[:M] = c0, c1, c2
    a_v[M:2 * M], b_v[M:2 * M], opp_v[M:2 * M] = c1, c2, c0
    a_v[2 * M:], b_v[2 * M:], opp_v[2 * M:] = c2, c0, c1
    am = np.arange(M, dtype=np.int32)
    tri_id[:M] = am
    tri_id[M:2 * M] = am
    tri_id[2 * M:] = am
    eu = np.minimum(a_v, b_v)
    ev = np.maximum(a_v, b_v)

    use_u64 = len(wpos) < (1 << 31)
    if use_u64:
        k64_e = (eu.astype(np.uint64) << 32) | ev.astype(np.uint64)
        order = np.argsort(k64_e)
        k_s = k64_e[order]
        opp_s = opp_v[order]
        tid_s = tri_id[order]
        is_new = np.empty(len(k_s), dtype=bool)
        is_new[0] = True
        is_new[1:] = k_s[1:] != k_s[:-1]
        g_st = np.flatnonzero(is_new)
        k_uniq = k_s[g_st]
        unique_edges = None
    else:
        order = np.lexsort((ev, eu))
        eu_s = eu[order]
        ev_s = ev[order]
        opp_s = opp_v[order]
        tid_s = tri_id[order]
        is_new = np.empty(len(eu_s), dtype=bool)
        is_new[0] = True
        is_new[1:] = (eu_s[1:] != eu_s[:-1]) | (ev_s[1:] != ev_s[:-1])
        g_st = np.flatnonzero(is_new)
        k_uniq = None
        unique_edges = np.stack([eu_s[g_st], ev_s[g_st]], axis=1).astype(np.int64)

    g_en = np.empty_like(g_st)
    g_en[:-1] = g_st[1:]
    g_en[-1] = len(opp_s)
    g_cnt = g_en - g_st

    nonmanifold_edges = int(np.sum(g_cnt > 2))
    diag_mask = np.zeros(len(g_st), dtype=bool)
    m2 = np.flatnonzero(g_cnt == 2)

    if len(m2) > 0:
        s2 = g_st[m2]
        t0_a = tid_s[s2]
        t1_a = tid_s[s2 + 1]
        w0 = opp_s[s2]
        w1 = opp_s[s2 + 1]
        f0 = fn[t0_a]
        f1 = fn[t1_a]
        cos_d = f0[:, 0] * f1[:, 0] + f0[:, 1] * f1[:, 1] + f0[:, 2] * f1[:, 2]
        ok = (w0 != w1) & (cos_d > 0.35)

        if np.any(ok):
            e_idx = m2[ok]
            if use_u64:
                ku_ok = k_uniq[e_idx]
                cu = (ku_ok >> 32).astype(np.int32)
                cv = (ku_ok & 0xFFFFFFFF).astype(np.int32)
            else:
                cu = unique_edges[e_idx, 0]
                cv = unique_edges[e_idx, 1]
            cw0 = w0[ok]
            cw1 = w1[ok]
            ct0 = t0_a[ok]
            ct1 = t1_a[ok]
            c_cos = cos_d[ok]

            wx = np.ascontiguousarray(w32[:, 0])
            wy = np.ascontiguousarray(w32[:, 1])
            wz = np.ascontiguousarray(w32[:, 2])
            pux, puy, puz = wx[cu], wy[cu], wz[cu]
            pvx, pvy, pvz = wx[cv], wy[cv], wz[cv]
            w0x, w0y, w0z = wx[cw0], wy[cw0], wz[cw0]
            w1x, w1y, w1z = wx[cw1], wy[cw1], wz[cw1]

            ux, uy, uz = pvx - pux, pvy - puy, pvz - puz
            a0x, a0y, a0z = w0x - pux, w0y - puy, w0z - puz
            a1x, a1y, a1z = w1x - pux, w1y - puy, w1z - puz
            dot_u_a0 = ux * a0x + uy * a0y + uz * a0z
            dot_u_a1 = ux * a1x + uy * a1y + uz * a1z
            dot_a0_a1 = a0x * a1x + a0y * a1y + a0z * a1z
            l2_uv = ux * ux + uy * uy + uz * uz
            # Opposite-side test via Lagrange identity: dot(cross(e_uv, w0-u), cross(w1-u, e_uv)) > 0
            opp_side = (dot_u_a1 * dot_u_a0 - l2_uv * dot_a0_a1) > 0.0

            if np.any(opp_side):
                e_idx = e_idx[opp_side]
                ct0 = ct0[opp_side]
                ct1 = ct1[opp_side]
                c_cos = c_cos[opp_side]
                ux, uy, uz = ux[opp_side], uy[opp_side], uz[opp_side]
                a0x, a0y, a0z = a0x[opp_side], a0y[opp_side], a0z[opp_side]
                a1x, a1y, a1z = a1x[opp_side], a1y[opp_side], a1z[opp_side]
                b0x = w0x[opp_side] - pvx[opp_side]
                b0y = w0y[opp_side] - pvy[opp_side]
                b0z = w0z[opp_side] - pvz[opp_side]
                b1x = w1x[opp_side] - pvx[opp_side]
                b1y = w1y[opp_side] - pvy[opp_side]
                b1z = w1z[opp_side] - pvz[opp_side]
                dot_u_a0 = dot_u_a0[opp_side]
                dot_u_a1 = dot_u_a1[opp_side]
                l2_uv = l2_uv[opp_side]

                l_uv = np.sqrt(l2_uv)
                l_uw0 = np.sqrt(a0x * a0x + a0y * a0y + a0z * a0z)
                l_uw1 = np.sqrt(a1x * a1x + a1y * a1y + a1z * a1z)
                l_vw0 = np.sqrt(b0x * b0x + b0y * b0y + b0z * b0z)
                l_vw1 = np.sqrt(b1x * b1x + b1y * b1y + b1z * b1z)

                c_u1 = dot_u_a0 / np.maximum(l_uw0 * l_uv, 1e-12)
                c_u2 = dot_u_a1 / np.maximum(l_uw1 * l_uv, 1e-12)
                c_v1 = -(b0x * ux + b0y * uy + b0z * uz) / np.maximum(l_vw0 * l_uv, 1e-12)
                c_v2 = -(b1x * ux + b1y * uy + b1z * uz) / np.maximum(l_vw1 * l_uv, 1e-12)
                cos_w0 = (a0x * b0x + a0y * b0y + a0z * b0z) / np.maximum(l_uw0 * l_vw0, 1e-12)
                cos_w1 = (a1x * b1x + a1y * b1y + a1z * b1z) / np.maximum(l_uw1 * l_vw1, 1e-12)

                cos_u = c_u1 * c_u2 - np.sqrt(np.maximum(0.0, (1.0 - c_u1 * c_u1) * (1.0 - c_u2 * c_u2)))
                cos_v = c_v1 * c_v2 - np.sqrt(np.maximum(0.0, (1.0 - c_v1 * c_v1) * (1.0 - c_v2 * c_v2)))

                # Reject corner angles > 142 deg (preserves 12-spoke UV-sphere fans & 12-valent CC poles, rejects reflex quads)
                cos_lim = np.float32(math.cos(math.radians(142.0)))
                min_side = np.minimum(np.minimum(l_uw0, l_uw1), np.minimum(l_vw0, l_vw1))
                # Guard against dissolving radial spokes on high-triangle-valence UV-sphere star poles (tri_deg >= 9)
                tri_deg = np.bincount(qt.ravel(), minlength=len(wpos))
                cu_s = cu[opp_side]
                cv_s = cv[opp_side]
                cos_55 = np.float32(math.cos(math.radians(55.0)))
                cos_58 = np.float32(math.cos(math.radians(58.0)))
                cos_86 = np.float32(math.cos(math.radians(86.0)))
                cos_125 = np.float32(math.cos(math.radians(125.0)))
                star_u = (tri_deg[cu_s] >= 9) & (c_u1 > cos_55) & (c_u2 > cos_55) & (
                    ((cos_u > cos_58) & (cos_v < cos_86))
                    | (cos_v < cos_125)
                )
                star_v = (tri_deg[cv_s] >= 9) & (c_v1 > cos_55) & (c_v2 > cos_55) & (
                    ((cos_v > cos_58) & (cos_u < cos_86))
                    | (cos_u < cos_125)
                )
                star_spoke = star_u | star_v
                valid_q = (
                    (c_u1 + c_u2 >= 0.0)
                    & (c_v1 + c_v2 >= 0.0)
                    & (cos_u >= cos_lim)
                    & (cos_v >= cos_lim)
                    & (cos_w0 >= cos_lim)
                    & (cos_w1 >= cos_lim)
                    & (min_side > 1e-7)
                    & (~star_spoke)
                )

                if np.any(valid_q):
                    dev = 0.25 * (np.abs(cos_u) + np.abs(cos_v) + np.abs(cos_w0) + np.abs(cos_w1))
                    opp_sim = 0.5 * (
                        np.minimum(l_uw0, l_vw1) / np.maximum(np.maximum(l_uw0, l_vw1), 1e-12)
                        + np.minimum(l_vw0, l_uw1) / np.maximum(np.maximum(l_vw0, l_uw1), 1e-12)
                    )
                    ang_reg = np.clip(0.7 * (1.0 - dev) + 0.3 * opp_sim, 0.0, 1.0)
                    score = (c_cos + 0.5 * ang_reg)[valid_q].astype(np.float32)

                    rt0 = ct0[valid_q]
                    rt1 = ct1[valid_q]
                    rei = e_idx[valid_q]
                    K = len(score)
                    key64 = (score.view(np.uint32).astype(np.uint64) << 32) | np.arange(K, 0, -1, dtype=np.uint64)
                    used_arr = np.zeros(M, dtype=bool)
                    for _ in range(6):
                        if len(rt0) == 0:
                            break
                        best = np.zeros(M, dtype=np.uint64)
                        np.maximum.at(best, rt0, key64)
                        np.maximum.at(best, rt1, key64)
                        mut = (key64 == best[rt0]) & (key64 == best[rt1])
                        if not np.any(mut):
                            break
                        diag_mask[rei[mut]] = True
                        used_arr[rt0[mut]] = True
                        used_arr[rt1[mut]] = True
                        rem = (~used_arr[rt0]) & (~used_arr[rt1])
                        rt0 = rt0[rem]
                        rt1 = rt1[rem]
                        rei = rei[rem]
                        key64 = key64[rem]

                    if len(rt0) > 0:
                        ord_i = np.argsort(-key64)
                        used_b = bytearray(used_arr.tobytes())
                        for ti0, ti1, ei in zip(rt0[ord_i].tolist(), rt1[ord_i].tolist(), rei[ord_i].tolist()):
                            if not used_b[ti0] and not used_b[ti1]:
                                used_b[ti0] = 1
                                used_b[ti1] = 1
                                diag_mask[ei] = True

    if use_u64:
        q_k = k_uniq[~diag_mask]
        qedges = np.stack([q_k >> 32, q_k & 0xFFFFFFFF], axis=1).astype(np.int64)
    else:
        qedges = unique_edges[~diag_mask]
    return wpos, qedges, qt.astype(np.int64), nonmanifold_edges


def compute_closed_shell_metrics(wpos, qt):
    """Compute boundary edges, winding mismatches, total & per-component centroid-shifted signed volume (m^3)."""
    wpos = np.asarray(wpos, dtype=np.float64)
    qt = np.asarray(qt, dtype=np.int64)
    if len(wpos) == 0 or len(qt) == 0:
        return {
            "boundary_edges": 0,
            "winding_mismatch_edges": 0,
            "signed_volume_m3": 0.0,
            "inverted_closed_components": 0,
            "min_closed_comp_vol_m3": None,
        }
    valid_t = (qt[:, 0] != qt[:, 1]) & (qt[:, 1] != qt[:, 2]) & (qt[:, 2] != qt[:, 0])
    qt = qt[valid_t]
    T = len(qt)
    if T == 0:
        return {
            "boundary_edges": 0,
            "winding_mismatch_edges": 0,
            "signed_volume_m3": 0.0,
            "inverted_closed_components": 0,
            "min_closed_comp_vol_m3": None,
        }
    c0, c1, c2 = qt[:, 0], qt[:, 1], qt[:, 2]
    ha = np.concatenate([c0, c1, c2])
    hb = np.concatenate([c1, c2, c0])
    eu = np.minimum(ha, hb)
    ev = np.maximum(ha, hb)
    # Consistent manifold winding traverses each shared interior edge in opposite directions (+1 and -1)
    sgn = np.where(ha < hb, 1, -1).astype(np.int8)
    tri_id = np.tile(np.arange(T, dtype=np.int32), 3)

    if len(wpos) < (1 << 31):
        k64 = (eu.astype(np.uint64) << 32) | ev.astype(np.uint64)
        order = np.argsort(k64)
        ks = k64[order]
        is_new = np.empty(len(ks), dtype=bool)
        is_new[0] = True
        is_new[1:] = ks[1:] != ks[:-1]
    else:
        order = np.lexsort((ev, eu))
        eus = eu[order]
        evs = ev[order]
        is_new = np.empty(len(eus), dtype=bool)
        is_new[0] = True
        is_new[1:] = (eus[1:] != eus[:-1]) | (evs[1:] != evs[:-1])

    sgn_s = sgn[order]
    tid_s = tri_id[order]
    g_st = np.flatnonzero(is_new)
    g_en = np.empty_like(g_st)
    g_en[:-1] = g_st[1:]
    g_en[-1] = len(sgn_s)
    g_cnt = g_en - g_st

    boundary_edges = int(np.sum(g_cnt == 1))
    m2 = np.flatnonzero(g_cnt == 2)
    if len(m2) > 0:
        s2 = g_st[m2]
        winding_mismatch_edges = int(np.sum(sgn_s[s2] == sgn_s[s2 + 1]))
    else:
        winding_mismatch_edges = 0

    # Connected components over triangle indices 0..T-1 along shared undirected edges
    m_gt2 = np.flatnonzero(g_cnt > 2)
    if _HAS_SCIPY_CSGRAPH:
        u_parts = []
        v_parts = []
        if len(m2) > 0:
            s2 = g_st[m2]
            u_parts.append(tid_s[s2])
            v_parts.append(tid_s[s2 + 1])
        if len(m_gt2) > 0:
            for gi in m_gt2.tolist():
                st_i, en_i = int(g_st[gi]), int(g_en[gi])
                vs = tid_s[st_i + 1:en_i]
                u_parts.append(np.full(len(vs), int(tid_s[st_i]), dtype=np.int32))
                v_parts.append(vs)
        if u_parts:
            u_all = np.concatenate(u_parts)
            v_all = np.concatenate(v_parts)
            adj = _csr_matrix((np.ones(len(u_all), dtype=np.int8), (u_all, v_all)), shape=(T, T))
            K, comp_id = _csgraph_cc(adj, directed=False, return_labels=True)
            K = int(K)
        else:
            K = T
            comp_id = np.arange(T, dtype=np.int32)
    else:
        par = list(range(T))
        if len(m2) > 0:
            s2 = g_st[m2]
            for u, v in zip(tid_s[s2].tolist(), tid_s[s2 + 1].tolist()):
                while par[u] != u:
                    par[u] = par[par[u]]
                    u = par[u]
                while par[v] != v:
                    par[v] = par[par[v]]
                    v = par[v]
                if u != v:
                    par[v] = u
        if len(m_gt2) > 0:
            for gi in m_gt2.tolist():
                st_i, en_i = int(g_st[gi]), int(g_en[gi])
                u = int(tid_s[st_i])
                while par[u] != u:
                    par[u] = par[par[u]]
                    u = par[u]
                for k in range(st_i + 1, en_i):
                    v = int(tid_s[k])
                    while par[v] != v:
                        par[v] = par[par[v]]
                        v = par[v]
                    if u != v:
                        par[v] = u
        for i in range(T):
            x = i
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            par[i] = x

        _, comp_id = np.unique(np.asarray(par, dtype=np.int32), return_inverse=True)
        K = int(comp_id.max()) + 1
    comp_tris = np.bincount(comp_id, minlength=K)
    edge_comp = comp_id[tid_s[g_st]]
    comp_bnd_edges = np.bincount(edge_comp[g_cnt == 1], minlength=K)
    comp_nm_edges = np.bincount(edge_comp[g_cnt > 2], minlength=K)

    # Per-component centroid-shifted signed volume with overflow-safe scaling for extreme coordinates
    raw_max = float(np.max(np.abs(wpos))) if len(wpos) > 0 else 0.0
    pre_scale = raw_max if (math.isfinite(raw_max) and raw_max > 1e100) else 1.0
    w_pre = (wpos / pre_scale) if pre_scale != 1.0 else wpos
    cent = w_pre.mean(axis=0)
    w_shifted = w_pre - cent
    coord_max = float(np.max(np.abs(w_shifted))) if len(w_shifted) > 0 else 0.0
    post_scale = coord_max if (math.isfinite(coord_max) and coord_max > 1e80) else 1.0
    v_scale = pre_scale * post_scale
    w_safe = (w_shifted / post_scale) if post_scale != 1.0 else w_shifted

    tri_p0 = w_safe[c0]
    comp_cent = np.zeros((K, 3), dtype=np.float64)
    np.add.at(comp_cent, comp_id, tri_p0)
    comp_cent /= comp_tris[:, None]
    ref_c = comp_cent[comp_id]
    tri_vol6 = np.einsum("ij,ij->i", tri_p0 - ref_c, np.cross(w_safe[c1] - ref_c, w_safe[c2] - ref_c))
    comp_signed_vol = np.bincount(comp_id, weights=tri_vol6, minlength=K) / 6.0

    closed_mask = (comp_bnd_edges == 0) & (comp_nm_edges == 0) & (comp_tris >= 4)
    if np.any(closed_mask):
        closed_vols = comp_signed_vol[closed_mask]
        inverted_closed_components = int(np.sum((~np.isfinite(closed_vols)) | (closed_vols <= 0.0)))
        min_cv_raw = float(np.min(closed_vols)) * (v_scale ** 3) if v_scale == 1.0 else float(np.min(closed_vols))
        min_closed_comp_vol_m3 = min_cv_raw if math.isfinite(min_cv_raw) else None
    else:
        inverted_closed_components = 0
        min_closed_comp_vol_m3 = None

    v0 = w_safe[c0]
    v1 = w_safe[c1]
    v2 = w_safe[c2]
    sv_raw = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if v_scale == 1.0 and math.isfinite(sv_raw):
        signed_vol = sv_raw
    else:
        signed_vol = float(np.clip(sv_raw, -1e12, 1e12)) if math.isfinite(sv_raw) else 0.0
    return {
        "boundary_edges": boundary_edges,
        "winding_mismatch_edges": winding_mismatch_edges,
        "signed_volume_m3": signed_vol,
        "inverted_closed_components": inverted_closed_components,
        "min_closed_comp_vol_m3": min_closed_comp_vol_m3,
    }


def compute_triangle_quality(pos, idx):
    pos_arr = np.asarray(pos, dtype=np.float64)
    idx_arr = np.asarray(idx, dtype=np.int64)
    finite_v = np.all(np.isfinite(pos_arr), axis=1) if len(pos_arr) else np.zeros(0, dtype=bool)
    if len(idx_arr) > 0 and len(pos_arr) > 0:
        in_b = np.all((idx_arr >= 0) & (idx_arr < len(pos_arr)), axis=1)
        idx_b = idx_arr[in_b]
        idx_f = idx_b[np.all(finite_v[idx_b], axis=1)]
    else:
        idx_f = np.zeros((0, 3), dtype=np.int64)

    bad_tri_count = int(len(idx_arr) - len(idx_f))
    if len(idx_f) == 0:
        return {
            "degen_tris": bad_tri_count,
            "zero_edges": 0,
            "edge_p50_mm": 0.0,
            "edge_p95_mm": 0.0,
            "aspect_p50": 0.0,
            "aspect_p95": 0.0,
            "sliver_pct": 0.0,
        }

    v0, v1, v2 = pos_arr[idx_f[:, 0]], pos_arr[idx_f[:, 1]], pos_arr[idx_f[:, 2]]
    dv01 = v1 - v0
    dv12 = v2 - v1
    dv20 = v0 - v2
    max_d = float(max(np.max(np.abs(dv01)), np.max(np.abs(dv12)), np.max(np.abs(dv20))))
    q_scale = max_d if (math.isfinite(max_d) and max_d > 1e100) else 1.0
    if q_scale > 1.0:
        dv01_s, dv12_s, dv20_s = dv01 / q_scale, dv12 / q_scale, dv20 / q_scale
        e0_s = np.linalg.norm(dv01_s, axis=1)
        e1_s = np.linalg.norm(dv12_s, axis=1)
        e2_s = np.linalg.norm(dv20_s, axis=1)
        area_s = 0.5 * np.linalg.norm(np.cross(dv01_s, -dv20_s), axis=1)
        degen = bad_tri_count + int(np.sum(area_s < 1e-20))
        zero_e = int(np.sum((e0_s < 1e-12) | (e1_s < 1e-12) | (e2_s < 1e-12)))
        emax_s = np.maximum(np.maximum(e0_s, e1_s), e2_s)
        s_s = 0.5 * (e0_s + e1_s + e2_s)
        inrad_s = area_s / np.maximum(s_s, 1e-18)
        asp = emax_s / np.maximum(2.0 * inrad_s, 1e-18)
        all_e = np.minimum(np.concatenate([e0_s, e1_s, e2_s]) * min(q_scale, 1e12), 1e15) * 1000.0
    else:
        e0 = np.linalg.norm(dv01, axis=1)
        e1 = np.linalg.norm(dv12, axis=1)
        e2 = np.linalg.norm(dv20, axis=1)
        area = 0.5 * np.linalg.norm(np.cross(dv01, -dv20), axis=1)
        degen = bad_tri_count + int(np.sum((~np.isfinite(area)) | (area < 1e-10)))
        zero_e = int(np.sum((e0 < 1e-7) | (e1 < 1e-7) | (e2 < 1e-7)))
        emax = np.maximum(np.maximum(e0, e1), e2)
        s = 0.5 * (e0 + e1 + e2)
        inrad = area / np.maximum(s, 1e-12)
        asp = emax / np.maximum(2.0 * inrad, 1e-12)
        all_e = np.concatenate([e0, e1, e2]) * 1000.0
    asp = np.nan_to_num(asp, nan=1e6, posinf=1e6, neginf=0.0)
    all_e = np.nan_to_num(all_e, nan=0.0, posinf=1e12, neginf=0.0)
    return {
        "degen_tris": degen,
        "zero_edges": zero_e,
        "edge_p50_mm": round(float(np.percentile(all_e, 50)), 2),
        "edge_p95_mm": round(float(np.percentile(all_e, 95)), 2),
        "aspect_p50": round(float(np.percentile(asp, 50)), 2),
        "aspect_p95": round(float(np.percentile(asp, 95)), 2),
        "sliver_pct": round(float(np.mean(asp > 5.0)) * 100.0, 2),
    }
