"""Shared mesh geometry primitives: sphere fitting, exact point-to-triangle distance, components, loops, and chin detection."""

from collections import defaultdict
import heapq
import math

import numpy as np

try:
    from scipy.sparse import csr_matrix as _csr_matrix
    from scipy.sparse.csgraph import connected_components as _csgraph_cc, dijkstra as _csgraph_dijkstra
    _HAS_SCIPY_CSGRAPH = True
except ImportError:
    _csr_matrix = None
    _csgraph_cc = None
    _csgraph_dijkstra = None
    _HAS_SCIPY_CSGRAPH = False

try:
    from scipy.spatial import cKDTree as _cKDTree
    _HAS_SCIPY_KDTREE = True
except ImportError:
    _cKDTree = None
    _HAS_SCIPY_KDTREE = False


def fit_sphere_lstsq(pts):
    """Conditioned algebraic least-squares sphere fit returning (center, radius, rms) or None."""
    if len(pts) < 12:
        return None
    ref_o = pts.mean(axis=0)
    q = pts - ref_o[None, :]
    A_sph = np.column_stack([2.0 * q, np.ones(len(q), dtype=np.float64)])
    rhs_sph = np.sum(q * q, axis=1)
    try:
        sol, _, rank, _ = np.linalg.lstsq(A_sph, rhs_sph, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank != 4 or not np.all(np.isfinite(sol)):
        return None
    dc = sol[:3]
    r2_fit = float(sol[3] + np.dot(dc, dc))
    if r2_fit <= 0.0:
        return None
    r_fit = math.sqrt(r2_fit)
    center = ref_o + dc
    dists = np.linalg.norm(pts - center[None, :], axis=1)
    rms = float(np.sqrt(np.mean((dists - r_fit) ** 2)))
    return center, r_fit, rms


_fit_sphere_lstsq = fit_sphere_lstsq


def point_to_tris_min_mm(pts, tri_v0, tri_v1, tri_v2, prebuilt_tree=None, prebuilt_bounds=None):
    """Exact vectorized Eberly 6-region point-to-triangle nearest distance in mm with per-chunk AABB pruning
    and exact 3-edge fallback for needle/degenerate triangles."""
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float64)
    if len(tri_v0) == 0:
        return np.full(len(pts), 1e9, dtype=np.float64)

    fin_t = (
        np.all(np.isfinite(tri_v0), axis=1)
        & np.all(np.isfinite(tri_v1), axis=1)
        & np.all(np.isfinite(tri_v2), axis=1)
    )
    if not np.all(fin_t):
        tri_v0 = tri_v0[fin_t]
        tri_v1 = tri_v1[fin_t]
        tri_v2 = tri_v2[fin_t]
        prebuilt_tree = None
        prebuilt_bounds = None
        if len(tri_v0) == 0:
            return np.full(len(pts), 1e9, dtype=np.float64)

    use_cull = (len(tri_v0) >= 256)
    tri_lo = tri_hi = v_tree = None
    if use_cull:
        if prebuilt_bounds is not None and len(prebuilt_bounds[0]) == len(tri_v0):
            tri_lo, tri_hi = prebuilt_bounds
        else:
            tri_lo = np.minimum(np.minimum(tri_v0, tri_v1), tri_v2)
            tri_hi = np.maximum(np.maximum(tri_v0, tri_v1), tri_v2)
        if prebuilt_tree is not None:
            v_tree = prebuilt_tree
        elif _HAS_SCIPY_KDTREE and _cKDTree is not None:
            v_tree = _cKDTree(tri_v0)

    def _tri_precomp(t0, t1, t2):
        e0_ = t1 - t0
        e1_ = t2 - t0
        a_ = np.sum(e0_ * e0_, axis=1)
        b_ = np.sum(e0_ * e1_, axis=1)
        c_ = np.sum(e1_ * e1_, axis=1)
        det_ = a_ * c_ - b_ * b_
        return (
            e0_, e1_, a_, b_, c_, det_,
            np.maximum(a_ - 2.0 * b_ + c_, 1e-20),
            np.maximum(a_, 1e-20),
            np.maximum(c_, 1e-20),
            np.maximum(det_, 1e-20),
            det_ <= 1e-18 * np.maximum(a_ * c_, 1.0),
        )

    pre_vals = None if use_cull else _tri_precomp(tri_v0, tri_v1, tri_v2)

    out = np.full(len(pts), 1e9, dtype=np.float64)
    fin_p_all = np.all(np.isfinite(pts), axis=1)
    for st in range(0, len(pts), 64):
        en = min(len(pts), st + 64)
        fp_c = fin_p_all[st:en]
        if not np.any(fp_c):
            continue
        P = pts[st:en][fp_c]
        if use_cull:
            p_lo = P.min(axis=0)
            p_hi = P.max(axis=0)
            if v_tree is not None:
                ub_d, _ = v_tree.query(P, k=1)
                pad = float(np.max(ub_d)) + 1e-5
            else:
                step_u = max(1, len(tri_v0) // 256)
                d2_u = np.sum((P[:, None, :] - tri_v0[None, ::step_u, :]) ** 2, axis=2)
                pad = float(np.sqrt(np.max(d2_u.min(axis=1)))) + 1e-5
            t_keep = np.all((tri_hi >= p_lo - pad) & (tri_lo <= p_hi + pad), axis=1)
            if not np.any(t_keep):
                t_keep = np.ones(len(tri_v0), dtype=bool)
            tv0, tv1, tv2 = tri_v0[t_keep], tri_v1[t_keep], tri_v2[t_keep]
            e0, e1, a, b, c, det, denom, a_safe, c_safe, det_safe, degen_m = _tri_precomp(tv0, tv1, tv2)
        else:
            tv0, tv1, tv2 = tri_v0, tri_v1, tri_v2
            e0, e1, a, b, c, det, denom, a_safe, c_safe, det_safe, degen_m = pre_vals

        v0p = tv0[None, :, :] - P[:, None, :]
        d = np.sum(e0[None, :, :] * v0p, axis=2)
        e = np.sum(e1[None, :, :] * v0p, axis=2)

        s = b[None, :] * e - c[None, :] * d
        t = b[None, :] * d - a[None, :] * e

        s_r4 = np.where(d < 0.0, np.clip(-d / a_safe[None, :], 0.0, 1.0), 0.0)
        t_r4 = np.where(d < 0.0, 0.0, np.where(e >= 0.0, 0.0, np.clip(-e / c_safe[None, :], 0.0, 1.0)))
        s_r3 = np.zeros_like(s)
        t_r3 = np.clip(-e / c_safe[None, :], 0.0, 1.0)
        s_r5 = np.clip(-d / a_safe[None, :], 0.0, 1.0)
        t_r5 = np.zeros_like(t)
        s_r0 = s / det_safe[None, :]
        t_r0 = t / det_safe[None, :]

        tmp0_2 = b[None, :] + d
        tmp1_2 = c[None, :] + e
        numer_2 = tmp1_2 - tmp0_2
        s_r2_hyp = np.clip(numer_2 / denom[None, :], 0.0, 1.0)
        t_r2_hyp = 1.0 - s_r2_hyp
        t_r2_edge = np.where(e >= 0.0, 0.0, np.where(tmp1_2 <= 0.0, 1.0, np.clip(-e / c_safe[None, :], 0.0, 1.0)))
        cond_r2 = tmp1_2 > tmp0_2
        s_r2 = np.where(cond_r2, s_r2_hyp, 0.0)
        t_r2 = np.where(cond_r2, t_r2_hyp, t_r2_edge)

        tmp0_6 = b[None, :] + e
        tmp1_6 = a[None, :] + d
        numer_6 = tmp1_6 - tmp0_6
        t_r6_hyp = np.clip(numer_6 / denom[None, :], 0.0, 1.0)
        s_r6_hyp = 1.0 - t_r6_hyp
        s_r6_edge = np.where(d >= 0.0, 0.0, np.where(tmp1_6 <= 0.0, 1.0, np.clip(-d / a_safe[None, :], 0.0, 1.0)))
        cond_r6 = tmp1_6 > tmp0_6
        s_r6 = np.where(cond_r6, s_r6_hyp, s_r6_edge)
        t_r6 = np.where(cond_r6, t_r6_hyp, 0.0)

        numer_1 = (c[None, :] + e) - (b[None, :] + d)
        s_r1 = np.clip(numer_1 / denom[None, :], 0.0, 1.0)
        t_r1 = 1.0 - s_r1

        in_le = (s + t) <= det[None, :]
        u = np.where(
            in_le,
            np.where(s < 0.0, np.where(t < 0.0, s_r4, s_r3), np.where(t < 0.0, s_r5, s_r0)),
            np.where(s < 0.0, s_r2, np.where(t < 0.0, s_r6, s_r1)),
        )
        v = np.where(
            in_le,
            np.where(s < 0.0, np.where(t < 0.0, t_r4, t_r3), np.where(t < 0.0, t_r5, t_r0)),
            np.where(s < 0.0, t_r2, np.where(t < 0.0, t_r6, t_r1)),
        )
        cl = tv0[None, :, :] + u[:, :, None] * e0[None, :, :] + v[:, :, None] * e1[None, :, :]
        d2 = np.sum((P[:, None, :] - cl) ** 2, axis=2)

        if np.any(degen_m):
            dg_idx = np.flatnonzero(degen_m)
            dv0, dv1, dv2 = tv0[dg_idx], tv1[dg_idx], tv2[dg_idx]
            best_dg = np.full((len(P), len(dg_idx)), np.inf, dtype=np.float64)
            for sa, sb in ((dv0, dv1), (dv0, dv2), (dv1, dv2)):
                seg = sb - sa
                s2 = np.sum(seg * seg, axis=1)
                ap = P[:, None, :] - sa[None, :, :]
                tau = np.where(s2[None, :] > 1e-24, np.clip(np.sum(ap * seg[None, :, :], axis=2) / np.maximum(s2[None, :], 1e-24), 0.0, 1.0), 0.0)
                diff_s = ap - tau[:, :, None] * seg[None, :, :]
                best_dg = np.minimum(best_dg, np.sum(diff_s * diff_s, axis=2))
            d2[:, dg_idx] = best_dg

        chunk_res = np.sqrt(np.maximum(d2.min(axis=1), 0.0)) * 1000.0
        out_slice = out[st:en]
        out_slice[fp_c] = chunk_res
    return out


def mesh_components(pos_arr, idx_arr):
    nv = len(pos_arr)
    if nv == 0:
        return []
    idx_a = np.asarray(idx_arr, dtype=np.int64)
    if len(idx_a) == 0:
        return [[i] for i in range(nv)]
    if _HAS_SCIPY_CSGRAPH:
        valid = np.all((idx_a >= 0) & (idx_a < nv), axis=1)
        ia = idx_a[valid]
        if len(ia) > 0:
            u = np.concatenate([ia[:, 0], ia[:, 1]])
            v = np.concatenate([ia[:, 1], ia[:, 2]])
            adj = _csr_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(nv, nv))
            n_comp, labels = _csgraph_cc(adj, directed=False, return_labels=True)
            order = np.argsort(labels, kind="mergesort")
            counts = np.bincount(labels[order], minlength=int(n_comp))
            groups = np.split(order, np.cumsum(counts)[:-1])
            return sorted((g.tolist() for g in groups if len(g) > 0), key=len, reverse=True)
        return [[i] for i in range(nv)]

    par = list(range(nv))

    def _find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b, c in idx_a.tolist():
        if not (0 <= a < nv and 0 <= b < nv and 0 <= c < nv):
            continue
        ra, rb, rc = _find(a), _find(b), _find(c)
        if ra != rb:
            par[rb] = ra
        if ra != rc:
            par[rc] = ra
    groups = defaultdict(list)
    for vi in range(nv):
        groups[_find(vi)].append(vi)
    return sorted(groups.values(), key=len, reverse=True)


def welded_mesh_components(pos_arr, idx_arr, quant=1e5, seam_edges_only=False):
    """Connected components after position-welding (1e-5 m = 0.01 mm) so UV/hard-edge seams don't split shells."""
    nv = len(pos_arr)
    if nv == 0:
        return []
    idx_a = np.asarray(idx_arr, dtype=np.int64)
    if len(idx_a) == 0:
        return [[i] for i in range(nv)]
    valid = np.all((idx_a >= 0) & (idx_a < nv), axis=1)
    ia = idx_a[valid]
    if len(ia) == 0:
        return [[i] for i in range(nv)]
    if seam_edges_only:
        e01 = np.sort(ia[:, [0, 1]], axis=1)
        e12 = np.sort(ia[:, [1, 2]], axis=1)
        e20 = np.sort(ia[:, [2, 0]], axis=1)
        all_e = np.vstack([e01, e12, e20])
        keys_e = all_e[:, 0].astype(np.uint64) * np.uint64(nv) + all_e[:, 1].astype(np.uint64)
        uk, cnt = np.unique(keys_e, return_counts=True)
        b_keys = uk[cnt == 1]
        if len(b_keys) == 0:
            return mesh_components(pos_arr, ia)
        b_u = (b_keys // np.uint64(nv)).astype(np.int64)
        b_v = (b_keys % np.uint64(nv)).astype(np.int64)
        bnd_verts = np.unique(np.concatenate([b_u, b_v]))
        inv = np.arange(nv, dtype=np.int64)
        bp = pos_arr[bnd_verts]
        if float(np.max(np.abs(bp))) < 1e12:
            bq = np.round(bp * quant).astype(np.int64)
            _, b_inv = np.unique(bq, axis=0, return_inverse=True)
        else:
            _, b_inv = np.unique(bp, axis=0, return_inverse=True)
        first_rep = np.full(int(b_inv.max()) + 1, -1, dtype=np.int64)
        for bi_i, gv in enumerate(bnd_verts.tolist()):
            gid = int(b_inv[bi_i])
            if first_rep[gid] < 0:
                first_rep[gid] = gv
            inv[gv] = first_rep[gid]
        _, inv = np.unique(inv, return_inverse=True)
    else:
        if float(np.max(np.abs(pos_arr))) < 1e12:
            q = np.round(pos_arr * quant).astype(np.int64)
            _, inv = np.unique(q, axis=0, return_inverse=True)
        else:
            _, inv = np.unique(pos_arr, axis=0, return_inverse=True)
    nw = int(inv.max()) + 1
    wia = inv[ia]
    if _HAS_SCIPY_CSGRAPH:
        u = np.concatenate([wia[:, 0], wia[:, 1]])
        v = np.concatenate([wia[:, 1], wia[:, 2]])
        adj = _csr_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(nw, nw))
        n_groups, w_labels = _csgraph_cc(adj, directed=False, return_labels=True)
        n_groups = int(n_groups)
        labels = w_labels[inv]
    else:
        w_comps = mesh_components(np.zeros((nw, 3), dtype=np.float64), wia)
        w_to_cid = np.full(nw, -1, dtype=np.int32)
        for cid, wc in enumerate(w_comps):
            w_to_cid[np.asarray(wc, dtype=np.int64)] = cid
        n_groups = len(w_comps)
        labels = w_to_cid[inv]
    order = np.argsort(labels, kind="mergesort")
    counts = np.bincount(labels[order], minlength=n_groups)
    groups = np.split(order, np.cumsum(counts)[:-1])
    return sorted((g.tolist() for g in groups if len(g) > 0), key=len, reverse=True)


_welded_mesh_components = welded_mesh_components


def hair_strand_terminal_caps(cp, sub_idx):
    """Identify topological terminal end-cap vertex masks via 2-pass shortest-path graph diameter."""
    n = len(cp)
    if n < 6 or len(sub_idx) == 0:
        return None, None, 0.0, None, None
    if float(np.max(np.abs(cp))) < 1e12:
        q = np.round(cp * 1e5).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
    else:
        inv = np.arange(n, dtype=np.int64)
    nw = int(inv.max()) + 1
    if nw < 4:
        return None, None, 0.0, None, None

    w_pos = np.zeros((nw, 3), dtype=np.float64)
    w_pos[inv] = cp
    wt = inv[sub_idx]
    e_a = np.concatenate([wt[:, 0], wt[:, 1], wt[:, 2]])
    e_b = np.concatenate([wt[:, 1], wt[:, 2], wt[:, 0]])
    keep = e_a != e_b
    if not np.any(keep):
        return None, None, 0.0, None, None
    ea = np.minimum(e_a[keep], e_b[keep])
    eb = np.maximum(e_a[keep], e_b[keep])
    uk = np.unique((ea.astype(np.uint64) << 32) | eb.astype(np.uint64))
    ua = (uk >> 32).astype(np.int64)
    ub = (uk & 0xFFFFFFFF).astype(np.int64)
    elens = np.maximum(np.linalg.norm(w_pos[ub] - w_pos[ua], axis=1), 1e-6)

    if _HAS_SCIPY_CSGRAPH and _csgraph_dijkstra is not None:
        g_csr = _csr_matrix(
            (np.concatenate([elens, elens]), (np.concatenate([ua, ub]), np.concatenate([ub, ua]))),
            shape=(nw, nw),
        )

        def _dijkstra(src):
            return np.asarray(_csgraph_dijkstra(g_csr, directed=False, indices=int(src)), dtype=np.float64)
    else:
        adj = [[] for _ in range(nw)]
        for u_i, v_i, w_i in zip(ua.tolist(), ub.tolist(), elens.tolist()):
            adj[u_i].append((v_i, w_i))
            adj[v_i].append((u_i, w_i))

        def _dijkstra(src):
            dist = [float("inf")] * nw
            dist[src] = 0.0
            pq = [(0.0, src)]
            while pq:
                d, u_c = heapq.heappop(pq)
                if d > dist[u_c]:
                    continue
                for v_c, w_c in adj[u_c]:
                    nd = d + w_c
                    if nd < dist[v_c]:
                        dist[v_c] = nd
                        heapq.heappush(pq, (nd, v_c))
            return np.asarray(dist, dtype=np.float64)

    s0 = int(inv[int(np.argmin(cp[:, 1]))])
    d0 = _dijkstra(s0)
    fin0 = np.isfinite(d0)
    if int(np.sum(fin0)) < 4:
        return None, None, 0.0, None, None
    end_a = int(np.argmax(np.where(fin0, d0, -1.0)))
    da = _dijkstra(end_a)
    fina = np.isfinite(da)
    end_b = int(np.argmax(np.where(fina, da, -1.0)))
    arc_len = float(da[end_b])
    if not math.isfinite(arc_len) or arc_len < 1e-3:
        return None, None, 0.0, None, None
    db = _dijkstra(end_b)

    da_orig, db_orig = da[inv], db[inv]
    cap_rad = min(0.014, max(0.0055, 0.13 * arc_len))
    cap_a = np.isfinite(da_orig) & (da_orig <= cap_rad) & (da_orig <= db_orig)
    cap_b = np.isfinite(db_orig) & (db_orig <= cap_rad) & (db_orig < da_orig)
    if not np.any(cap_a):
        cap_a = (inv == end_a)
    if not np.any(cap_b):
        cap_b = (inv == end_b)
    return cap_a, cap_b, arc_len, da_orig, db_orig


_hair_strand_terminal_caps = hair_strand_terminal_caps


def extract_open_boundary_loops(mesh_parts):
    """Merge primitives of a role and extract individual connected open boundary loops (each >= 6 verts)."""
    if not mesh_parts:
        return []
    pos_list, idx_list = [], []
    v_off = 0
    for p_a, i_a in mesh_parts:
        if len(p_a) < 3 or len(i_a) == 0 or not np.all(np.isfinite(p_a)):
            continue
        pos_list.append(p_a)
        idx_list.append(i_a + v_off)
        v_off += len(p_a)
    if not pos_list:
        return []
    pos_a = np.vstack(pos_list)
    idx_a = np.vstack(idx_list)
    if float(np.max(np.abs(pos_a))) < 1e12:
        q = np.round(pos_a * 1e5).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
    else:
        _, inv = np.unique(pos_a, axis=0, return_inverse=True)
    wt = inv[idx_a]
    wt = wt[(wt[:, 0] != wt[:, 1]) & (wt[:, 1] != wt[:, 2]) & (wt[:, 2] != wt[:, 0])]
    if len(wt) == 0:
        return []
    nw = int(inv.max()) + 1
    all_he = np.vstack([wt[:, [0, 1]], wt[:, [1, 2]], wt[:, [2, 0]]])
    all_tri = np.tile(np.arange(len(wt), dtype=np.int64), 3)
    all_e = np.sort(all_he, axis=1)
    ek = all_e[:, 0].astype(np.uint64) * np.uint64(nw) + all_e[:, 1].astype(np.uint64)
    _, first_idx, cnt = np.unique(ek, return_index=True, return_counts=True)
    b_sel = first_idx[cnt == 1]
    b_he = all_he[b_sel]
    b_tri = all_tri[b_sel]
    if len(b_he) == 0:
        return []
    w_pos = np.zeros((nw, 3), dtype=np.float64)
    w_pos[inv] = pos_a
    out_edges = defaultdict(list)
    for ei, (u_b, v_b) in enumerate(b_he.tolist()):
        out_edges[u_b].append((ei, v_b))

    # Build incident triangle-fan adjacency ONLY for bow-tie boundary vertices (out-degree >= 2)
    bowtie_verts = {u for u, el in out_edges.items() if len(el) >= 2}
    vert_tris = defaultdict(list)
    if bowtie_verts:
        for ti, (a, b, c) in enumerate(wt.tolist()):
            if a in bowtie_verts:
                vert_tris[a].append((ti, b, c))
            if b in bowtie_verts:
                vert_tris[b].append((ti, c, a))
            if c in bowtie_verts:
                vert_tris[c].append((ti, a, b))

    fan_dist_cache = {}

    def _fan_dists(v_center, start_tri):
        key = (v_center, start_tri)
        if key in fan_dist_cache:
            return fan_dist_cache[key]
        tlist = vert_tris.get(v_center)
        if not tlist:
            fan_dist_cache[key] = {}
            return {}
        spoke_to_tris = defaultdict(list)
        tri_spokes = {}
        for ti, o1, o2 in tlist:
            spoke_to_tris[o1].append(ti)
            spoke_to_tris[o2].append(ti)
            tri_spokes[ti] = (o1, o2)
        dists = {start_tri: 0}
        q_bfs = [start_tri]
        qi = 0
        while qi < len(q_bfs):
            t_cur = q_bfs[qi]
            qi += 1
            d_cur = dists[t_cur]
            for sp in tri_spokes.get(t_cur, ()):
                for t_nb in spoke_to_tris.get(sp, ()):
                    if t_nb not in dists:
                        dists[t_nb] = d_cur + 1
                        q_bfs.append(t_nb)
        fan_dist_cache[key] = dists
        return dists

    used_e = [False] * len(b_he)
    loops = []
    for start_ei in range(len(b_he)):
        if used_e[start_ei]:
            continue
        used_e[start_ei] = True
        u0, cur = int(b_he[start_ei, 0]), int(b_he[start_ei, 1])
        cur_tri = int(b_tri[start_ei])
        prev = u0
        ring = [u0]
        pos_in_ring = {u0: 0}
        while cur not in pos_in_ring:
            pos_in_ring[cur] = len(ring)
            ring.append(cur)
            cands = [(ei, nb) for ei, nb in out_edges.get(cur, ()) if not used_e[ei]]
            if not cands:
                break
            if len(cands) == 1:
                nxt_ei, nxt = cands[0]
            else:
                d_in = w_pos[cur] - w_pos[prev]
                dn_in = float(np.linalg.norm(d_in))
                if dn_in > 1e-9:
                    d_in = d_in / dn_in
                f_dists = _fan_dists(cur, cur_tri)
                best_c = cands[0]
                best_key = (1, 1 << 30, -2.0)
                for ei, nb in cands:
                    t_cand = int(b_tri[ei])
                    in_fan = 0 if t_cand in f_dists else 1
                    f_hop = f_dists.get(t_cand, 1 << 30)
                    d_out = w_pos[nb] - w_pos[cur]
                    dn_out = float(np.linalg.norm(d_out))
                    sc_d = float(np.dot(d_in, d_out / dn_out)) if dn_out > 1e-9 else 0.0
                    cand_key = (in_fan, f_hop, -sc_d)
                    if cand_key < best_key:
                        best_key = cand_key
                        best_c = (ei, nb)
                nxt_ei, nxt = best_c
            used_e[nxt_ei] = True
            cur_tri = int(b_tri[nxt_ei])
            prev, cur = cur, nxt
        if cur in pos_in_ring:
            cycle = ring[pos_in_ring[cur]:]
            if len(cycle) >= 6:
                loops.append(w_pos[np.asarray(cycle, dtype=np.int64)])
    return loops


_extract_open_boundary_loops = extract_open_boundary_loops


def find_chin_bin_open_mouth_safe(z_prof, b_nose, depth_scale):
    """Find chin bin below nose without dipping into an open/parted mouth cavity."""
    nbins = len(z_prof)
    b_lo_ref = min(b_nose, max(1, int(0.15 * nbins)))
    z_ref = float(np.percentile(z_prof[b_lo_ref:b_nose + 1], 70))
    b_sub_hi = max(1, b_nose - max(2, int(0.15 * b_nose)))
    z_max_sub = float(np.max(z_prof[:b_sub_hi + 1]))
    z_chin_cap = min(z_max_sub, z_ref)
    rise_min = max(1e-4, 0.12 * depth_scale)

    z_min = float(z_prof[0])
    z_max_init = float(z_prof[0])
    found_rise = False
    broke_at_dip = False
    b_peak = 0
    z_peak = float(z_prof[0])

    for b in range(1, b_nose + 1):
        zb = float(z_prof[b])
        if not found_rise:
            if (
                z_max_init >= z_prof[b_nose] - 0.30 * depth_scale
                and (z_max_init - zb) >= 0.18 * depth_scale
                and (z_max_init - z_min) < rise_min
            ):
                return None
            if zb < z_min:
                z_min = zb
            if zb > z_max_init:
                z_max_init = zb
            if (zb - z_min) >= max(rise_min, 0.45 * (z_chin_cap - z_min)) and zb >= z_min + 0.55 * max(rise_min, z_ref - z_min):
                found_rise = True
                b_peak = b
                z_peak = zb
        else:
            if zb >= z_peak:
                z_peak = zb
                b_peak = b
            elif zb < z_peak - 0.04 * depth_scale:
                broke_at_dip = True
                break

    if not found_rise:
        return None

    b_throat = int(np.argmin(z_prof[:b_peak + 1]))
    z_neck_min = float(z_prof[b_throat])
    z_above = z_peak if broke_at_dip else float(np.percentile(z_prof[b_throat:b_nose + 1], 70))
    if (z_above - z_neck_min) < rise_min:
        return None
    thresh = z_neck_min + 0.28 * (z_above - z_neck_min)
    chin_b = b_peak
    for b in range(b_peak, b_throat - 1, -1):
        if float(z_prof[b]) >= thresh:
            chin_b = b
        else:
            break
    if chin_b <= b_throat or chin_b >= b_nose or chin_b > b_sub_hi:
        return None
    return chin_b


_find_chin_bin_open_mouth_safe = find_chin_bin_open_mouth_safe
_find_chin_bin_open_mouth_safe_aa = find_chin_bin_open_mouth_safe


def _midline_z_profile_chin_and_nose(mid_y, mid_z, raw_ymin, top_y, depth_scale):
    if len(mid_y) < 8:
        return None, None, None
    nbins = 48
    edges = np.linspace(raw_ymin, top_y, nbins + 1)
    z_prof = np.full(nbins, np.nan, dtype=np.float64)
    for b in range(nbins):
        m = (mid_y >= edges[b]) & (mid_y <= edges[b + 1])
        if np.any(m):
            z_prof[b] = float(mid_z[m].max())
    valid = np.isfinite(z_prof)
    if int(np.sum(valid)) < 6:
        return None, None, None
    b_idx = np.arange(nbins)
    z_prof = np.interp(b_idx, b_idx[valid], z_prof[valid])
    y_cent = 0.5 * (edges[:-1] + edges[1:])
    b_lo = max(1, int(0.22 * nbins))
    b_hi = max(b_lo + 2, int(0.72 * nbins))
    b_nose = b_lo + int(np.argmax(z_prof[b_lo:b_hi]))
    y_nose = float(y_cent[b_nose])
    b_throat_est = int(np.argmin(z_prof[:max(1, b_nose)]))
    y_throat = float(y_cent[b_throat_est])
    chin_b = find_chin_bin_open_mouth_safe(z_prof, b_nose, depth_scale)
    chin_y = float(y_cent[chin_b]) if chin_b is not None else None
    return chin_y, y_nose, y_throat


def _chin_y_from_midline_z(mid_y, mid_z, raw_ymin, top_y, depth_scale):
    chin_y, _, _ = _midline_z_profile_chin_and_nose(mid_y, mid_z, raw_ymin, top_y, depth_scale)
    return chin_y


def _clamp_chin_fallback(fallback_y, p, x_mid, half_w, raw_ymin, top_y, y_nose, y_throat):
    """Keep fallback chin Y strictly above neck base (when neck present) and strictly below nose tip."""
    raw_h = max(1e-3, top_y - raw_ymin)
    y_hi = (y_nose - max(0.05 * raw_h, 0.008)) if y_nose is not None else (raw_ymin + 0.45 * raw_h)
    y_hi = min(y_hi, top_y - 0.35 * raw_h)
    bot_m = p[:, 1] <= raw_ymin + 0.08 * raw_h
    w_bot = float(np.percentile(np.abs(p[bot_m, 0] - x_mid), 95)) if int(np.sum(bot_m)) >= 6 else 0.0
    has_neck = (
        y_nose is not None
        and (y_nose - raw_ymin) >= 0.28 * raw_h
        and 0.18 * half_w <= w_bot <= 0.78 * half_w
    )
    if has_neck:
        y_lo = raw_ymin + max(0.06 * raw_h, 0.010)
        if y_throat is not None and raw_ymin < y_throat < y_hi - 0.02 * raw_h:
            y_lo = max(y_lo, y_throat + 0.01 * raw_h)
    else:
        y_lo = raw_ymin
    if y_hi <= y_lo:
        return min(fallback_y, y_nose - 1e-3) if y_nose is not None else fallback_y
    return float(np.clip(fallback_y, y_lo, y_hi))


def _estimate_cranial_dome_top_y(p, x_mid, half_w, raw_ymin, raw_top_y, ant=None):
    """Estimate central skull crown Y, ignoring tall narrow lateral ear/horn spikes above the forehead/crown."""
    hw = max(1e-3, float(half_w))
    central_m = np.abs(p[:, 0] - x_mid) <= 0.35 * hw
    if int(np.sum(central_m)) < 8:
        return raw_top_y
    dome_top_y = float(p[central_m, 1].max())
    sag_m = np.abs(p[:, 0] - x_mid) <= 0.18 * hw
    if int(np.sum(sag_m)) >= 6:
        sag_top_y = float(p[sag_m, 1].max())
        if dome_top_y - sag_top_y > max(0.020, 0.10 * max(1e-3, sag_top_y - raw_ymin)):
            dome_top_y = sag_top_y
    elif ant is not None and len(ant) >= 12:
        ant_c = ant[np.abs(ant[:, 0] - x_mid) <= 0.35 * hw]
        if len(ant_c) >= 6:
            dome_top_y = min(dome_top_y, float(ant_c[:, 1].max()))
    base_span = max(1e-3, dome_top_y - raw_ymin)
    if raw_top_y - dome_top_y > max(0.015, 0.08 * base_span):
        return dome_top_y
    return raw_top_y


def has_body_torso_stack(P, ymin, raw_h):
    """Return True only when P spans a full/upper body with torso/shoulders below, not a standalone head + tall ears."""
    if P is None or len(P) < 30 or raw_h <= 0.45:
        return False
    if raw_h >= 0.95:
        return True
    x_mid = float(np.median(P[:, 0]))
    abs_x = np.abs(P[:, 0] - x_mid)
    low_m = (P[:, 1] >= ymin + 0.05 * raw_h) & (P[:, 1] <= ymin + 0.55 * raw_h)
    up_m = (P[:, 1] >= ymin + 0.65 * raw_h) & (P[:, 1] <= ymin + 0.95 * raw_h)
    if int(np.sum(low_m)) < 12 or int(np.sum(up_m)) < 12:
        return False
    w_low = float(np.percentile(abs_x[low_m], 98))
    w_up = float(np.percentile(abs_x[up_m], 95))
    sag_top_m = (P[:, 1] >= ymin + 0.85 * raw_h) & (abs_x <= max(0.015, 0.35 * max(w_up, 1e-3)))
    return (w_low >= 1.25 * max(w_up, 1e-3)) and (int(np.sum(sag_top_m)) >= 4)


def detect_anterior_chin_y(p):
    """Detect chin Y via anterior midline Z-profile inflection (used by topology face-flow analyzer)."""
    raw_ymin, raw_top_y = float(p[:, 1].min()), float(p[:, 1].max())
    x_mid = float(np.median(p[:, 0]))
    z0 = float(np.median(p[:, 2]))
    z_front = float(np.percentile(p[:, 2], 99))
    z_depth = max(1e-3, z_front - z0)
    z_tol = 0.12 * z_depth
    front_v = p[p[:, 2] > z0 + z_tol]
    if len(front_v) < 60:
        front_v = p[p[:, 2] > z0]
    if len(front_v) < 10:
        return None
    half_w = max(1e-3, float(np.percentile(np.abs(front_v[:, 0] - x_mid), 98)))
    top_y = _estimate_cranial_dome_top_y(p, x_mid, half_w, raw_ymin, raw_top_y, ant=front_v)
    mid_tol = max(1e-3, 0.24 * half_w)

    mid_ant = p[(np.abs(p[:, 0] - x_mid) < mid_tol) & (p[:, 2] > z0 - 0.15 * z_depth) & (p[:, 1] <= top_y + 1e-4)]
    chin_y, y_nose, y_throat = _midline_z_profile_chin_and_nose(
        mid_ant[:, 1], mid_ant[:, 2], raw_ymin, top_y, z_depth
    )
    if chin_y is None:
        mid_f = front_v[(np.abs(front_v[:, 0] - x_mid) < mid_tol) & (front_v[:, 1] <= top_y + 1e-4)]
        if len(mid_f) < 5:
            return None
        chin_y = _clamp_chin_fallback(
            float(mid_f[:, 1].min()), p, x_mid, half_w, raw_ymin, top_y, y_nose, y_throat
        )

    return chin_y, top_y, half_w, z0, z_depth, front_v


_detect_anterior_chin_y = detect_anterior_chin_y


def detect_face_chin_y(pos, nrm, fwd_sign=1.0):
    """Detect chin Y and anterior face bounds using positions + normals (used by audit_avatar)."""
    if len(pos) < 30 or nrm is None:
        return None
    fin = np.all(np.isfinite(pos), axis=1) & np.all(np.isfinite(nrm), axis=1)
    if int(np.sum(fin)) < 30:
        return None
    p = pos[fin]
    n = nrm[fin]
    fs = 1.0 if float(fwd_sign) >= 0.0 else -1.0
    pz = p[:, 2] * fs
    nz = n[:, 2] * fs
    x_mid = float(np.median(p[:, 0]))
    z_min, z_max = float(pz.min()), float(pz.max())
    z_span = max(1e-3, z_max - z_min)
    z0 = float(np.median(pz))
    ant_mask = (nz > 0.2) & ((pz >= z0 - 0.15 * z_span) if (z_max - z0) >= 0.035 else np.ones(len(p), dtype=bool))
    if int(np.sum(ant_mask)) < 12:
        ant_mask = nz > 0.2
    ant = p[ant_mask]
    if len(ant) < 12:
        return None
    face_hw = max(1e-3, float(np.percentile(np.abs(ant[:, 0] - x_mid), 98)))
    mid_tol = max(1e-3, 0.22 * face_hw)
    mid_front = ant[np.abs(ant[:, 0] - x_mid) < mid_tol]
    if len(mid_front) < 5:
        return None

    raw_ymin, raw_top_y = float(p[:, 1].min()), float(p[:, 1].max())
    head_top_y = _estimate_cranial_dome_top_y(p, x_mid, face_hw, raw_ymin, raw_top_y, ant=ant)
    z0 = float(np.median(pz))
    z_jaw_cut = z0 if (z_max - z0) >= 0.30 * face_hw else (z_min + 0.25 * z_span)
    ant_jaw = p[(nz > 0.15) & (pz > z_jaw_cut)]
    if len(ant_jaw) < 12:
        ant_jaw = ant
    mid_ant_sel = (np.abs(p[:, 0] - x_mid) < mid_tol) & (pz >= z_min + 0.35 * z_span) & (p[:, 1] <= head_top_y + 1e-4)
    chin_y, y_nose, y_throat = _midline_z_profile_chin_and_nose(
        p[mid_ant_sel, 1], pz[mid_ant_sel], raw_ymin, head_top_y, max(1e-3, z_max - z0)
    )
    if chin_y is None:
        mid_front_c = mid_front[mid_front[:, 1] <= head_top_y + 1e-4]
        fb_min = float(mid_front_c[:, 1].min()) if len(mid_front_c) > 0 else float(mid_front[:, 1].min())
        chin_y = _clamp_chin_fallback(
            fb_min, p, x_mid, face_hw, raw_ymin, head_top_y, y_nose, y_throat
        )
    h_span = max(1e-3, head_top_y - chin_y)
    return chin_y, head_top_y, h_span, face_hw, x_mid, z_min, z_span, z_jaw_cut, ant_jaw


detect_face_chin_y_aa = detect_face_chin_y
_detect_face_chin_y_aa = detect_face_chin_y


def detect_body_head_neck_y(P, ymin, body_h):
    """Detect neck constriction Y coordinate when bare-body mesh P includes an integrated head."""
    if P is None or len(P) < 12 or not math.isfinite(ymin) or not math.isfinite(body_h) or body_h <= 1e-6:
        return None
    fin = np.all(np.isfinite(P), axis=1)
    if not np.all(fin):
        P = P[fin]
        if len(P) < 12:
            return None
    x_mid = float(np.median(P[:, 0]))
    abs_x = np.abs(P[:, 0] - x_mid)
    bands = []
    for k_s in range(28):
        f_lo = 0.44 + k_s * 0.02
        f_hi = min(1.00, f_lo + 0.03)
        bm_all = (P[:, 1] >= ymin + f_lo * body_h) & (P[:, 1] <= ymin + f_hi * body_h)
        if int(np.sum(bm_all)) < 6:
            continue
        ax_all = abs_x[bm_all]
        w_all_k = float(np.percentile(ax_all, 98))
        ax_core = ax_all[ax_all < 0.28 * body_h]
        w_core_k = float(np.percentile(ax_core, 95)) if len(ax_core) >= 6 else w_all_k
        bands.append((0.5 * (f_lo + f_hi), w_all_k, w_core_k))
    if len(bands) < 4:
        return None

    sh_cands = [b for b in bands if 0.44 <= b[0] <= 0.92]
    max_sh_w = max((b[1] for b in sh_cands), default=0.0)
    sh_top_f = max((b[0] for b in sh_cands if b[1] >= 0.80 * max_sh_w and b[1] > 0.125 * body_h), default=0.44)

    best_cand = None
    for f_n, w_all_n, w_core_n in bands:
        if not (0.48 <= f_n <= 0.92):
            continue
        if w_core_n >= 0.12 * body_h or w_all_n >= 0.15 * body_h:
            continue
        above = [b for b in bands if f_n + 0.04 - 1e-9 <= b[0] <= 0.98 + 1e-9]
        below = [b for b in bands if max(0.38, f_n - 0.20) - 1e-9 <= b[0] <= f_n - 0.02 + 1e-9]
        if len(above) < 2 or not below:
            continue
        sw_c = max(b[2] for b in above)
        above_max_x = max(b[1] for b in above)
        sh_below = max(b[1] for b in below)
        if not (
            sw_c > w_core_n * 1.18
            and sw_c <= 0.27 * body_h
            and above_max_x <= 0.29 * body_h
            and sh_below > w_core_n * 1.25
            and sh_below >= 1.02 * sw_c
        ):
            continue

        head_h = 1.0 - f_n
        sag_cran_m = (
            (P[:, 1] >= ymin + (f_n + 0.55 * head_h) * body_h)
            & (abs_x <= max(0.015, 0.32 * sw_c))
        )
        if int(np.sum(sag_cran_m)) < 4 or float(P[sag_cran_m, 1].max()) < ymin + (f_n + 0.78 * head_h) * body_h:
            continue
        mid_cran_m = (
            (P[:, 1] >= ymin + (f_n + 0.50 * head_h) * body_h)
            & (P[:, 1] <= ymin + (f_n + 0.85 * head_h) * body_h)
            & (abs_x < 0.28 * body_h)
        )
        if int(np.sum(mid_cran_m)) < 6:
            continue
        mid_cran_w = float(np.percentile(abs_x[mid_cran_m], 95))
        if mid_cran_w < max(w_core_n * 1.12, 0.62 * sw_c):
            continue

        hi_cran_m = (
            (P[:, 1] >= ymin + (f_n + 0.84 * head_h) * body_h)
            & (P[:, 1] <= ymin + (f_n + 0.96 * head_h) * body_h)
            & (abs_x < 0.28 * body_h)
        )
        if int(np.sum(hi_cran_m)) >= 4:
            hi_cran_w = float(np.percentile(abs_x[hi_cran_m], 75))
            if hi_cran_w < 0.42 * sw_c:
                continue

        crown_m = (
            (P[:, 1] >= ymin + (f_n + 0.94 * head_h) * body_h)
            & (abs_x < 0.28 * body_h)
        )
        if int(np.sum(crown_m)) >= 1:
            crown_w = float(np.percentile(abs_x[crown_m], 95))
            if crown_w >= 0.90 * sw_c:
                continue

        above_sh_prio = 0 if f_n > sh_top_f else 1
        cand_score = (above_sh_prio, w_core_n, -f_n)
        if best_cand is None or cand_score < best_cand[0]:
            best_cand = (cand_score, f_n)

    if best_cand is None:
        return None
    return ymin + best_cand[1] * body_h


_detect_body_head_neck_y = detect_body_head_neck_y
