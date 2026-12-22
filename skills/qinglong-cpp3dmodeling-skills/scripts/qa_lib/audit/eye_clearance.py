"""Dynamic eye gaze (+/-30 deg yaw, +/-20 deg pitch) and EA_blink eyelid clearance auditing."""

import math

import numpy as np

from qa_lib.gltf_io import is_int
from qa_lib.mesh_geom import fit_sphere_lstsq
from qa_lib.mesh_roles import (
    _NON_SKIN_MAT_EXCLUDE,
    eye_side_from_name as _eye_side_from_name,
    is_cornea_name,
    is_eye_shadow_name,
    is_eyeball_name,
    is_facial_skin_mesh_name,
    tokenize_name,
)


def _ray_tris_max_t(origin, dirs, v0, e1, e2, chunk=128, precomp=None):
    """Vectorized Moller-Trumbore max positive ray-triangle hit distance from one origin along K unit rays."""
    k = len(dirs)
    out = np.full(k, -1.0, dtype=np.float64)
    if k == 0 or len(v0) == 0:
        return out
    if precomp is None:
        s = origin[None, :] - v0  # (T, 3)
        q = np.cross(s, e1)       # (T, 3)
        n_neg_T = np.ascontiguousarray(np.cross(e2, e1).T)
        e2_x_s_T = np.ascontiguousarray(np.cross(e2, s).T)
        q_T = np.ascontiguousarray(q.T)
        e2_dot_q = np.einsum("tj,tj->t", e2, q)  # (T,)
    else:
        n_neg_T, e2_x_s_T, q_T, e2_dot_q = precomp
    eps = 1e-6
    for start in range(0, k, chunk):
        d = dirs[start:start + chunk]  # (C, 3)
        det = d @ n_neg_T
        valid = np.abs(det) > 1e-12
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
        u = (d @ e2_x_s_T) * inv_det
        valid &= (u >= -eps) & (u <= 1.0 + eps)
        v = (d @ q_T) * inv_det
        valid &= (v >= -eps) & ((u + v) <= 1.0 + eps)
        t = inv_det * e2_dot_q[None, :]
        valid &= (t > 1e-6)
        t[~valid] = -1.0
        out[start:start + chunk] = t.max(axis=1)
    return out


def _rot_yaw_pitch(yaw_deg, pitch_deg):
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    return ry @ rx


def _orthonormal_frame(fwd_dir):
    """Build right-handed orthonormal tangent axes (right, up, fwd) orthogonal to fwd_dir."""
    fwd = np.asarray(fwd_dir, dtype=np.float64) if fwd_dir is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fn = float(np.linalg.norm(fwd))
    fwd = (fwd / fn) if fn > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(fwd, world_up))) > 0.99:
        world_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    right = np.cross(world_up, fwd)
    rn = float(np.linalg.norm(right))
    right = (right / rn) if rn > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up = np.cross(fwd, right)
    un = float(np.linalg.norm(up))
    up = (up / un) if un > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return right, up, fwd


def _orbital_sample_pts(pos_arr, idx_arr, pivot, r_ball, r_max_eye, fwd_dir=None, is_full_sphere=True):
    """Collect orbital vertices plus centroids and edge midpoints of incident triangles to catch chord sagitta."""
    right, up, fwd = _orthonormal_frame(fwd_dir)

    rel = pos_arr - pivot[None, :]
    rel_r = rel @ right
    rel_u = rel @ up
    rel_fwd = rel @ fwd
    dist = np.linalg.norm(rel, axis=1)
    # Full-sphere eyeballs keep inner socket flanges/caruncles around the equator (rel_fwd ~ 0.1..0.24*r_ball),
    # while outerCanthusWrapDeg > 0 wraps eyelids down to ~0.26*r_ball; lens eyeballs sit further forward.
    fwd_floor = 0.26 if is_full_sphere else 0.15
    fwd_seed = max(0.08, fwd_floor - 0.04)
    r_tight = r_max_eye + 0.0005
    tri_seed_mask = (
        (rel_fwd > fwd_seed * r_ball)
        & (np.abs(rel_r) <= 1.35 * r_ball)
        & (np.abs(rel_u) <= 1.25 * r_ball)
        & (dist > 1e-4)
        & (dist <= r_max_eye + 0.004)
    )
    mask = (
        (rel_fwd > fwd_floor * r_ball)
        & (np.abs(rel_r) <= 1.30 * r_ball)
        & (np.abs(rel_u) <= 1.20 * r_ball)
        & (dist > 1e-4)
        & (dist <= r_tight)
    )
    if not np.any(tri_seed_mask) and not np.any(mask):
        return None, None
    pts_parts = []
    if np.any(mask):
        pts_parts.append(pos_arr[mask])
    if len(idx_arr) > 0 and np.any(tri_seed_mask):
        tri_m = tri_seed_mask[idx_arr[:, 0]] | tri_seed_mask[idx_arr[:, 1]] | tri_seed_mask[idx_arr[:, 2]]
        if np.any(tri_m):
            sub = idx_arr[tri_m]
            tv0, tv1, tv2 = pos_arr[sub[:, 0]], pos_arr[sub[:, 1]], pos_arr[sub[:, 2]]
            extra = np.vstack([
                (tv0 + tv1 + tv2) / 3.0,
                0.5 * (tv0 + tv1),
                0.5 * (tv1 + tv2),
                0.5 * (tv2 + tv0),
            ])
            rel_e = extra - pivot[None, :]
            rel_e_r = rel_e @ right
            rel_e_u = rel_e @ up
            rel_e_fwd = rel_e @ fwd
            dist_e = np.linalg.norm(rel_e, axis=1)
            e_mask = (
                (rel_e_fwd > fwd_floor * r_ball)
                & (np.abs(rel_e_r) <= 1.30 * r_ball)
                & (np.abs(rel_e_u) <= 1.20 * r_ball)
                & (dist_e > 1e-4)
                & (dist_e <= r_tight)
            )
            if np.any(e_mask):
                pts_parts.append(extra[e_mask])
    if not pts_parts:
        return None, None
    pts_all = np.vstack(pts_parts)
    if float(np.max(np.abs(pts_all))) < 1e12:
        _, uidx = np.unique(np.round(pts_all * 1e6).astype(np.int64), axis=0, return_index=True)
        pts_u = pts_all[uidx]
    else:
        pts_u = pts_all
    rel_u = pts_u - pivot[None, :]
    dist_u = np.linalg.norm(rel_u, axis=1)
    valid_u = dist_u > 1e-6
    if not np.any(valid_u):
        return None, None
    rel_u = rel_u[valid_u]
    dist_u = dist_u[valid_u]
    return rel_u / dist_u[:, None], dist_u


def _audit_eye_gaze_blink_clearance(world_prims, eye_bone_pos, fwd_dir=None):
    """Verify rotating Eye_L/R + Cornea_L/R never clip stationary Eye_Shadow or Face eyelids (rest + EA_blink)."""
    sides = ("left", "right")
    eye_tris = {s: [] for s in sides}
    eye_pts = {s: [] for s in sides}
    shadow_pts = {s: [] for s in sides}
    face_prims = []
    _NON_FACE_SKIN_MAT_TOKS = _NON_SKIN_MAT_EXCLUDE | {
        "hair", "eyeshadows", "eyeliners", "corneas", "eyeball", "eyeballs", "irises", "pupils",
    }

    raw_shadow_prims = []
    raw_eye_prims = []
    all_ball_pts = []
    all_cornea_pts = []
    all_shadow_pts = []
    all_face_pts = []

    for wp in world_prims:
        if wp["is_out"] or len(wp["pos"]) == 0 or len(wp["idx"]) == 0:
            continue
        mname = wp["mname"]
        pos = wp["pos"]
        if not np.all(np.isfinite(pos)):
            continue
        if is_eye_shadow_name(mname):
            raw_shadow_prims.append(wp)
            all_shadow_pts.append(pos)
        elif is_cornea_name(mname) or is_eyeball_name(mname):
            is_ball = is_eyeball_name(mname)
            raw_eye_prims.append((wp, is_ball))
            if is_ball:
                all_ball_pts.append(pos)
            else:
                all_cornea_pts.append(pos)
        elif is_facial_skin_mesh_name(mname):
            mat_toks = set(tokenize_name(wp["mat_name"] or ""))
            if not (mat_toks & _NON_FACE_SKIN_MAT_TOKS):
                face_prims.append(wp)
                all_face_pts.append(pos)

    if not face_prims:
        for wp in world_prims:
            if wp["is_out"] or len(wp["pos"]) == 0 or len(wp["idx"]) == 0 or not wp.get("m_is_body"):
                continue
            if not np.all(np.isfinite(wp["pos"])):
                continue
            mat_toks = set(tokenize_name(wp["mat_name"] or ""))
            if not (mat_toks & _NON_FACE_SKIN_MAT_TOKS):
                face_prims.append(wp)
                all_face_pts.append(wp["pos"])

    if fwd_dir is not None:
        if isinstance(fwd_dir, (int, float)):
            fwd_vec = np.array([0.0, 0.0, 1.0 if float(fwd_dir) >= 0.0 else -1.0], dtype=np.float64)
        else:
            fv = np.asarray(fwd_dir, dtype=np.float64)
            fn = float(np.linalg.norm(fv))
            fwd_vec = (fv / fn) if fn > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fwd_z = 1.0
        ball_mean_z = float(np.vstack(all_ball_pts)[:, 2].mean()) if all_ball_pts else None
        if ball_mean_z is not None and all_cornea_pts:
            dz = float(np.vstack(all_cornea_pts)[:, 2].mean()) - ball_mean_z
            if abs(dz) > 1e-4:
                fwd_z = 1.0 if dz > 0.0 else -1.0
        elif ball_mean_z is not None and all_shadow_pts:
            dz = float(np.vstack(all_shadow_pts)[:, 2].mean()) - ball_mean_z
            if abs(dz) > 1e-4:
                fwd_z = 1.0 if dz > 0.0 else -1.0
        elif ball_mean_z is not None and all_face_pts:
            dz = ball_mean_z - float(np.vstack(all_face_pts)[:, 2].mean())
            if abs(dz) > 0.005:
                fwd_z = 1.0 if dz > 0.0 else -1.0
        elif "leftEye" in eye_bone_pos and "rightEye" in eye_bone_pos:
            dx_lr = float(eye_bone_pos["leftEye"][0] - eye_bone_pos["rightEye"][0])
            if abs(dx_lr) > 1e-4:
                fwd_z = 1.0 if dx_lr > 0.0 else -1.0
        fwd_vec = np.array([0.0, 0.0, fwd_z], dtype=np.float64)

    right_vec, up_vec, fwd_vec = _orthonormal_frame(fwd_vec)

    has_both_bones = ("leftEye" in eye_bone_pos) and ("rightEye" in eye_bone_pos)
    if has_both_bones:
        l_pivot_b = np.asarray(eye_bone_pos["leftEye"], dtype=np.float64)
        r_pivot_b = np.asarray(eye_bone_pos["rightEye"], dtype=np.float64)
        eye_mid_r = 0.5 * (float(l_pivot_b @ right_vec) + float(r_pivot_b @ right_vec))
    else:
        l_pivot_b = r_pivot_b = None
        all_e_pts = all_ball_pts + all_cornea_pts
        if all_e_pts:
            er_all = np.concatenate([p @ right_vec for p in all_e_pts])
            eye_mid_r = 0.5 * (float(er_all.min()) + float(er_all.max()))
        else:
            eye_mid_r = 0.0

    def _split_side_masks(mname, pos, idx):
        explicit = _eye_side_from_name(mname)
        if explicit == "left":
            return (("left", np.ones(len(idx), dtype=bool)),)
        if explicit == "right":
            return (("right", np.ones(len(idx), dtype=bool)),)
        tri_c = (pos[idx[:, 0]] + pos[idx[:, 1]] + pos[idx[:, 2]]) / 3.0
        if has_both_bones:
            d2_l = np.sum((tri_c - l_pivot_b[None, :]) ** 2, axis=1)
            d2_r = np.sum((tri_c - r_pivot_b[None, :]) ** 2, axis=1)
            left_m = d2_l <= d2_r
        else:
            left_m = (tri_c @ right_vec) >= eye_mid_r
        return (("left", left_m), ("right", ~left_m))

    for wp in raw_shadow_prims:
        pos, idx, mname = wp["pos"], wp["idx"], wp["mname"]
        for s, mask in _split_side_masks(mname, pos, idx):
            if np.any(mask):
                sub = idx[mask]
                sv0, sv1, sv2 = pos[sub[:, 0]], pos[sub[:, 1]], pos[sub[:, 2]]
                shadow_pts[s].append(np.vstack([
                    pos[np.unique(sub)],
                    (sv0 + sv1 + sv2) / 3.0,
                    0.5 * (sv0 + sv1),
                    0.5 * (sv1 + sv2),
                    0.5 * (sv2 + sv0),
                ]))

    for wp, is_ball in raw_eye_prims:
        pos, idx, mname = wp["pos"], wp["idx"], wp["mname"]
        for s, mask in _split_side_masks(mname, pos, idx):
            if np.any(mask):
                sub = idx[mask]
                eye_tris[s].append((pos[sub[:, 0]], pos[sub[:, 1]], pos[sub[:, 2]]))
                if is_ball:
                    eye_pts[s].append(pos[np.unique(sub)])

    gaze_poses = [(yaw, pitch) for yaw in (-30.0, -15.0, 0.0, 15.0, 30.0) for pitch in (-20.0, 0.0, 20.0)]
    gaze_mats = [(_yaw, _pitch, _rot_yaw_pitch(_yaw, _pitch)) for _yaw, _pitch in gaze_poses]

    min_shadow_mm = worst_shadow_pose = None
    min_lid_mm = worst_lid_pose = None
    min_blink_mm = worst_blink_label = None
    max_aperture_ratio = None
    any_full_sphere = False
    checked_sides = []

    for s in sides:
        if not eye_tris[s]:
            continue
        v0 = np.vstack([t[0] for t in eye_tris[s]])
        v1 = np.vstack([t[1] for t in eye_tris[s]])
        v2 = np.vstack([t[2] for t in eye_tris[s]])
        all_eye_v = np.vstack([v0, v1, v2])
        e1 = v1 - v0
        e2 = v2 - v0

        is_full_sphere = False
        f_span = r_eq = 0.0
        bp = None
        if eye_pts[s]:
            bp = np.vstack(eye_pts[s])
            r_proj = bp @ right_vec
            u_proj = bp @ up_vec
            f_proj = bp @ fwd_vec
            x_span = float(r_proj.max() - r_proj.min())
            y_span = float(u_proj.max() - u_proj.min())
            f_min = float(f_proj.min())
            f_max = float(f_proj.max())
            f_span = f_max - f_min
            r_eq = 0.5 * min(x_span, y_span)
            is_full_sphere = (r_eq > 1e-4) and (f_span >= 1.5 * r_eq)

        bone_key = "leftEye" if s == "left" else "rightEye"
        if bone_key in eye_bone_pos:
            pivot = np.asarray(eye_bone_pos[bone_key], dtype=np.float64)
            r_ball = (
                float(np.median(np.linalg.norm(bp - pivot[None, :], axis=1)))
                if bp is not None
                else float(np.max(np.linalg.norm(all_eye_v - pivot[None, :], axis=1)))
            )
        elif bp is not None:
            c_r = 0.5 * (float(r_proj.min()) + float(r_proj.max()))
            c_u = 0.5 * (float(u_proj.min()) + float(u_proj.max()))
            r_ball = 0.5 * max(x_span, y_span)
            c_f = 0.5 * (f_min + f_max) if is_full_sphere else (f_max - r_eq)
            pivot = c_r * right_vec + c_u * up_vec + c_f * fwd_vec
            if is_full_sphere and len(bp) >= 24 and r_eq > 1e-4:
                rear = bp[f_proj <= float(np.median(f_proj))]
                fit = fit_sphere_lstsq(rear)
                if fit is not None:
                    c_fit, r_fit, rms = fit
                    if 0.85 * r_eq <= r_fit <= 1.15 * r_eq and rms < 0.03 * r_fit:
                        pivot = c_fit
                        r_ball = r_fit
            elif (not is_full_sphere) and len(bp) >= 16 and r_eq > 1e-4:
                rel_c = bp - pivot[None, :]
                rel_perp = rel_c - (rel_c @ fwd_vec)[:, None] * fwd_vec[None, :]
                radial_xy = np.linalg.norm(rel_perp, axis=1)
                f_p15 = float(np.percentile(f_proj, 15))
                f_p78 = float(np.percentile(f_proj, 78))
                collar = bp[(radial_xy >= 0.55 * r_eq) & (radial_xy <= 0.96 * r_eq) & (f_proj >= f_p15) & (f_proj <= f_p78)]
                if len(collar) < 8:
                    collar = bp[(radial_xy >= 0.50 * r_eq) & (radial_xy <= 0.98 * r_eq)]
                fit = fit_sphere_lstsq(collar)
                if fit is not None:
                    c_fit, r_fit, rms = fit
                    if r_eq <= r_fit <= 2.6 * r_eq and rms < 0.025 * r_fit:
                        max_depth = 1.35 * r_eq
                        apex_f = float(np.max(f_proj))
                        fit_depth = apex_f - float(c_fit @ fwd_vec)
                        if fit_depth > max_depth:
                            pivot = c_fit + fwd_vec * (fit_depth - max_depth)
                            r_ball = max_depth
                        else:
                            pivot = c_fit
                            r_ball = r_fit
        else:
            continue

        if not (math.isfinite(r_ball) and r_ball >= 0.004):
            continue
        checked_sides.append(s)
        any_full_sphere = any_full_sphere or is_full_sphere

        for fp in face_prims:
            rel_ap = fp["pos"] - pivot[None, :]
            d_piv = np.linalg.norm(rel_ap, axis=1)
            rel_fwd = rel_ap @ fwd_vec
            rim_mask = (d_piv <= 1.25 * r_ball) & (rel_fwd > 0.25 * r_ball)
            if int(np.sum(rim_mask)) >= 8:
                rim = rel_ap[rim_mask]
                rim_r = rim @ right_vec
                rim_u = rim @ up_vec
                for xc in np.linspace(-0.45, 0.45, 13):
                    sl_m = np.abs(rim_r - xc * r_ball) < 0.14 * r_ball
                    if int(np.sum(sl_m)) < 4:
                        continue
                    ys = np.sort(rim_u[sl_m])
                    diffs = np.diff(ys)
                    gi = int(np.argmax(diffs))
                    if ys[gi] < 0.25 * r_ball and ys[gi + 1] > -0.25 * r_ball:
                        hh_ratio = 0.5 * float(diffs[gi]) / r_ball
                        if max_aperture_ratio is None or hh_ratio > max_aperture_ratio:
                            max_aperture_ratio = hh_ratio
        r_max_eye = float(np.max(np.linalg.norm(all_eye_v - pivot[None, :], axis=1)))

        s_vec = pivot[None, :] - v0
        q_vec = np.cross(s_vec, e1)
        eye_precomp = (
            np.ascontiguousarray(np.cross(e2, e1).T),
            np.ascontiguousarray(np.cross(e2, s_vec).T),
            np.ascontiguousarray(q_vec.T),
            np.einsum("tj,tj->t", e2, q_vec),
        )

        # 1. Stationary Eye_Shadow vs rotated Eye + Cornea across all gaze poses
        if shadow_pts[s]:
            sp_raw = np.vstack(shadow_pts[s])
            if float(np.max(np.abs(sp_raw))) < 1e12:
                _, s_uidx = np.unique(np.round(sp_raw * 1e6).astype(np.int64), axis=0, return_index=True)
                sp = sp_raw[s_uidx]
            else:
                sp = sp_raw
            rel_s = sp - pivot[None, :]
            dist_s = np.linalg.norm(rel_s, axis=1)
            near_s = (dist_s > 1e-6) & (dist_s <= r_max_eye + 0.0005)
            if np.any(near_s):
                d_s = rel_s[near_s] / dist_s[near_s, None]
                r_s = dist_s[near_s]
                for yaw, pitch, rmat in gaze_mats:
                    d_local = d_s @ rmat
                    t_hit = _ray_tris_max_t(pivot, d_local, v0, e1, e2, precomp=eye_precomp)
                    hit_m = t_hit > 0.0
                    if np.any(hit_m):
                        clr_mm = float(np.min(r_s[hit_m] - t_hit[hit_m])) * 1000.0
                        if min_shadow_mm is None or clr_mm < min_shadow_mm:
                            min_shadow_mm = clr_mm
                            worst_shadow_pose = f"{s}(yaw={yaw:+.0f},pitch={pitch:+.0f})"

        # 2. Face anterior eyelids vs rotated Eye + Cornea (rest gaze sweep + Stage 6 EA_blink)
        orb_pad = r_max_eye + 0.025
        for fp in face_prims:
            fpos, fidx = fp["pos"], fp["idx"]
            v_near = np.all(np.abs(fpos - pivot[None, :]) <= orb_pad, axis=1)
            if not np.any(v_near):
                continue
            t_near = v_near[fidx[:, 0]] | v_near[fidx[:, 1]] | v_near[fidx[:, 2]]
            sub_t = fidx[t_near]
            if len(sub_t) > 0:
                u_verts, inv_sub = np.unique(sub_t, return_inverse=True)
                sub_pos = fpos[u_verts]
                sub_idx = inv_sub.reshape(-1, 3)
            else:
                u_verts = np.flatnonzero(v_near)
                sub_pos = fpos[u_verts]
                sub_idx = np.zeros((0, 3), dtype=np.int64)

            d_f, r_f = _orbital_sample_pts(sub_pos, sub_idx, pivot, r_ball, r_max_eye, fwd_dir=fwd_vec, is_full_sphere=is_full_sphere)
            if d_f is not None:
                for yaw, pitch, rmat in gaze_mats:
                    d_local = d_f @ rmat
                    t_hit = _ray_tris_max_t(pivot, d_local, v0, e1, e2, precomp=eye_precomp)
                    hit_m = t_hit > 0.0
                    if np.any(hit_m):
                        clr_mm = float(np.min(r_f[hit_m] - t_hit[hit_m])) * 1000.0
                        if min_lid_mm is None or clr_mm < min_lid_mm:
                            min_lid_mm = clr_mm
                            worst_lid_pose = f"{s}(yaw={yaw:+.0f},pitch={pitch:+.0f})"

            blink_deltas = fp.get("blink_deltas") or {}
            side_keys = [
                "EA_blink", "blink",
                "EA_blink_L" if s == "left" else "EA_blink_R",
                "EA_blink_smile",
                "EA_blink_smile_L" if s == "left" else "EA_blink_smile_R",
            ]
            for bk in side_keys:
                delta = blink_deltas.get(bk)
                if delta is None or len(delta) != len(fpos) or not np.all(np.isfinite(delta)):
                    continue
                sub_delta = delta[u_verts]
                if len(sub_delta) == 0 or float(np.max(np.abs(sub_delta))) < 1e-7:
                    continue
                for w_val in (0.5, 1.0):
                    bpos = sub_pos + w_val * sub_delta
                    d_b, r_b = _orbital_sample_pts(bpos, sub_idx, pivot, r_ball, r_max_eye, fwd_dir=fwd_vec, is_full_sphere=is_full_sphere)
                    if d_b is not None:
                        for yaw, pitch, rmat in gaze_mats:
                            d_local = d_b @ rmat
                            t_hit = _ray_tris_max_t(pivot, d_local, v0, e1, e2, precomp=eye_precomp)
                            hit_m = t_hit > 0.0
                            if np.any(hit_m):
                                clr_mm = float(np.min(r_b[hit_m] - t_hit[hit_m])) * 1000.0
                                if min_blink_mm is None or clr_mm < min_blink_mm:
                                    min_blink_mm = clr_mm
                                    worst_blink_label = f"{s}:{bk}@{w_val:.1f}(yaw={yaw:+.0f},pitch={pitch:+.0f})"

    return {
        "checked_sides": checked_sides,
        "min_shadow_clear_mm": round(min_shadow_mm, 3) if min_shadow_mm is not None else None,
        "worst_shadow_pose": worst_shadow_pose,
        "min_lid_clear_mm": round(min_lid_mm, 3) if min_lid_mm is not None else None,
        "worst_lid_pose": worst_lid_pose,
        "min_blink_clear_mm": round(min_blink_mm, 3) if min_blink_mm is not None else None,
        "worst_blink_label": worst_blink_label,
        "eye_aperture_radius_ratio": round(max_aperture_ratio, 3) if max_aperture_ratio is not None else None,
        "eye_full_sphere": any_full_sphere,
    }


def audit_eye_clearance(world_prims, vrm1, vrm0, human_bones_dict, world_mats):
    """Resolve leftEye/rightEye bone pivots & anterior axis from VRM 1.0/0.x and audit dynamic gaze/blink clearance."""
    eye_bone_pos = {}
    for bname in ("leftEye", "rightEye"):
        bobj = human_bones_dict.get(bname)
        if isinstance(bobj, dict):
            ni = bobj.get("node")
            if is_int(ni) and 0 <= ni < len(world_mats) and np.all(np.isfinite(world_mats[ni][:3, 3])):
                eye_bone_pos[bname] = world_mats[ni][:3, 3].copy()
    if not eye_bone_pos and isinstance(vrm0, dict):
        hb0_raw = (vrm0.get("humanoid") or {}).get("humanBones") if isinstance(vrm0.get("humanoid"), dict) else None
        if isinstance(hb0_raw, list):
            for entry0 in hb0_raw:
                if isinstance(entry0, dict) and entry0.get("bone") in ("leftEye", "rightEye"):
                    ni0 = entry0.get("node")
                    if is_int(ni0) and 0 <= ni0 < len(world_mats) and np.all(np.isfinite(world_mats[ni0][:3, 3])):
                        eye_bone_pos[entry0["bone"]] = world_mats[ni0][:3, 3].copy()
    if isinstance(vrm1, dict):
        eye_fwd_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    elif isinstance(vrm0, dict):
        eye_fwd_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        eye_fwd_dir = None
    return _audit_eye_gaze_blink_clearance(world_prims, eye_bone_pos, fwd_dir=eye_fwd_dir)
