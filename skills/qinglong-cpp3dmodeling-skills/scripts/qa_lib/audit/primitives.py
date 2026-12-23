"""Pass 1 world-primitive extraction, LBS evaluation, UV coverage, skinning weights, and mesh fingerprinting."""

from collections import defaultdict
import hashlib
import json
import math

import numpy as np

from qa_lib.audit.materials import _hash_quantized, rasterize_uv_atlas_coverage, transform_uv_khr
from qa_lib.gltf_io import (
    batch_inv_transpose_3x3,
    build_skin_joint_mats,
    compute_lbs_matrices,
    count_oob_joint_indices,
    extract_primitive_triangles,
    is_int,
    read_accessor,
)
from qa_lib.mesh_roles import (
    FINGER_CHAINS,
    LEFT_DISTAL_FINGER_BONES,
    LEFT_HAND_BONES,
    RIGHT_DISTAL_FINGER_BONES,
    RIGHT_HAND_BONES,
    is_body_mesh_name,
    is_face_mesh_name,
    is_facial_skin_mesh_name,
    is_outline_material,
)


def build_mesh_keys(meshes):
    """Disambiguate mesh names across meshes so duplicates never collide in preservation audit."""
    mesh_keys = []
    name_seen = defaultdict(int)
    for mi, m in enumerate(meshes):
        base_name = (m.get("name") if isinstance(m, dict) else None) or f"mesh_{mi}"
        base_name = str(base_name)
        occ = name_seen[base_name]
        name_seen[base_name] += 1
        mesh_keys.append(base_name if occ == 0 else f"{base_name}#{occ}")
    return mesh_keys


def _is_finite_weight(x):
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(float(x))
    except (OverflowError, TypeError, ValueError):
        return False


def validate_mesh_weights(meshes):
    """Validate mesh.weights length and finiteness against primitive morph targets across all meshes."""
    invalid_mesh_weights = []
    for mi, m in enumerate(meshes):
        if not isinstance(m, dict) or "weights" not in m:
            continue
        mw = m["weights"]
        prims_m = m.get("primitives")
        mname_w = m.get("name", f"mesh_{mi}")
        if not isinstance(mw, list):
            invalid_mesh_weights.append((f"mesh[{mi}]({mname_w})", f"weights expected array, got {type(mw).__name__}"))
        else:
            if any(not _is_finite_weight(x) for x in mw):
                invalid_mesh_weights.append((f"mesh[{mi}]({mname_w})", "weights contains non-finite/non-numeric entry"))
            if isinstance(prims_m, list):
                for pi_m, pm in enumerate(prims_m):
                    if not isinstance(pm, dict):
                        continue
                    targs_m = pm.get("targets")
                    n_t = len(targs_m) if isinstance(targs_m, list) else 0
                    if len(mw) != n_t:
                        invalid_mesh_weights.append((f"mesh[{mi}]({mname_w}).prim[{pi_m}]", f"weights len={len(mw)} != targets({n_t})"))
                        break
    return invalid_mesh_weights


def _check_color0_outline_mask(
    extra_raw,
    extra_arr,
    mname,
    m_is_facial_skin,
    m_is_body,
    mat,
    color0_outline_mask_meshes,
    color0_outline_mask_warnings,
):
    c_rgba = extra_arr.copy()
    if extra_raw.dtype == np.uint8:
        c_rgba /= 255.0
    elif extra_raw.dtype == np.uint16:
        c_rgba /= 65535.0
    fin_c = np.all(np.isfinite(c_rgba[:, :3]), axis=1)
    if not np.any(fin_c):
        return
    lum_c = 0.2126 * c_rgba[fin_c, 0] + 0.7152 * c_rgba[fin_c, 1] + 0.0722 * c_rgba[fin_c, 2]
    dark_frac = float(np.mean(lum_c < 0.05))
    bright_p90 = float(np.percentile(lum_c, 90))
    alpha_mask_frac = 0.0
    if c_rgba.shape[1] >= 4:
        a_vals = c_rgba[fin_c, 3]
        if np.all(np.isfinite(a_vals)) and float(np.percentile(a_vals, 90)) > 0.50:
            alpha_mask_frac = float(np.mean(a_vals < 0.05))
    is_skin_mesh = m_is_facial_skin or m_is_body
    m_exts_c = mat.get("extensions") if isinstance(mat.get("extensions"), dict) else {}
    mt_c = m_exts_c.get("VRMC_materials_mtoon") if isinstance(m_exts_c.get("VRMC_materials_mtoon"), dict) else None
    missing_ow_tex = (mt_c is not None and mt_c.get("outlineWidthMultiplyTexture") is None)
    if is_skin_mesh and ((dark_frac > 0.005 and bright_p90 > 0.50) or alpha_mask_frac > 0.005):
        color0_outline_mask_meshes.append((mname, round(max(dark_frac, alpha_mask_frac) * 100.0, 1)))
    elif (not is_skin_mesh) and ((dark_frac > 0.02 and bright_p90 > 0.50) or alpha_mask_frac > 0.02):
        # Binary {0,1} COLOR_0 on MToon without outlineWidthMultiplyTexture is an outline mask abuse;
        # two-tone vertex-colored garments / AO vertex paint only emit an advisory warning.
        binary_frac = float(np.mean((lum_c < 0.05) | (lum_c > 0.95)))
        if missing_ow_tex and binary_frac > 0.96:
            color0_outline_mask_meshes.append((mname, round(max(dark_frac, alpha_mask_frac) * 100.0, 1)))
        else:
            color0_outline_mask_warnings.append((mname, round(max(dark_frac, alpha_mask_frac) * 100.0, 1)))


def _count_welded_nonmanifold(pos, idx):
    fin_v = np.all(np.isfinite(pos), axis=1)
    if not np.any(fin_v):
        return 0
    v_remap = np.full(len(pos), -1, dtype=np.int64)
    v_remap[fin_v] = np.arange(int(np.sum(fin_v)), dtype=np.int64)
    in_b_t = np.all((idx >= 0) & (idx < len(pos)), axis=1)
    idx_b = idx[in_b_t]
    idx_f = idx_b[np.all(fin_v[idx_b], axis=1)]
    if len(idx_f) == 0:
        return 0
    fin_p_arr = pos[fin_v]
    if float(np.max(np.abs(fin_p_arr))) < 1e12:
        q = np.round(fin_p_arr * 1e6).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
    else:
        _, inv = np.unique(fin_p_arr, axis=0, return_inverse=True)
    qt = inv[v_remap[idx_f]]
    qt = qt[(qt[:, 0] != qt[:, 1]) & (qt[:, 1] != qt[:, 2]) & (qt[:, 2] != qt[:, 0])]
    if len(qt) == 0:
        return 0
    edges = np.vstack([
        np.sort(qt[:, [0, 1]], axis=1),
        np.sort(qt[:, [1, 2]], axis=1),
        np.sort(qt[:, [2, 0]], axis=1),
    ])
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts > 2))


_BLINK_MORPH_NAMES = {
    "EA_blink", "EA_blink_L", "EA_blink_R", "blink",
    "EA_blink_smile", "EA_blink_smile_L", "EA_blink_smile_R",
}

_EXPR_CHEEK_MORPH_NAMES = {
    "EA_happy", "happy", "EA_happy_mouth", "EA_happy_eye", "EA_brow_happy",
    "EA_aa", "aa",
}


def _resolve_tex_uv(tex_info, attrs, uv0, gltf, bin_data, acc_cache, n_verts):
    """Resolve transformed VEC2 UVs for a glTF textureInfo dict, verifying length matches vertex count."""
    if not isinstance(tex_info, dict):
        return None
    t_ext = tex_info.get("extensions") if isinstance(tex_info.get("extensions"), dict) else {}
    tt = t_ext.get("KHR_texture_transform")
    if isinstance(tt, dict) and is_int(tt.get("texCoord")):
        tc_idx = tt["texCoord"]
    elif is_int(tex_info.get("texCoord")):
        tc_idx = tex_info["texCoord"]
    else:
        tc_idx = 0
    tc_attr = f"TEXCOORD_{tc_idx}"
    if tc_attr == "TEXCOORD_0":
        uv_src = uv0
    elif tc_attr in attrs:
        uv_src = read_accessor(gltf, bin_data, attrs[tc_attr], acc_cache=acc_cache).astype(np.float64)
    else:
        uv_src = None
    if uv_src is None or uv_src.ndim != 2 or uv_src.shape[1] < 2 or len(uv_src) != n_verts or len(uv_src) == 0:
        return None
    return transform_uv_khr(uv_src, tt)


def _resolve_tex_wrap_modes(tex_obj, samplers):
    wrap_s, wrap_t = 10497, 10497
    samp_i = tex_obj.get("sampler") if isinstance(tex_obj, dict) else None
    if is_int(samp_i) and 0 <= samp_i < len(samplers) and isinstance(samplers[samp_i], dict):
        ws = samplers[samp_i].get("wrapS", 10497)
        wt = samplers[samp_i].get("wrapT", 10497)
        if is_int(ws):
            wrap_s = ws
        if is_int(wt):
            wrap_t = wt
    return wrap_s, wrap_t


def _hash_joint_bindings(digest, joints, weights, slot_ranks):
    """Hash the bone driving each influence, not its skin-local palette index."""
    slots = joints.astype(np.uint32)
    if len(slot_ranks):
        valid = slots < len(slot_ranks)
        slots[valid] = slot_ranks[slots[valid]]
    if weights is not None and weights.shape == slots.shape:
        slots[weights == 0] = 0  # Unused padding does not bind a bone.
    digest.update(slots.tobytes())


def extract_world_primitives(
    gltf,
    bin_data,
    mesh_instances,
    world_mats,
    human_bones_dict,
    mat_keys,
    acc_cache,
    skin_cache,
    need_fingerprints=True,
    node_stable_keys=None,
):
    """Pass 1: decode primitives, apply LBS/world transforms, collect metrics, UVs, and preservation hashes."""
    meshes = gltf.get("meshes") if isinstance(gltf.get("meshes"), list) else []
    materials = gltf.get("materials") if isinstance(gltf.get("materials"), list) else []
    textures = gltf.get("textures") if isinstance(gltf.get("textures"), list) else []
    samplers = gltf.get("samplers") if isinstance(gltf.get("samplers"), list) else []
    images = gltf.get("images") if isinstance(gltf.get("images"), list) else []
    nodes = gltf.get("nodes") if isinstance(gltf.get("nodes"), list) else []
    skins = gltf.get("skins") if isinstance(gltf.get("skins"), list) else []
    has_humanoid_bones = bool(human_bones_dict)
    eye4 = np.eye(4, dtype=np.float64)

    mesh_keys = build_mesh_keys(meshes)
    invalid_mesh_weights = validate_mesh_weights(meshes)

    # Single bitmask LUT per node index replaces 12 per-vertex np.isin scans (OPT-10)
    node_hand_bits = defaultdict(int)
    for bname, bobj in human_bones_dict.items():
        if isinstance(bobj, dict) and is_int(bobj.get("node")):
            ni = bobj["node"]
            if bname in LEFT_HAND_BONES:
                node_hand_bits[ni] |= 1
            if bname in RIGHT_HAND_BONES:
                node_hand_bits[ni] |= 2
            if bname in LEFT_DISTAL_FINGER_BONES:
                node_hand_bits[ni] |= 4
                for ci_f, ch in enumerate(FINGER_CHAINS):
                    if bname.startswith(f"left{ch}"):
                        node_hand_bits[ni] |= (1 << (4 + ci_f))
            if bname in RIGHT_DISTAL_FINGER_BONES:
                node_hand_bits[ni] |= 8
                for ci_f, ch in enumerate(FINGER_CHAINS):
                    if bname.startswith(f"right{ch}"):
                        node_hand_bits[ni] |= (1 << (9 + ci_f))

    left_hand_verts = right_hand_verts = left_distal_verts = right_distal_verts = 0
    left_skinned_chains, right_skinned_chains = set(), set()

    total_verts = total_tris = total_prims = outline_tris = 0
    degen_tris = zero_edges = nonfinite_verts = body_nonmanifold = face_nonmanifold = 0
    weight_bad_verts = oob_joint_verts = skinned_verts = 0
    missing_normal_prims = missing_texcoord0_prims = missing_tangents_on_normalmap = 0
    non_surface_prims = nonfinite_uv_verts = 0
    uv_zero_area_meshes = []
    uv_oob_meshes = []
    uv_atlas_grids = {}
    uv_atlas_meshes = defaultdict(set)
    aux_uv_grids = {}
    aux_uv_meshes = defaultdict(set)
    mat_bound_meshes = defaultdict(set)
    color0_outline_mask_meshes = []
    color0_outline_mask_warnings = []
    missing_material_prims = []

    global_min = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    global_max = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    body_min = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    body_max = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    has_body_mesh = False
    body_mesh_indices = set()

    cross_atlas_meshes = []
    mesh_fingerprints = {}
    all_morph_names, face_morph_names = set(), set()
    world_prims = []
    mat_uv_samples = defaultdict(list)
    mat_uv_centroids = defaultdict(list)

    mesh_fp_acc = {
        mi: {
            "verts": 0, "tris": 0,
            "geom": hashlib.sha256() if need_fingerprints else None,
            "mat_bind": hashlib.sha256() if need_fingerprints else None,
            "morph": hashlib.sha256() if need_fingerprints else None,
            "weight": hashlib.sha256() if need_fingerprints else None,
            "pages": set(), "is_face": False,
        }
        for mi in range(len(meshes))
    }

    seen_meshes_counted = set()
    seen_prim_attr_keys = set()
    for inst_idx, (inst_node, mi, wmat) in enumerate(mesh_instances):
        first_instance = mi not in seen_meshes_counted
        m = meshes[mi] if 0 <= mi < len(meshes) else None
        if not isinstance(m, dict):
            continue
        mname = str(m.get("name") or f"mesh_{mi}")
        prims_list = m.get("primitives") if isinstance(m.get("primitives"), list) else []
        m_has_skin_attr = any(
            isinstance(p.get("attributes"), dict) and "JOINTS_0" in p["attributes"]
            for p in prims_list if isinstance(p, dict)
        )
        m_is_body = is_body_mesh_name(mname, has_humanoid_skin=(has_humanoid_bones or m_has_skin_attr))
        m_is_face = is_face_mesh_name(mname)
        m_is_facial_skin = is_facial_skin_mesh_name(mname)
        if m_is_body:
            has_body_mesh = True
            body_mesh_indices.add(mi)
        extras_m = m.get("extras") if isinstance(m.get("extras"), dict) else {}
        tn_raw = extras_m.get("targetNames")
        target_names = [x if isinstance(x, str) else "" for x in tn_raw] if isinstance(tn_raw, list) else []
        max_prim_targets = max((len(p.get("targets")) for p in prims_list if isinstance(p, dict) and isinstance(p.get("targets"), list)), default=0)
        valid_target_names = [x for x in target_names[:max_prim_targets] if x] if max_prim_targets > 0 else []
        all_morph_names.update(valid_target_names)
        if m_is_face or len(valid_target_names) >= 15:
            face_morph_names.update(valid_target_names)

        node_skin_idx = nodes[inst_node].get("skin") if inst_node is not None and 0 <= inst_node < len(nodes) and isinstance(nodes[inst_node], dict) else None
        if not is_int(node_skin_idx):
            node_skin_idx = None
        skin_joints = (
            skins[node_skin_idx].get("joints", [])
            if node_skin_idx is not None and 0 <= node_skin_idx < len(skins) and isinstance(skins[node_skin_idx], dict)
            else []
        )
        if not isinstance(skin_joints, list):
            skin_joints = []

        # glTF 2.0 sec 3.7.3.1: ignore skinned mesh node's own world transform
        joint_mats = None
        use_lbs = False
        if node_skin_idx is not None:
            wmat = eye4
            if node_skin_idx not in skin_cache:
                jm = build_skin_joint_mats(gltf, bin_data, node_skin_idx, world_mats, acc_cache=acc_cache, skins=skins)
                is_id = bool(jm is not None and np.allclose(jm, eye4[None, :, :], atol=1e-6))
                skin_cache[node_skin_idx] = (jm, is_id)
            joint_mats, is_id = skin_cache[node_skin_idx]
            use_lbs = (joint_mats is not None) and (not is_id)

        fp_acc = mesh_fp_acc[mi]
        fp_acc["is_face"] = m_is_face or (m_is_body and len(valid_target_names) >= 15)
        if need_fingerprints:
            if first_instance:
                fp_acc["morph"].update(json.dumps(target_names, ensure_ascii=False).encode("utf-8"))
            fp_acc["geom"].update(b"INST" + (np.round(wmat, 5) + 0.0).tobytes())
            # Each instance can bind a different skin. Use the same stable keys as
            # the order-independent inverse-bind fingerprint in vrm1.py.
            keys = [(node_stable_keys or {}).get(j, f"idx:{j}") if is_int(j) else "invalid"
                    for j in skin_joints]
            palette, slot_ranks = np.unique(keys, return_inverse=True)
            fp_acc["weight"].update(json.dumps([node_skin_idx, palette.tolist()]).encode("utf-8"))

        M3 = wmat[:3, :3]
        det_m3 = float(np.linalg.det(M3)) if node_skin_idx is None else 1.0
        try:
            norm_mat = np.linalg.inv(M3).T
        except np.linalg.LinAlgError:
            norm_mat = np.linalg.pinv(M3).T

        for pi, p in enumerate(prims_list):
            if not isinstance(p, dict):
                continue
            total_prims += 1
            attrs = p.get("attributes") if isinstance(p.get("attributes"), dict) else {}
            if "POSITION" not in attrs:
                continue
            mat_i = p.get("material", None)
            has_mat_ref = is_int(mat_i) and 0 <= mat_i < len(materials) and isinstance(materials[mat_i], dict)
            mat = materials[mat_i] if has_mat_ref else {}
            mat_name = str(mat.get("name") or "")
            if has_mat_ref:
                mat_bound_meshes[mat_i].add(mname)
            elif first_instance:
                missing_material_prims.append(f"{mname}:<no_material>")
            mat_bind_key = mat_keys[mat_i] if is_int(mat_i) and 0 <= mat_i < len(mat_keys) else "<none>"
            pmode_val = p.get("mode", 4)
            pmode_raw = int(pmode_val) if is_int(pmode_val) else 4
            is_out = is_outline_material(mat)

            pos_local = read_accessor(gltf, bin_data, attrs["POSITION"], acc_cache=acc_cache).astype(np.float64)
            if pos_local.ndim != 2 or pos_local.shape[1] < 3:
                raise ValueError(f"Mesh {mname} POSITION accessor must be VEC3, got shape {pos_local.shape}")
            j_raw = read_accessor(gltf, bin_data, attrs["JOINTS_0"], acc_cache=acc_cache) if "JOINTS_0" in attrs else None
            w_raw = read_accessor(gltf, bin_data, attrs["WEIGHTS_0"], acc_cache=acc_cache) if "WEIGHTS_0" in attrs else None
            j1_raw = read_accessor(gltf, bin_data, attrs["JOINTS_1"], acc_cache=acc_cache) if "JOINTS_1" in attrs else None
            w1_raw = read_accessor(gltf, bin_data, attrs["WEIGHTS_1"], acc_cache=acc_cache) if "WEIGHTS_1" in attrs else None
            if need_fingerprints and j_raw is not None:
                _hash_joint_bindings(fp_acc["weight"], j_raw, w_raw, slot_ranks)
                if j1_raw is not None and w1_raw is not None:
                    _hash_joint_bindings(fp_acc["weight"], j1_raw, w1_raw, slot_ranks)
            M_v = compute_lbs_matrices(joint_mats, j_raw, w_raw, j1_raw, w1_raw, len(pos_local), eye4) if use_lbs else None
            if M_v is not None:
                pos = np.einsum("vij,vj->vi", M_v[:, :3, :3], pos_local) + M_v[:, :3, 3]
            elif node_skin_idx is not None:
                pos = pos_local
            else:
                pos = pos_local @ M3.T + wmat[:3, 3][None, :]
            if first_instance:
                if need_fingerprints:
                    fp_acc["geom"].update(f"PRIM:mode={pmode_raw}".encode("utf-8"))
                    fp_acc["mat_bind"].update(f"PRIM:mat={mat_bind_key}".encode("utf-8"))
                fp_acc["verts"] += len(pos)
                total_verts += len(pos)

            if not np.all(np.isfinite(pos)):
                if first_instance:
                    nonfinite_verts += int(np.sum(~np.all(np.isfinite(pos), axis=1)))
            elif len(pos) > 0:
                global_min = np.minimum(global_min, pos.min(axis=0))
                global_max = np.maximum(global_max, pos.max(axis=0))
                if m_is_body and not is_out:
                    body_min = np.minimum(body_min, pos.min(axis=0))
                    body_max = np.maximum(body_max, pos.max(axis=0))

            nrm = None
            if "NORMAL" in attrs:
                nrm_local = read_accessor(gltf, bin_data, attrs["NORMAL"], acc_cache=acc_cache).astype(np.float64)
                if nrm_local.ndim == 2 and nrm_local.shape[1] >= 3:
                    if not np.all(np.isfinite(nrm_local)) and first_instance:
                        nonfinite_verts += int(np.sum(~np.all(np.isfinite(nrm_local), axis=1)))
                    if len(nrm_local) == len(pos_local):
                        if M_v is not None:
                            inv_t = batch_inv_transpose_3x3(M_v[:, :3, :3])
                            nrm = np.einsum("vij,vj->vi", inv_t, nrm_local[:, :3])
                        else:
                            nrm = nrm_local[:, :3] @ norm_mat.T
                        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
                        nrm = nrm / np.maximum(nrm_len, 1e-12)
                    if first_instance and need_fingerprints:
                        fp_acc["geom"].update(b"NORMAL")
                        _hash_quantized(fp_acc["geom"], nrm_local, 1e4)

            if "TANGENT" in attrs and first_instance and need_fingerprints:
                tan_local = read_accessor(gltf, bin_data, attrs["TANGENT"], acc_cache=acc_cache).astype(np.float64)
                fp_acc["geom"].update(b"TANGENT")
                _hash_quantized(fp_acc["geom"], tan_local, 1e4)
            uv0 = None
            if "TEXCOORD_0" in attrs:
                uv0_raw = read_accessor(gltf, bin_data, attrs["TEXCOORD_0"], acc_cache=acc_cache).astype(np.float64)
                if uv0_raw.ndim == 2 and uv0_raw.shape[1] >= 2:
                    uv0 = uv0_raw[:, :2]
                    if first_instance and need_fingerprints:
                        fp_acc["geom"].update(b"TEXCOORD_0")
                        _hash_quantized(fp_acc["geom"], uv0, 1e5)
            if first_instance:
                for extra_attr, q_scale in (("TEXCOORD_1", 1e5), ("TEXCOORD_2", 1e5), ("COLOR_0", 1e4)):
                    if extra_attr in attrs:
                        if not need_fingerprints and extra_attr != "COLOR_0":
                            continue
                        extra_raw = read_accessor(gltf, bin_data, attrs[extra_attr], acc_cache=acc_cache)
                        extra_arr = extra_raw.astype(np.float64)
                        if need_fingerprints:
                            fp_acc["geom"].update(extra_attr.encode("utf-8"))
                            _hash_quantized(fp_acc["geom"], extra_arr, q_scale)
                        if extra_attr == "COLOR_0" and not is_out and extra_arr.ndim == 2 and extra_arr.shape[1] >= 3 and len(extra_arr) >= 16:
                            _check_color0_outline_mask(
                                extra_raw, extra_arr, mname, m_is_facial_skin, m_is_body, mat,
                                color0_outline_mask_meshes, color0_outline_mask_warnings,
                            )

            blink_deltas = {}
            expr_deltas = {}
            targs_p = p.get("targets")
            for ti_m, targ in enumerate(targs_p if isinstance(targs_p, list) else ()):
                if not isinstance(targ, dict):
                    continue
                tname_m = target_names[ti_m] if ti_m < len(target_names) else ""
                is_blink_cand = (m_is_facial_skin or m_is_body) and (tname_m in _BLINK_MORPH_NAMES)
                is_expr_cand = (m_is_facial_skin or m_is_body) and (tname_m in _EXPR_CHEEK_MORPH_NAMES)
                if not need_fingerprints and not is_blink_cand and not is_expr_cand:
                    continue
                for tkey in sorted(targ.keys()):
                    if not need_fingerprints and tkey != "POSITION":
                        continue
                    tarr = read_accessor(gltf, bin_data, targ[tkey], acc_cache=acc_cache).astype(np.float64)
                    if first_instance and need_fingerprints:
                        fp_acc["morph"].update(tkey.encode("utf-8"))
                        _hash_quantized(fp_acc["morph"], tarr, 1e5)
                    if (
                        (is_blink_cand or is_expr_cand)
                        and tkey == "POSITION"
                        and tarr.ndim == 2
                        and tarr.shape == (len(pos_local), 3)
                    ):
                        if M_v is not None:
                            d_world = np.einsum("vij,vj->vi", M_v[:, :3, :3], tarr)
                        elif node_skin_idx is not None:
                            d_world = tarr
                        else:
                            d_world = tarr @ M3.T
                        if is_blink_cand:
                            blink_deltas[tname_m] = d_world
                        if is_expr_cand:
                            expr_deltas[tname_m] = d_world

            idx, _ = extract_primitive_triangles(gltf, bin_data, p, len(pos), acc_cache=acc_cache)
            if idx is None:
                if first_instance:
                    if need_fingerprints:
                        _hash_quantized(fp_acc["geom"], pos_local, 1e5)
                    non_surface_prims += 1
                continue
            oob_tri_count = 0
            if len(idx) > 0:
                valid_tri_idx = np.all((idx >= 0) & (idx < len(pos)), axis=1)
                if not np.all(valid_tri_idx):
                    oob_tri_count = int(np.sum(~valid_tri_idx))
                    idx = idx[valid_tri_idx]
                # glTF 2.0 sec 3.7.3.1 & 3.7.4: reverse winding for non-skinned det(W) < 0 nodes
                if node_skin_idx is None and det_m3 < 0.0 and len(idx) > 0:
                    idx = idx[:, [0, 2, 1]]

            prim_attr_key = (mi, pi)
            if prim_attr_key not in seen_prim_attr_keys:
                seen_prim_attr_keys.add(prim_attr_key)
                if not is_out:
                    if "NORMAL" not in attrs:
                        missing_normal_prims += 1
                    if "TEXCOORD_0" not in attrs:
                        missing_texcoord0_prims += 1
                if mat.get("normalTexture") is not None and "TANGENT" not in attrs:
                    missing_tangents_on_normalmap += 1

            pbr_m = mat.get("pbrMetallicRoughness") if isinstance(mat.get("pbrMetallicRoughness"), dict) else {}
            m_exts_u = mat.get("extensions") if isinstance(mat.get("extensions"), dict) else {}
            mt_u = m_exts_u.get("VRMC_materials_mtoon") if isinstance(m_exts_u.get("VRMC_materials_mtoon"), dict) else {}
            bct = pbr_m.get("baseColorTexture") if isinstance(pbr_m, dict) else None
            bct_idx = bct.get("index") if isinstance(bct, dict) else None
            if is_int(bct_idx) and 0 <= bct_idx < len(textures):
                tex_obj = textures[bct_idx]
                src_i = tex_obj.get("source") if isinstance(tex_obj, dict) else None
                if is_int(src_i) and 0 <= src_i < len(images):
                    fp_acc["pages"].add(src_i)

            # Resolve active texture UV independently of first_instance, verifying len == len(pos_local)
            # and falling back to any bound texture slot's texCoord when baseColorTexture is absent (P1-22)
            primary_tex_info = bct if isinstance(bct, dict) else None
            if primary_tex_info is None:
                for cand_t in (
                    mat.get("normalTexture"),
                    pbr_m.get("metallicRoughnessTexture"),
                    mat.get("occlusionTexture"),
                    mt_u.get("shadeMultiplyTexture"),
                    mat.get("emissiveTexture"),
                    mt_u.get("outlineWidthMultiplyTexture"),
                ):
                    if isinstance(cand_t, dict):
                        primary_tex_info = cand_t
                        break
            uv_bct_transformed = _resolve_tex_uv(
                primary_tex_info, attrs, uv0, gltf, bin_data, acc_cache, len(pos_local)
            )
            if first_instance and uv_bct_transformed is not None and is_int(mat_i) and 0 <= mat_i < len(materials):
                uv_samp = uv_bct_transformed
                in_b_uv = np.all((idx >= 0) & (idx < len(uv_samp)), axis=1) if len(idx) > 0 else np.zeros(0, dtype=bool)
                idx_uv = idx[in_b_uv] if len(idx) > 0 else np.zeros((0, 3), dtype=np.int64)
                if len(idx_uv) > 0:
                    ua_s = uv_samp[idx_uv[:, 0], :2]
                    ub_s = uv_samp[idx_uv[:, 1], :2]
                    uc_s = uv_samp[idx_uv[:, 2], :2]
                    uv_a2 = np.abs(
                        (ub_s[:, 0] - ua_s[:, 0]) * (uc_s[:, 1] - ua_s[:, 1])
                        - (ub_s[:, 1] - ua_s[:, 1]) * (uc_s[:, 0] - ua_s[:, 0])
                    )
                    nz_uv = np.isfinite(uv_a2) & (uv_a2 > 1e-12)
                    if np.any(nz_uv):
                        idx_uv = idx_uv[nz_uv]
                        step_t = max(1, len(idx_uv) // 2048)
                        isub = idx_uv[::step_t]
                        u0_s = uv_samp[isub[:, 0], :2]
                        u1_s = uv_samp[isub[:, 1], :2]
                        u2_s = uv_samp[isub[:, 2], :2]
                        tri_mid_uv = (u0_s + u1_s + u2_s) / 3.0
                        if len(isub) <= 256:
                            pts_int = np.vstack([
                                tri_mid_uv,
                                0.76 * u0_s + 0.12 * u1_s + 0.12 * u2_s,
                                0.12 * u0_s + 0.76 * u1_s + 0.12 * u2_s,
                                0.12 * u0_s + 0.12 * u1_s + 0.76 * u2_s,
                            ])
                        else:
                            pts_int = tri_mid_uv
                        mat_uv_centroids[mat_i].append(pts_int)
                        mat_uv_samples[mat_i].append(pts_int)
                    else:
                        step_v = max(1, len(uv_samp) // 2048)
                        mat_uv_samples[mat_i].append(uv_samp[::step_v, :2])
                else:
                    step_v = max(1, len(uv_samp) // 2048)
                    mat_uv_samples[mat_i].append(uv_samp[::step_v, :2])

            ntris = len(idx)
            total_tris += ntris
            if is_out:
                outline_tris += ntris
            if first_instance:
                fp_acc["tris"] += ntris
                if oob_tri_count > 0:
                    degen_tris += oob_tri_count

                if ntris > 0:
                    v0, v1, v2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
                    e01 = np.linalg.norm(v1 - v0, axis=1)
                    e12 = np.linalg.norm(v2 - v1, axis=1)
                    e20 = np.linalg.norm(v0 - v2, axis=1)
                    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
                    degen_tris += int(np.sum((~np.isfinite(area)) | (area < 1e-10)))
                    zero_edges += int(np.sum(
                        (~np.isfinite(e01)) | (e01 < 1e-7)
                        | (~np.isfinite(e12)) | (e12 < 1e-7)
                        | (~np.isfinite(e20)) | (e20 < 1e-7)
                    ))
                    if (m_is_body or m_is_facial_skin) and not is_out:
                        nm = _count_welded_nonmanifold(pos, idx)
                        if m_is_body:
                            body_nonmanifold += nm
                        if m_is_facial_skin:
                            face_nonmanifold += nm

                if need_fingerprints:
                    _hash_quantized(fp_acc["geom"], pos_local, 1e5)
                    fp_acc["geom"].update(idx.astype(np.int32).tobytes())

            w_arr = j_arr = None
            has_jw1 = (
                j1_raw is not None and w1_raw is not None
                and w_raw is not None and j_raw is not None
                and len(j_raw) == len(w_raw)
                and j_raw.ndim == 2 and w_raw.ndim == 2
                and j_raw.shape[1] >= 4 and w_raw.shape[1] >= 4
                and len(j1_raw) == len(j_raw) and len(w1_raw) == len(w_raw)
                and j1_raw.ndim == 2 and w1_raw.ndim == 2
                and j1_raw.shape[1] >= 4 and w1_raw.shape[1] >= 4
            )
            if w_raw is not None:
                if w_raw.ndim == 2 and w_raw.shape[1] >= 1:
                    w_arr = w_raw.astype(np.float64)
                    if has_jw1:
                        w_arr = np.hstack([w_arr[:, :4], w1_raw[:, :4].astype(np.float64)])
                    skinned_verts += len(w_arr)
                    if first_instance:
                        wsum = w_arr.sum(axis=1)
                        bad = (~np.all(np.isfinite(w_arr), axis=1)) | (np.abs(wsum - 1.0) > 1e-3) | np.any(w_arr < -1e-4, axis=1)
                        weight_bad_verts += int(np.sum(bad))
                        if need_fingerprints:
                            _hash_quantized(fp_acc["weight"], w_arr, 1e4)
                else:
                    skinned_verts += len(w_raw)
                    if first_instance:
                        weight_bad_verts += len(w_raw)
                        if need_fingerprints:
                            _hash_quantized(fp_acc["weight"], w_raw, 1e4)
            if node_skin_idx is not None and j_raw is not None:
                n_skin_joints = len(skin_joints)
                if has_jw1:
                    oob_joint_verts += count_oob_joint_indices(n_skin_joints, j_raw, w_raw, j1_raw, w1_raw)
                else:
                    oob_joint_verts += count_oob_joint_indices(n_skin_joints, j_raw, w_raw)
            if j_raw is not None:
                j_arr = j_raw.astype(np.uint32)
                if has_jw1:
                    j_arr = np.hstack([j_arr[:, :4], j1_raw[:, :4].astype(np.uint32)])

            if m_is_body and not is_out and w_arr is not None and j_arr is not None and w_arr.shape == j_arr.shape and skin_joints and node_hand_bits:
                j_bits_lut = np.zeros(len(skin_joints), dtype=np.uint16)
                for ji_l, jn in enumerate(skin_joints):
                    if is_int(jn) and jn in node_hand_bits:
                        j_bits_lut[ji_l] = node_hand_bits[jn]
                valid_j = j_arr < len(j_bits_lut)
                active = (w_arr > 0.05) & valid_j
                v_bits = np.where(active, j_bits_lut[np.minimum(j_arr, max(0, len(j_bits_lut) - 1))], np.uint16(0))
                vert_or = np.bitwise_or.reduce(v_bits, axis=1)
                all_or = int(np.bitwise_or.reduce(vert_or)) if len(vert_or) > 0 else 0
                if all_or:
                    if all_or & 1:
                        left_hand_verts += int(np.count_nonzero(vert_or & 1))
                    if all_or & 2:
                        right_hand_verts += int(np.count_nonzero(vert_or & 2))
                    if all_or & 4:
                        left_distal_verts += int(np.count_nonzero(vert_or & 4))
                    if all_or & 8:
                        right_distal_verts += int(np.count_nonzero(vert_or & 8))
                    for ci_f, ch in enumerate(FINGER_CHAINS):
                        if all_or & (1 << (4 + ci_f)):
                            left_skinned_chains.add(ch)
                        if all_or & (1 << (9 + ci_f)):
                            right_skinned_chains.add(ch)

            uv_degenerate = False
            uv0_valid = uv0 if (uv0 is not None and len(uv0) == len(pos_local)) else None
            uv_active = uv_bct_transformed if (uv_bct_transformed is not None and len(uv_bct_transformed) > 0) else uv0_valid
            if uv_active is not None and len(uv_active) > 0:
                fin_uv = np.all(np.isfinite(uv_active), axis=1)
                if first_instance and not np.all(fin_uv):
                    nonfinite_uv_verts += int(np.sum(~fin_uv))
                if np.any(fin_uv):
                    u_span = float(uv_active[fin_uv, 0].max() - uv_active[fin_uv, 0].min())
                    v_span = float(uv_active[fin_uv, 1].max() - uv_active[fin_uv, 1].min())
                    uv_degenerate = (u_span < 1e-4) and (v_span < 1e-4)
                else:
                    uv_degenerate = True
                if first_instance and not is_out and len(idx) > 0 and uv_active.ndim == 2 and uv_active.shape[1] >= 2 and np.all(fin_uv):
                    in_uv = np.all((idx >= 0) & (idx < len(uv_active)), axis=1)
                    if np.any(in_uv):
                        i_u = idx[in_uv]
                        uv_a, uv_b, uv_c = uv_active[i_u[:, 0], :2], uv_active[i_u[:, 1], :2], uv_active[i_u[:, 2], :2]
                        uv_areas = 0.5 * np.abs((uv_b[:, 0] - uv_a[:, 0]) * (uv_c[:, 1] - uv_a[:, 1]) - (uv_b[:, 1] - uv_a[:, 1]) * (uv_c[:, 0] - uv_a[:, 0]))
                        mat_uses_2d_tex = any(x is not None for x in (
                            pbr_m.get("baseColorTexture"), pbr_m.get("metallicRoughnessTexture"),
                            mat.get("normalTexture"), mat.get("emissiveTexture"), mat.get("occlusionTexture"),
                            mt_u.get("shadeMultiplyTexture"), mt_u.get("outlineWidthMultiplyTexture"),
                        ))
                        z_frac = float(np.mean(uv_areas <= 1e-10))
                        if mat_uses_2d_tex and z_frac > 0.05:
                            uv_zero_area_meshes.append((mname, round(z_frac * 100.0, 1)))
                        bct_m = pbr_m.get("baseColorTexture") if isinstance(pbr_m, dict) else None
                        bct_i = bct_m.get("index") if isinstance(bct_m, dict) else None
                        if is_int(bct_i) and 0 <= bct_i < len(textures) and isinstance(textures[bct_i], dict):
                            src_p = textures[bct_i].get("source")
                            if is_int(src_p):
                                wrap_s_a, wrap_t_a = _resolve_tex_wrap_modes(textures[bct_i], samplers)
                                if wrap_s_a == 33071 or wrap_t_a == 33071:
                                    oob_m = np.zeros(len(uv_active), dtype=bool)
                                    if wrap_s_a == 33071:
                                        oob_m |= (uv_active[:, 0] < -0.01) | (uv_active[:, 0] > 1.01)
                                    if wrap_t_a == 33071:
                                        oob_m |= (uv_active[:, 1] < -0.01) | (uv_active[:, 1] > 1.01)
                                    oob_frac = float(np.mean(oob_m))
                                    if oob_frac > 0.01:
                                        uv_oob_meshes.append((mname, round(oob_frac * 100.0, 1)))
                                rasterize_uv_atlas_coverage(
                                    uv_active, i_u, src_p, wrap_s_a, wrap_t_a,
                                    uv_atlas_grids, uv_atlas_meshes, mname,
                                )
                        nt_m = mat.get("normalTexture")
                        nt_i = nt_m.get("index") if isinstance(nt_m, dict) else None
                        if is_int(nt_i) and 0 <= nt_i < len(textures) and isinstance(textures[nt_i], dict):
                            ns_p = textures[nt_i].get("source")
                            if is_int(ns_p):
                                uv_norm = _resolve_tex_uv(nt_m, attrs, uv0, gltf, bin_data, acc_cache, len(pos_local))
                                if uv_norm is None:
                                    uv_norm = uv_active
                                if uv_norm is not None and len(uv_norm) == len(pos_local) and np.all(np.isfinite(uv_norm)):
                                    ws_n, wt_n = _resolve_tex_wrap_modes(textures[nt_i], samplers)
                                    rasterize_uv_atlas_coverage(
                                        uv_norm, i_u, ns_p, ws_n, wt_n,
                                        aux_uv_grids, aux_uv_meshes, mname,
                                    )

            world_prims.append({
                "inst_id": inst_idx,
                "mi": mi, "pi": pi, "mname": mname, "m_is_body": m_is_body, "mat_name": mat_name,
                "mat_double_sided": bool(mat.get("doubleSided", False)),
                "mat_alpha_mode": str(mat.get("alphaMode", "OPAQUE")),
                "mat_has_tex": isinstance(bct, dict),
                "has_normal": "NORMAL" in attrs,
                "has_texcoord0": "TEXCOORD_0" in attrs,
                "has_texcoord1": "TEXCOORD_1" in attrs,
                "has_texcoord2": "TEXCOORD_2" in attrs,
                "has_tangent": "TANGENT" in attrs,
                "has_normal_tex": mat.get("normalTexture") is not None,
                "oob_tri_count": oob_tri_count,
                "is_out": is_out, "pos": pos, "nrm": nrm, "idx": idx,
                "blink_deltas": blink_deltas, "expr_deltas": expr_deltas, "uv_degenerate": uv_degenerate,
            })

        seen_meshes_counted.add(mi)

    for mi, fp_acc in mesh_fp_acc.items():
        m_fp = meshes[mi] if isinstance(meshes[mi], dict) else {}
        mname = m_fp.get("name", f"mesh_{mi}")
        mkey = mesh_keys[mi]
        if len(fp_acc["pages"]) >= 3:
            cross_atlas_meshes.append((mname, sorted(fp_acc["pages"])))
        if need_fingerprints:
            extras_fp = m_fp.get("extras") if isinstance(m_fp.get("extras"), dict) else {}
            t_names_fp = extras_fp.get("targetNames")
            mesh_fingerprints[mkey] = {
                "name": mname, "verts": fp_acc["verts"], "tris": fp_acc["tris"],
                "geom_sha": fp_acc["geom"].hexdigest(), "mat_bind_sha": fp_acc["mat_bind"].hexdigest(),
                "morph_sha": fp_acc["morph"].hexdigest(), "weight_sha": fp_acc["weight"].hexdigest(),
                "is_face": fp_acc["is_face"],
                "morph_count": len(t_names_fp) if isinstance(t_names_fp, list) else 0,
            }

    if global_max[1] < global_min[1]:
        global_min = np.zeros(3, dtype=np.float64)
        global_max = np.zeros(3, dtype=np.float64)
    height_m = float(global_max[1] - global_min[1])
    width_m = float(global_max[0] - global_min[0])
    if not math.isfinite(height_m):
        height_m = 0.0
    if not math.isfinite(width_m):
        width_m = 0.0

    return {
        "mesh_keys": mesh_keys, "world_prims": world_prims, "mesh_fingerprints": mesh_fingerprints,
        "total_verts": total_verts, "total_tris": total_tris, "outline_tris": outline_tris,
        "total_prims": total_prims, "degen_tris": degen_tris, "zero_edges": zero_edges,
        "nonfinite_verts": nonfinite_verts, "nonfinite_uv_verts": nonfinite_uv_verts,
        "body_nonmanifold": body_nonmanifold, "face_nonmanifold": face_nonmanifold,
        "skinned_verts": skinned_verts, "weight_bad_verts": weight_bad_verts,
        "oob_joint_verts": oob_joint_verts,
        "left_hand_verts": left_hand_verts, "right_hand_verts": right_hand_verts,
        "left_distal_verts": left_distal_verts, "right_distal_verts": right_distal_verts,
        "left_skinned_chains": left_skinned_chains, "right_skinned_chains": right_skinned_chains,
        "global_min": global_min, "global_max": global_max, "height_m": height_m, "width_m": width_m,
        "body_min": body_min, "body_max": body_max, "has_body_mesh": has_body_mesh,
        "body_mesh_indices": body_mesh_indices, "all_morph_names": all_morph_names,
        "face_morph_names": face_morph_names, "invalid_mesh_weights": invalid_mesh_weights,
        "missing_normal_prims": missing_normal_prims,
        "missing_texcoord0_prims": missing_texcoord0_prims,
        "missing_tangents_on_normalmap": missing_tangents_on_normalmap,
        "missing_material_prims": missing_material_prims,
        "color0_outline_mask_meshes": color0_outline_mask_meshes,
        "color0_outline_mask_warnings": color0_outline_mask_warnings,
        "uv_zero_area_meshes": uv_zero_area_meshes, "uv_oob_meshes": uv_oob_meshes, "uv_atlas_grids": uv_atlas_grids,
        "uv_atlas_meshes": uv_atlas_meshes, "aux_uv_grids": aux_uv_grids, "mat_bound_meshes": mat_bound_meshes,
        "mat_uv_samples": mat_uv_samples, "mat_uv_centroids": mat_uv_centroids,
        "non_surface_prims": non_surface_prims, "cross_atlas_meshes": cross_atlas_meshes,
    }
