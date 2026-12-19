"""VRM 1.0 humanoid/expressions/SpringBone validation, canonical fingerprints, and preservation diffing."""

from collections import defaultdict
import hashlib
import json
import math

import numpy as np

from qa_lib.audit.materials import _normalize_json_val
from qa_lib.gltf_io import is_int, read_accessor, safe_float_list
from qa_lib.mesh_roles import (
    REQUIRED_CUSTOM_EXPRESSIONS,
    REQUIRED_PRESET_EXPRESSIONS,
)


def _build_node_parent_map(nodes):
    """Build (parents_n, multiparent_nodes) in a single O(N + E) pass over glTF nodes."""
    n = len(nodes)
    parents_n = [-1] * n
    multiparent_nodes = {}
    for p_idx, nd_p in enumerate(nodes):
        if not isinstance(nd_p, dict):
            continue
        ch_list = nd_p.get("children")
        if not isinstance(ch_list, list):
            continue
        for ch_idx in ch_list:
            if is_int(ch_idx) and 0 <= ch_idx < n:
                if parents_n[ch_idx] == -1:
                    parents_n[ch_idx] = p_idx
                elif parents_n[ch_idx] != p_idx:
                    mp = multiparent_nodes.setdefault(ch_idx, [parents_n[ch_idx]])
                    if p_idx not in mp:
                        mp.append(p_idx)
    return parents_n, multiparent_nodes


def _build_stable_node_keys(nodes, human_bones_dict, parent_map=None):
    """Build node-index-independent hierarchical keys for skeleton nodes."""
    n = len(nodes)
    parents, _ = parent_map if parent_map is not None else _build_node_parent_map(nodes)

    node_to_human = {}
    for bname, bobj in (human_bones_dict.items() if isinstance(human_bones_dict, dict) else ()):
        if isinstance(bobj, dict) and is_int(bobj.get("node")):
            ni = bobj["node"]
            if 0 <= ni < n and ni not in node_to_human:
                node_to_human[ni] = bname

    hier_paths = [""] * n
    for i in range(n):
        chain = []
        cur = i
        seen = set()
        while cur != -1:
            if cur in seen:
                raise ValueError(f"Cyclic glTF node hierarchy at node {cur}")
            seen.add(cur)
            nd_cur = nodes[cur] if isinstance(nodes[cur], dict) else {}
            chain.append(str(nd_cur.get("name") or "<unnamed>"))
            cur = parents[cur]
        hier_paths[i] = "/".join(reversed(chain))

    stable_keys = {}
    key_counts = defaultdict(int)
    roots = [i for i in range(n) if parents[i] == -1]
    order = []
    seen_order = set()
    stack = list(reversed(roots))
    while stack:
        cur = stack.pop()
        if cur in seen_order:
            continue
        seen_order.add(cur)
        order.append(cur)
        ch_cur = nodes[cur].get("children") if isinstance(nodes[cur], dict) else None
        if isinstance(ch_cur, list):
            for ch in reversed(ch_cur):
                if is_int(ch) and 0 <= ch < n:
                    stack.append(ch)
    for i in range(n):
        if i not in seen_order:
            order.append(i)

    for ni in order:
        if ni in node_to_human:
            base = f"human:{node_to_human[ni]}"
        else:
            base = f"aux:{hier_paths[ni]}"
        occ = key_counts[base]
        key_counts[base] += 1
        stable_keys[ni] = base if occ == 0 else f"{base}#{occ}"
    return hier_paths, stable_keys, node_to_human


def _audit_humanoid_bones(vrm1, nodes, parent_map=None):
    human_bones = set()
    invalid_human_bone_nodes = []
    duplicate_human_bone_nodes = []
    nonuniform_humanoid_scale_nodes = []
    hum_raw = vrm1.get("humanoid")
    hb_map = hum_raw.get("humanBones") if isinstance(hum_raw, dict) else None
    if not isinstance(hb_map, dict):
        return human_bones, invalid_human_bone_nodes, duplicate_human_bone_nodes, nonuniform_humanoid_scale_nodes

    human_bones = set(hb_map.keys())
    node_to_bones = defaultdict(list)
    parents_n, multiparent_nodes = parent_map if parent_map is not None else _build_node_parent_map(nodes)
    checked_scale_nodes = set()
    for bname, bobj in hb_map.items():
        ni = bobj.get("node") if isinstance(bobj, dict) else None
        if not is_int(ni) or ni < 0 or ni >= len(nodes):
            invalid_human_bone_nodes.append((bname, ni))
        else:
            node_to_bones[ni].append(bname)
            anc_stack = [ni]
            seen_anc = set()
            while anc_stack:
                cur_n = anc_stack.pop()
                if cur_n < 0 or cur_n >= len(nodes) or cur_n in seen_anc:
                    continue
                seen_anc.add(cur_n)
                if cur_n not in checked_scale_nodes:
                    checked_scale_nodes.add(cur_n)
                    nd_cur = nodes[cur_n]
                    node_name = str(nd_cur.get("name") or f"node_{cur_n}") if isinstance(nd_cur, dict) else f"node_{cur_n}"
                    if cur_n in multiparent_nodes:
                        nonuniform_humanoid_scale_nodes.append(
                            (node_name, bname, f"multi-parent glTF node (parents={multiparent_nodes[cur_n]})")
                        )
                    if isinstance(nd_cur, dict):
                        has_matrix = "matrix" in nd_cur
                        has_trs = any(k in nd_cur for k in ("translation", "rotation", "scale"))
                        if has_matrix and has_trs:
                            nonuniform_humanoid_scale_nodes.append((node_name, bname, "mixed matrix+TRS"))
                        if "scale" in nd_cur:
                            sc = nd_cur.get("scale")
                            sv = safe_float_list(sc, 3)
                            if sv is None:
                                nonuniform_humanoid_scale_nodes.append((node_name, bname, repr(sc)))
                            elif min(sv) <= 0.0 or (max(sv) - min(sv)) > 1e-4 * max(sv):
                                nonuniform_humanoid_scale_nodes.append((node_name, bname, [round(x, 6) for x in sv]))
                        if has_matrix:
                            mat_raw = nd_cur.get("matrix")
                            mv = safe_float_list(mat_raw, 16)
                            if mv is None:
                                nonuniform_humanoid_scale_nodes.append((node_name, bname, repr(mat_raw)))
                            else:
                                m4 = np.array(mv, dtype=np.float64).reshape(4, 4).T
                                m3 = m4[:3, :3]
                                with np.errstate(over="ignore", invalid="ignore"):
                                    c = np.linalg.norm(m3, axis=0)
                                    det = float(np.linalg.det(m3))
                                c_min = float(np.min(c))
                                c_max = float(np.max(c))
                                bad_proj = (not np.all(np.isfinite(m4[3, :]))) or (
                                    float(np.max(np.abs(m4[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-6
                                )
                                bad_mat = (
                                    bad_proj
                                    or (not np.all(np.isfinite(c)))
                                    or (not math.isfinite(det))
                                    or c_min <= 0.0
                                    or (c_max - c_min) > 1e-4 * c_max
                                    or det <= 0.0
                                )
                                if not bad_mat:
                                    u = m3 / c[None, :]
                                    gram = u.T @ u
                                    off_diag = max(abs(float(gram[0, 1])), abs(float(gram[0, 2])), abs(float(gram[1, 2])))
                                    if off_diag > 1e-3:
                                        bad_mat = True
                                if bad_mat:
                                    err_info = {
                                        "matrix_scales": [round(float(x), 6) if math.isfinite(float(x)) else repr(float(x)) for x in c],
                                        "det": round(det, 6) if math.isfinite(det) else repr(det),
                                    }
                                    if bad_proj:
                                        err_info["bottom_row"] = [round(float(x), 6) if math.isfinite(x) else repr(x) for x in m4[3, :]]
                                    nonuniform_humanoid_scale_nodes.append((node_name, bname, err_info))
                if cur_n in multiparent_nodes:
                    for p_m in multiparent_nodes[cur_n]:
                        if p_m not in seen_anc:
                            anc_stack.append(p_m)
                elif parents_n[cur_n] != -1 and parents_n[cur_n] not in seen_anc:
                    anc_stack.append(parents_n[cur_n])
    for ni, blist in node_to_bones.items():
        if len(blist) > 1:
            duplicate_human_bone_nodes.append((ni, sorted(blist)))
    return human_bones, invalid_human_bone_nodes, duplicate_human_bone_nodes, nonuniform_humanoid_scale_nodes


def _audit_expressions(vrm1, nodes, meshes, materials, n_accessors=None, accessors_list=None):
    if n_accessors is None and isinstance(accessors_list, list):
        n_accessors = len(accessors_list)
    preset_exprs = {}
    custom_exprs = {}
    empty_expr_binds = []
    invalid_expr_binds = []

    raw_expr_root = vrm1.get("expressions")
    if raw_expr_root is None:
        expr_root = {}
    elif not isinstance(raw_expr_root, dict):
        invalid_expr_binds.append(("expressions", f"expected object, got {type(raw_expr_root).__name__}"))
        expr_root = {}
    else:
        expr_root = raw_expr_root

    raw_preset = expr_root.get("preset")
    if raw_preset is None:
        preset_exprs = {}
    elif not isinstance(raw_preset, dict):
        invalid_expr_binds.append(("expressions.preset", f"expected object, got {type(raw_preset).__name__}"))
        preset_exprs = {}
    else:
        preset_exprs = raw_preset

    raw_custom = expr_root.get("custom")
    if raw_custom is None:
        custom_exprs = {}
    elif not isinstance(raw_custom, dict):
        invalid_expr_binds.append(("expressions.custom", f"expected object, got {type(raw_custom).__name__}"))
        custom_exprs = {}
    else:
        custom_exprs = raw_custom

    lookat_obj = vrm1.get("lookAt")
    if isinstance(lookat_obj, dict):
        lookat_type = lookat_obj["type"] if "type" in lookat_obj else "bone"
    else:
        lookat_type = None
    meta_obj = vrm1.get("meta")
    meta = meta_obj if isinstance(meta_obj, dict) else {}

    _VALID_OVERRIDES = {"none", "block", "blend"}
    _VALID_MAT_COLOR_TYPES = {"color", "shadeColor", "emissiveColor", "matcapColor", "rimColor", "outlineColor"}
    _MTOON_ONLY_COLOR_TYPES = {"shadeColor", "matcapColor", "rimColor", "outlineColor"}
    _VALID_MORPH_ATTRS = ("POSITION", "NORMAL", "TANGENT")

    def _is_finite_num_list(val, n_exp):
        return safe_float_list(val, n_exp) is not None

    def _check_expr_binds(label, ename, ex):
        if not isinstance(ex, dict):
            invalid_expr_binds.append((f"{label}.{ename}", "not an object"))
            return
        for ov_k in ("overrideBlink", "overrideLookAt", "overrideMouth"):
            if ov_k in ex:
                ov_v = ex[ov_k]
                if not isinstance(ov_v, str) or ov_v not in _VALID_OVERRIDES:
                    invalid_expr_binds.append((f"{label}.{ename}.{ov_k}", f"invalid override value {ov_v!r}"))
        if "isBinary" in ex and not isinstance(ex["isBinary"], bool):
            invalid_expr_binds.append((f"{label}.{ename}.isBinary", f"expected boolean, got {ex['isBinary']!r}"))

        raw_mb = ex.get("morphTargetBinds")
        if raw_mb is None:
            m_binds = []
        elif not isinstance(raw_mb, list):
            invalid_expr_binds.append((f"{label}.{ename}.morphTargetBinds", f"expected array, got {type(raw_mb).__name__}"))
            m_binds = []
        else:
            m_binds = raw_mb

        raw_matb = ex.get("materialColorBinds")
        if raw_matb is None:
            mat_binds = []
        elif not isinstance(raw_matb, list):
            invalid_expr_binds.append((f"{label}.{ename}.materialColorBinds", f"expected array, got {type(raw_matb).__name__}"))
            mat_binds = []
        else:
            mat_binds = raw_matb

        raw_texb = ex.get("textureTransformBinds")
        if raw_texb is None:
            tex_binds = []
        elif not isinstance(raw_texb, list):
            invalid_expr_binds.append((f"{label}.{ename}.textureTransformBinds", f"expected array, got {type(raw_texb).__name__}"))
            tex_binds = []
        else:
            tex_binds = raw_texb

        is_bone_gaze = (label == "preset" and ename in ("lookUp", "lookDown", "lookLeft", "lookRight") and lookat_type == "bone")
        is_required = (label == "preset" and ename in REQUIRED_PRESET_EXPRESSIONS) or (label == "custom" and ename in REQUIRED_CUSTOM_EXPRESSIONS)
        has_nonzero_bind = (len(mat_binds) + len(tex_binds)) > 0
        for bi, b in enumerate(m_binds):
            if not isinstance(b, dict):
                invalid_expr_binds.append((f"{label}.{ename}[{bi}]", "bind not an object"))
                continue
            b_node = b.get("node")
            b_idx = b.get("index")
            bw = b.get("weight")
            bw_ok = False
            fw = None
            if isinstance(bw, (int, float)) and not isinstance(bw, bool):
                try:
                    fw = float(bw)
                    bw_ok = math.isfinite(fw) and (0.0 <= fw <= 1.0 + 1e-6)
                except OverflowError:
                    bw_ok = False
            if not bw_ok:
                invalid_expr_binds.append((f"{label}.{ename}[{bi}]", f"weight={bw!r} must be finite in [0, 1]"))
            elif fw > 0.0:
                has_nonzero_bind = True
            if not is_int(b_node) or b_node < 0 or b_node >= len(nodes):
                invalid_expr_binds.append((f"{label}.{ename}[{bi}]", f"node={b_node} out of range"))
                continue
            nd_b = nodes[b_node] if isinstance(nodes[b_node], dict) else {}
            m_idx = nd_b.get("mesh")
            if not is_int(m_idx) or m_idx < 0 or m_idx >= len(meshes) or not isinstance(meshes[m_idx], dict):
                invalid_expr_binds.append((f"{label}.{ename}[{bi}]", f"node {b_node} has no valid mesh"))
                continue
            prims = meshes[m_idx].get("primitives")
            if not isinstance(prims, list) or not prims or not is_int(b_idx) or b_idx < 0:
                invalid_expr_binds.append((f"{label}.{ename}[{bi}]", f"invalid target index={b_idx} on mesh {m_idx}"))
                continue
            has_valid_target_attr = False
            prim_target_failed = False
            for pi_m, prim_m in enumerate(prims):
                targs = prim_m.get("targets") if isinstance(prim_m, dict) else None
                if not isinstance(targs, list):
                    targs = []
                if b_idx >= len(targs):
                    invalid_expr_binds.append((f"{label}.{ename}[{bi}]", f"prim[{pi_m}] index={b_idx} >= targets({len(targs)})"))
                    prim_target_failed = True
                    break
                targ_d = targs[b_idx]
                if not isinstance(targ_d, dict):
                    invalid_expr_binds.append((f"{label}.{ename}[{bi}]", f"prim[{pi_m}] target[{b_idx}] not an object"))
                    prim_target_failed = True
                    break
                for attr_k in _VALID_MORPH_ATTRS:
                    if attr_k not in targ_d:
                        continue
                    av = targ_d[attr_k]
                    if (not is_int(av)) or av < 0 or (n_accessors is not None and av >= n_accessors):
                        invalid_expr_binds.append((
                            f"{label}.{ename}[{bi}]",
                            f"prim[{pi_m}] target[{b_idx}].{attr_k}={av!r} invalid/out of range (accessors={n_accessors})",
                        ))
                        prim_target_failed = True
                    elif isinstance(accessors_list, list) and av < len(accessors_list):
                        acc_obj = accessors_list[av]
                        if not isinstance(acc_obj, dict) or acc_obj.get("type") != "VEC3":
                            acc_type = acc_obj.get("type") if isinstance(acc_obj, dict) else type(acc_obj).__name__
                            invalid_expr_binds.append((
                                f"{label}.{ename}[{bi}]",
                                f"prim[{pi_m}] target[{b_idx}].{attr_k}={av} accessor type={acc_type!r} (expected 'VEC3')",
                            ))
                            prim_target_failed = True
                        else:
                            has_valid_target_attr = True
                    else:
                        has_valid_target_attr = True
            if not prim_target_failed and not has_valid_target_attr:
                invalid_expr_binds.append((f"{label}.{ename}[{bi}]", f"mesh {m_idx} target[{b_idx}] missing POSITION/NORMAL/TANGENT"))

        if is_required and ename != "neutral" and not is_bone_gaze and not has_nonzero_bind:
            empty_expr_binds.append(f"{label}.{ename}")

        for bi, b in enumerate(mat_binds):
            if not isinstance(b, dict):
                invalid_expr_binds.append((f"{label}.{ename}.materialColorBinds[{bi}]", "bind not an object"))
                continue
            mat_i = b.get("material")
            mat_valid = is_int(mat_i) and 0 <= mat_i < len(materials)
            if not mat_valid:
                invalid_expr_binds.append((f"{label}.{ename}.materialColorBinds[{bi}]", f"material={mat_i} out of range"))
            mct = b.get("type")
            if not isinstance(mct, str) or mct not in _VALID_MAT_COLOR_TYPES:
                invalid_expr_binds.append((f"{label}.{ename}.materialColorBinds[{bi}]", f"invalid type={mct!r}"))
            elif mat_valid and mct in _MTOON_ONLY_COLOR_TYPES:
                mat_obj = materials[mat_i] if isinstance(materials[mat_i], dict) else {}
                mat_exts = mat_obj.get("extensions") if isinstance(mat_obj.get("extensions"), dict) else {}
                if "VRMC_materials_mtoon" not in mat_exts:
                    invalid_expr_binds.append(
                        (f"{label}.{ename}.materialColorBinds[{bi}]", f"type={mct!r} requires VRMC_materials_mtoon on material[{mat_i}]")
                    )
            tv = b.get("targetValue")
            if not _is_finite_num_list(tv, 4):
                invalid_expr_binds.append((f"{label}.{ename}.materialColorBinds[{bi}]", f"invalid targetValue={tv!r} (expected 4 finite numbers)"))

        for bi, b in enumerate(tex_binds):
            if not isinstance(b, dict):
                invalid_expr_binds.append((f"{label}.{ename}.textureTransformBinds[{bi}]", "bind not an object"))
                continue
            mat_i = b.get("material")
            if not is_int(mat_i) or mat_i < 0 or mat_i >= len(materials):
                invalid_expr_binds.append((f"{label}.{ename}.textureTransformBinds[{bi}]", f"material={mat_i} out of range"))
            if "scale" in b and not _is_finite_num_list(b["scale"], 2):
                invalid_expr_binds.append((f"{label}.{ename}.textureTransformBinds[{bi}]", f"invalid scale={b['scale']!r} (expected 2 finite numbers)"))
            if "offset" in b and not _is_finite_num_list(b["offset"], 2):
                invalid_expr_binds.append((f"{label}.{ename}.textureTransformBinds[{bi}]", f"invalid offset={b['offset']!r} (expected 2 finite numbers)"))

    for pname, pex in preset_exprs.items():
        _check_expr_binds("preset", pname, pex)
    for cname, cex in custom_exprs.items():
        _check_expr_binds("custom", cname, cex)

    return preset_exprs, custom_exprs, lookat_type, meta, empty_expr_binds, invalid_expr_binds


def _is_fin_num(v):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _audit_lookat(vrm1, nodes, human_bones_dict):
    """Validate VRMC_vrm.lookAt schema (offsetFromHeadBone, rangeMap* bounds, and eye bones when type=='bone')."""
    invalid_lookat = []
    if "lookAt" not in vrm1 or vrm1["lookAt"] is None:
        return invalid_lookat
    la = vrm1["lookAt"]
    if not isinstance(la, dict):
        invalid_lookat.append(f"lookAt expected object, got {type(la).__name__}")
        return invalid_lookat
    if "type" not in la:
        lt = "bone"
    else:
        lt = la["type"]
        if lt not in ("bone", "expression"):
            invalid_lookat.append(f"lookAt.type={lt!r} (expected 'bone' or 'expression')")
    if "offsetFromHeadBone" in la and la["offsetFromHeadBone"] is not None:
        if safe_float_list(la["offsetFromHeadBone"], 3) is None:
            invalid_lookat.append(f"lookAt.offsetFromHeadBone={la['offsetFromHeadBone']!r} (expected 3 finite numbers)")
    for rm_k in ("rangeMapHorizontalInner", "rangeMapHorizontalOuter", "rangeMapVerticalDown", "rangeMapVerticalUp"):
        if rm_k in la and la[rm_k] is not None:
            rm = la[rm_k]
            if not isinstance(rm, dict):
                invalid_lookat.append(f"lookAt.{rm_k} expected object, got {type(rm).__name__}")
                continue
            if "inputMaxValue" in rm:
                imv = rm["inputMaxValue"]
                if not _is_fin_num(imv) or float(imv) <= 0.0:
                    invalid_lookat.append(f"lookAt.{rm_k}.inputMaxValue={imv!r} (expected finite > 0)")
            if "outputScale" in rm:
                osc = rm["outputScale"]
                if not _is_fin_num(osc) or float(osc) < 0.0:
                    invalid_lookat.append(f"lookAt.{rm_k}.outputScale={osc!r} (expected finite >= 0)")
    if lt == "bone":
        hb_d = human_bones_dict if isinstance(human_bones_dict, dict) else {}
        for eye_b in ("leftEye", "rightEye"):
            eb_obj = hb_d.get(eye_b)
            eb_ni = eb_obj.get("node") if isinstance(eb_obj, dict) else None
            if not is_int(eb_ni) or eb_ni < 0 or eb_ni >= len(nodes):
                invalid_lookat.append(f"lookAt.type='bone' requires valid humanoid bone '{eye_b}'")
    return invalid_lookat


def _audit_springbone(sb1, nodes, node_stable_keys, need_fingerprints=True, sb_present=None, parent_map=None):
    def _normalize_spring(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in sorted(obj.items()):
                if k in ("node", "center") and is_int(v) and v in node_stable_keys:
                    out[k] = node_stable_keys[v]
                else:
                    out[k] = _normalize_spring(v)
            return out
        if isinstance(obj, list):
            return [_normalize_spring(x) for x in obj]
        return _normalize_json_val(obj)

    parents_n, multiparent_nodes = parent_map if parent_map is not None else _build_node_parent_map(nodes)

    def _is_strict_ancestor(anc_idx, desc_idx):
        if anc_idx == desc_idx or anc_idx < 0 or desc_idx < 0 or anc_idx >= len(nodes) or desc_idx >= len(nodes):
            return False
        cur = parents_n[desc_idx]
        steps = 0
        while cur != -1 and steps < len(nodes):
            if cur == anc_idx:
                return True
            cur = parents_n[cur]
            steps += 1
        return False

    sb1_dict = sb1 if isinstance(sb1, dict) else {}
    invalid_springbone = []
    uses_extended_collider = False
    reported_mp = set()
    checked_mp = set()

    def _check_mp_chain(start_idx):
        stack_mp = [start_idx]
        while stack_mp:
            u = stack_mp.pop()
            if u < 0 or u >= len(nodes) or u in checked_mp:
                continue
            checked_mp.add(u)
            if u in multiparent_nodes and u not in reported_mp:
                reported_mp.add(u)
                invalid_springbone.append(
                    f"node {u} has multiple parents {multiparent_nodes[u]} (violates glTF 2.0 single-parent tree)"
                )
                for p_m in multiparent_nodes[u]:
                    if p_m not in checked_mp:
                        stack_mp.append(p_m)
            elif parents_n[u] != -1 and parents_n[u] not in checked_mp:
                stack_mp.append(parents_n[u])

    if sb1 is not None and not isinstance(sb1, dict):
        invalid_springbone.append(f"VRMC_springBone expected object, got {type(sb1).__name__}")
    elif sb_present is True and sb1 is None:
        invalid_springbone.append("VRMC_springBone expected object, got NoneType")
    if isinstance(sb1, dict):
        sb_sv = sb1.get("specVersion")
        if sb_sv != "1.0":
            invalid_springbone.append(f"specVersion={sb_sv!r} (expected '1.0')")
        if "colliders" not in sb1:
            sb_colls = []
        elif not isinstance(sb1["colliders"], list):
            invalid_springbone.append(f"colliders expected array, got {type(sb1['colliders']).__name__}")
            sb_colls = []
        else:
            sb_colls = sb1["colliders"]
            for ci_s, co in enumerate(sb_colls):
                if not isinstance(co, dict):
                    invalid_springbone.append(f"colliders[{ci_s}] not an object")
                    continue
                cn_i = co.get("node")
                if not is_int(cn_i) or cn_i < 0 or cn_i >= len(nodes):
                    invalid_springbone.append(f"colliders[{ci_s}].node={cn_i!r} out of range")
                else:
                    _check_mp_chain(cn_i)
                raw_c_exts = co.get("extensions")
                if raw_c_exts is not None and not isinstance(raw_c_exts, dict):
                    invalid_springbone.append(f"colliders[{ci_s}].extensions expected object, got {type(raw_c_exts).__name__}")
                c_exts = raw_c_exts if isinstance(raw_c_exts, dict) else {}
                has_valid_ext_shape = False
                if "VRMC_springBone_extended_collider" in c_exts:
                    uses_extended_collider = True
                    ext_col = c_exts["VRMC_springBone_extended_collider"]
                    if not isinstance(ext_col, dict):
                        invalid_springbone.append(
                            f"colliders[{ci_s}] VRMC_springBone_extended_collider expected object, got {type(ext_col).__name__}"
                        )
                    else:
                        ext_sv = ext_col.get("specVersion")
                        if ext_sv != "1.0":
                            invalid_springbone.append(
                                f"colliders[{ci_s}] VRMC_springBone_extended_collider.specVersion={ext_sv!r} (expected '1.0')"
                            )
                        ext_sh = ext_col.get("shape")
                        if not isinstance(ext_sh, dict):
                            invalid_springbone.append(f"colliders[{ci_s}] VRMC_springBone_extended_collider.shape missing or not an object")
                        else:
                            for ek_null in ("sphere", "capsule", "plane"):
                                if ek_null in ext_sh and ext_sh[ek_null] is None:
                                    invalid_springbone.append(f"colliders[{ci_s}] extended shape.{ek_null} not an object")
                            ext_keys = [k for k in ("sphere", "capsule", "plane") if k in ext_sh and ext_sh[k] is not None]
                            if len(ext_keys) != 1:
                                invalid_springbone.append(f"colliders[{ci_s}] extended collider shape must define exactly one of 'sphere', 'capsule', or 'plane'")
                            else:
                                ek = ext_keys[0]
                                eo = ext_sh[ek]
                                if not isinstance(eo, dict):
                                    invalid_springbone.append(f"colliders[{ci_s}] extended shape.{ek} not an object")
                                else:
                                    has_valid_ext_shape = True
                                    if ek == "plane":
                                        if "offset" in eo and safe_float_list(eo["offset"], 3) is None:
                                            invalid_springbone.append(f"colliders[{ci_s}] extended plane.offset invalid")
                                        if "normal" in eo:
                                            nv_p = safe_float_list(eo["normal"], 3)
                                            if nv_p is None or math.hypot(*nv_p) < 1e-4:
                                                invalid_springbone.append(f"colliders[{ci_s}] extended plane.normal must be non-zero finite vec3")
                                    else:
                                        if "inside" in eo and not isinstance(eo["inside"], bool):
                                            invalid_springbone.append(
                                                f"colliders[{ci_s}] extended {ek}.inside={eo['inside']!r} (expected boolean)"
                                            )
                                        r_val = eo.get("radius")
                                        if not _is_fin_num(r_val) or float(r_val) < 0.0:
                                            invalid_springbone.append(f"colliders[{ci_s}] extended {ek}.radius={r_val!r} (expected finite >= 0)")
                                        if "offset" in eo and safe_float_list(eo["offset"], 3) is None:
                                            invalid_springbone.append(f"colliders[{ci_s}] extended {ek}.offset invalid")
                                        if ek == "capsule" and "tail" in eo and safe_float_list(eo["tail"], 3) is None:
                                            invalid_springbone.append(f"colliders[{ci_s}] extended capsule.tail invalid")
                shape = co.get("shape")
                if not isinstance(shape, dict):
                    if not has_valid_ext_shape:
                        invalid_springbone.append(f"colliders[{ci_s}].shape missing or not an object")
                else:
                    if "sphere" in shape and shape["sphere"] is None:
                        invalid_springbone.append(f"colliders[{ci_s}].shape.sphere not an object")
                    if "capsule" in shape and shape["capsule"] is None:
                        invalid_springbone.append(f"colliders[{ci_s}].shape.capsule not an object")
                    has_sph = "sphere" in shape and shape["sphere"] is not None
                    has_cap = "capsule" in shape and shape["capsule"] is not None
                    if has_sph == has_cap and not has_valid_ext_shape:
                        invalid_springbone.append(f"colliders[{ci_s}].shape must define exactly one of 'sphere' or 'capsule'")
                    elif has_sph and has_cap:
                        invalid_springbone.append(f"colliders[{ci_s}].shape cannot define both 'sphere' and 'capsule'")
                    elif has_sph:
                        sp_sh = shape["sphere"]
                        if not isinstance(sp_sh, dict):
                            invalid_springbone.append(f"colliders[{ci_s}].shape.sphere not an object")
                        else:
                            if "radius" in sp_sh:
                                r_val = sp_sh["radius"]
                                if not _is_fin_num(r_val) or float(r_val) < 0.0:
                                    invalid_springbone.append(f"colliders[{ci_s}].shape.sphere.radius={r_val!r} (expected finite >= 0)")
                            elif not has_valid_ext_shape:
                                invalid_springbone.append(f"colliders[{ci_s}].shape.sphere.radius=None (expected finite >= 0)")
                            if "offset" in sp_sh and safe_float_list(sp_sh["offset"], 3) is None:
                                invalid_springbone.append(f"colliders[{ci_s}].shape.sphere.offset={sp_sh['offset']!r} invalid")
                    elif has_cap:
                        cap_sh = shape["capsule"]
                        if not isinstance(cap_sh, dict):
                            invalid_springbone.append(f"colliders[{ci_s}].shape.capsule not an object")
                        else:
                            if "radius" in cap_sh:
                                r_val = cap_sh["radius"]
                                if not _is_fin_num(r_val) or float(r_val) < 0.0:
                                    invalid_springbone.append(f"colliders[{ci_s}].shape.capsule.radius={r_val!r} (expected finite >= 0)")
                            elif not has_valid_ext_shape:
                                invalid_springbone.append(f"colliders[{ci_s}].shape.capsule.radius=None (expected finite >= 0)")
                            if "offset" in cap_sh and safe_float_list(cap_sh["offset"], 3) is None:
                                invalid_springbone.append(f"colliders[{ci_s}].shape.capsule.offset={cap_sh['offset']!r} invalid")
                            if "tail" in cap_sh and safe_float_list(cap_sh["tail"], 3) is None:
                                invalid_springbone.append(f"colliders[{ci_s}].shape.capsule.tail={cap_sh['tail']!r} invalid")
        if "colliderGroups" not in sb1:
            sb_cgs = []
        elif not isinstance(sb1["colliderGroups"], list):
            invalid_springbone.append(f"colliderGroups expected array, got {type(sb1['colliderGroups']).__name__}")
            sb_cgs = []
        else:
            sb_cgs = sb1["colliderGroups"]
            for gi_s, cg in enumerate(sb_cgs):
                if not isinstance(cg, dict):
                    invalid_springbone.append(f"colliderGroups[{gi_s}] not an object")
                    continue
                if "colliders" not in cg:
                    c_list = []
                elif not isinstance(cg["colliders"], list):
                    invalid_springbone.append(f"colliderGroups[{gi_s}].colliders expected array, got {type(cg['colliders']).__name__}")
                    c_list = None
                else:
                    c_list = cg["colliders"]
                if c_list is not None:
                    for c_ref in c_list:
                        if not is_int(c_ref) or c_ref < 0 or c_ref >= len(sb_colls):
                            invalid_springbone.append(f"colliderGroups[{gi_s}] collider index {c_ref!r} out of range")
        if "springs" not in sb1:
            sb_springs = []
        elif not isinstance(sb1["springs"], list):
            invalid_springbone.append(f"springs expected array, got {type(sb1['springs']).__name__}")
            sb_springs = []
        else:
            sb_springs = sb1["springs"]
            all_spring_joints = []
            parsed_chains = []
            seen_global_joints = {}
            for si_s, sp_s in enumerate(sb_springs):
                if not isinstance(sp_s, dict):
                    invalid_springbone.append(f"springs[{si_s}] not an object")
                    continue
                sc_n = None
                has_valid_center = False
                if "center" in sp_s and sp_s["center"] is not None:
                    sc_n = sp_s["center"]
                    if not is_int(sc_n) or sc_n < 0 or sc_n >= len(nodes):
                        invalid_springbone.append(f"springs[{si_s}].center={sc_n!r} out of range")
                    else:
                        has_valid_center = True
                        _check_mp_chain(sc_n)
                j_list = sp_s.get("joints")
                valid_j_nodes = []
                if not isinstance(j_list, list) or len(j_list) < 2:
                    j_desc = len(j_list) if isinstance(j_list, list) else type(j_list).__name__
                    invalid_springbone.append(f"springs[{si_s}].joints requires >= 2 joints (got {j_desc})")
                else:
                    seen_j = set()
                    for ji_s, jo in enumerate(j_list):
                        if not isinstance(jo, dict):
                            invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}] not an object")
                            continue
                        jn_i = jo.get("node")
                        if not is_int(jn_i) or jn_i < 0 or jn_i >= len(nodes):
                            invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].node={jn_i!r} out of range")
                        else:
                            _check_mp_chain(jn_i)
                            if jn_i in seen_j:
                                invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].node={jn_i} duplicate node in chain")
                            else:
                                if jn_i in seen_global_joints:
                                    prev_si, prev_ji = seen_global_joints[jn_i]
                                    invalid_springbone.append(
                                        f"springs[{si_s}].joints[{ji_s}].node={jn_i} already driven by springs[{prev_si}].joints[{prev_ji}] (cross-chain duplicate joint)"
                                    )
                                else:
                                    seen_global_joints[jn_i] = (si_s, ji_s)
                                seen_j.add(jn_i)
                                valid_j_nodes.append((ji_s, jn_i))
                                all_spring_joints.append((si_s, ji_s, jn_i))
                        if "hitRadius" in jo and (not _is_fin_num(jo["hitRadius"]) or float(jo["hitRadius"]) < 0.0):
                            invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].hitRadius={jo['hitRadius']!r} (expected finite >= 0)")
                        if "stiffness" in jo and (not _is_fin_num(jo["stiffness"]) or float(jo["stiffness"]) < 0.0):
                            invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].stiffness={jo['stiffness']!r} (expected finite >= 0)")
                        if "dragForce" in jo and (not _is_fin_num(jo["dragForce"]) or not (0.0 <= float(jo["dragForce"]) <= 1.0)):
                            invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].dragForce={jo['dragForce']!r} (expected finite in [0, 1])")
                        gp_val = 0.0
                        if "gravityPower" in jo:
                            if not _is_fin_num(jo["gravityPower"]) or float(jo["gravityPower"]) < 0.0:
                                invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].gravityPower={jo['gravityPower']!r} (expected finite >= 0)")
                            else:
                                gp_val = float(jo["gravityPower"])
                        if "gravityDir" in jo:
                            gd = safe_float_list(jo["gravityDir"], 3)
                            if gd is None:
                                invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].gravityDir={jo['gravityDir']!r} invalid")
                            elif gp_val > 1e-6 and math.hypot(*gd) < 1e-4:
                                invalid_springbone.append(f"springs[{si_s}].joints[{ji_s}].gravityDir={gd!r} zero-length with gravityPower={gp_val}")
                    # VRMC_springBone-1.0: every Head joint[k] MUST be a strict ancestor of its Tail joint[k+1]
                    for pk in range(len(valid_j_nodes) - 1):
                        ji_a, n_a = valid_j_nodes[pk]
                        ji_b, n_b = valid_j_nodes[pk + 1]
                        if not _is_strict_ancestor(n_a, n_b):
                            invalid_springbone.append(
                                f"springs[{si_s}].joints[{ji_a}]->[{ji_b}] hierarchy violation: node {n_a} must be an ancestor of node {n_b}"
                            )
                parsed_chains.append((si_s, has_valid_center, sc_n, valid_j_nodes))
                if "colliderGroups" in sp_s:
                    cg_refs = sp_s["colliderGroups"]
                    if not isinstance(cg_refs, list):
                        invalid_springbone.append(f"springs[{si_s}].colliderGroups expected array, got {type(cg_refs).__name__}")
                    else:
                        for cg_i in cg_refs:
                            if not is_int(cg_i) or cg_i < 0 or cg_i >= len(sb_cgs):
                                invalid_springbone.append(f"springs[{si_s}].colliderGroups ref {cg_i!r} out of range")
            # VRMC_springBone-1.0: springs[i].center must be joints[0] or an ancestor of joints[0],
            # and must NOT be a joint of another SpringChain or a descendant of any SpringJoint!
            for si_s, has_valid_center, sc_n, valid_j_nodes in parsed_chains:
                if not has_valid_center or not valid_j_nodes:
                    continue
                root_j_node = valid_j_nodes[0][1]
                if sc_n != root_j_node and not _is_strict_ancestor(sc_n, root_j_node):
                    invalid_springbone.append(
                        f"springs[{si_s}].center={sc_n} must be joints[0] ({root_j_node}) or an ancestor of joints[0]"
                    )
                    continue
                for osi, oji, ojn in all_spring_joints:
                    if osi == si_s and oji == 0 and ojn == sc_n:
                        continue
                    if sc_n == ojn or _is_strict_ancestor(ojn, sc_n):
                        invalid_springbone.append(
                            f"springs[{si_s}].center={sc_n} cannot be a joint or descendant of springs[{osi}].joints[{oji}] (node {ojn})"
                        )
                        break
    spring_hash = (
        hashlib.sha256(
            json.dumps(_normalize_spring(sb1_dict), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if need_fingerprints
        else ""
    )
    spring_chains = len(sb1_dict.get("springs", [])) if isinstance(sb1_dict.get("springs"), list) else 0
    spring_colliders = len(sb1_dict.get("colliders", [])) if isinstance(sb1_dict.get("colliders"), list) else 0
    return invalid_springbone, spring_hash, spring_chains, spring_colliders, uses_extended_collider


def audit_vrm1_and_fingerprints(
    gltf,
    bin_data,
    vrm1,
    sb1,
    nodes,
    meshes,
    materials,
    skins,
    local_mats,
    human_bones_dict,
    hier_paths,
    node_stable_keys,
    mesh_keys,
    mat_keys,
    acc_cache=None,
    need_fingerprints=True,
    parent_map=None,
):
    """Audit VRM 1.0 humanoid bones, expressions, SpringBones, and deterministic skeleton/expression fingerprints."""
    if parent_map is None:
        parent_map = _build_node_parent_map(nodes)
    parents_n, multiparent_nodes = parent_map
    human_bones = set()
    invalid_human_bone_nodes = []
    duplicate_human_bone_nodes = []
    nonuniform_humanoid_scale_nodes = []
    preset_exprs = {}
    custom_exprs = {}
    lookat_type = None
    invalid_lookat = []
    meta = {}
    empty_expr_binds = []
    invalid_expr_binds = []

    if isinstance(vrm1, dict):
        (
            human_bones,
            invalid_human_bone_nodes,
            duplicate_human_bone_nodes,
            nonuniform_humanoid_scale_nodes,
        ) = _audit_humanoid_bones(vrm1, nodes, parent_map=parent_map)
        accs_e = gltf.get("accessors") if isinstance(gltf, dict) else None
        accs_list_e = accs_e if isinstance(accs_e, list) else None
        n_accessors = len(accs_list_e) if accs_list_e is not None else 0
        (
            preset_exprs,
            custom_exprs,
            lookat_type,
            meta,
            empty_expr_binds,
            invalid_expr_binds,
        ) = _audit_expressions(vrm1, nodes, meshes, materials, n_accessors=n_accessors, accessors_list=accs_list_e)
        invalid_lookat = _audit_lookat(vrm1, nodes, human_bones_dict)

    bone_fps = {}
    joint_indices = set()
    for s in skins:
        if isinstance(s, dict):
            s_j = s.get("joints")
            if isinstance(s_j, list):
                for j in s_j:
                    if is_int(j):
                        joint_indices.add(j)

    human_bone_names_sha = ""
    skins_ibm_sha = ""
    if need_fingerprints:
        fp_node_indices = set(joint_indices)
        if isinstance(human_bones_dict, dict):
            for bobj in human_bones_dict.values():
                ni_hb = bobj.get("node") if isinstance(bobj, dict) else None
                if is_int(ni_hb) and 0 <= ni_hb < len(nodes):
                    hb_stack = [ni_hb]
                    seen_hb = set()
                    while hb_stack:
                        cur_hb = hb_stack.pop()
                        if cur_hb in seen_hb:
                            continue
                        seen_hb.add(cur_hb)
                        fp_node_indices.add(cur_hb)
                        if cur_hb in multiparent_nodes:
                            for p_hb in multiparent_nodes[cur_hb]:
                                if p_hb not in seen_hb:
                                    hb_stack.append(p_hb)
                        elif parents_n[cur_hb] != -1 and parents_n[cur_hb] not in seen_hb:
                            hb_stack.append(parents_n[cur_hb])

        for ni in sorted(fp_node_indices):
            if ni < 0 or ni >= len(nodes):
                continue
            nd = nodes[ni] if isinstance(nodes[ni], dict) else {}
            key = node_stable_keys.get(ni, f"idx:{ni}")
            lmat = local_mats[ni]
            bt_v = safe_float_list(nd.get("translation"), 3) or [0.0, 0.0, 0.0]
            br_v = safe_float_list(nd.get("rotation"), 4) or [0.0, 0.0, 0.0, 1.0]
            bs_v = safe_float_list(nd.get("scale"), 3) or [1.0, 1.0, 1.0]
            bone_fps[key] = {
                "name": str(nd.get("name") or ""),
                "path": hier_paths[ni],
                "t": [round(x, 5) + 0.0 for x in bt_v],
                "r": [round(x, 5) + 0.0 for x in br_v],
                "s": [round(x, 5) + 0.0 for x in bs_v],
                "mat_sha": hashlib.sha256((np.round(np.nan_to_num(lmat, nan=0.0, posinf=1e12, neginf=-1e12), 5) + 0.0).tobytes()).hexdigest(),
            }

        hb_name_map = {}
        for bname, bobj in (human_bones_dict.items() if isinstance(human_bones_dict, dict) else ()):
            ni = bobj.get("node") if isinstance(bobj, dict) else None
            if is_int(ni) and 0 <= ni < len(nodes):
                nd_hb = nodes[ni] if isinstance(nodes[ni], dict) else {}
                hb_name_map[bname] = {"name": str(nd_hb.get("name") or ""), "path": hier_paths[ni]}
            else:
                hb_name_map[bname] = None
        human_bone_names_sha = hashlib.sha256(
            json.dumps(hb_name_map, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        ibm_hasher = hashlib.sha256()
        eye16_bytes = (np.round(np.eye(4, dtype=np.float64).reshape(16), 5) + 0.0).tobytes()
        accs = gltf.get("accessors") if isinstance(gltf, dict) else None
        for si, sk in enumerate(skins):
            if not isinstance(sk, dict):
                continue
            skel_ni = sk.get("skeleton")
            skel_key = node_stable_keys.get(skel_ni, "") if is_int(skel_ni) else ""
            ibm_hasher.update(f"skin:{si}:skel={skel_key}".encode("utf-8"))
            s_joints = sk.get("joints")
            if not isinstance(s_joints, list):
                s_joints = []
            ibm_idx = sk.get("inverseBindMatrices")
            ibm_arr = None
            if isinstance(accs, list) and is_int(ibm_idx) and 0 <= ibm_idx < len(accs):
                raw_ibm = read_accessor(gltf, bin_data, ibm_idx, acc_cache=acc_cache).astype(np.float64)
                if raw_ibm.ndim == 2 and raw_ibm.shape[1] == 16:
                    ibm_arr = raw_ibm
            joint_ibms = []
            for ji, jnode in enumerate(s_joints):
                jkey = node_stable_keys.get(jnode, f"invalid:{jnode}") if is_int(jnode) else f"invalid:{jnode}"
                if ibm_arr is not None and ji < len(ibm_arr):
                    mat_q = (np.round(np.nan_to_num(ibm_arr[ji], nan=0.0, posinf=1e12, neginf=-1e12), 5) + 0.0).tobytes()
                else:
                    mat_q = eye16_bytes
                joint_ibms.append((jkey, mat_q))
            for jkey, mat_q in sorted(joint_ibms, key=lambda x: (x[0], x[1])):
                ibm_hasher.update(jkey.encode("utf-8"))
                ibm_hasher.update(mat_q)
        skins_ibm_sha = ibm_hasher.hexdigest()

    gltf_exts = gltf.get("extensions") if isinstance(gltf, dict) and isinstance(gltf.get("extensions"), dict) else {}
    sb_present = ("VRMC_springBone" in gltf_exts) or (sb1 is not None)
    invalid_springbone, spring_hash, spring_chains, spring_colliders, uses_extended_collider = _audit_springbone(
        sb1, nodes, node_stable_keys, need_fingerprints=need_fingerprints, sb_present=sb_present, parent_map=parent_map
    )

    def _canonicalize_vrm_expr_lookat(obj):
        if isinstance(obj, dict):
            out = {}
            for k, v in sorted(obj.items()):
                if k == "node" and is_int(v) and 0 <= v < len(nodes):
                    nd_o = nodes[v] if isinstance(nodes[v], dict) else {}
                    m_ref = nd_o.get("mesh")
                    m_tag = mesh_keys[m_ref] if is_int(m_ref) and 0 <= m_ref < len(mesh_keys) else ""
                    out[k] = {"node_key": node_stable_keys.get(v, f"idx:{v}"), "mesh": m_tag}
                elif k == "material" and is_int(v) and 0 <= v < len(mat_keys):
                    out[k] = mat_keys[v]
                else:
                    out[k] = _canonicalize_vrm_expr_lookat(v)
            return out
        if isinstance(obj, list):
            return [_canonicalize_vrm_expr_lookat(x) for x in obj]
        return _normalize_json_val(obj)

    lookat_sha = ""
    expr_lookat_sha = ""
    if need_fingerprints:
        vrm_expr_raw = vrm1.get("expressions") if isinstance(vrm1, dict) else None
        vrm_lookat_raw = vrm1.get("lookAt") if isinstance(vrm1, dict) else None
        lookat_sha = hashlib.sha256(
            json.dumps(_canonicalize_vrm_expr_lookat(vrm_lookat_raw), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        expr_lookat_sha = hashlib.sha256(
            json.dumps(
                {
                    "expressions": _canonicalize_vrm_expr_lookat(vrm_expr_raw),
                    "lookAt": _canonicalize_vrm_expr_lookat(vrm_lookat_raw),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

    return {
        "human_bones": human_bones,
        "invalid_human_bone_nodes": invalid_human_bone_nodes,
        "duplicate_human_bone_nodes": duplicate_human_bone_nodes,
        "nonuniform_humanoid_scale_nodes": nonuniform_humanoid_scale_nodes,
        "preset_exprs": preset_exprs,
        "custom_exprs": custom_exprs,
        "lookat_type": lookat_type,
        "invalid_lookat": invalid_lookat,
        "meta": meta,
        "empty_expr_binds": empty_expr_binds,
        "invalid_expr_binds": invalid_expr_binds,
        "joint_indices": joint_indices,
        "bone_fps": bone_fps,
        "human_bone_names_sha": human_bone_names_sha,
        "skins_ibm_sha": skins_ibm_sha,
        "invalid_springbone": invalid_springbone,
        "spring_hash": spring_hash,
        "spring_chains": spring_chains,
        "spring_colliders": spring_colliders,
        "uses_extended_collider": uses_extended_collider,
        "lookat_sha": lookat_sha,
        "expr_lookat_sha": expr_lookat_sha,
    }


def run_preservation_audit(prev_info, curr_info, scope, stage=7):
    diffs = []
    if scope in ("non-face", "materials-only", "physics-only", "all"):
        # A wrapper rename is legitimate only when both exports echo their own
        # meta.name. Editing metadata alone leaves the wrapper untouched.
        old_root = prev_info.get("_display_root_name")
        new_root = curr_info.get("_display_root_name")
        if old_root is not None and new_root is not None and old_root != new_root:
            if (stage != 7 or scope != "all" or old_root != prev_info["meta"].get("name")
                    or new_root != curr_info["meta"].get("name")):
                diffs.append("Scene root renamed outside a VRM metadata release")
        if prev_info["bone_fps"] != curr_info["bone_fps"]:
            prev_keys = set(prev_info["bone_fps"].keys())
            curr_keys = set(curr_info["bone_fps"].keys())
            changed_bones = [k for k in (prev_keys & curr_keys) if prev_info["bone_fps"][k] != curr_info["bone_fps"][k]]
            diffs.append(f"Skeleton/rest-pose drifted (added={len(curr_keys - prev_keys)}, removed={len(prev_keys - curr_keys)}, moved={len(changed_bones)})")
        if prev_info.get("human_bone_names_sha") != curr_info.get("human_bone_names_sha"):
            diffs.append("VRMC_vrm.humanoid.humanBones node-name mapping changed unexpectedly")
        if prev_info.get("skins_ibm_sha") != curr_info.get("skins_ibm_sha"):
            diffs.append("Skin inverseBindMatrices changed unexpectedly")

    if scope in ("non-face", "physics-only", "all"):
        if prev_info["material_names"] != curr_info["material_names"]:
            diffs.append("Material list changed unexpectedly")
        if prev_info.get("materials_sha") != curr_info.get("materials_sha"):
            diffs.append("Material parameters changed unexpectedly")
        if sorted(prev_info["image_hashes"]) != sorted(curr_info["image_hashes"]):
            diffs.append("Embedded texture image bytes changed unexpectedly")

    if scope in ("non-face", "materials-only", "all"):
        if prev_info["spring_hash"] != curr_info["spring_hash"]:
            diffs.append("VRMC_springBone configuration changed unexpectedly")

    if scope in ("materials-only", "physics-only", "all"):
        if prev_info.get("expr_lookat_sha") != curr_info.get("expr_lookat_sha"):
            diffs.append("VRMC_vrm.expressions / VRMC_vrm.lookAt changed unexpectedly")
    elif scope == "non-face":
        # Stage 6 authors VRMC_vrm.lookAt alongside expressions; lock lookAt from Stage 7+
        if stage >= 7 and prev_info.get("lookat_sha") != curr_info.get("lookat_sha"):
            diffs.append("VRMC_vrm.lookAt configuration changed unexpectedly")

    prev_m = prev_info["mesh_fingerprints"]
    curr_m = curr_info["mesh_fingerprints"]

    for mkey in sorted(set(curr_m.keys()) - set(prev_m.keys())):
        diffs.append(f"Unexpected new mesh added: {mkey}")

    for mkey, pfp in prev_m.items():
        if mkey not in curr_m:
            diffs.append(f"Preserved mesh missing: {mkey}")
            continue
        cfp = curr_m[mkey]
        if pfp["geom_sha"] != cfp["geom_sha"]:
            diffs.append(f"Preserved mesh geometry/attributes changed: {mkey}")
        if scope in ("non-face", "physics-only", "all") and pfp.get("mat_bind_sha") != cfp.get("mat_bind_sha"):
            diffs.append(f"Preserved mesh material binding changed: {mkey}")
        if pfp["weight_sha"] != cfp["weight_sha"]:
            diffs.append(f"Preserved mesh weights changed: {mkey}")
        # In scope == "non-face", ONLY face morph targets may change (including integrated Body meshes gaining Stage 6 EA_* morphs);
        # non-face morphs & all base geom/weights stay frozen
        if scope in ("materials-only", "physics-only", "all") or (scope == "non-face" and not (pfp["is_face"] or cfp["is_face"])):
            if pfp["morph_count"] != cfp["morph_count"] or pfp["morph_sha"] != cfp["morph_sha"]:
                diffs.append(f"Preserved mesh morph targets changed: {mkey} ({pfp['morph_count']} -> {cfp['morph_count']})")

    return diffs
