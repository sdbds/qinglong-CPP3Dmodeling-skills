"""Model topology inspection and T1-T6 production quality gate evaluation."""

import os

import numpy as np

from ..gltf_io import (
    build_skin_joint_mats,
    compute_lbs_matrices,
    compute_scene_transforms,
    extract_triangles,
    is_int,
    load_glb,
    read_accessor,
)
from ..mesh_roles import REQUIRED_54_HUMANOID_BONES, classify_primitive, tokenize_set
from .anatomy import analyze_body_topology, analyze_face_topology
from .mesh_metrics import (
    compute_closed_shell_metrics,
    compute_triangle_quality,
    extract_quad_edges,
)


def _skin_joint_positions(gltf, mesh_index, world_mats):
    """Recover T5 landmarks from the actual GLB skin, never from arbitrary scene nodes."""
    nodes = gltf.get("nodes") or []
    skins = gltf.get("skins") or []
    bindings = [n.get("skin") for n in nodes if isinstance(n, dict) and n.get("mesh") == mesh_index]
    if not bindings or not is_int(bindings[0]) or any(i != bindings[0] for i in bindings):
        return {}
    si = bindings[0]
    if not 0 <= si < len(skins) or not isinstance(skins[si], dict):
        return {}
    joints = skins[si].get("joints")
    if not isinstance(joints, list):
        return {}
    canonical = {k.lower(): k for k in REQUIRED_54_HUMANOID_BONES}
    named = {}
    for i in joints:
        if not is_int(i) or not 0 <= i < min(len(nodes), len(world_mats)) or not isinstance(nodes[i], dict):
            continue
        name = str(nodes[i].get("name") or "").lower().replace("_", "").replace("-", "")
        if name in canonical:
            key = canonical[name]
            named[key] = None if key in named else world_mats[i][:3, 3]

    # A partial or ambiguous chain must still take the existing PCA fallback.
    positions = {}
    for side in ("left", "right"):
        for parts in (("UpperArm", "LowerArm", "Hand"), ("UpperLeg", "LowerLeg", "Foot")):
            keys = [side + part for part in parts]
            chain = [named.get(k) for k in keys]
            if any(p is None or not np.isfinite(p).all() for p in chain):
                continue
            if np.all(np.linalg.norm(np.diff(chain, axis=0), axis=1) > 1e-6):
                positions.update(zip(keys, chain))
    if positions:
        for key in ("hips", "chest", "upperChest"):
            if named.get(key) is not None and np.isfinite(named[key]).all():
                positions[key] = named[key]
    return positions


def inspect_topology(path, gltf=None, bin_data=None, shared_ctx=None):
    if gltf is None or bin_data is None:
        gltf, bin_data = load_glb(path)
    model_sig = (id(gltf), len(bin_data))
    valid_shared = isinstance(shared_ctx, dict) and shared_ctx.get("_model_sig") == model_sig
    pre_world_prims = shared_ctx.get("world_prims") if (valid_shared and isinstance(shared_ctx.get("world_prims"), list)) else None
    world_mats = shared_ctx.get("world_mats") if (valid_shared and isinstance(shared_ctx.get("world_mats"), list)) else None
    mesh_instances = None
    if pre_world_prims is None or world_mats is None:
        _, world_mats, mesh_instances = compute_scene_transforms(gltf, include_skin=True)
    mats = gltf.get("materials") if isinstance(gltf.get("materials"), list) else []
    meshes = gltf.get("meshes") if isinstance(gltf.get("meshes"), list) else []
    skins = gltf.get("skins") if isinstance(gltf.get("skins"), list) else []
    exts = gltf.get("extensions") if isinstance(gltf.get("extensions"), dict) else {}
    skin_cache = shared_ctx.get("skin_cache") if (valid_shared and isinstance(shared_ctx.get("skin_cache"), dict)) else {}
    acc_cache = shared_ctx.get("acc_cache") if (valid_shared and isinstance(shared_ctx.get("acc_cache"), dict)) else {}
    eye4 = np.eye(4, dtype=np.float64)

    is_vrm1 = "VRMC_vrm" in exts and isinstance(exts.get("VRMC_vrm"), dict)
    is_vrm0 = "VRM" in exts and isinstance(exts.get("VRM"), dict)
    forward_sign = -1.0 if (is_vrm0 and not is_vrm1) else 1.0

    # Map VRM 1.0 or VRM 0.x humanoid bones -> world positions
    bone_pos_map = {}
    if is_vrm1:
        hb = (exts["VRMC_vrm"].get("humanoid") or {}).get("humanBones") or {}
        if isinstance(hb, dict):
            for bname, spec in hb.items():
                ni = spec.get("node") if isinstance(spec, dict) else None
                if is_int(ni) and 0 <= ni < len(world_mats):
                    bone_pos_map[bname] = world_mats[ni][:3, 3].copy()
    elif is_vrm0:
        hb_list = (exts["VRM"].get("humanoid") or {}).get("humanBones") or []
        if isinstance(hb_list, list):
            for spec in hb_list:
                if not isinstance(spec, dict):
                    continue
                bname = spec.get("bone")
                ni = spec.get("node")
                if bname and is_int(ni) and 0 <= ni < len(world_mats):
                    bone_pos_map[bname] = world_mats[ni][:3, 3].copy()

    global_min = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    global_max = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    prim_reports = []
    deferred_body = []
    hair_base_tris = 0
    hair_dyn_tris = 0
    missing_normal_prims = 0
    missing_texcoord0_prims = 0
    missing_tangent_normalmap_prims = 0
    has_texcoord1_count = 0
    has_texcoord2_count = 0
    seen_prims = set()

    def _iter_decoded_prims():
        if pre_world_prims is not None:
            for wp in pre_world_prims:
                pos = wp["pos"]
                idx = wp["idx"]
                oob_t = int(wp.get("oob_tri_count", 0))
                if len(pos) == 0 or (len(idx) == 0 and oob_t == 0):
                    continue
                yield (
                    wp.get("mi"), wp.get("pi", 0), wp["mname"], wp["mat_name"],
                    pos, idx, oob_t, bool(wp.get("mat_has_tex", False)),
                    bool(wp.get("has_normal", True)), bool(wp.get("has_texcoord0", True)),
                    bool(wp.get("has_texcoord1", False)), bool(wp.get("has_texcoord2", False)),
                    bool(wp.get("has_tangent", False)), bool(wp.get("has_normal_tex", False)),
                )
            return

        for _, mi, wmat, skin_idx in mesh_instances:
            m = meshes[mi]
            if not isinstance(m, dict):
                continue
            mname = str(m.get("name") or f"mesh_{mi}")
            # glTF 2.0 sec 3.7.3.1: transforms of a skinned mesh node MUST be ignored
            W = eye4 if skin_idx is not None else wmat
            joint_mats = None
            use_lbs = False
            if skin_idx is not None:
                if skin_idx not in skin_cache:
                    jm = build_skin_joint_mats(gltf, bin_data, skin_idx, world_mats, acc_cache=acc_cache, skins=skins)
                    is_id = bool(jm is not None and np.allclose(jm, eye4[None, :, :], atol=1e-6))
                    skin_cache[skin_idx] = (jm, is_id)
                joint_mats, is_id = skin_cache[skin_idx]
                use_lbs = (joint_mats is not None) and (not is_id)
            for pi, p in enumerate(m.get("primitives") if isinstance(m.get("primitives"), list) else []):
                if not isinstance(p, dict):
                    continue
                attrs = p.get("attributes") if isinstance(p.get("attributes"), dict) else {}
                if "POSITION" not in attrs:
                    continue
                mat_i = p.get("material")
                mat = mats[mat_i] if is_int(mat_i) and 0 <= mat_i < len(mats) and isinstance(mats[mat_i], dict) else {}
                mat_nm = str(mat.get("name") or "")

                raw_pos = read_accessor(gltf, bin_data, attrs["POSITION"], acc_cache=acc_cache).astype(np.float64)
                if raw_pos.ndim != 2 or raw_pos.shape[1] < 3 or len(raw_pos) == 0:
                    continue
                raw_pos = raw_pos[:, :3]
                if use_lbs and "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                    j_raw = read_accessor(gltf, bin_data, attrs["JOINTS_0"], acc_cache=acc_cache)
                    w_raw = read_accessor(gltf, bin_data, attrs["WEIGHTS_0"], acc_cache=acc_cache)
                    j1_raw = read_accessor(gltf, bin_data, attrs["JOINTS_1"], acc_cache=acc_cache) if "JOINTS_1" in attrs else None
                    w1_raw = read_accessor(gltf, bin_data, attrs["WEIGHTS_1"], acc_cache=acc_cache) if "WEIGHTS_1" in attrs else None
                    M_v = compute_lbs_matrices(joint_mats, j_raw, w_raw, j1_raw, w1_raw, len(raw_pos), eye4)
                    if M_v is not None:
                        pos = np.einsum("vij,vj->vi", M_v[:, :3, :3], raw_pos) + M_v[:, :3, 3]
                    else:
                        pos = raw_pos
                elif skin_idx is not None:
                    pos = raw_pos
                else:
                    pos = raw_pos @ W[:3, :3].T + W[:3, 3][None, :]
                idx = extract_triangles(gltf, bin_data, p, len(raw_pos), acc_cache=acc_cache)
                if len(idx) == 0:
                    continue
                # Per glTF 2.0 sec 3.7.3.1 & 3.7.4, renderers reverse front-face winding ONLY for
                # non-skinned nodes with negative-determinant world transforms (never per-triangle for LBS bones).
                if skin_idx is None and float(np.linalg.det(W[:3, :3])) < 0.0:
                    idx = idx[:, [0, 2, 1]]
                pbr_m = mat.get("pbrMetallicRoughness") if isinstance(mat, dict) else None
                mat_has_tex = isinstance(pbr_m, dict) and pbr_m.get("baseColorTexture") is not None
                yield (
                    mi, pi, mname, mat_nm, pos, idx, 0, mat_has_tex,
                    "NORMAL" in attrs, "TEXCOORD_0" in attrs,
                    "TEXCOORD_1" in attrs, "TEXCOORD_2" in attrs,
                    "TANGENT" in attrs, mat.get("normalTexture") is not None,
                )

    for (
        mi, pi, mname, mat_nm, pos, idx, oob_t, mat_has_tex,
        has_nrm, has_tc0, has_tc1, has_tc2, has_tan, has_nrm_tex,
    ) in _iter_decoded_prims():
        ntris = len(idx) + oob_t
        if ntris == 0:
            continue

        finite_v = np.all(np.isfinite(pos), axis=1)
        nonfinite_verts = int(np.sum(~finite_v))
        if np.any(finite_v):
            fin_pos = pos[finite_v]
            global_min = np.minimum(global_min, fin_pos.min(axis=0))
            global_max = np.maximum(global_max, fin_pos.max(axis=0))
            bbox = fin_pos.max(axis=0) - fin_pos.min(axis=0)
        else:
            bbox = np.zeros(3, dtype=np.float64)

        role = classify_primitive(mname, mat_nm, ntris, bbox, has_tex=mat_has_tex)
        if role == "outline":
            continue

        prim_key = (mi, pi)
        if prim_key not in seen_prims:
            seen_prims.add(prim_key)
            if not has_nrm:
                missing_normal_prims += 1
            if not has_tc0:
                missing_texcoord0_prims += 1
            if has_nrm_tex and not has_tan:
                missing_tangent_normalmap_prims += 1
            if has_tc1:
                has_texcoord1_count += 1
            if has_tc2:
                has_texcoord2_count += 1
            if role == "hair_base":
                hair_base_tris += ntris
            elif role == "hair_dynamic":
                hair_dyn_tris += ntris

        tri_q = compute_triangle_quality(pos, idx)
        if oob_t > 0:
            tri_q["degen_tris"] += oob_t
        wpos, qedges, qt, nm_edges = extract_quad_edges(pos, idx)
        shell_m = compute_closed_shell_metrics(wpos, qt)
        qdeg = np.bincount(qedges.ravel(), minlength=len(wpos)) if len(qedges) else np.zeros(1, dtype=int)

        entry = {
            "mesh": mname,
            "prim": pi,
            "material": mat_nm,
            "role": role,
            "tris": ntris,
            "welded_verts": len(wpos),
            "nonfinite_verts": nonfinite_verts,
            "nonmanifold_edges": nm_edges,
            "boundary_edges": shell_m["boundary_edges"],
            "winding_mismatch_edges": shell_m["winding_mismatch_edges"],
            "signed_volume_m3": round(shell_m["signed_volume_m3"], 9),
            "inverted_closed_components": shell_m["inverted_closed_components"],
            "min_closed_comp_vol_m3": (
                round(shell_m["min_closed_comp_vol_m3"], 9)
                if shell_m["min_closed_comp_vol_m3"] is not None
                else None
            ),
            "quad_max_deg": int(qdeg.max()) if len(qdeg) else 0,
            "quad_poles_ge9": int(np.sum(qdeg >= 9)),
            "quad_poles_ge12": int(np.sum(qdeg >= 12)),
            **tri_q,
        }

        if role == "face_skin" and ntris >= 800:
            entry["face_flow"] = analyze_face_topology(wpos, qedges, forward_sign)
        elif role == "body_skin" and bbox[1] >= 0.30:
            deferred_body.append((entry, wpos, qedges, mi))

        prim_reports.append(entry)

    has_separate_face = any(pr["role"] == "face_skin" for pr in prim_reports)
    has_head_mesh = has_separate_face
    has_head_bone = ("head" in bone_pos_map)
    has_body_skin = any(pr["role"] == "body_skin" for pr in prim_reports)
    has_head_parts = has_head_mesh or has_head_bone
    is_headless_hint = True if has_separate_face else None
    for entry, wpos, qedges, mi in deferred_body:
        joint_positions = None if is_vrm1 or is_vrm0 else _skin_joint_positions(gltf, mi, world_mats)
        entry["body_flow"] = analyze_body_topology(
            wpos, qedges, bone_pos_map, forward_sign,
            has_separate_face=has_separate_face,
            is_headless_hint=is_headless_hint,
            joint_positions=joint_positions,
        )

    height_m = round(float(global_max[1] - global_min[1]), 4) if global_max[1] > global_min[1] else 0.0
    has_lower_body_bones = any(k in bone_pos_map for k in ("hips", "leftFoot", "rightFoot", "leftLowerLeg", "rightLowerLeg"))
    is_head_only = (height_m < 0.65) and (not has_body_skin) and (not has_lower_body_bones)
    any_body_has_head = any((pr.get("body_flow") or {}).get("includes_head", False) for pr in prim_reports)
    is_headless_body = has_body_skin and (not has_head_parts) and (not any_body_has_head)

    return {
        "file": os.path.basename(path),
        "height_m": height_m,
        "is_head_only": is_head_only,
        "is_headless_body": is_headless_body,
        "primitives": prim_reports,
        "hair_base_tris": hair_base_tris,
        "hair_dyn_tris": hair_dyn_tris,
        "missing_normal_prims": missing_normal_prims,
        "missing_texcoord0_prims": missing_texcoord0_prims,
        "missing_tangent_normalmap_prims": missing_tangent_normalmap_prims,
        "texcoord1_prims": has_texcoord1_count,
        "texcoord2_prims": has_texcoord2_count,
    }


def evaluate_topology_gates(report, stage, profile="anime", anatomy_mode="full"):
    failures = []
    warnings = []
    anatomy_mode = (anatomy_mode or "full").strip().lower()

    def fail(gate, msg):
        failures.append(f"[{gate}] {msg}")

    def warn(gate, msg):
        warnings.append(f"[{gate}] {msg}")

    prims = report.get("primitives") or []
    total_tris = sum(int(pr.get("tris", 0)) for pr in prims)
    if not prims or total_tris == 0:
        fail("T1_EMPTY", "Model contains 0 surface triangles (empty scene cannot pass topology gate)")
        return failures, warnings

    eff_full_h = (report["height_m"] / 0.85) if report.get("is_headless_body") else report["height_m"]
    h_scale = 1.0 if report["is_head_only"] else max(0.35, min(1.50, eff_full_h / 1.65))
    strict = (profile == "realistic")

    for pr in prims:
        label = f"{pr['mesh']}[{pr['prim']}]"
        role = pr["role"]
        tris = pr["tris"]
        qmax = pr["quad_max_deg"]
        sliv = pr["sliver_pct"]
        ap95 = pr["aspect_p95"]
        ep95_norm = pr["edge_p95_mm"] / h_scale

        # --- Gate T1: Manifold & Zero High-Valence Star Poles ---
        if pr.get("nonfinite_verts", 0) > 0:
            fail("T1_MANIFOLD", f"{label}: {pr['nonfinite_verts']} non-finite (NaN/Inf) vertices (must be 0)")
        if pr["degen_tris"] > 0:
            fail("T1_MANIFOLD", f"{label}: {pr['degen_tris']} degenerate tris (must be 0)")
        if pr["zero_edges"] > 0:
            fail("T1_MANIFOLD", f"{label}: {pr['zero_edges']} zero-length edges (must be 0)")
        if role in ("body_skin", "face_skin", "cloth", "hair_base", "hair_dynamic", "footwear", "eye") and pr["nonmanifold_edges"] > 0:
            fail("T1_MANIFOLD", f"{label} ({role}): {pr['nonmanifold_edges']} non-manifold edges (must be 0)")
        if role in ("body_skin", "face_skin", "cloth", "footwear", "headwear", "hair_base", "hair_dynamic", "eye") and pr.get("winding_mismatch_edges", 0) > 0:
            fail(
                "T1_WINDING",
                f"{label} ({role}): {pr['winding_mismatch_edges']} interior edges have same-direction half-edges (inconsistent face winding; must be 0)"
            )
        bnd_e = pr.get("boundary_edges", 0)
        if pr.get("inverted_closed_components", 0) > 0:
            min_cv = pr.get("min_closed_comp_vol_m3")
            min_s = (
                f"{float(min_cv):.3e}"
                if (isinstance(min_cv, (int, float)) and not isinstance(min_cv, bool) and np.isfinite(float(min_cv)))
                else "non-finite"
            )
            fail(
                "T1_WINDING",
                f"{label} ({role}): {pr['inverted_closed_components']} closed component(s) have non-positive signed volume "
                f"(min={min_s} m^3) — normals are inverted inside-out!"
            )
        elif bnd_e == 0 and pr["nonmanifold_edges"] == 0 and tris >= 12:
            sv = pr.get("signed_volume_m3", 1.0)
            sv_fin = isinstance(sv, (int, float)) and not isinstance(sv, bool) and np.isfinite(float(sv))
            if (not sv_fin) or float(sv) <= 0.0:
                sv_s = f"{float(sv):.3e}" if sv_fin else "non-finite"
                fail(
                    "T1_WINDING",
                    f"{label} ({role}): closed watertight shell has non-positive signed volume ({sv_s} m^3) — normals are inverted inside-out!"
                )
        m_toks_gate = tokenize_set(pr["mesh"]) | tokenize_set(pr["material"])
        is_solid_eye = (role == "eye") and not bool(
            m_toks_gate & {
                "cornea", "corneas", "shadow", "shadows", "eyeshadow",
                "overlay", "overlays", "highlight", "highlights", "glint", "glints",
                "wet", "tear", "tears", "lash", "lashes", "eyelash", "eyelashes",
                "brow", "brows", "eyebrow", "eyebrows",
                "socket", "sockets", "liner", "liners", "eyeliner", "eyeliners",
                "crease", "lid", "lids", "eyelid", "eyelids", "caruncle", "lacrimal",
            }
        )
        if role == "hair_base" and tris >= 64 and bnd_e > 0:
            fail(
                "T1_WATERTIGHT",
                f"{label} ({role}): solid scalp shell has {bnd_e} open boundary edges (must be 0 watertight; cap with gridCap())"
            )
        elif is_solid_eye and tris >= 64 and bnd_e > 0:
            warn(
                "T1_WATERTIGHT",
                f"{label} (eye): anterior lens/eyeball shell has {bnd_e} open boundary edges (valid for useLensEyeball=true; close back cap if full sphere intended)"
            )

        if tris >= 300:
            if role in ("face_skin", "body_skin"):
                pole_fail = 10 if strict else 12
                if qmax > pole_fail:
                    fail(
                        "T1_STAR_POLE",
                        f"{label} ({role}): extreme star pole quad_max_deg={qmax} > {pole_fail} (poles>=12: {pr['quad_poles_ge12']}) — "
                        f"replace UV-sphere/star cap() with subdiv.hpp::gridCap() or quadEllipsoid()!"
                    )
                elif qmax > 8:
                    warn("T1_STAR_POLE", f"{label} ({role}): elevated pole valence quad_max_deg={qmax} (ideal <=6 via gridCap)")
            elif role in ("cloth", "hair_base", "footwear", "headwear", "eye"):
                if qmax > 12:
                    warn("T1_STAR_POLE", f"{label} ({role}): polar UV cap quad_max_deg={qmax} (advisory; prefer gridCap() <=6 on curved deforming shells)")

        # --- Gate T2: Base Body Isotropy & Edge-Length Uniformity ---
        if role == "body_skin" and tris >= 1000:
            max_sliv = 8.0 if strict else 12.0
            max_asp = 6.5 if strict else 8.0
            max_edge = 26.0 if strict else 32.0
            if sliv > max_sliv or ap95 > max_asp or ep95_norm > max_edge:
                fail(
                    "T2_BODY_ISOTROPY",
                    f"{label}: Body quads severely stretched (sliver={sliv:.1f}% [max {max_sliv}%], aspP95={ap95:.2f} [max {max_asp}], "
                    f"norm_edgeP95={ep95_norm:.1f}mm [max {max_edge}mm]) — apply topology_kit.hpp::makeIsotropicCloth() / subdiv.hpp::splitLongBands()!"
                )
            elif sliv > 6.0 or ap95 > 6.0:
                warn("T2_BODY_ISOTROPY", f"{label}: moderate Body quad stretching (sliver={sliv:.1f}%, aspP95={ap95:.2f})")

        # --- Gate T3: Face Isotropy, Zero Crown Pinch & Anatomical Loop Flow ---
        if role == "face_skin" and tris >= 800:
            max_f_sliv = 6.0 if strict else 9.0
            max_f_asp = 6.5 if strict else 8.0
            if sliv > max_f_sliv or ap95 > max_f_asp:
                fail(
                    "T3_FACE_ISOTROPY",
                    f"{label}: Face mesh pinched/stretched (sliver={sliv:.1f}% [max {max_f_sliv}%], aspP95={ap95:.2f} [max {max_f_asp}]) — "
                    f"stop skull rings at yRel<=0.86 & close dome with gridCap() + clean facial inset loops!"
                )
            ff = pr.get("face_flow", {})
            if ff:
                cmax = ff.get("crown_max_quad_deg", 0)
                if cmax > 8:
                    warn(
                        "T3_FACE_CROWN_POLE",
                        f"{label}: Cranial dome has polar vertex quad_max_deg={cmax} (>8; static hair-covered region, advisory only)"
                    )
                jaw_a = ff.get("jawline_align")
                if jaw_a is not None and jaw_a < (0.32 if strict else 0.24):
                    warn(
                        "T3_FACE_LOOP_FLOW",
                        f"{label}: Jawline edge-flow alignment={jaw_a:.3f} (<{0.32 if strict else 0.24}; advisory — verify smooth jawline morph deformation)"
                    )
                nl_o = ff.get("nasolabial_oblique")
                if nl_o is not None and nl_o < (0.28 if strict else 0.20):
                    warn(
                        "T3_FACE_LOOP_FLOW",
                        f"{label}: Mid-face nasolabial/mask oblique edge flow={nl_o:.3f} (<{0.28 if strict else 0.20}; advisory)"
                    )

        if role == "face_detail" and tris >= 200:
            if ap95 > 18.0:
                fail(
                    "T3_LASH_SLIVERS",
                    f"{label} (brows/lashes): hyper-sliver ribbon quads aspP95={ap95:.2f} (>18.0, sliver={sliv:.1f}%) — "
                    f"space ribbon segments adaptively to arc length!"
                )
            elif ap95 > 13.0:
                warn("T3_LASH_SLIVERS", f"{label}: elongated brow/lash ribbons (aspP95={ap95:.2f}, sliver={sliv:.1f}%)")

        # --- Gate T4: Deforming Cloth & Drape Isotropy (MagicaCloth 2 / XPBD Readiness) ---
        if role == "cloth" and tris >= 400:
            is_narrow_strip = (tris < 900) and bool(
                m_toks_gate & {"necktie", "tie", "ribbon", "ribbons", "bow", "bows", "collar", "sash", "choker", "strap", "belt", "harness"}
            )
            c_sliv = 12.0 if strict else (24.0 if is_narrow_strip else 18.0)
            c_asp = 7.5 if strict else (15.0 if is_narrow_strip else 10.0)
            c_edge = 32.0 if strict else 40.0
            if sliv > c_sliv or ap95 > c_asp or ep95_norm > c_edge:
                fail(
                    "T4_CLOTH_ISOTROPY",
                    f"{label} (cloth): non-isotropic long strips unsuitable for cloth sim "
                    f"(sliver={sliv:.1f}% [max {c_sliv}%], aspP95={ap95:.2f} [max {c_asp}], norm_edgeP95={ep95_norm:.1f}mm [max {c_edge}mm]) — "
                    f"apply topology_kit.hpp::makeIsotropicCloth(m, maxEdgeMm=22.0, maxAspect=2.2)!"
                )
            elif sliv > 12.0 or ap95 > 7.5 or ep95_norm > 32.0:
                warn(
                    "T4_CLOTH_ISOTROPY",
                    f"{label} (cloth): mild anisotropy (sliver={sliv:.1f}%, aspP95={ap95:.2f}, norm_edgeP95={ep95_norm:.1f}mm) — ideal <2.5 aspect for MagicaCloth"
                )

        if role == "hair_dynamic" and tris >= 400 and ap95 > 24.0:
            warn("T4_HAIR_SLIVERS", f"{label} (hair): heavily stretched hair strips aspP95={ap95:.2f} (increase axial lock rows)")

        # --- Gate T5: Body Joint Loop Density & Shoulder/Pelvis Anatomical Redirect Flow ---
        bf = pr.get("body_flow")
        if bf:
            sh_o = bf.get("shoulder_oblique")
            hip_o = bf.get("hip_oblique")
            sh_min = 0.22 if strict else 0.16
            hip_min = 0.18 if strict else 0.14
            if sh_o is not None and sh_o < sh_min:
                warn(
                    "T5_SHOULDER_FLOW",
                    f"{label}: Low oblique clavicle/deltoid shoulder redirect flow (shoulder_oblique={sh_o:.3f} < {sh_min}; advisory — prefer topology_kit.hpp::buildShoulderSpiralBranch)"
                )
            if hip_o is not None and hip_o < hip_min:
                warn(
                    "T5_PELVIS_FLOW",
                    f"{label}: Low oblique pelvis/hip redirect flow (hip_oblique={hip_o:.3f} < {hip_min}; advisory — prefer topology_kit.hpp::buildPelvisBriefsBranch)"
                )
            jrings = bf.get("joint_rings", {})
            major_starved = [f"{k}={v}" for k, v in jrings.items() if v < 3 and (k.startswith("elbow") or k.startswith("knee"))]
            minor_starved = [f"{k}={v}" for k, v in jrings.items() if v < 3 and not (k.startswith("elbow") or k.startswith("knee"))]
            if major_starved and anatomy_mode != "culled":
                fail(
                    "T5_JOINT_LOOPS",
                    f"{label}: Insufficient major bending joint loops (<3 rings at elbows/knees): {', '.join(major_starved)} — "
                    f"use topology_kit.hpp::addJointFlexRings() (>=3-5 outer-dense rings)!"
                )
            elif major_starved:
                warn("T5_JOINT_LOOPS", f"{label}: [culled anatomy] low joint rings on major joints: {', '.join(major_starved)}")
            if minor_starved:
                warn(
                    "T5_JOINT_LOOPS",
                    f"{label}: Low ring density on wrist/ankle joint bands (<3 rings): {', '.join(minor_starved)} — verify smooth wrist/ankle deformation"
                )
            lum = bf.get("sagittal_lumbar_arch_mm")
            if strict and lum is not None and lum < 4.0:
                warn(
                    "T5_ANATOMY_SCURVE",
                    f"{label}: Flat sagittal lumbar arch ({lum:.1f}mm < 4.0mm in realistic mode; advisory — consider topology_kit.hpp::evalSagittalSpineOffsetMm)"
                )

    # --- Gate T6: Polygon Density Allocation & Vertex Attribute Readiness ---
    if report["hair_dyn_tris"] >= 2000 and report["hair_base_tris"] > 4500:
        fail(
            "T6_HIDDEN_WASTE",
            f"Occluded Hair_Base scalp cap consumes {report['hair_base_tris']:,} tris (>4,500) despite Hair_Dynamic coverage — "
            f"reduce Hair_Base control density and cap crown with gridCap()!"
        )
    elif report["hair_dyn_tris"] >= 2000 and report["hair_base_tris"] > 3500:
        warn("T6_HIDDEN_WASTE", f"Hair_Base uses {report['hair_base_tris']:,} tris (target <=3,500 when covered by Hair_Dynamic)")

    if stage >= 4:
        if report["missing_normal_prims"] > 0:
            fail("T6_ATTRIBUTES", f"{report['missing_normal_prims']} primitives missing NORMAL attribute")
        if report["missing_texcoord0_prims"] > 0:
            fail("T6_ATTRIBUTES", f"{report['missing_texcoord0_prims']} primitives missing TEXCOORD_0 attribute")
        if report["missing_tangent_normalmap_prims"] > 0:
            fail("T6_ATTRIBUTES", f"{report['missing_tangent_normalmap_prims']} normal-mapped primitives missing TANGENT attribute")

    return failures, warnings
