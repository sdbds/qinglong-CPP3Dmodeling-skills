#!/usr/bin/env python3
"""
Automated QA & Preservation Auditor for C++/CUDA VRM 1.0 / glTF 2.0 Avatars.

Validates stage gates (Stages 3-7) and Stage 6/7/8 preservation invariants:
  - Polycount, draw calls (primitives), material budgets, zero static outline hulls
  - Degenerate triangles, zero-length edges, non-manifold edges on body/face
  - Full underlying base-body coverage (feet to crown, distal bare hands/fingers)
  - Semantic texture atlas size (<=2048), estimated BC7 VRAM, cross-atlas fragmentation
  - Dual-channel MToon 1.0 + PBR material contract (rejects unlit-only without MToon)
  - 54 VRM 1.0 Humanoid bones (valid distinct nodes), normalized WEIGHTS_0, VRMC_springBone
  - 26 EA_* facial morph keys -> 32 required VRM 1.0 expressions (14 preset + 18 custom;
    up to 36 with optional lookUp/Down/Left/Right) + valid morphTargetBinds + override blocks
  - Non-destructive Preservation Audit (--preserve-from <prev.vrm>)

Usage:
  python audit_avatar.py output/Avatar.vrm --stage 7
  python audit_avatar.py build/stage6.vrm --stage 6 --preserve-from state/snapshots/stage-5/model.vrm --preserve-scope non-face
"""

import argparse
from collections import defaultdict
import json
import os
import struct
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from _common_cv import configure_utf8_stdio
from qa_lib.reports import diagnostic, report_outputs, report_path
from qa_lib.audit import (
    _audit_eye_gaze_blink_clearance, _build_stable_node_keys, _canonicalize_material_val,
    _decode_data_uri, _decode_pil_rgba, _extract_open_boundary_loops, _eye_side_from_name,
    _hash_quantized, _normalize_json_val, _orbital_sample_pts, _png_has_trns,
    _probe_mat_uv_linear_luminance, _probe_tex_linear_luminance, _ray_tris_max_t, _rot_yaw_pitch,
    _srgb_rgb_to_linear_lum, _wrap_uv_coord, audit_eye_clearance, audit_hair_geometry, audit_images,
    audit_materials_and_uvs, audit_vrm1_and_fingerprints, audit_world_geometry, build_material_keys,
    evaluate_gates, extract_open_boundary_loops, extract_world_primitives, probe_image_dimensions,
    rasterize_uv_atlas_coverage, run_preservation_audit, transform_uv_khr,
)
from qa_lib.audit.materials import _extract_tex_uv_binding
from qa_lib.audit.vrm1 import _build_node_parent_map
from qa_lib.gltf_io import (
    _batch_inv_transpose_3x3, _compute_lbs_matrices, _is_int, _node_local_mat4,
    _quat_to_mat4, _safe_float_list, _sanitize_json_obj, build_skin_joint_mats,
    compute_scene_transforms, count_oob_joint_indices, extract_primitive_triangles, load_glb, read_accessor,
)
from qa_lib.mesh_geom import (
    _detect_face_chin_y_aa, _find_chin_bin_open_mouth_safe_aa, _fit_sphere_lstsq,
    _hair_strand_terminal_caps, _welded_mesh_components, mesh_components, point_to_tris_min_mm,
)
from qa_lib.mesh_roles import (
    EMOTION_PRESETS, FINGER_CHAINS, LEFT_DISTAL_FINGER_BONES, LEFT_HAND_BONES,
    REQUIRED_26_EA_MORPHS, REQUIRED_54_HUMANOID_BONES, REQUIRED_CUSTOM_EXPRESSIONS,
    REQUIRED_PRESET_EXPRESSIONS, RIGHT_DISTAL_FINGER_BONES, RIGHT_HAND_BONES,
    _is_animal_ear_name, _is_cornea_name, _is_eye_shadow_name, _is_eyeball_name,
    _is_hair_card_mesh_name, _is_hair_cuff_anchor_name, _is_lash_mesh_name, _tokenize_name,
    is_body_mesh_name, is_face_mesh_name, is_facial_skin_mesh_name, is_footwear_mesh_name,
    is_hair_base_mesh_name, is_hair_dynamic_mesh_name, is_outline_material,
)


def _build_skin_joint_mats(gltf, bin_data, skins, skin_idx, world_mats):
    """Compatibility wrapper matching the legacy 5-argument `_build_skin_joint_mats` signature."""
    return build_skin_joint_mats(gltf, bin_data, skin_idx, world_mats, skins=skins)


def _collect_normal_uv_samples(gltf, bin_data, meshes, materials, mesh_instances, acc_cache):
    """Lazily collect normalTexture UV samples only when texCoord or KHR_texture_transform differs from baseColorTexture."""
    mat_nt_info = {}
    for mi_m, mat_o in enumerate(materials):
        if not isinstance(mat_o, dict):
            continue
        nt_o = mat_o.get("normalTexture")
        if not isinstance(nt_o, dict):
            continue
        pbr_o = mat_o.get("pbrMetallicRoughness") if isinstance(mat_o.get("pbrMetallicRoughness"), dict) else {}
        bct_o = pbr_o.get("baseColorTexture") if isinstance(pbr_o, dict) else None
        if isinstance(bct_o, dict) and _extract_tex_uv_binding(nt_o) != _extract_tex_uv_binding(bct_o):
            mat_nt_info[mi_m] = nt_o
    if not mat_nt_info:
        return None
    normal_uv_samples = defaultdict(list)
    seen_meshes = set()
    for _inst_node, mi, _wmat in mesh_instances:
        if mi in seen_meshes or not (0 <= mi < len(meshes)):
            continue
        seen_meshes.add(mi)
        m = meshes[mi]
        if not isinstance(m, dict):
            continue
        prims_list = m.get("primitives") if isinstance(m.get("primitives"), list) else []
        for p in prims_list:
            if not isinstance(p, dict):
                continue
            mat_i = p.get("material", None)
            if not (_is_int(mat_i) and mat_i in mat_nt_info):
                continue
            attrs = p.get("attributes") if isinstance(p.get("attributes"), dict) else {}
            if "POSITION" not in attrs:
                continue
            pos_acc = read_accessor(gltf, bin_data, attrs["POSITION"], acc_cache=acc_cache)
            n_verts = len(pos_acc)
            if n_verts <= 0:
                continue
            nt_o = mat_nt_info[mat_i]
            nt_ext = nt_o.get("extensions") if isinstance(nt_o.get("extensions"), dict) else {}
            tt = nt_ext.get("KHR_texture_transform")
            if isinstance(tt, dict) and _is_int(tt.get("texCoord")):
                tc_idx = int(tt["texCoord"])
            elif _is_int(nt_o.get("texCoord")):
                tc_idx = int(nt_o["texCoord"])
            else:
                tc_idx = 0
            tc_attr = f"TEXCOORD_{tc_idx}"
            if tc_attr not in attrs:
                continue
            uv_src = read_accessor(gltf, bin_data, attrs[tc_attr], acc_cache=acc_cache).astype(np.float64)
            if uv_src.ndim != 2 or uv_src.shape[1] < 2 or len(uv_src) != n_verts:
                continue
            uv_samp = transform_uv_khr(uv_src, tt)
            idx, _ = extract_primitive_triangles(gltf, bin_data, p, n_verts, acc_cache=acc_cache)
            if idx is not None and len(idx) > 0:
                in_b = np.all((idx >= 0) & (idx < len(uv_samp)), axis=1)
                idx_uv = idx[in_b]
            else:
                idx_uv = np.zeros((0, 3), dtype=np.int64)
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
                    normal_uv_samples[mat_i].append(pts_int)
                else:
                    step_v = max(1, len(uv_samp) // 2048)
                    normal_uv_samples[mat_i].append(uv_samp[::step_v, :2])
            else:
                step_v = max(1, len(uv_samp) // 2048)
                normal_uv_samples[mat_i].append(uv_samp[::step_v, :2])
    return normal_uv_samples or None


def _display_root_name(gltf, nodes, skins, human_bones, vrm1):
    """Identify the native VRM scene wrapper, never a joint or a mesh."""
    asset = gltf.get("asset")
    if not (isinstance(vrm1, dict) and isinstance(asset, dict)
            and str(asset.get("generator", "")).startswith("qinglong-cpp3dmodeling-skills ")
            and gltf.get("scenes") == [{"nodes": [0]}] and nodes and isinstance(nodes[0], dict)):
        return None
    if ("mesh" in nodes[0] or "skin" in nodes[0]
            or any(isinstance(b, dict) and b.get("node") == 0 for b in human_bones.values())
            or any(isinstance(s, dict) and isinstance(s.get("joints"), list) and 0 in s["joints"] for s in skins)):
        return None
    name = nodes[0].get("name")
    return name if isinstance(name, str) else None


def inspect_model(path, gltf=None, bin_data=None, shared_ctx=None, need_fingerprints=True,
                  *, normalize_display_root=True):
    if gltf is None or bin_data is None:
        gltf, bin_data = load_glb(path)
    meshes = gltf.get("meshes") if isinstance(gltf.get("meshes"), list) else []
    materials = gltf.get("materials") if isinstance(gltf.get("materials"), list) else []
    textures = gltf.get("textures") if isinstance(gltf.get("textures"), list) else []
    samplers = gltf.get("samplers") if isinstance(gltf.get("samplers"), list) else []
    nodes = gltf.get("nodes") if isinstance(gltf.get("nodes"), list) else []
    skins = gltf.get("skins") if isinstance(gltf.get("skins"), list) else []
    exts = gltf.get("extensions") if isinstance(gltf.get("extensions"), dict) else {}
    vrm1 = exts.get("VRMC_vrm", None)
    vrm0 = exts.get("VRM", None)
    sb1 = exts.get("VRMC_springBone", None)

    hum_obj = vrm1.get("humanoid") if isinstance(vrm1, dict) else None
    hb_raw = hum_obj.get("humanBones") if isinstance(hum_obj, dict) else None
    human_bones_dict = hb_raw if isinstance(hb_raw, dict) else {}

    local_mats, world_mats, mesh_instances = compute_scene_transforms(gltf)
    node_parent_map = _build_node_parent_map(nodes)
    display_root = None
    if need_fingerprints and normalize_display_root:
        display_root = _display_root_name(gltf, nodes, skins, human_bones_dict, vrm1)
    if display_root is not None:
        # Use the default wrapper label for all dependent fingerprints. Compare
        # the actual names separately, without mutating the input or its transforms.
        nodes = [dict(nodes[0], name="Avatar"), *nodes[1:]]
    hier_paths, node_stable_keys, _ = _build_stable_node_keys(nodes, human_bones_dict, parent_map=node_parent_map)
    skin_cache = {}
    model_sig = (id(gltf), len(bin_data))
    if isinstance(shared_ctx, dict):
        if shared_ctx.get("_model_sig") != model_sig:
            shared_ctx.clear()
            shared_ctx["_model_sig"] = model_sig
        acc_cache = shared_ctx.setdefault("acc_cache", {})
        shared_ctx["world_mats"] = world_mats
        shared_ctx["skin_cache"] = skin_cache
    else:
        acc_cache = {}

    mat_keys = build_material_keys(materials)
    p1 = extract_world_primitives(
        gltf, bin_data, mesh_instances, world_mats, human_bones_dict, mat_keys, acc_cache, skin_cache,
        need_fingerprints=need_fingerprints, node_stable_keys=node_stable_keys,
    )
    if isinstance(shared_ctx, dict):
        shared_ctx["world_prims"] = p1["world_prims"]
    img_res = audit_images(gltf, bin_data, path)
    normal_uv_samples = _collect_normal_uv_samples(
        gltf, bin_data, meshes, materials, mesh_instances, acc_cache
    )
    mat_res = audit_materials_and_uvs(
        materials, textures, samplers,
        img_res["img_info"], img_res["img_hashes"], img_res["img_raw_bytes"],
        p1["uv_atlas_grids"], p1["uv_atlas_meshes"], p1["mat_uv_samples"], p1["missing_material_prims"],
        mat_bound_meshes=p1["mat_bound_meshes"], aux_uv_grids=p1["aux_uv_grids"],
        need_fingerprints=need_fingerprints, mat_uv_centroids=p1["mat_uv_centroids"],
        normal_uv_samples=normal_uv_samples,
    )

    fwd_sign = -1.0 if (isinstance(vrm0, dict) and not isinstance(vrm1, dict)) else 1.0
    hb_head = human_bones_dict.get("head")
    has_head_bone = (
        isinstance(hb_head, dict)
        and _is_int(hb_head.get("node"))
        and 0 <= hb_head["node"] < len(nodes)
    )
    geom_res = audit_world_geometry(
        p1["world_prims"], p1["height_m"], p1["global_min"], fwd_sign,
        has_head_bone=has_head_bone,
    )
    hair_res = audit_hair_geometry(p1["world_prims"], fwd_sign=fwd_sign)
    eye_gaze_clearance = audit_eye_clearance(p1["world_prims"], vrm1, vrm0, human_bones_dict, world_mats)
    vrm_res = audit_vrm1_and_fingerprints(
        gltf, bin_data, vrm1, sb1, nodes, meshes, materials, skins, local_mats,
        human_bones_dict, hier_paths, node_stable_keys, p1["mesh_keys"], mat_keys,
        acc_cache=acc_cache, need_fingerprints=need_fingerprints, parent_map=node_parent_map,
    )

    has_body_bounds = p1["has_body_mesh"] and p1["body_max"][0] >= p1["body_min"][0]
    return {
        "file": os.path.basename(path),
        "size_mib": round(os.path.getsize(path) / (1024 * 1024), 2),
        "extensions_used": gltf.get("extensionsUsed") if isinstance(gltf.get("extensionsUsed"), list) else [],
        "meshes": len(meshes),
        "primitives": p1["total_prims"],
        "non_surface_prims": p1["non_surface_prims"],
        "materials": len(materials),
        "material_names": mat_res["mat_names"],
        "materials_sha": mat_res["materials_sha"],
        "verts": p1["total_verts"],
        "tris": p1["total_tris"],
        "outline_tris": p1["outline_tris"],
        "degen_tris": p1["degen_tris"],
        "zero_edges": p1["zero_edges"],
        "nonfinite_verts": p1["nonfinite_verts"],
        "body_nonmanifold": p1["body_nonmanifold"],
        "face_nonmanifold": p1["face_nonmanifold"],
        "missing_tangents_on_normalmap": p1["missing_tangents_on_normalmap"],
        "nonfinite_uv_verts": p1["nonfinite_uv_verts"],
        "uv_zero_area_meshes": p1["uv_zero_area_meshes"],
        "uv_oob_meshes": p1["uv_oob_meshes"],
        "low_fill_uv_atlases": mat_res["low_fill_uv_atlases"],
        "color0_outline_mask_meshes": p1["color0_outline_mask_meshes"],
        "color0_outline_mask_warnings": p1["color0_outline_mask_warnings"],
        "neck_seam_max_mm": geom_res["neck_seam_max_mm"],
        "neck_seam_p95_mm": geom_res["neck_seam_p95_mm"],
        "global_min": p1["global_min"].tolist(),
        "global_max": p1["global_max"].tolist(),
        "height_m": round(p1["height_m"], 4),
        "width_m": round(p1["width_m"], 4),
        "has_body_mesh": p1["has_body_mesh"],
        "body_mesh_count": len(p1["body_mesh_indices"]),
        "body_min": p1["body_min"].tolist() if has_body_bounds else None,
        "body_max": p1["body_max"].tolist() if has_body_bounds else None,
        "left_hand_verts": p1["left_hand_verts"],
        "right_hand_verts": p1["right_hand_verts"],
        "left_distal_verts": p1["left_distal_verts"],
        "right_distal_verts": p1["right_distal_verts"],
        "left_finger_chains": sorted(p1["left_skinned_chains"]),
        "right_finger_chains": sorted(p1["right_skinned_chains"]),
        "images": img_res["img_info"],
        "image_hashes": img_res["img_hashes"],
        "oversized_imgs": img_res["oversized_imgs"],
        "flat_basecolor_imgs": img_res["flat_basecolor_imgs"],
        "est_bc7_mib": round(img_res["est_bc7_bytes"] / (1024 * 1024), 2),
        "cross_atlas_meshes": p1["cross_atlas_meshes"],
        "mtoon_materials": mat_res["mtoon_count"],
        "invalid_mtoon_mats": mat_res["invalid_mtoon_mats"],
        "non_mtoon_vrm_mats": mat_res["non_mtoon_vrm_mats"],
        "unlit_only_materials": len(mat_res["unlit_only_mats"]),
        "unlit_only_mat_names": mat_res["unlit_only_mats"],
        "pbr_orm_materials": mat_res["pbr_tex_count"],
        "normal_mapped_materials": mat_res["normal_tex_count"],
        "harsh_skin_outlines": mat_res["harsh_skin_outlines"],
        "dark_skin_outline_warnings": mat_res["dark_skin_outline_warnings"],
        "outlined_colors": mat_res["outlined_colors"],
        "broken_mask_alpha_mats": mat_res["broken_mask_alpha_mats"],
        "unused_hair_alpha_mats": mat_res["unused_hair_alpha_mats"],
        "flat_normal_imgs": mat_res["flat_normal_imgs"],
        "identical_shade_mats": mat_res["identical_shade_mats"],
        "shoe_len_m": geom_res["shoe_len_m"],
        "detached_trims": geom_res["detached_trims"],
        "garment_cliff_spikes": geom_res["garment_cliff_spikes"],
        "face_jaw_pinch_mm": round(geom_res["face_jaw_pinch_mm"], 2),
        "face_oblique_cheek_hollow_mm": round(geom_res.get("face_oblique_cheek_hollow_mm", 0.0), 2),
        "face_expr_cheek_hollow_delta_mm": round(geom_res.get("face_expr_cheek_hollow_delta_mm", 0.0), 2),
        "face_cheek_norm_max_deg": round(geom_res["face_cheek_norm_max_deg"], 1),
        "face_cheek_norm_p95_deg": round(geom_res["face_cheek_norm_p95_deg"], 1),
        "face_cheek_crease_edges": geom_res["face_cheek_crease_edges"],
        "face_cheek_split_max_deg": round(geom_res["face_cheek_split_max_deg"], 1),
        "face_cheek_split_p95_deg": round(geom_res["face_cheek_split_p95_deg"], 1),
        "face_cheek_split_edges": geom_res["face_cheek_split_edges"],
        "face_cheek_geom_dt_p95_deg": round(geom_res["face_cheek_geom_dt_p95_deg"], 1),
        "face_cheek_geom_dt_max_deg": round(geom_res["face_cheek_geom_dt_max_deg"], 1),
        "face_cheek_kink_edges": geom_res["face_cheek_kink_edges"],
        "hair_comp_count": hair_res["hair_comp_count"],
        "hair_outer_comp_count": hair_res.get("hair_outer_comp_count", hair_res["hair_comp_count"]),
        "hair_card_comp_count": hair_res["hair_card_comp_count"],
        "hair_cards_mat_warnings": hair_res["hair_cards_mat_warnings"],
        "hair_oversized_mesh_warnings": hair_res.get("hair_oversized_mesh_warnings", []),
        "hair_dyn_total_tris": hair_res["hair_dyn_total_tris"],
        "hair_dyn_max_comp_frac": hair_res["hair_dyn_max_comp_frac"],
        "hair_max_comp_is_clean_canopy": hair_res["hair_max_comp_is_clean_canopy"],
        "hair_has_volume_core": hair_res.get("hair_has_volume_core", False),
        "hair_dyn_uv_degenerate": hair_res["hair_dyn_uv_degenerate"],
        "hair_tip_std_mm": hair_res["hair_tip_std_mm"],
        "hair_span_y_m": round(hair_res["hair_span_y"], 4),
        "hair_blunt_exposed_roots": hair_res["hair_blunt_exposed_roots"],
        "hair_blunt_tip_count": hair_res["hair_blunt_tip_count"],
        "hair_blunt_tip_max_mm": round(hair_res["hair_blunt_tip_max_mm"], 1),
        "hair_bloated_strand_count": hair_res["hair_bloated_strand_count"],
        "hair_bloated_max_thick_mm": round(hair_res["hair_bloated_max_thick_mm"], 1),
        "hair_bloated_non_core_count": hair_res.get("hair_bloated_non_core_count", 0),
        "hair_bloated_non_core_max_mm": round(hair_res.get("hair_bloated_non_core_max_mm", 0.0), 1),
        "hair_bloated_non_core_canopy_count": hair_res.get("hair_bloated_non_core_canopy_count", 0),
        "hair_bloated_non_core_canopy_max_mm": round(hair_res.get("hair_bloated_non_core_canopy_max_mm", 0.0), 1),
        "hair_bloated_non_core_strand_max_mm": round(hair_res.get("hair_bloated_non_core_strand_max_mm", 0.0), 1),
        "hair_bloated_canopy_count": hair_res["hair_bloated_canopy_count"],
        "hair_bloated_canopy_max_mm": round(hair_res["hair_bloated_canopy_max_mm"], 1),
        "hair_wide_banana_count": hair_res["hair_wide_banana_count"],
        "hair_wide_banana_max_w_mm": round(hair_res["hair_wide_banana_max_w_mm"], 1),
        "hair_wide_banana_max_t_mm": round(hair_res["hair_wide_banana_max_t_mm"], 1),
        "hair_head_scale": hair_res["hair_head_scale"],
        "lash_face_min_mm": geom_res["lash_face_min_mm"],
        "lash_face_median_mm": geom_res["lash_face_median_mm"],
        "body_bust_proj_mm": geom_res["body_bust_proj_mm"],
        "body_bust_l70_r_p95": geom_res["body_bust_l70_r_p95"],
        "body_bust_l70_r_max": geom_res["body_bust_l70_r_max"],
        "body_bust_l70_fill": geom_res["body_bust_l70_fill"],
        "body_bust_l85_fill": geom_res["body_bust_l85_fill"],
        "body_bust_sternum_gap_mm": geom_res["body_bust_sternum_gap_mm"],
        "eye_aperture_radius_ratio": eye_gaze_clearance.get("eye_aperture_radius_ratio"),
        "eye_gaze_clearance": eye_gaze_clearance,
        "skins": len(skins),
        "joints": len(vrm_res["joint_indices"]),
        "skinned_verts": p1["skinned_verts"],
        "weight_bad_verts": p1["weight_bad_verts"],
        "oob_joint_verts": p1["oob_joint_verts"],
        "has_vrm1": isinstance(vrm1, dict),
        "has_springbone": isinstance(sb1, dict),
        "vrm1_spec_version": vrm1.get("specVersion") if isinstance(vrm1, dict) else None,
        "human_bones": sorted(vrm_res["human_bones"]),
        "missing_human_bones": sorted(REQUIRED_54_HUMANOID_BONES - vrm_res["human_bones"]),
        "invalid_human_bone_nodes": vrm_res["invalid_human_bone_nodes"],
        "duplicate_human_bone_nodes": vrm_res["duplicate_human_bone_nodes"],
        "nonuniform_humanoid_scale_nodes": vrm_res["nonuniform_humanoid_scale_nodes"],
        "all_morph_names": sorted(p1["all_morph_names"]),
        "face_morph_names": sorted(p1["face_morph_names"]),
        "missing_26_ea_morphs": sorted(REQUIRED_26_EA_MORPHS - p1["all_morph_names"]),
        "invalid_mesh_weights": p1["invalid_mesh_weights"],
        "preset_expressions": vrm_res["preset_exprs"],
        "custom_expressions": vrm_res["custom_exprs"],
        "empty_expr_binds": vrm_res["empty_expr_binds"],
        "invalid_expr_binds": vrm_res["invalid_expr_binds"],
        "lookat_type": vrm_res["lookat_type"],
        "invalid_lookat": vrm_res["invalid_lookat"],
        "spring_chains": vrm_res["spring_chains"],
        "spring_colliders": vrm_res["spring_colliders"],
        "uses_extended_collider": vrm_res["uses_extended_collider"],
        "invalid_springbone": vrm_res["invalid_springbone"],
        "spring_hash": vrm_res["spring_hash"],
        "lookat_sha": vrm_res["lookat_sha"],
        "expr_lookat_sha": vrm_res["expr_lookat_sha"],
        "human_bone_names_sha": vrm_res["human_bone_names_sha"],
        "skins_ibm_sha": vrm_res["skins_ibm_sha"],
        "meta": vrm_res["meta"],
        "_display_root_name": display_root,
        "mesh_fingerprints": p1["mesh_fingerprints"],
        "bone_fps": vrm_res["bone_fps"],
    }


def main():
    configure_utf8_stdio()

    ap = argparse.ArgumentParser(description="Audit C++/CUDA VRM 1.0 / glTF 2.0 Avatar against production stage gates.")
    ap.add_argument("model", help="Path to .vrm or .glb model")
    ap.add_argument("--stage", type=int, default=7, choices=[3, 4, 5, 6, 7], help="Pipeline stage gate to evaluate (default: 7)")
    ap.add_argument("--preserve-from", dest="preserve_from", default=None, help="Previous snapshot .vrm/.glb for Preservation Audit")
    ap.add_argument("--preserve-scope", dest="preserve_scope",
                    choices=["non-face", "materials-only", "physics-only", "all"],
                    help="Preservation scope (default: all at Stage 7, non-face before Stage 7)")
    ap.add_argument("--topology-profile", dest="topology_profile", default="anime",
                    choices=["anime", "realistic"],
                    help="Topology gate strictness profile for integrated check_topology (default: anime)")
    ap.add_argument("--anatomy-mode", dest="anatomy_mode", default="full",
                    choices=["full", "culled"],
                    help="Underlying bare anatomy gate mode: 'full' requires bare 5-finger hands & bare feet under clothes; 'culled' allows hidden body culling to save polycount (default: full)")
    ap.add_argument("--hair-style", dest="hair_style", default="layered",
                    choices=["layered", "volumetric-cloud"],
                    help="Hair geometry mode: 'layered' enforces discrete quad-ribbon clumps; 'volumetric-cloud' permits SDF/sculpted volumetric cores paired with >=8 layered outer ribbons (default: layered)")
    ap.add_argument("--no-topology", dest="no_topology", action="store_true",
                    help="Skip integrated T1-T6 topology quality gate (for legacy snapshot inspection only)")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional path to write full JSON report")
    args = ap.parse_args()
    with report_outputs(args.json_out, inputs=(args.model, args.preserve_from), ensure_ascii=False) as publish:
        _run(args, publish)


def _run(args, publish):
    if args.preserve_scope is None:
        args.preserve_scope = "all" if args.stage == 7 else "non-face"

    is_vrm_ext = args.model.lower().endswith(".vrm")
    _PARSE_ERRORS = (
        OSError, ValueError, KeyError, IndexError, TypeError, AttributeError,
        OverflowError, np.linalg.LinAlgError, struct.error, json.JSONDecodeError,
        UnicodeDecodeError, RecursionError,
    )
    shared_ctx = {}
    need_fps = bool(args.preserve_from)
    release_check = args.stage == 7 and args.preserve_scope == "all"
    try:
        gltf, bin_data = load_glb(args.model)
        info = inspect_model(
            args.model, gltf=gltf, bin_data=bin_data, shared_ctx=shared_ctx,
            need_fingerprints=need_fps, normalize_display_root=release_check,
        )
    except _PARSE_ERRORS as exc:
        print(f"ERROR: Failed to parse glTF/VRM input ({report_path(args.model)}): {diagnostic(exc)}", file=sys.stderr)
        sys.exit(2)

    failures, warnings = evaluate_gates(
        info, args.stage, is_vrm_ext,
        anatomy_mode=args.anatomy_mode,
        hair_style=args.hair_style,
    )

    def _is_dup_topo_failure(tf_msg):
        if info["tris"] == 0 and tf_msg.startswith("[T1_EMPTY]"):
            return True
        if tf_msg.startswith("[T1_MANIFOLD]"):
            if info["degen_tris"] > 0 and "degenerate tris" in tf_msg:
                return True
            if info["zero_edges"] > 0 and "zero-length edges" in tf_msg:
                return True
            if info["nonfinite_verts"] > 0 and "non-finite (NaN/Inf) vertices" in tf_msg:
                return True
            if info["body_nonmanifold"] > 0 and "(body_skin):" in tf_msg and "non-manifold edges" in tf_msg:
                return True
            if info["face_nonmanifold"] > 0 and "(face_skin):" in tf_msg and "non-manifold edges" in tf_msg:
                return True
        if tf_msg.startswith("[T6_ATTRIBUTES]") and info["missing_tangents_on_normalmap"] > 0 and "missing TANGENT" in tf_msg:
            return True
        return False

    topo_report = None
    if not args.no_topology:
        if _SCRIPT_DIR not in sys.path:
            sys.path.insert(0, _SCRIPT_DIR)
        try:
            import check_topology as _ct
            topo_report = _ct.inspect_topology(args.model, gltf=gltf, bin_data=bin_data, shared_ctx=shared_ctx)
            t_fails, t_warns = _ct.evaluate_topology_gates(
                topo_report, args.stage, args.topology_profile, anatomy_mode=args.anatomy_mode
            )
            for tf_msg in t_fails:
                if not _is_dup_topo_failure(tf_msg):
                    failures.append(tf_msg)
            warnings.extend(t_warns)
        except ImportError:
            failures.append("check_topology.py not found alongside audit_avatar.py — sync ALL skill scripts into tools/ (or pass --no-topology)!")
        except _PARSE_ERRORS as exc:
            print(f"ERROR: Failed to inspect topology ({report_path(args.model)}): {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)

    preserve_diffs = []
    if args.preserve_from:
        try:
            prev_info = inspect_model(args.preserve_from, normalize_display_root=release_check)
        except _PARSE_ERRORS as exc:
            print(f"ERROR: Failed to parse --preserve-from input ({report_path(args.preserve_from)}): {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)
        preserve_diffs = run_preservation_audit(prev_info, info, args.preserve_scope, stage=args.stage)
        for d in preserve_diffs:
            failures.append(f"[PRESERVATION:{args.preserve_scope}] {d}")

    status = "PASS" if not failures else "FAIL"
    print(f"=== AVATAR AUDIT [{status}] | {info['file']} (Stage {args.stage}) ===")
    print(f"  Size: {info['size_mib']} MiB | Meshes: {info['meshes']} | Primitives: {info['primitives']} | Materials: {info['materials']}")
    print(f"  Tris: {info['tris']:,} (outline={info['outline_tris']:,}) | Verts: {info['verts']:,} | Height: {info['height_m']} m")
    print(f"  Topology: degen={info['degen_tris']}, zeroE={info['zero_edges']}, nonMan(body={info['body_nonmanifold']}, face={info['face_nonmanifold']})")
    print(f"  Textures: {len(info['images'])} imgs, est BC7+mip={info['est_bc7_mib']} MiB, MToon={info['mtoon_materials']}, UnlitOnly={info['unlit_only_materials']}, PBR_ORM={info['pbr_orm_materials']}, NormalMap={info['normal_mapped_materials']}")
    print(f"  Rig/VRM1: skins={info['skins']}, joints={info['joints']}, humanBones={len(info['human_bones'])}/54, badWeights={info['weight_bad_verts']}, springs={info['spring_chains']}, colliders={info['spring_colliders']}")
    print(f"  Expressions: EA_morphs={26 - len(info['missing_26_ea_morphs'])}/26, presets={len(info['preset_expressions'])}, custom={len(info['custom_expressions'])}, lookAt={info['lookat_type']}")
    if info["has_body_mesh"] and info["body_min"] is not None:
        print(f"  BaseBody bounds: Y=[{info['body_min'][1]:.3f}, {info['body_max'][1]:.3f}] m, X=[{info['body_min'][0]:.3f}, {info['body_max'][0]:.3f}] m (full X span={info['width_m']:.3f} m)")
    if topo_report is not None:
        worst_pole = max((p["quad_max_deg"] for p in topo_report["primitives"]), default=0)
        worst_sliv = max((p["sliver_pct"] for p in topo_report["primitives"] if p["role"] in ("body_skin", "face_skin", "cloth")), default=0.0)
        print(f"  TopologyGate ({args.topology_profile}): checked={len(topo_report['primitives'])} prims, maxQuadDeg={worst_pole}, maxCoreSliver={worst_sliv:.1f}%")

    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"  [WARN] {w}")
    if failures:
        print(f"\nFAILURES ({len(failures)}):")
        for fmsg in failures:
            print(f"  [FAIL] {fmsg}")
    else:
        print("\nAll stage gate checks passed.")

    if args.json_out:
        out_doc = {
            "status": status,
            "stage": args.stage,
            "anatomy_mode": args.anatomy_mode,
            "hair_style": args.hair_style,
            "failures": failures,
            "warnings": warnings,
            "preservation_diffs": preserve_diffs,
            "metrics": {k: v for k, v in info.items() if k not in ("mesh_fingerprints", "bone_fps", "preset_expressions", "custom_expressions", "_display_root_name")},
            "topology_report": topo_report,
        }
        publish(_sanitize_json_obj(out_doc))

    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
