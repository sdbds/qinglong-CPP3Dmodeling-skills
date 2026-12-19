"""Layer A embedded GLB/VRM texture atlas, UV overlap, stretch, density, and seam-gutter forensics."""

from collections import defaultdict
import math
import os

import numpy as np
from PIL import Image

from qa_lib.cv.image_ops import dilate1, erode1
from qa_lib.reports import report_path
from qa_lib.gltf_io import (
    compute_scene_transforms,
    extract_triangles,
    is_int,
    load_glb,
    read_accessor,
)
from qa_lib.mesh_roles import (
    classify_primitive,
    is_hair_card_mesh_name,
    is_outline_material,
    tokenize_set,
)
from qa_lib.textures.channel_audit import (
    audit_normal_maps,
    audit_orm_channels,
    audit_outline_masks,
    audit_shade_maps,
    build_atlas_review_row,
)
from qa_lib.textures.uv_ops import (
    apply_uv_transform,
    are_lr_mirror_twins,
    compute_uv_stretch_and_density,
    downsample_mask,
    load_glb_image_rgba,
    rasterize_uv_triangles,
    resize_rgba,
    tex_source_and_sampler,
)

_STRETCH_STRICT_ROLES = {"cloth", "face_skin", "body_skin", "footwear", "headwear"}
_BROW_ONLY_TOKENS = {"brow", "brows", "eyebrow", "eyebrows"}
_BROW_ONLY_EXCLUDE_TOKENS = {
    "lash", "lashes", "eyelash", "eyelashes",
    "shadow", "eyeshadow", "eyeshadows",
    "eye", "eyes", "face",
}


def _is_brow_only_mesh(mesh_name):
    toks = tokenize_set(mesh_name)
    return bool(toks & _BROW_ONLY_TOKENS) and not bool(toks & _BROW_ONLY_EXCLUDE_TOKENS)
_ROLE_PRIORITY = {
    "face_skin": 100,
    "body_skin": 95,
    "cloth": 90,
    "footwear": 85,
    "headwear": 85,
    "hair_dynamic": 80,
    "hair_base": 60,
    "eye": 50,
    "face_detail": 45,
    "mouth_inner": 40,
    "accessory": 30,
    "hardware": 20,
    "other": 10,
}


def _safe_float(val, default=1.0):
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return float(default)


def _factor_rgb(val, default=(1.0, 1.0, 1.0)):
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return (
            max(0.0, _safe_float(val[0], default[0])),
            max(0.0, _safe_float(val[1], default[1])),
            max(0.0, _safe_float(val[2], default[2])),
        )
    return tuple(default)


def _tt_key(tt):
    if not isinstance(tt, dict):
        return None
    off = tt.get("offset")
    ox = _safe_float(off[0], 0.0) if isinstance(off, (list, tuple)) and len(off) >= 2 else 0.0
    oy = _safe_float(off[1], 0.0) if isinstance(off, (list, tuple)) and len(off) >= 2 else 0.0
    sc = tt.get("scale")
    sx = _safe_float(sc[0], 1.0) if isinstance(sc, (list, tuple)) and len(sc) >= 2 else 1.0
    sy = _safe_float(sc[1], 1.0) if isinstance(sc, (list, tuple)) and len(sc) >= 2 else 1.0
    rot = _safe_float(tt.get("rotation", 0.0), 0.0)
    return (round(ox, 6), round(oy, 6), round(sx, 6), round(sy, 6), round(rot, 6))


def _mesh_area_3d(pos_w, idx):
    if len(idx) == 0 or len(pos_w) == 0:
        return 0.0
    valid_i = np.all((idx >= 0) & (idx < len(pos_w)), axis=1)
    idx = idx[valid_i]
    if len(idx) == 0:
        return 0.0
    p0, p1, p2 = pos_w[idx[:, 0]], pos_w[idx[:, 1]], pos_w[idx[:, 2]]
    fin = np.all(np.isfinite(p0), axis=1) & np.all(np.isfinite(p1), axis=1) & np.all(np.isfinite(p2), axis=1)
    if not np.any(fin):
        return 0.0
    return float(0.5 * np.sum(np.linalg.norm(np.cross(p1[fin] - p0[fin], p2[fin] - p0[fin]), axis=1)))


def collect_model_texture_bindings(gltf, bin_data, model_dir, img_cache, grid_res=256):
    """Traverse scene primitives once and gather per-atlas UV masks, stretch/density, and channel bindings."""
    _, _, mesh_instances = compute_scene_transforms(gltf, include_skin=False)
    meshes = gltf.get("meshes") or []
    materials = gltf.get("materials") or []
    acc_cache = {}

    seen_mesh_prims = set()
    atlas_prims = defaultdict(list)
    normal_cov = defaultdict(lambda: np.zeros((grid_res, grid_res), dtype=bool))
    orm_prims = []
    shade_pairs = {}
    outline_mask_checks = []
    uv_oob_warns = []
    missing_uv_warns = []
    seen_missing_uv = set()
    mesh_reports = []

    for _, mesh_idx, world_mat in mesh_instances:
        if not is_int(mesh_idx) or mesh_idx < 0 or mesh_idx >= len(meshes):
            continue
        mesh = meshes[mesh_idx]
        if not isinstance(mesh, dict):
            continue
        mname = str(mesh.get("name") or f"mesh_{mesh_idx}")
        for pi, p in enumerate(mesh.get("primitives") or []):
            if not isinstance(p, dict):
                continue
            key = (mesh_idx, pi)
            if key in seen_mesh_prims:
                continue
            seen_mesh_prims.add(key)

            attrs = p.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos_local = read_accessor(gltf, bin_data, attrs["POSITION"], acc_cache=acc_cache).astype(np.float64)
            if pos_local.ndim != 2 or pos_local.shape[1] < 3 or len(pos_local) == 0:
                continue
            idx = extract_triangles(gltf, bin_data, p, len(pos_local), acc_cache=acc_cache)
            if len(idx) == 0:
                continue

            mat_i = p.get("material")
            mat = materials[mat_i] if (is_int(mat_i) and 0 <= mat_i < len(materials) and isinstance(materials[mat_i], dict)) else {}
            if is_outline_material(mat):
                continue
            mat_name = str(mat.get("name") or f"mat_{mat_i}")
            pbr = mat.get("pbrMetallicRoughness") if isinstance(mat.get("pbrMetallicRoughness"), dict) else {}
            exts = mat.get("extensions") if isinstance(mat.get("extensions"), dict) else {}
            mtoon = exts.get("VRMC_materials_mtoon") if isinstance(exts.get("VRMC_materials_mtoon"), dict) else {}

            pos_h = np.concatenate([pos_local[:, :3], np.ones((len(pos_local), 1), dtype=np.float64)], axis=1)
            pos_w = (pos_h @ world_mat.T)[:, :3]
            extents = np.max(pos_w, axis=0) - np.min(pos_w, axis=0) if np.all(np.isfinite(pos_w)) else np.zeros(3)

            bc_img, bc_ws, bc_wt, bc_tc, bc_tt = tex_source_and_sampler(gltf, pbr.get("baseColorTexture"))
            sh_img, sh_ws, sh_wt, sh_tc, sh_tt = tex_source_and_sampler(gltf, mtoon.get("shadeMultiplyTexture"))
            n_img, n_ws, n_wt, n_tc, n_tt = tex_source_and_sampler(gltf, mat.get("normalTexture"))
            mr_img, mr_ws, mr_wt, mr_tc, mr_tt = tex_source_and_sampler(gltf, pbr.get("metallicRoughnessTexture"))
            occ_info = mat.get("occlusionTexture") if isinstance(mat.get("occlusionTexture"), dict) else None
            occ_img, occ_ws, occ_wt, occ_tc, occ_tt = tex_source_and_sampler(gltf, occ_info)
            om_img, om_ws, om_wt, om_tc, om_tt = tex_source_and_sampler(gltf, mtoon.get("outlineWidthMultiplyTexture"))

            bc_factor = _factor_rgb(pbr.get("baseColorFactor"), (1.0, 1.0, 1.0))
            sh_factor = _factor_rgb(mtoon.get("shadeColorFactor"), (1.0, 1.0, 1.0))
            occ_strength = _safe_float(occ_info.get("strength", 1.0), 1.0) if occ_info else 1.0
            outline_width_mode = str(mtoon.get("outlineWidthMode", "none")) if mtoon else "none"
            outline_width_factor = _safe_float(mtoon.get("outlineWidthFactor", 0.0), 0.0) if mtoon else 0.0

            has_any_tex = any(x is not None for x in (bc_img, sh_img, n_img, mr_img, occ_img, om_img))
            role = classify_primitive(mname, mat_name, len(idx), extents, has_tex=has_any_tex)

            uv_cache = {}
            cov_cache = {}

            def _get_uv(tc_i, tt):
                k = (tc_i, _tt_key(tt))
                if k in uv_cache:
                    return uv_cache[k]
                attr_name = f"TEXCOORD_{tc_i}"
                if attr_name not in attrs:
                    uv_cache[k] = None
                    return None
                raw_uv = read_accessor(gltf, bin_data, attrs[attr_name], acc_cache=acc_cache).astype(np.float64)
                if raw_uv.ndim != 2 or raw_uv.shape[1] < 2 or len(raw_uv) != len(pos_local):
                    uv_cache[k] = None
                    return None
                res_uv = apply_uv_transform(raw_uv, tt)
                if not np.any(np.all(np.isfinite(res_uv), axis=1)):
                    uv_cache[k] = None
                    return None
                uv_cache[k] = res_uv
                return res_uv

            def _get_cov(ws, wt, tc_i, tt):
                k = (ws, wt, tc_i, _tt_key(tt))
                if k in cov_cache:
                    return cov_cache[k]
                uv_s = _get_uv(tc_i, tt)
                if uv_s is None:
                    cov_cache[k] = None
                    return None
                cov = rasterize_uv_triangles(uv_s, idx, grid_res, wrap_s=ws, wrap_t=wt)
                cov_cache[k] = cov
                return cov

            bc_meta = None
            uv_bc = _get_uv(bc_tc, bc_tt) if bc_img is not None else None
            cov_bc = None
            stretch_p95 = 1.0
            density = 0.0
            area_3d = 0.0

            if bc_img is not None and uv_bc is not None:
                fin_uv = np.all(np.isfinite(uv_bc), axis=1)
                u_min, u_max = float(uv_bc[fin_uv, 0].min()), float(uv_bc[fin_uv, 0].max())
                v_min, v_max = float(uv_bc[fin_uv, 1].min()), float(uv_bc[fin_uv, 1].max())
                is_tiling = (
                    (bc_ws in (10497, 33648) or bc_wt in (10497, 33648))
                    and (u_min < -0.05 or u_max > 1.05 or v_min < -0.05 or v_max > 1.05)
                )
                oob_frac = float(np.mean(
                    (uv_bc[fin_uv, 0] < -0.01) | (uv_bc[fin_uv, 0] > 1.01)
                    | (uv_bc[fin_uv, 1] < -0.01) | (uv_bc[fin_uv, 1] > 1.01)
                ))
                if (bc_ws == 33071 or bc_wt == 33071) and oob_frac > 0.01:
                    uv_oob_warns.append((mname, round(oob_frac * 100.0, 1)))

                alpha_mode = str(mat.get("alphaMode", "OPAQUE"))
                cov_512 = None
                if (not is_tiling) and alpha_mode == "OPAQUE" and grid_res <= 512:
                    bc_cov_k = (bc_ws, bc_wt, bc_tc, _tt_key(bc_tt))
                    cov_512 = rasterize_uv_triangles(uv_bc, idx, 512, wrap_s=bc_ws, wrap_t=bc_wt)
                    cov_bc = downsample_mask(cov_512, grid_res)
                    cov_cache[bc_cov_k] = cov_bc
                else:
                    cov_bc = _get_cov(bc_ws, bc_wt, bc_tc, bc_tt)
                _, _, bc_meta = load_glb_image_rgba(gltf, bin_data, bc_img, model_dir, img_cache)
                stretch_p95, density, area_3d = compute_uv_stretch_and_density(
                    pos_w, uv_bc, idx, bc_meta["w"], bc_meta["h"]
                )
                atlas_prims[bc_img].append({
                    "mesh": mname,
                    "mat": mat_name,
                    "role": role,
                    "alpha_mode": alpha_mode,
                    "is_tiling": is_tiling,
                    "cov_256": cov_bc,
                    "cov_512": cov_512,
                    "uv": uv_bc,
                    "idx": idx,
                    "wrap_s": bc_ws,
                    "wrap_t": bc_wt,
                    "tex_coord": bc_tc,
                    "tex_transform": bc_tt,
                    "baseColorFactor": bc_factor,
                    "shadeColorFactor": sh_factor,
                    "occlusionStrength": occ_strength,
                    "outlineWidthMode": outline_width_mode,
                    "outlineWidthFactor": outline_width_factor,
                    "stretch_p95": stretch_p95,
                    "texel_density": density,
                    "area_3d": area_3d,
                })
            elif bc_img is not None:
                tc_attr = f"TEXCOORD_{bc_tc}"
                miss_k = (mname, mat_name, tc_attr)
                if miss_k not in seen_missing_uv:
                    seen_missing_uv.add(miss_k)
                    missing_uv_warns.append(miss_k)
                area_3d = _mesh_area_3d(pos_w, idx)
            else:
                area_3d = _mesh_area_3d(pos_w, idx)

            if sh_img is not None and bc_img is not None and cov_bc is not None:
                sh_cov = _get_cov(sh_ws, sh_wt, sh_tc, sh_tt)
                if sh_cov is not None:
                    same_uv = (
                        bc_ws == sh_ws and bc_wt == sh_wt
                        and bc_tc == sh_tc and _tt_key(bc_tt) == _tt_key(sh_tt)
                    )
                    pair_k = (
                        bc_img, sh_img,
                        tuple(round(x, 4) for x in bc_factor),
                        tuple(round(x, 4) for x in sh_factor),
                        same_uv,
                    )
                    if pair_k not in shade_pairs:
                        shade_pairs[pair_k] = {
                            "mat_name": mat_name,
                            "bc_cov": np.zeros((grid_res, grid_res), dtype=bool),
                            "sh_cov": np.zeros((grid_res, grid_res), dtype=bool),
                            "bc_factor": bc_factor,
                            "sh_factor": sh_factor,
                            "same_uv": same_uv,
                        }
                    shade_pairs[pair_k]["bc_cov"] |= cov_bc
                    shade_pairs[pair_k]["sh_cov"] |= sh_cov

            if n_img is not None:
                cov_n = _get_cov(n_ws, n_wt, n_tc, n_tt)
                if cov_n is not None:
                    normal_cov[n_img] |= cov_n

            if mr_img is not None or occ_img is not None:
                mr_cov = _get_cov(mr_ws, mr_wt, mr_tc, mr_tt) if mr_img is not None else None
                occ_cov = _get_cov(occ_ws, occ_wt, occ_tc, occ_tt) if occ_img is not None else None
                if mr_cov is not None or occ_cov is not None:
                    orm_prims.append((
                        mname, role, mat_name, mat,
                        mr_img if mr_cov is not None else None,
                        occ_img if occ_cov is not None else None,
                        mr_cov, occ_cov, occ_strength, area_3d,
                    ))

            if om_img is not None:
                uv_om = _get_uv(om_tc, om_tt)
                om_cov = _get_cov(om_ws, om_wt, om_tc, om_tt)
                if om_cov is not None:
                    om_geom = (uv_om, idx, om_ws, om_wt) if uv_om is not None else None
                    outline_mask_checks.append((mname, role, mat_name, om_img, om_cov, outline_width_mode, outline_width_factor, om_geom))
            elif mtoon and outline_width_mode != "none" and outline_width_factor > 0.0 and (is_hair_card_mesh_name(mname) or role == "eye"):
                outline_mask_checks.append((mname, role, mat_name, None, None, outline_width_mode, outline_width_factor))

            if bc_img is not None and cov_bc is not None and bc_meta is not None:
                mesh_reports.append({
                    "mesh": mname,
                    "material": mat_name,
                    "role": role,
                    "basecolor_img": bc_meta["name"],
                    "area_3d_m2": round(area_3d, 4),
                    "uv_stretch_p95": round(stretch_p95, 2),
                    "texel_density_px_m": round(density, 1),
                    "uv_cells_256": int(np.sum(cov_bc)),
                })
            elif has_any_tex:
                aux_slot = next(
                    (s for s in (
                        (n_img, n_ws, n_wt, n_tc, n_tt),
                        (mr_img, mr_ws, mr_wt, mr_tc, mr_tt),
                        (occ_img, occ_ws, occ_wt, occ_tc, occ_tt),
                        (sh_img, sh_ws, sh_wt, sh_tc, sh_tt),
                        (om_img, om_ws, om_wt, om_tc, om_tt),
                    ) if s[0] is not None),
                    None,
                )
                if aux_slot is not None:
                    a_img, a_ws, a_wt, a_tc, a_tt = aux_slot
                    uv_a = _get_uv(a_tc, a_tt)
                    cov_a = _get_cov(a_ws, a_wt, a_tc, a_tt)
                    if uv_a is not None and cov_a is not None:
                        _, _, a_meta = load_glb_image_rgba(gltf, bin_data, a_img, model_dir, img_cache)
                        a_str, a_dens, a_area = compute_uv_stretch_and_density(
                            pos_w, uv_a, idx, a_meta["w"], a_meta["h"]
                        )
                        mesh_reports.append({
                            "mesh": mname,
                            "material": mat_name,
                            "role": role,
                            "basecolor_img": None,
                            "area_3d_m2": round(a_area if a_area > 0 else area_3d, 4),
                            "uv_stretch_p95": round(a_str, 2),
                            "texel_density_px_m": round(a_dens, 1),
                            "uv_cells_256": int(np.sum(cov_a)),
                        })

    return {
        "atlas_prims": atlas_prims,
        "normal_cov": normal_cov,
        "orm_prims": orm_prims,
        "shade_pairs": shade_pairs,
        "outline_mask_checks": outline_mask_checks,
        "uv_oob_warns": uv_oob_warns,
        "missing_uv_warns": missing_uv_warns,
        "mesh_reports": mesh_reports,
    }


def _check_seam_gutter_bleed(precs, bc_rgba, aname, seam_grid_res=512, resize_cache=None, bc_img=None):
    """Detect un-dilated UV island gutter halos on opaque non-tiling atlases."""
    cov_512 = np.zeros((seam_grid_res, seam_grid_res), dtype=bool)
    has_non_tiling_opaque = any((not r["is_tiling"]) and r["alpha_mode"] == "OPAQUE" for r in precs)
    if not has_non_tiling_opaque:
        return cov_512, 0.0, None

    for r in precs:
        if (not r["is_tiling"]) and r["alpha_mode"] == "OPAQUE":
            cached_512 = r.get("cov_512")
            if cached_512 is not None and cached_512.shape == (seam_grid_res, seam_grid_res):
                cov_512 |= cached_512
            elif cached_512 is not None and cached_512.shape[0] > seam_grid_res and cached_512.shape[1] > seam_grid_res:
                cov_512 |= downsample_mask(cached_512, seam_grid_res)
            else:
                rasterize_uv_triangles(
                    r["uv"], r["idx"], seam_grid_res,
                    wrap_s=r["wrap_s"], wrap_t=r["wrap_t"], fill_grid=cov_512,
                )
    fill_frac = float(np.mean(cov_512))
    if not (0.05 < fill_frac < 0.96):
        return cov_512, 0.0, None

    bc_512 = resize_rgba(
        bc_rgba, seam_grid_res, seam_grid_res, cache=resize_cache, cache_key=bc_img
    )[..., :3].astype(np.float32)
    outer_ring = dilate1(cov_512) & (~cov_512)
    if int(np.sum(outer_ring)) < 120:
        return cov_512, 0.0, None

    cov_f = cov_512.astype(np.float32)
    p_cov = np.pad(cov_f, 1, mode="constant", constant_values=0.0)
    cnt_n = (
        p_cov[:-2, :-2] + p_cov[:-2, 1:-1] + p_cov[:-2, 2:]
        + p_cov[1:-1, :-2] + p_cov[1:-1, 1:-1] + p_cov[1:-1, 2:]
        + p_cov[2:, :-2] + p_cov[2:, 1:-1] + p_cov[2:, 2:]
    )
    p_rgb = np.pad(bc_512 * cov_f[..., None], ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    sum_n = (
        p_rgb[:-2, :-2] + p_rgb[:-2, 1:-1] + p_rgb[:-2, 2:]
        + p_rgb[1:-1, :-2] + p_rgb[1:-1, 1:-1] + p_rgb[1:-1, 2:]
        + p_rgb[2:, :-2] + p_rgb[2:, 1:-1] + p_rgb[2:, 2:]
    )
    valid_o = outer_ring & (cnt_n >= 1.0)
    if int(np.sum(valid_o)) < 120:
        return cov_512, 0.0, None

    adj_rgb = sum_n[valid_o] / cnt_n[valid_o, None]
    jump = np.linalg.norm(bc_512[valid_o] - adj_rgb, axis=1)
    gutter_p90 = float(np.percentile(jump, 90))
    gutter_mean = float(np.mean(jump))
    warn_msg = None
    if gutter_p90 > 45.0 and gutter_mean > 22.0:
        warn_msg = (
            f"Atlas [{aname}]: un-dilated UV seam gutter halo (outer border jump mean={gutter_mean:.1f}, "
            f"p90={gutter_p90:.1f} — call dilateAtlasSeams(canvas, 16) to eliminate mipmap seam lines)"
        )
    return cov_512, gutter_p90, warn_msg


def audit_single_atlas(
    gltf, bin_data, model_dir, img_cache, bc_img, precs, aux_imgs,
    want_review_row=False, grid_res=256, seam_grid_res=512, resize_cache=None,
):
    """Audit one BaseColor atlas for UV overlap, stretch, texel density, flat/crushed BaseColor, and seam bleed."""
    failures = []
    warnings_list = []
    bc_rgba, _, bc_meta = load_glb_image_rgba(gltf, bin_data, bc_img, model_dir, img_cache)
    aname = bc_meta["name"]
    if bc_rgba is None:
        if bc_meta.get("format_unsupported") == "ktx2":
            return None, None, [], [bc_meta["warning"]]
        return None, None, [f"Atlas [{aname}]: failed to decode BaseColor image"], []

    # Merge multi-primitive parts sharing the same mesh name using 3D-area-weighted texel density;
    # keep `is_tiling` tracked per-primitive so non-tiling primitives still undergo UV overlap checks.
    by_mesh = {}
    for rec in precs:
        mn = rec["mesh"]
        r_role = rec["role"]
        is_til = bool(rec["is_tiling"])
        prim_geom = (rec["uv"], rec["idx"], rec["wrap_s"], rec["wrap_t"], is_til)
        uv_area_i = (rec["texel_density"] ** 2) * rec["area_3d"] if (rec["texel_density"] > 0 and rec["area_3d"] > 0) else 0.0
        dens_area_i = rec["area_3d"] if (rec["texel_density"] > 0 and rec["area_3d"] > 0) else 0.0
        if mn not in by_mesh:
            by_mesh[mn] = {
                "mesh": mn, "role": r_role, "roles": {r_role},
                "has_non_tiling": not is_til,
                "cov_256": rec["cov_256"].copy(),
                "non_tiling_cov_256": np.zeros_like(rec["cov_256"]) if is_til else rec["cov_256"].copy(),
                "stretch_p95": rec["stretch_p95"],
                "uv_area_sum": uv_area_i, "density_area_3d": dens_area_i,
                "texel_density": rec["texel_density"], "area_3d": rec["area_3d"],
                "prims": [prim_geom],
            }
        else:
            e = by_mesh[mn]
            e["roles"].add(r_role)
            if _ROLE_PRIORITY.get(r_role, 0) > _ROLE_PRIORITY.get(e["role"], 0):
                e["role"] = r_role
            e["cov_256"] |= rec["cov_256"]
            if not is_til:
                e["has_non_tiling"] = True
                e["non_tiling_cov_256"] |= rec["cov_256"]
            e["stretch_p95"] = max(e["stretch_p95"], rec["stretch_p95"])
            e["area_3d"] += rec["area_3d"]
            e["uv_area_sum"] += uv_area_i
            e["density_area_3d"] += dens_area_i
            e["prims"].append(prim_geom)

    for e in by_mesh.values():
        if e["density_area_3d"] > 1e-8:
            e["texel_density"] = math.sqrt(e["uv_area_sum"] / e["density_area_3d"])

    mesh_list = list(by_mesh.values())
    overlap_mask_256 = np.zeros((grid_res, grid_res), dtype=bool)
    overlap_pairs = []
    max_overlap_pct = 0.0
    overlap_res = 1024
    cov_1024_cache = {}

    def _get_cov_1024(m_entry):
        mn = m_entry["mesh"]
        if mn not in cov_1024_cache:
            m1024 = np.zeros((overlap_res, overlap_res), dtype=bool)
            for uv_p, idx_p, ws_p, wt_p, is_til_p in m_entry["prims"]:
                if is_til_p:
                    continue
                rasterize_uv_triangles(
                    uv_p, idx_p, overlap_res, wrap_s=ws_p, wrap_t=wt_p,
                    fill_grid=m1024, strict_interior=True,
                )
            cov_1024_cache[mn] = (m1024, int(np.sum(m1024)))
        return cov_1024_cache[mn]

    for i in range(len(mesh_list)):
        a = mesh_list[i]
        if (not a["has_non_tiling"]) or int(np.sum(a["non_tiling_cov_256"])) < 4:
            continue
        for j in range(i + 1, len(mesh_list)):
            b = mesh_list[j]
            if (not b["has_non_tiling"]) or int(np.sum(b["non_tiling_cov_256"])) < 4:
                continue
            roles_ab = a["roles"] | b["roles"]
            if roles_ab <= {"hair_dynamic", "hair_base"} or roles_ab <= {"eye", "face_detail"}:
                continue
            if (
                roles_ab <= {"face_detail", "hair_dynamic", "hair_base"}
                and all(_is_brow_only_mesh(m["mesh"]) for m in (a, b) if "face_detail" in m["roles"])
            ):
                continue
            # Conservative 256px broadphase before exact 1024px strict_interior narrowphase
            if not np.any(a["non_tiling_cov_256"] & b["non_tiling_cov_256"]):
                continue
            cov1024_a, cnt_a = _get_cov_1024(a)
            cov1024_b, cnt_b = _get_cov_1024(b)
            if cnt_a < 32 or cnt_b < 32:
                continue
            inter_1024 = cov1024_a & cov1024_b
            ov_px = int(np.sum(inter_1024))
            if ov_px == 0:
                continue
            ov_pct = 100.0 * ov_px / float(min(cnt_a, cnt_b))
            if ov_pct < 2.0:
                continue
            overlap_mask_256 |= downsample_mask(inter_1024, grid_res)
            max_overlap_pct = max(max_overlap_pct, ov_pct)
            is_twin = are_lr_mirror_twins(a["mesh"], b["mesh"])
            overlap_pairs.append({
                "mesh_a": a["mesh"], "mesh_b": b["mesh"],
                "overlap_pct": round(ov_pct, 1), "lr_mirror_twin": is_twin,
            })
            if ov_pct >= 8.0 and not is_twin:
                failures.append(
                    f"Atlas [{aname}]: UV island overlap {ov_pct:.1f}% between '{a['mesh']}' and '{b['mesh']}' "
                    f"(separate UV charts so garment/body textures cannot corrupt each other)"
                )
            else:
                note = " (L/R mirror twins — separate UVs if asymmetric details are needed)" if is_twin else ""
                warnings_list.append(
                    f"Atlas [{aname}]: UV island overlap {ov_pct:.1f}% between '{a['mesh']}' and '{b['mesh']}'{note}"
                )

    high_stretch_mask_256 = np.zeros((grid_res, grid_res), dtype=bool)
    cloth_densities = []
    max_stretch = 1.0
    for m in mesh_list:
        max_stretch = max(max_stretch, m["stretch_p95"])
        if any(r in _STRETCH_STRICT_ROLES for r in m["roles"]) and m["area_3d"] >= 0.005:
            if m["stretch_p95"] > 8.0:
                high_stretch_mask_256 |= m["cov_256"]
                failures.append(
                    f"Atlas [{aname}] mesh '{m['mesh']}': severe UV stretch distortion p95={m['stretch_p95']:.2f}x > 8.0x "
                    f"(distorts stitches/patterns; unwrap with metric arc-length UVs)"
                )
            elif m["stretch_p95"] > 4.5:
                high_stretch_mask_256 |= m["cov_256"]
                warnings_list.append(
                    f"Atlas [{aname}] mesh '{m['mesh']}': elevated UV stretch distortion p95={m['stretch_p95']:.2f}x > 4.5x"
                )
        if any(r in ("cloth", "footwear", "headwear") for r in m["roles"]) and m["area_3d"] >= 0.02 and m["texel_density"] > 0.0:
            cloth_densities.append((m["mesh"], m["texel_density"]))
            if m["texel_density"] < 150.0:
                warnings_list.append(
                    f"Atlas [{aname}] mesh '{m['mesh']}': low texel density {m['texel_density']:.0f} px/m < 150 px/m "
                    f"(too coarse for crisp stitches/buttons/trims)"
                )

    if len(cloth_densities) >= 2:
        d_vals = [d for _, d in cloth_densities]
        ratio = max(d_vals) / max(min(d_vals), 1e-4)
        if ratio > 4.5:
            lo_m = min(cloth_densities, key=lambda x: x[1])
            hi_m = max(cloth_densities, key=lambda x: x[1])
            warnings_list.append(
                f"Atlas [{aname}]: garment texel density imbalance {ratio:.1f}x "
                f"('{lo_m[0]}'={lo_m[1]:.0f} px/m vs '{hi_m[0]}'={hi_m[1]:.0f} px/m)"
            )

    # Per-mesh BaseColor flat-fill & dark-cloth black-crush forensics
    bc_rgb_256 = resize_rgba(
        bc_rgba, grid_res, grid_res, cache=resize_cache, cache_key=bc_img
    )[..., :3].astype(np.float32)
    flat_meshes = []
    crushed_meshes = []
    for m in mesh_list:
        cm = m["cov_256"]
        if int(np.sum(cm)) < 100 or m["area_3d"] < 0.02:
            continue
        cm_in = erode1(cm)
        px = bc_rgb_256[cm_in if int(np.sum(cm_in)) >= 60 else cm]
        rgb_std = float(np.sqrt(np.sum(np.var(px, axis=0))))
        if any(r in ("cloth", "face_skin") for r in m["roles"]) and rgb_std < 1.8:
            flat_meshes.append((m["mesh"], round(rgb_std, 2)))
        if "cloth" in m["roles"]:
            lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
            crush_frac = float(np.mean(lum < 24.0))
            if crush_frac > 0.20:
                crushed_meshes.append((m["mesh"], round(crush_frac * 100.0, 1)))

    if flat_meshes:
        warnings_list.append(
            f"Atlas [{aname}]: flat solid-fill garment/face UV charts (RGB std < 1.8 — missing folds/shading/details): {flat_meshes[:6]}"
        )
    if crushed_meshes:
        warnings_list.append(
            f"Atlas [{aname}]: dark cloth black-crush (>20% texels < sRGB 24 — raise dark albedo floor to >=29/255): {crushed_meshes[:6]}"
        )

    cov_512, seam_gutter_p90, gutter_warn = _check_seam_gutter_bleed(
        precs, bc_rgba, aname, seam_grid_res=seam_grid_res, resize_cache=resize_cache, bc_img=bc_img,
    )
    if gutter_warn:
        warnings_list.append(gutter_warn)

    union_256 = np.zeros((grid_res, grid_res), dtype=bool)
    for m in mesh_list:
        union_256 |= m["cov_256"]
    atlas_fill_pct = 100.0 * float(np.mean(union_256))

    atlas_entry = {
        "atlas": aname,
        "size": [bc_meta["w"], bc_meta["h"]],
        "bytes": bc_meta["bytes"],
        "mesh_count": len(mesh_list),
        "uv_fill_pct": round(atlas_fill_pct, 1),
        "max_overlap_pct": round(max_overlap_pct, 1),
        "overlap_pairs": overlap_pairs,
        "max_stretch_p95": round(max_stretch, 2),
        "seam_gutter_jump_p90": round(seam_gutter_p90, 1),
        "flat_meshes": flat_meshes,
        "crushed_dark_meshes": crushed_meshes,
    }

    review_row = None
    if want_review_row:
        review_row = build_atlas_review_row(
            gltf, bin_data, model_dir, img_cache,
            bc_rgba, bc_meta, aux_imgs,
            cov_512, union_256, high_stretch_mask_256, overlap_mask_256,
            atlas_fill_pct, max_overlap_pct, max_stretch,
            resize_cache=resize_cache, bc_img=bc_img,
        )
    return atlas_entry, review_row, failures, warnings_list


def evaluate_model_textures(model_path, out_dir=None, stage=4, *, texture_root=None):
    """Run Layer A UV, atlas, overlap, stretch, seam-gutter, and PBR/MToon channel forensics on a GLB/VRM."""
    gltf, bin_data = load_glb(model_path)
    model_dir = texture_root
    img_cache = {}
    resize_cache = {}
    grid_res = 256

    b = collect_model_texture_bindings(gltf, bin_data, model_dir, img_cache, grid_res=grid_res)
    failures = []
    warnings_list = []
    if b["uv_oob_warns"]:
        warnings_list.append(f"UV coordinates out of [0,1] on CLAMP_TO_EDGE materials: {b['uv_oob_warns'][:6]}")
    if b.get("missing_uv_warns"):
        for mname, mat_name, tc_attr in b["missing_uv_warns"]:
            warnings_list.append(
                f"Mesh '{mname}' (mat '{mat_name}'): binds baseColorTexture without valid {tc_attr} UV attribute — "
                f"skipping BaseColor atlas UV forensics for this primitive"
            )

    # Pair each BaseColor atlas with its Shade / Normal / ORM textures for contact-sheet visualization
    bc_to_aux = {}
    for mat in gltf.get("materials") or []:
        if not isinstance(mat, dict) or is_outline_material(mat):
            continue
        pbr = mat.get("pbrMetallicRoughness") if isinstance(mat.get("pbrMetallicRoughness"), dict) else {}
        exts = mat.get("extensions") if isinstance(mat.get("extensions"), dict) else {}
        mtoon = exts.get("VRMC_materials_mtoon") if isinstance(exts.get("VRMC_materials_mtoon"), dict) else {}
        bc_i, _, _, _, _ = tex_source_and_sampler(gltf, pbr.get("baseColorTexture"))
        if bc_i is None:
            continue
        aux = bc_to_aux.setdefault(bc_i, {"shade": None, "normal": None, "orm": None})
        if aux["shade"] is None:
            aux["shade"], _, _, _, _ = tex_source_and_sampler(gltf, mtoon.get("shadeMultiplyTexture"))
        if aux["normal"] is None:
            aux["normal"], _, _, _, _ = tex_source_and_sampler(gltf, mat.get("normalTexture"))
        if aux["orm"] is None:
            aux["orm"], _, _, _, _ = tex_source_and_sampler(gltf, pbr.get("metallicRoughnessTexture"))
        if aux["orm"] is None:
            aux["orm"], _, _, _, _ = tex_source_and_sampler(gltf, mat.get("occlusionTexture"))

    atlas_reports = []
    atlas_review_rows = []
    for bc_img, precs in sorted(b["atlas_prims"].items()):
        entry, row, a_fails, a_warns = audit_single_atlas(
            gltf, bin_data, model_dir, img_cache, bc_img, precs, bc_to_aux.get(bc_img, {}),
            want_review_row=bool(out_dir and len(atlas_review_rows) < 6),
            grid_res=grid_res,
            resize_cache=resize_cache,
        )
        failures.extend(a_fails)
        warnings_list.extend(a_warns)
        if entry is not None:
            atlas_reports.append(entry)
        if row is not None:
            atlas_review_rows.append(row)

    normal_reports, n_fails, n_warns = audit_normal_maps(
        gltf, bin_data, model_dir, img_cache, b["normal_cov"], grid_res, resize_cache=resize_cache,
    )
    orm_warns = audit_orm_channels(
        gltf, bin_data, model_dir, img_cache, b["orm_prims"], grid_res, resize_cache=resize_cache,
    )
    shade_reports, sh_warns = audit_shade_maps(
        gltf, bin_data, model_dir, img_cache, b["shade_pairs"], grid_res, resize_cache=resize_cache,
    )
    om_warns = audit_outline_masks(
        gltf, bin_data, model_dir, img_cache, b["outline_mask_checks"], grid_res, resize_cache=resize_cache,
    )

    failures.extend(n_fails)
    warnings_list.extend(n_warns + orm_warns + sh_warns + om_warns)

    atlas_sheet_path = None
    if out_dir and atlas_review_rows:
        os.makedirs(out_dir, exist_ok=True)
        atlas_sheet_path = os.path.join(out_dir, "texture_atlas_review.png")
        Image.fromarray(np.concatenate(atlas_review_rows, axis=0), mode="RGB").save(atlas_sheet_path)

    has_ktx2_atlas = any(
        img_cache.get(bc_img, (None, b"", {}))[2].get("format_unsupported") == "ktx2"
        for bc_img in b["atlas_prims"]
    )
    if stage >= 4 and len(atlas_reports) == 0 and not has_ktx2_atlas:
        failures.append("Model has 0 textured BaseColor atlases (expected baked Stage 4+ textures)")

    return {
        "model": report_path(model_path),
        "atlases": atlas_reports,
        "normals": normal_reports,
        "shades": shade_reports,
        "meshes": b["mesh_reports"],
        "atlas_review_sheet": report_path(atlas_sheet_path),
        "warnings": warnings_list,
    }, failures
