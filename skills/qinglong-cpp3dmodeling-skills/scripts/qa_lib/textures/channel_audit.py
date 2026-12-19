"""PBR & MToon 1.0 baked channel forensics (Normal, ORM, Shade, OutlineMask) and atlas contact-sheet rendering."""

import math

import numpy as np

from qa_lib.cv.image_ops import erode1
from qa_lib.mesh_roles import is_hair_card_mesh_name, tokenize_set
from qa_lib.textures.uv_ops import draw_banner, load_glb_image_rgba, rasterize_uv_triangles, resize_rgba


def _safe_finite_float(val, default=1.0):
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, (bool, np.bool_)) and math.isfinite(float(val)):
        return float(val)
    return float(default)


def _safe_clamped_float(val, default=1.0, lo=0.0, hi=1.0):
    return min(float(hi), max(float(lo), _safe_finite_float(val, default)))


def _safe_factor_rgb(raw, default=(1.0, 1.0, 1.0)):
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) >= 3:
        return np.array(
            [min(1e6, max(0.0, _safe_finite_float(raw[i], default[i]))) for i in range(3)],
            dtype=np.float64,
        )
    return np.array(default, dtype=np.float64)


def _srgb_to_linear(s):
    arr = np.clip(np.asarray(s, dtype=np.float32), 0.0, 1.0)
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(lin):
    arr = np.clip(np.nan_to_num(np.asarray(lin, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return np.where(arr <= 0.0031308, arr * 12.92, 1.055 * (np.maximum(arr, 0.0) ** (1.0 / 2.4)) - 0.055).astype(np.float32)

_METALLIC_OK_TOKENS = {
    "armor", "armour", "metal", "metallic", "gold", "silver", "chrome", "steel", "iron",
    "buckle", "buckles", "button", "buttons", "zip", "zipper", "clasp", "pin", "badge",
    "ring", "chain", "rivet", "jewelry", "jewel", "brooch", "charm", "bell", "hardware",
    "latex", "vinyl", "patent", "leather", "visored", "visor", "gem", "crystal", "pearl",
}


def build_atlas_review_row(
    gltf, bin_data, model_dir, img_cache,
    bc_rgba, bc_meta, aux_imgs,
    cov_512, union_256, high_stretch_mask_256, overlap_mask_256,
    atlas_fill_pct, max_overlap_pct, max_stretch,
    resize_cache=None, bc_img=None,
):
    """Build one 4-column 512x512 diagnostic row: BaseColor+UV/Overlap | Shade | Normal | ORM."""
    tile_s = 512
    bc_tile = resize_rgba(bc_rgba, tile_s, tile_s, cache=resize_cache, cache_key=bc_img)[..., :3].copy()
    cov_vis = cov_512 if np.any(cov_512) else np.repeat(np.repeat(union_256, 2, axis=0), 2, axis=1)
    edges_vis = cov_vis & (~erode1(cov_vis))
    bc_tile[edges_vis] = np.clip(
        bc_tile[edges_vis].astype(np.float32) * 0.35 + np.array([0, 229, 255]) * 0.65, 0, 255
    ).astype(np.uint8)
    if np.any(high_stretch_mask_256):
        st_vis = np.repeat(np.repeat(high_stretch_mask_256, 2, axis=0), 2, axis=1)
        bc_tile[st_vis] = np.clip(
            bc_tile[st_vis].astype(np.float32) * 0.65 + np.array([255, 170, 20]) * 0.35, 0, 255
        ).astype(np.uint8)
    if np.any(overlap_mask_256):
        ov_vis = np.repeat(np.repeat(overlap_mask_256, 2, axis=0), 2, axis=1)
        bc_tile[ov_vis] = np.clip(
            bc_tile[ov_vis].astype(np.float32) * 0.35 + np.array([255, 40, 60]) * 0.65, 0, 255
        ).astype(np.uint8)

    c1 = draw_banner(
        bc_tile,
        f"BaseColor: {bc_meta['name']} ({bc_meta['w']}x{bc_meta['h']}) fill={atlas_fill_pct:.0f}% ov={max_overlap_pct:.1f}% str={max_stretch:.1f}x",
    )

    def _make_aux_tile(img_i, label):
        if img_i is None:
            blank = np.full((tile_s, tile_s, 3), 36, dtype=np.uint8)
            return draw_banner(blank, f"{label}: (none)", bg_rgb=(44, 44, 52), fg_rgb=(180, 180, 190))
        arr, _, meta = load_glb_image_rgba(gltf, bin_data, img_i, model_dir, img_cache)
        if arr is None:
            blank = np.full((tile_s, tile_s, 3), 48, dtype=np.uint8)
            msg = f"{label}: KTX2 unsupported" if meta.get("format_unsupported") == "ktx2" else f"{label}: decode failed"
            return draw_banner(blank, msg, bg_rgb=(90, 30, 30))
        t = resize_rgba(arr, tile_s, tile_s, cache=resize_cache, cache_key=img_i)[..., :3]
        return draw_banner(t, f"{label}: {meta['name']} ({meta['w']}x{meta['h']})")

    c2 = _make_aux_tile(aux_imgs.get("shade"), "Shade")
    c3 = _make_aux_tile(aux_imgs.get("normal"), "Normal")
    c4 = _make_aux_tile(aux_imgs.get("orm"), "ORM (R=AO G=Rgh B=Met)")
    return np.concatenate([c1, c2, c3, c4], axis=1)


def audit_normal_maps(gltf, bin_data, model_dir, img_cache, normal_cov, grid_res=256, resize_cache=None):
    """Validate tangent-space Normal map Z-orientation (FAIL if >10% nz<=0) and flatness (WARN if >99.5% neutral)."""
    normal_reports = []
    failures = []
    warnings_list = []

    for n_img, cov in sorted(normal_cov.items()):
        n_rgba, _, n_meta = load_glb_image_rgba(gltf, bin_data, n_img, model_dir, img_cache)
        nname = n_meta["name"]
        if n_rgba is None:
            if n_meta.get("format_unsupported") == "ktx2":
                warnings_list.append(n_meta["warning"])
            else:
                failures.append(f"Normal map [{nname}]: failed to decode image")
            continue
        n_256 = resize_rgba(
            n_rgba, grid_res, grid_res, cache=resize_cache, cache_key=n_img
        )[..., :3].astype(np.float32)
        cm = cov if int(np.sum(cov)) >= 64 else np.ones((grid_res, grid_res), dtype=bool)
        px = n_256[cm]
        nz = (px[:, 2] / 127.5) - 1.0
        bad_nz_frac = float(np.mean(nz <= 0.0))
        flat_frac = float(np.mean(
            (np.abs(px[:, 0] - 128.0) <= 2.0) & (np.abs(px[:, 1] - 128.0) <= 2.0) & (px[:, 2] >= 252.0)
        ))
        normal_reports.append({
            "image": nname,
            "bad_nz_pct": round(bad_nz_frac * 100.0, 2),
            "flat_neutral_pct": round(flat_frac * 100.0, 2),
        })
        if bad_nz_frac > 0.10:
            failures.append(
                f"Normal map [{nname}]: {bad_nz_frac * 100:.1f}% covered texels have tangent Z <= 0 "
                f"(corrupt blue channel or non-normal map bound to normalTexture)"
            )
        elif flat_frac > 0.995:
            warnings_list.append(
                f"Normal map [{nname}]: {flat_frac * 100:.2f}% flat neutral (128,128,255) — "
                f"add fabric micro-weave, stitch grooves, and seam bevels for crisp relief"
            )
    return normal_reports, failures, warnings_list


def audit_orm_channels(gltf, bin_data, model_dir, img_cache, orm_prims, grid_res=256, resize_cache=None):
    """Check ORM (R=AO, G=Roughness, B=Metallic) ranges on cloth and skin meshes."""
    warnings_list = []
    orm_checked = set()

    for rec in orm_prims:
        if len(rec) >= 10:
            mname, role, mat_name, mat, mr_img, occ_img, mr_cov, occ_cov, occ_strength, area_3d = rec[:10]
            occ_strength = _safe_clamped_float(occ_strength, 1.0, 0.0, 1.0)
        else:
            mname, role, mat_name, mat, mr_img, occ_img, cov, area_3d = rec
            mr_cov = cov
            occ_cov = cov
            occ_info = mat.get("occlusionTexture") if isinstance(mat.get("occlusionTexture"), dict) else {}
            occ_strength = _safe_clamped_float(occ_info.get("strength", 1.0), 1.0, 0.0, 1.0)

        if area_3d < 0.01:
            continue
        pbr = mat.get("pbrMetallicRoughness") if isinstance(mat.get("pbrMetallicRoughness"), dict) else {}
        r_fac = _safe_clamped_float(pbr.get("roughnessFactor", 1.0), 1.0, 0.0, 1.0)
        m_fac = _safe_clamped_float(pbr.get("metallicFactor", 1.0), 1.0, 0.0, 1.0)
        toks = tokenize_set(f"{mname} {mat_name}")

        if occ_img is not None and occ_cov is not None and int(np.sum(occ_cov)) >= 64:
            k_occ = ("occ", mname, mat_name, occ_img)
            if k_occ not in orm_checked:
                orm_checked.add(k_occ)
                o_rgba, _, o_meta = load_glb_image_rgba(gltf, bin_data, occ_img, model_dir, img_cache)
                if o_rgba is not None:
                    ao = resize_rgba(
                        o_rgba, grid_res, grid_res, cache=resize_cache, cache_key=occ_img
                    )[..., 0].astype(np.float32) / 255.0
                    eff_ao = 1.0 + float(occ_strength) * (ao - 1.0)
                    ao_mean = float(np.mean(eff_ao[occ_cov]))
                    if ao_mean < 0.35:
                        warnings_list.append(
                            f"ORM/AO [{o_meta['name']}] on '{mname}': crushed dark AO mean={ao_mean:.2f} < 0.35"
                        )
                elif o_meta.get("format_unsupported") == "ktx2":
                    warnings_list.append(o_meta["warning"])

        if mr_img is not None and mr_cov is not None and int(np.sum(mr_cov)) >= 64:
            k_mr = ("mr", mname, mat_name, mr_img)
            if k_mr not in orm_checked:
                orm_checked.add(k_mr)
                mr_rgba, _, mr_meta = load_glb_image_rgba(gltf, bin_data, mr_img, model_dir, img_cache)
                if mr_rgba is not None:
                    mr_256 = resize_rgba(mr_rgba, grid_res, grid_res, cache=resize_cache, cache_key=mr_img)
                    rgh = (mr_256[..., 1].astype(np.float32) / 255.0) * r_fac
                    met = (mr_256[..., 2].astype(np.float32) / 255.0) * m_fac
                    rgh_med = float(np.median(rgh[mr_cov]))
                    met_med = float(np.median(met[mr_cov]))
                    if role == "cloth" and not (toks & _METALLIC_OK_TOKENS):
                        if rgh_med < 0.15:
                            warnings_list.append(
                                f"ORM [{mr_meta['name']}] on cloth '{mname}': mirror-plastic roughness median={rgh_med:.2f} < 0.15 (fabric target 0.55-0.92)"
                            )
                        if met_med > 0.35:
                            warnings_list.append(
                                f"ORM [{mr_meta['name']}] on cloth '{mname}': unexpected metallic fabric median={met_med:.2f} > 0.35"
                            )
                    elif role in ("face_skin", "body_skin") and met_med > 0.25:
                        warnings_list.append(
                            f"ORM [{mr_meta['name']}] on skin '{mname}': metallic skin median={met_med:.2f} > 0.25"
                        )
                elif mr_meta.get("format_unsupported") == "ktx2":
                    warnings_list.append(mr_meta["warning"])
    return warnings_list


def audit_shade_maps(gltf, bin_data, model_dir, img_cache, shade_pairs, grid_res=256, resize_cache=None):
    """Verify MToon shadeMultiplyTexture is meaningfully shifted from BaseColor and not crushed black."""
    shade_reports = []
    warnings_list = []

    for pair_k, val in sorted(shade_pairs.items()):
        bc_img, sh_img = pair_k[0], pair_k[1]
        if isinstance(val, dict):
            bc_cov = val["bc_cov"]
            sh_cov = val["sh_cov"]
            bc_fac = _safe_factor_rgb(val.get("bc_factor"), (1.0, 1.0, 1.0))
            sh_fac = _safe_factor_rgb(val.get("sh_factor"), (1.0, 1.0, 1.0))
            same_uv = bool(val.get("same_uv", True))
        else:
            _, cov = val
            bc_cov = cov
            sh_cov = cov
            bc_fac = np.ones(3, dtype=np.float32)
            sh_fac = np.ones(3, dtype=np.float32)
            same_uv = True

        bc_rgba, _, bc_meta = load_glb_image_rgba(gltf, bin_data, bc_img, model_dir, img_cache)
        sh_rgba, _, sh_meta = load_glb_image_rgba(gltf, bin_data, sh_img, model_dir, img_cache)
        if bc_rgba is None or sh_rgba is None:
            for meta in (bc_meta, sh_meta):
                if meta.get("format_unsupported") == "ktx2" and meta.get("warning") not in warnings_list:
                    warnings_list.append(meta["warning"])
            continue
        b_256 = resize_rgba(
            bc_rgba, grid_res, grid_res, cache=resize_cache, cache_key=bc_img
        )[..., :3].astype(np.float32)
        s_256 = resize_rgba(
            sh_rgba, grid_res, grid_res, cache=resize_cache, cache_key=sh_img
        )[..., :3].astype(np.float32)

        # PNG textures are sRGB while glTF baseColorFactor & MToon shadeColorFactor are linear;
        # normalize HDR channels (>1.0) by per-channel peak so distinct HDR factors don't clip to 255.
        bcf_arr = np.asarray(bc_fac, dtype=np.float64)
        scf_arr = np.asarray(sh_fac, dtype=np.float64)
        ch_peak = np.maximum(1.0, np.maximum(bcf_arr, scf_arr))
        bcf_f32 = (bcf_arr / ch_peak).astype(np.float32)
        scf_f32 = (scf_arr / ch_peak).astype(np.float32)
        b_lin = _srgb_to_linear(b_256 / 255.0)
        s_lin = _srgb_to_linear(s_256 / 255.0)
        b_eff = _linear_to_srgb(b_lin * bcf_f32[None, None, :]) * 255.0
        s_eff = _linear_to_srgb(s_lin * scf_f32[None, None, :]) * 255.0
        # Evaluate shade black-crush against actual unnormalized shade factor so HDR baseColorFactor doesn't dim shade lum
        s_lum_eff = s_eff if np.all(ch_peak <= 1.0) else (_linear_to_srgb(s_lin * scf_arr.astype(np.float32)[None, None, :]) * 255.0)

        b_cm = bc_cov if int(np.sum(bc_cov)) >= 64 else np.ones((grid_res, grid_res), dtype=bool)
        s_cm = sh_cov if int(np.sum(sh_cov)) >= 64 else np.ones((grid_res, grid_res), dtype=bool)
        if same_uv:
            diff_l1 = float(np.mean(np.abs(b_eff[b_cm] - s_eff[b_cm])))
            sh_lum = float(np.mean(0.2126 * s_lum_eff[b_cm, 0] + 0.7152 * s_lum_eff[b_cm, 1] + 0.0722 * s_lum_eff[b_cm, 2]))
        else:
            diff_l1 = float(np.mean(np.abs(np.mean(b_eff[b_cm], axis=0) - np.mean(s_eff[s_cm], axis=0))))
            sh_lum = float(np.mean(0.2126 * s_lum_eff[s_cm, 0] + 0.7152 * s_lum_eff[s_cm, 1] + 0.0722 * s_lum_eff[s_cm, 2]))

        shade_reports.append({
            "base": bc_meta["name"],
            "shade": sh_meta["name"],
            "mean_l1_diff": round(diff_l1, 2),
            "shade_lum_mean": round(sh_lum, 1),
        })
        if diff_l1 < 1.5:
            warnings_list.append(
                f"Shade [{sh_meta['name']}] vs BaseColor [{bc_meta['name']}]: nearly identical (L1 diff={diff_l1:.2f} < 1.5 — "
                f"bake a hue-shifted cool shadow map or adjust shadeColorFactor instead of reusing identical BaseColor)"
            )
        if sh_lum < 8.0:
            warnings_list.append(
                f"Shade [{sh_meta['name']}]: crushed black shadow map (mean lum={sh_lum:.1f} < 8.0)"
            )
    return shade_reports, warnings_list


def audit_outline_masks(gltf, bin_data, model_dir, img_cache, outline_mask_checks, grid_res=256, resize_cache=None):
    """Warn if Hair_Cards or eye meshes carry enabled outlines without zero-masked outlineWidthMultiplyTexture."""
    warnings_list = []
    seen_checks = set()
    for rec in outline_mask_checks:
        om_geom = None
        if len(rec) >= 8:
            mname, role, mat_name, om_img, cov, outline_width_mode, outline_width_factor, om_geom = rec[:8]
        elif len(rec) >= 7:
            mname, role, mat_name, om_img, cov, outline_width_mode, outline_width_factor = rec[:7]
        elif len(rec) >= 6:
            mname, role, mat_name, om_img, cov, outline_width_mode = rec[:6]
            outline_width_factor = None
        else:
            mname, role, mat_name, om_img, cov = rec
            outline_width_mode = "worldCoordinates"
            outline_width_factor = None

        if outline_width_mode == "none":
            continue
        if outline_width_factor is not None and _safe_finite_float(outline_width_factor, 0.0) <= 0.0:
            continue
        if not (is_hair_card_mesh_name(mname) or role == "eye"):
            continue

        dedup_k = (mname, mat_name, om_img)
        if dedup_k in seen_checks:
            continue
        seen_checks.add(dedup_k)

        if om_img is None:
            warnings_list.append(
                f"OutlineMask missing on '{mname}' (mat '{mat_name}', outlineWidthMode='{outline_width_mode}'): "
                f"hair cards & eyes with enabled outlines should bind an outlineWidthMultiplyTexture with green=0 "
                f"(or set outlineWidthMode='none') to prevent harsh black halos"
            )
            continue

        if cov is None and om_geom is None:
            continue
        om_rgba, _, om_meta = load_glb_image_rgba(gltf, bin_data, om_img, model_dir, img_cache)
        if om_rgba is not None:
            om_g = om_rgba[..., 1].astype(np.float32) / 255.0
            oh, ow = om_g.shape[:2]
            if oh <= 0 or ow <= 0:
                continue
            # Sample OutlineMask at full resolution with nearest/strict-interior mapping (never BILINEAR)
            # so bright skin borders never bleed into compact dark eye/hair-card islands.
            sample_mask = None
            if om_geom is not None:
                uv_om, idx_om, om_ws, om_wt = om_geom
                hi_res = min(1024, max(int(grid_res), min(oh, ow)))
                strict_cov = rasterize_uv_triangles(
                    uv_om, idx_om, hi_res, wrap_s=om_ws, wrap_t=om_wt, strict_interior=True
                )
                if int(np.sum(strict_cov)) >= 8:
                    sample_mask = strict_cov
            if sample_mask is None:
                if cov is None or int(np.sum(cov)) == 0:
                    continue
                sample_mask = np.asarray(cov, dtype=bool)

            sh, sw = sample_mask.shape[:2]
            if oh >= sh and ow >= sw:
                if oh == sh and ow == sw:
                    cov_hi = sample_mask
                else:
                    ys = (np.arange(oh, dtype=np.int64) * sh) // oh
                    xs = (np.arange(ow, dtype=np.int64) * sw) // ow
                    cov_hi = sample_mask[ys[:, None], xs[None, :]]
                if int(np.sum(cov_hi)) < 8:
                    continue
                om_mean = float(np.mean(om_g[cov_hi]))
            else:
                if int(np.sum(sample_mask)) < 8:
                    continue
                ys = (np.arange(sh, dtype=np.int64) * oh) // sh
                xs = (np.arange(sw, dtype=np.int64) * ow) // sw
                om_nn = om_g[ys[:, None], xs[None, :]]
                om_mean = float(np.mean(om_nn[sample_mask]))

            if om_mean > 0.15:
                warnings_list.append(
                    f"OutlineMask [{om_meta['name']}] on '{mname}': mean={om_mean:.2f} > 0.15 "
                    f"(hair cards & eyes should have outlineMask=0 to prevent harsh black halos)"
                )
        elif om_meta.get("format_unsupported") == "ktx2":
            warnings_list.append(om_meta["warning"])
    return warnings_list
