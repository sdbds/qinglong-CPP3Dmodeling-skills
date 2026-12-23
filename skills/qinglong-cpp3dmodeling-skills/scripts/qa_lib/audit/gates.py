"""Stage 3-7 hard FAIL and WARN gate evaluation for VRM 1.0 / glTF 2.0 avatar audits."""

import math

from qa_lib.mesh_roles import (
    EMOTION_PRESETS,
    LEFT_DISTAL_FINGER_BONES,
    REQUIRED_CUSTOM_EXPRESSIONS,
    REQUIRED_PRESET_EXPRESSIONS,
)


def evaluate_gates(info, stage, is_vrm_ext=False, anatomy_mode="full", hair_style="layered"):
    failures = []
    warnings = []
    anatomy_mode = (anatomy_mode or "full").strip().lower()
    hair_style = (hair_style or "layered").strip().lower()

    def fail(msg):
        failures.append(msg)

    def warn(msg):
        warnings.append(msg)

    # --- Stage >= 3: Geometry, Topology & Full Base Anatomy ---
    if info["tris"] == 0:
        fail("Model contains 0 surface triangles (empty or non-surface scene cannot pass Stage 3+)")
    elif info["tris"] > 150000:
        fail(f"Polycount exceeds hard ceiling: {info['tris']:,} tris (max 150,000; target 60k-120k)")
    elif info["tris"] > 120000:
        warn(f"Polycount above ideal target: {info['tris']:,} tris (target 60k-120k)")
    elif info["tris"] < 15000 and stage >= 4:
        warn(f"Polycount unusually low for full avatar: {info['tris']:,} tris")

    if info["outline_tris"] > 0:
        fail(f"Static inverted-hull outline geometry forbidden: {info['outline_tris']:,} outline tris found (must be 0; use MToon shader outline)")

    if info["primitives"] > 36:
        fail(f"Draw calls / primitives exceed hard limit: {info['primitives']} (max 36; target <= 28)")
    elif info["primitives"] > 28:
        warn(f"Primitives above ideal target: {info['primitives']} (target <= 28)")

    if info["materials"] > 24:
        fail(f"Material count exceeds hard limit: {info['materials']} (max 24; target <= 16)")
    elif info["materials"] > 16:
        warn(f"Material count above ideal target: {info['materials']} (target <= 16)")

    if info["nonfinite_verts"] > 0:
        fail(f"Non-finite (NaN/Inf) vertex positions/normals: {info['nonfinite_verts']}")
    if info.get("nonfinite_uv_verts", 0) > 0:
        fail(f"Non-finite (NaN/Inf) TEXCOORD_0 values: {info['nonfinite_uv_verts']}")
    if info.get("color0_outline_mask_meshes"):
        fail(
            f"Forbidden COLOR_0 dark-mask values detected (never store outline width masks in COLOR_0; "
            f"use MToon outlineWidthMultiplyTexture!): {info['color0_outline_mask_meshes'][:6]}"
        )
    if info.get("color0_outline_mask_warnings"):
        warn(
            f"Dark/high-contrast COLOR_0 vertex colors detected on non-skin meshes (verify these are intentional vertex colors, not outline masks): "
            f"{info['color0_outline_mask_warnings'][:6]}"
        )
    ns_max = info.get("neck_seam_max_mm")
    ns_p95 = info.get("neck_seam_p95_mm")
    if ns_max is not None and ns_p95 is not None:
        if ns_max > 1.5 or ns_p95 > 1.0:
            msg_ns = f"Face<->Body neck seam ring mismatch (max={ns_max:.2f} mm, p95={ns_p95:.2f} mm > 1.0 mm) — match neck ring vertex positions seamlessly!"
            if stage >= 4:
                fail(msg_ns)
            else:
                warn(f"[Stage {stage} advisory] {msg_ns}")
        elif ns_max > 0.5:
            warn(f"Minor Face<->Body neck seam gap (max={ns_max:.2f} mm, p95={ns_p95:.2f} mm)")
    if info["degen_tris"] > 0:
        fail(f"Degenerate triangles found: {info['degen_tris']} (must be 0)")
    if info["zero_edges"] > 0:
        fail(f"Zero-length edges found: {info['zero_edges']} (must be 0)")
    if info["body_nonmanifold"] > 0:
        fail(f"Non-manifold edges on body mesh: {info['body_nonmanifold']} (must be 0)")
    if info["face_nonmanifold"] > 0:
        fail(f"Non-manifold edges on face mesh: {info['face_nonmanifold']} (must be 0)")
    if info["detached_trims"]:
        sample = info["detached_trims"][:6]
        fail(
            f"Detached/floating footwear trims or laces ({len(info['detached_trims'])} comps with min_dist>1.5mm or max_dist>5.5mm off shoe upper — "
            f"seat trims/panels/welts/lace ends flush onto the shoe surface!): {sample}"
        )
    if info.get("garment_cliff_spikes"):
        fail(
            f"Abrupt localized garment cliff-fin/stretch spikes detected (>45mm horizontal stretch across <8mm strip — "
            f"remove band-aid displacement hacks and reshape the garment smoothly!): {info['garment_cliff_spikes']}"
        )
    if info.get("invalid_mesh_weights"):
        fail(f"Invalid mesh.weights on morph-target meshes: {info['invalid_mesh_weights'][:10]}")
    def _fmt_mm(val):
        return f"{int(round(val))}" if abs(val - round(val)) < 0.05 else f"{val:.1f}"

    raw_h_sc = info.get("hair_head_scale")
    if isinstance(raw_h_sc, (int, float)) and not isinstance(raw_h_sc, bool) and math.isfinite(float(raw_h_sc)) and float(raw_h_sc) > 0.0:
        hair_scale = max(0.75, min(1.35, float(raw_h_sc)))
        jaw_scale = max(1.0, hair_scale)
    else:
        hair_scale = 1.0
        raw_hm = info.get("height_m")
        h_m_ref = float(raw_hm) if isinstance(raw_hm, (int, float)) and not isinstance(raw_hm, bool) and math.isfinite(float(raw_hm)) and float(raw_hm) > 0.0 else 1.60
        jaw_scale = max(1.0, min(1.35, h_m_ref / 1.60))

    jaw_pinch_thr = 5.0 * jaw_scale
    if info["face_jaw_pinch_mm"] > jaw_pinch_thr:
        fail(f"Face lower-cheek/jaw silhouette has concave gaunt pinch ({info['face_jaw_pinch_mm']:.2f} mm > {jaw_pinch_thr:.1f} mm) — smooth cheek-to-chin curve convexly!")
    oblique_hollow_mm = float(info.get("face_oblique_cheek_hollow_mm") or 0.0)
    oblique_warn_thr = 4.5 * jaw_scale
    oblique_fail_thr = 7.5 * jaw_scale
    if stage >= 3 and oblique_hollow_mm > oblique_fail_thr:
        fail(
            f"Face 3/4 high-angle oblique cheek silhouette has sunken hollow "
            f"({oblique_hollow_mm:.2f} mm > {oblique_fail_thr:.1f} mm) — restore convex malar-to-jaw 3D cheek fullness!"
        )
    elif stage >= 3 and oblique_hollow_mm > oblique_warn_thr:
        warn(
            f"Face 3/4 high-angle oblique cheek silhouette shows mild concavity "
            f"({oblique_hollow_mm:.2f} mm > {oblique_warn_thr:.1f} mm; advisory)"
        )
    expr_hollow_delta_mm = float(info.get("face_expr_cheek_hollow_delta_mm") or 0.0)
    expr_hollow_warn_thr = 2.5 * jaw_scale
    expr_hollow_fail_thr = 5.0 * jaw_scale
    if stage >= 6 and expr_hollow_delta_mm > expr_hollow_fail_thr:
        fail(
            f"Expression morph (EA_happy/EA_aa) caves cheek inward "
            f"(+{expr_hollow_delta_mm:.2f} mm > {expr_hollow_fail_thr:.1f} mm; smile/speech morph caves cheek inward!)"
        )
    elif stage >= 6 and expr_hollow_delta_mm > expr_hollow_warn_thr:
        warn(
            f"Expression morph (EA_happy/EA_aa) increases cheek concavity "
            f"(+{expr_hollow_delta_mm:.2f} mm > {expr_hollow_warn_thr:.1f} mm; verify smile/speech morph does not cave cheek inward)"
        )
    sp_max = info.get("face_cheek_split_max_deg", info.get("face_cheek_norm_max_deg", 0.0))
    sp_p95 = info.get("face_cheek_split_p95_deg", info.get("face_cheek_norm_p95_deg", 0.0))
    sp_edges = info.get("face_cheek_split_edges", info.get("face_cheek_crease_edges", 0))
    geom_dt_p95 = info.get("face_cheek_geom_dt_p95_deg", 0.0)
    kink_edges = info.get("face_cheek_kink_edges", 0)
    if stage >= 4 and (sp_p95 > 42.0 or (sp_max > 42.0 and sp_edges >= 3)):
        fail(f"Abrupt anterior cheek normal discontinuity (split_max={sp_max:.1f} deg, split_p95={sp_p95:.1f} deg, edges={sp_edges}) — causes jagged 90° side-light cheek shadow scars; apply C1-smooth stylized face normals!")
    elif stage >= 4 and kink_edges >= 4:
        fail(f"Extreme welded cheek geometric kink (dt>70 deg on {kink_edges} edges, geom_dt_p95={geom_dt_p95:.1f} deg) — smooth folded cheek geometry!")
    elif stage >= 4 and sp_p95 > 28.0:
        warn(f"Elevated anterior cheek split-normal jump (split_p95={sp_p95:.1f} deg, split_max={sp_max:.1f} deg) — verify smooth 90° side-light shading.")
    elif stage >= 4 and geom_dt_p95 > 55.0:
        warn(f"Elevated welded cheek geometric dihedral (geom_dt_p95={geom_dt_p95:.1f} deg > 55 deg with smooth normals) — verify low-poly cheek curvature.")

    is_short_hair = info.get("hair_span_y_m", 0.0) > 0.0 and info["hair_span_y_m"] < max(0.25, 0.22 * info.get("height_m", 1.6))
    volumetric_mode = (hair_style == "volumetric-cloud") or bool(info.get("hair_has_volume_core", False))
    outer_comps = info.get("hair_outer_comp_count", info.get("hair_comp_count", 0))
    has_volumetric_core = volumetric_mode and outer_comps >= 8
    clean_canopy_exempt = (
        not info.get("hair_dyn_uv_degenerate", False)
        and (
            bool(info.get("hair_max_comp_is_clean_canopy", False))
            or has_volumetric_core
            or (is_short_hair and outer_comps >= 6)
        )
    )
    vol_low_comp_warned = False
    if (
        info.get("hair_dyn_total_tris", 0) >= 2000
        and info.get("hair_dyn_max_comp_frac", 0.0) > 0.60
        and (outer_comps < 18 or info.get("hair_dyn_uv_degenerate", False))
        and not clean_canopy_exempt
    ):
        fail(
            f"Hair_Dynamic appears voxel-remeshed/melted into a single solid blob "
            f"(largest component = {info['hair_dyn_max_comp_frac'] * 100.0:.1f}% of tris, "
            f"components={info['hair_comp_count']}, outer_ribbons={outer_comps}, degenerate_uv={info.get('hair_dyn_uv_degenerate', False)}) — "
            f"pair volumetric cores with >=8 discrete layered outer ribbons (or pass --hair-style volumetric-cloud with >=8 outer ribbons for fluffy cloud manes)!"
        )
    elif volumetric_mode and info.get("hair_dyn_total_tris", 0) > 0 and outer_comps < 8:
        warn(
            f"Volumetric hair core has only {outer_comps} outer ribbon components (recommend >=8 layered bangs/tips for crisp anime silhouette breakup)"
        )
        vol_low_comp_warned = True
    eff_comps = outer_comps if volumetric_mode else info["hair_comp_count"]
    if eff_comps > 0:
        min_comps = 8 if has_volumetric_core else (6 if is_short_hair else 10)
        if (eff_comps < min_comps and not vol_low_comp_warned) or (not is_short_hair and info["hair_tip_std_mm"] is not None and info["hair_tip_std_mm"] < 10.0):
            warn(f"Hair_Dynamic may look uniform/chunky (components={eff_comps}, tip_Y_std={info['hair_tip_std_mm']} mm) — verify layered stepping & silhouette breakup")
        elif eff_comps > 60:
            warn(f"Hair_Dynamic has many small strips (components={eff_comps}) — prefer 24-55 broad sculpted macro-volumes + 6-12 accent wisps instead of chaotic micro-strip pileups!")
    if info.get("hair_oversized_mesh_warnings"):
        warn(
            f"Hair_Dynamic mesh(es) exceeded 120,000-vertex geometric audit cap and skipped canopy/bloat/root checks: "
            f"{info['hair_oversized_mesh_warnings'][:6]}"
        )
    if info.get("hair_blunt_exposed_roots", 0) >= 8:
        fail(
            f"Hair_Dynamic has {info['hair_blunt_exposed_roots']} blunt exposed lock roots protruding >=6mm outside/above Hair_Base "
            f"(converge hair roots smoothly into the crown whorl inside Hair_Base instead of flat-cutting top/side root stubs!)"
        )
    elif info.get("hair_blunt_exposed_roots", 0) >= 4:
        warn(f"Hair_Dynamic has {info['hair_blunt_exposed_roots']} exposed blunt lock roots outside Hair_Base — seat roots smoothly into the crown whorl.")
    if info.get("hair_blunt_tip_count", 0) >= 1:
        warn(
            f"Hair_Dynamic has {info['hair_blunt_tip_count']} blunt flat-bottom hanging strand(s) "
            f"(max distal tip span={info.get('hair_blunt_tip_max_mm', 0.0):.1f} mm) — check StrandBuildSpec::widthTipMm / ClumpTierSpec::widthTipMm "
            f"(keep 1.5-4.0 mm for tapered wispy anime locks unless an intentional blunt hime-cut!)"
        )
    bloat_total = info.get("hair_bloated_strand_count", 0)
    bloat_canopy = info.get("hair_bloated_canopy_count", 0)
    bloat_strand_only = max(0, bloat_total - bloat_canopy)
    bloat_max = info.get("hair_bloated_max_thick_mm", 0.0)
    bloat_canopy_max = info.get("hair_bloated_canopy_max_mm", 0.0)
    has_non_core_metrics = ("hair_bloated_non_core_count" in info) or ("hair_bloated_non_core_canopy_count" in info)
    bloat_non_core_canopy = info.get("hair_bloated_non_core_canopy_count", 0)
    bloat_non_core_canopy_max = info.get("hair_bloated_non_core_canopy_max_mm", 0.0)
    bloat_non_core = info.get("hair_bloated_non_core_count", bloat_non_core_canopy if has_non_core_metrics else bloat_total)
    bloat_non_core_max = info.get("hair_bloated_non_core_max_mm", bloat_non_core_canopy_max if has_non_core_metrics else bloat_max)
    bloat_non_core_strand_only = max(0, bloat_non_core - bloat_non_core_canopy)
    bloat_fail_mm = 58.0 * hair_scale
    canopy_warn_mm = 36.0 * hair_scale
    strand_warn_mm = 44.0 * hair_scale
    banana_w_mm = 68.0 * hair_scale
    banana_t_mm = 14.5 * hair_scale
    if not has_volumetric_core:
        can_max_disp = bloat_canopy_max if bloat_canopy_max > 0.0 else bloat_max
        if bloat_total >= 5 and bloat_max >= bloat_fail_mm:
            if bloat_canopy > 0 and bloat_strand_only == 0:
                fail(
                    f"Hair_Dynamic/Hair_Inner has {bloat_canopy} severely bloated canopy wall(s) "
                    f"(max canopy wall thickness={can_max_disp:.1f} mm >= {_fmt_mm(bloat_fail_mm)} mm) — "
                    f"keep canopy shell thickness sleek (~8-20 mm), NOT 6-10 cm bloated shells!"
                )
            elif bloat_canopy > 0 and bloat_strand_only > 0:
                fail(
                    f"Hair_Dynamic/Hair_Inner has {bloat_canopy} overly thick canopy wall(s) "
                    f"(max={can_max_disp:.1f} mm) and {bloat_strand_only} severely bloated sausage/tube strand(s) "
                    f"(overall max={bloat_max:.1f} mm >= {_fmt_mm(bloat_fail_mm)} mm) — "
                    f"sculpt anime locks as sleek layered ribbons (thickMidMm ~ 8-28 mm), NOT 6-10 cm bloated logs!"
                )
            else:
                fail(
                    f"Hair_Dynamic/Hair_Inner has {bloat_strand_only} severely bloated sausage/tube strand(s) "
                    f"(max cross-section thickness={bloat_max:.1f} mm >= {_fmt_mm(bloat_fail_mm)} mm) — "
                    f"sculpt anime locks as sleek layered ribbons (thickMidMm ~ 8-28 mm), NOT 6-10 cm bloated logs!"
                )
        elif bloat_total >= 1:
            if bloat_canopy > 0 and bloat_strand_only == 0:
                warn(
                    f"Hair_Dynamic/Hair_Inner has {bloat_canopy} overly thick canopy wall(s) "
                    f"(max canopy wall thickness={bloat_canopy_max:.1f} mm >= {_fmt_mm(canopy_warn_mm)} mm) — "
                    f"keep canopy shell thickness sleek (~8-20 mm) for clean anime hair silhouettes."
                )
            elif bloat_canopy > 0 and bloat_strand_only > 0:
                warn(
                    f"Hair_Dynamic/Hair_Inner has {bloat_canopy} overly thick canopy wall(s) (max={bloat_canopy_max:.1f} mm >= {_fmt_mm(canopy_warn_mm)} mm) "
                    f"and {bloat_strand_only} thick tube-like strand(s) (max={bloat_max:.1f} mm >= {_fmt_mm(strand_warn_mm)} mm) — "
                    f"keep thickMidMm slender relative to widthMidMm for clean anime ribbon silhouettes."
                )
            else:
                warn(
                    f"Hair_Dynamic/Hair_Inner has {bloat_strand_only} overly thick tube-like strand(s) "
                    f"(max cross-section thickness={bloat_max:.1f} mm >= {_fmt_mm(strand_warn_mm)} mm) — "
                    f"keep thickMidMm slender relative to widthMidMm for clean anime ribbon silhouettes."
                )
    elif has_non_core_metrics:
        # Under --hair-style volumetric-cloud with NO dedicated Hair_Core/Hair_Cloud mesh, the main canopy IS the
        # volumetric cloud core (exempt canopy bloat, still audit bloated non-core strands). When a dedicated
        # Hair_Core/Hair_Cloud mesh exists (hair_has_volume_core=True), audit BOTH non-core canopies and strands!
        exempt_cloud_canopy = (hair_style == "volumetric-cloud") and (not info.get("hair_has_volume_core", False))
        nc_canopy = 0 if exempt_cloud_canopy else bloat_non_core_canopy
        nc_strand = bloat_non_core_strand_only
        nc_total = nc_strand if exempt_cloud_canopy else max(bloat_non_core, nc_canopy + nc_strand)
        nc_str_max = info.get("hair_bloated_non_core_strand_max_mm")
        if exempt_cloud_canopy:
            nc_max = float(nc_str_max) if (nc_str_max is not None and nc_str_max > 0.0) else bloat_non_core_max
        else:
            nc_max = max(bloat_non_core_max, bloat_non_core_canopy_max)
        nc_can_max_disp = bloat_non_core_canopy_max if bloat_non_core_canopy_max > 0.0 else nc_max
        nc_str_max_disp = float(nc_str_max) if (nc_str_max is not None and nc_str_max > 0.0) else nc_max
        if nc_total >= 5 and nc_max >= bloat_fail_mm:
            if nc_canopy > 0 and nc_strand == 0:
                fail(
                    f"Hair_Dynamic/Hair_Inner has {nc_canopy} severely bloated non-core canopy wall(s) "
                    f"(max canopy wall thickness={nc_can_max_disp:.1f} mm >= {_fmt_mm(bloat_fail_mm)} mm) — "
                    f"volumetric-core exemption applies only to the Hair_Core/Hair_Cloud mesh, keep outer canopy shells sleek (~8-20 mm)!"
                )
            elif nc_canopy > 0 and nc_strand > 0:
                fail(
                    f"Hair_Dynamic/Hair_Inner has {nc_canopy} overly thick non-core canopy wall(s) "
                    f"(max={nc_can_max_disp:.1f} mm) and {nc_strand} severely bloated non-core sausage/tube strand(s) "
                    f"(overall max={nc_max:.1f} mm >= {_fmt_mm(bloat_fail_mm)} mm) — "
                    f"volumetric-core exemption applies only to the core mesh, NOT unrelated 6-10 cm bloated shells/logs!"
                )
            else:
                fail(
                    f"Hair_Dynamic/Hair_Inner has {nc_strand} severely bloated non-core sausage/tube strand(s) "
                    f"(max cross-section thickness={nc_max:.1f} mm >= {_fmt_mm(bloat_fail_mm)} mm) — "
                    f"volumetric-core exemption applies only to the core/canopy mesh, NOT unrelated 6-10 cm bloated logs!"
                )
        elif nc_total >= 1:
            if nc_canopy > 0 and nc_strand == 0:
                warn(
                    f"Hair_Dynamic/Hair_Inner has {nc_canopy} overly thick non-core canopy wall(s) "
                    f"(max canopy wall thickness={nc_can_max_disp:.1f} mm >= {_fmt_mm(canopy_warn_mm)} mm) — "
                    f"keep non-core outer canopy shell thickness sleek (~8-20 mm) for clean anime hair silhouettes."
                )
            elif nc_canopy > 0 and nc_strand > 0:
                warn(
                    f"Hair_Dynamic/Hair_Inner has {nc_canopy} overly thick non-core canopy wall(s) (max={nc_can_max_disp:.1f} mm >= {_fmt_mm(canopy_warn_mm)} mm) "
                    f"and {nc_strand} overly thick non-core tube-like strand(s) (max={nc_str_max_disp:.1f} mm >= {_fmt_mm(strand_warn_mm)} mm) — "
                    f"keep outer canopy walls and ribbon thickMidMm slender relative to widthMidMm."
                )
            else:
                warn(
                    f"Hair_Dynamic/Hair_Inner has {nc_strand} overly thick non-core tube-like strand(s) "
                    f"(max cross-section thickness={nc_max:.1f} mm >= {_fmt_mm(strand_warn_mm)} mm) — "
                    f"keep outer ribbon thickMidMm slender relative to widthMidMm."
                )
    if info.get("hair_wide_banana_count", 0) >= 4:
        fail(
            f"Hair_Dynamic/Hair_Inner has {info['hair_wide_banana_count']} wide separated banana/paddle plank strands "
            f"(max width={info.get('hair_wide_banana_max_w_mm', 0.0):.1f} mm >= {_fmt_mm(banana_w_mm)} mm, "
            f"max thick={info.get('hair_wide_banana_max_t_mm', 0.0):.1f} mm >= {_fmt_mm(banana_t_mm)} mm) — "
            f"replace thick separated 70-90 mm octopus/banana logs with a continuous `hair_template::addFlowMacroCanopy()` canopy "
            f"paired with surface-coupled `addCoupledClumpTier()` locks (widthMidMm=24-40 mm, thickMidMm=7-12 mm)!"
        )
    elif info.get("hair_wide_banana_count", 0) >= 1:
        warn(
            f"Hair_Dynamic/Hair_Inner has {info['hair_wide_banana_count']} wide paddle-like hair strand(s) "
            f"(max width={info.get('hair_wide_banana_max_w_mm', 0.0):.1f} mm, thick={info.get('hair_wide_banana_max_t_mm', 0.0):.1f} mm) — "
            f"prefer continuous `addFlowMacroCanopy()` + surface-coupled `addCoupledClumpTier()` ribbons over thick 70+ mm individual planks."
        )

    # Dynamic eye gaze (±30 deg yaw / ±20 deg pitch) & blink envelope clearance gates
    egc = info.get("eye_gaze_clearance") or {}
    sh_clr = egc.get("min_shadow_clear_mm")
    if sh_clr is not None:
        if sh_clr < -0.05:
            fail(
                f"Eye_Shadow penetrated by rotating Eye/Cornea under gaze sweep: min_clear={sh_clr:.3f} mm at {egc.get('worst_shadow_pose')} "
                f"(seat Eye_Shadow on concentric maxCorneaRadiusMm + clearMm envelope in eye_template.hpp!)"
            )
        elif sh_clr < 0.05:
            warn(f"Tight Eye_Shadow gaze clearance: min_clear={sh_clr:.3f} mm at {egc.get('worst_shadow_pose')} (recommend >= 0.08 mm)")
    lid_clr = egc.get("min_lid_clear_mm")
    if lid_clr is not None:
        if lid_clr < -0.05:
            fail(
                f"Face eyelid penetrated by rotating Eye/Cornea under gaze sweep: min_clear={lid_clr:.3f} mm at {egc.get('worst_lid_pose')} "
                f"(keep eyelid rim >= maxCorneaRadiusMm + 0.20 mm!)"
            )
        elif lid_clr < 0.05:
            warn(f"Tight Face eyelid gaze clearance: min_clear={lid_clr:.3f} mm at {egc.get('worst_lid_pose')}")
    blink_clr = egc.get("min_blink_clear_mm")
    if stage >= 6 and blink_clr is not None:
        if blink_clr < -0.05:
            fail(
                f"EA_blink eyelid pokes inside Eye/Cornea surface: min_clear={blink_clr:.3f} mm at {egc.get('worst_blink_label')} "
                f"(arc blink lid vertices outside maxCorneaRadiusMm + 0.35 mm!)"
            )
        elif blink_clr < 0.05:
            warn(f"Tight EA_blink cornea clearance: min_clear={blink_clr:.3f} mm at {egc.get('worst_blink_label')}")

    ap_rad_ratio = egc.get("eye_aperture_radius_ratio")
    if egc.get("eye_full_sphere") and ap_rad_ratio is not None and ap_rad_ratio > 0.78:
        warn(
            f"Eye aperture wraps > 78% of eyeball sphere radius (ratio={ap_rad_ratio:.2f}, bug-eye bulge risk) "
            f"— enable HeadParams::useLensEyeball = true with larger curvature radius!"
        )

    l_min = info.get("lash_face_min_mm")
    l_med = info.get("lash_face_median_mm")
    if l_min is not None and l_med is not None and (l_med > 2.4 or l_min > 1.6):
        warn(
            f"Brows_Lashes appear floating forward off eyelid skin (min={l_min:.2f} mm, median={l_med:.2f} mm) "
            f"— use eye_template::makeOrbitalSurfaceProjector() instead of manual Z-lift!"
        )

    s_scale = min(1.0, max(0.5, float(info.get("height_m") or 1.60)) / 1.60)
    proj_fail_mm = 20.0 * s_scale
    proj_gap_mm = 22.0 * s_scale
    gap_warn_mm = 8.0 * s_scale
    b_proj = info.get("body_bust_proj_mm")
    b_r95 = info.get("body_bust_l70_r_p95")
    b_rmax = info.get("body_bust_l70_r_max")
    b_f85 = info.get("body_bust_l85_fill")
    b_sgap = info.get("body_bust_sternum_gap_mm")
    if b_proj is not None and b_proj >= proj_fail_mm and b_r95 is not None and b_rmax is not None and b_f85 is not None:
        if (b_r95 > 1.13 and b_rmax > 1.26) or (b_f85 > 0.865 and b_r95 > 1.11):
            bust_msg = (
                f"Body chest dome has boxy/rectangular corner lump (proj={b_proj:.1f} mm, L70 r_p95={b_r95:.3f}, "
                f"r_max={b_rmax:.3f}, L85 hull/box={b_f85:.3f}; smooth circle ~1.00 / 0.785) — "
                f"use topology_kit::carveSymmetricChestHoles() + insetChestLoops(m, hole, BustParams)!"
            )
            if anatomy_mode == "culled":
                warn(f"[culled anatomy advisory] {bust_msg}")
            else:
                fail(bust_msg)
        elif b_r95 > 1.09 or b_f85 > 0.845:
            warn(
                f"Body chest dome slightly squared (proj={b_proj:.1f} mm, L70 r_p95={b_r95:.3f}, "
                f"r_max={b_rmax:.3f}, L85 hull/box={b_f85:.3f}) — verify circular teardrop silhouette in front/3/4/side views."
            )
        if b_proj >= proj_gap_mm and b_sgap is not None and b_sgap < gap_warn_mm:
            warn(
                f"Body chest domes collide near X=0 sternum midline (L70 gap={b_sgap:.1f} mm < {gap_warn_mm:.1f} mm) "
                f"— leave sternumGapCols >= 1 via topology_kit::carveSymmetricChestHoles()!"
            )

    # Grounding & underlying base body checks (for full-body or stage >= 4)
    if stage >= 4 or info["height_m"] > 1.0:
        ymin = info["global_min"][1]
        if abs(ymin) > 0.02:
            g_msg = f"Model not grounded near Y=0.000 (min Y = {ymin:.4f} m, tolerance ±0.020 m)"
            if stage >= 4:
                fail(g_msg)
            else:
                warn(f"[Stage {stage} advisory] {g_msg}")
        if not info["has_body_mesh"] or info["body_min"] is None:
            fail("No recognizable base Body mesh found (base Body mesh required)")
        elif anatomy_mode != "culled":
            bmin, bmax = info["body_min"], info["body_max"]
            if bmin[1] > max(0.06, 0.05 * info["height_m"]):
                fail(f"Incomplete base body: lowest skin vertex is Y={bmin[1] * 100:.1f} cm above floor (missing complete feet inside shoes — or pass --anatomy-mode culled for non-removable footwear!)")
            body_w = bmax[0] - bmin[0]
            full_w = info["width_m"]

            has_hand_rig = ("leftHand" in info["human_bones"]) and ("rightHand" in info["human_bones"])
            if stage >= 5 and has_hand_rig and info["skinned_verts"] > 0:
                if info["left_hand_verts"] == 0 or info["right_hand_verts"] == 0:
                    fail(
                        f"Incomplete bare hands on body mesh: skinned verts on leftHand/rightHand = "
                        f"({info['left_hand_verts']}, {info['right_hand_verts']})"
                    )
                elif any(b in info["human_bones"] for b in LEFT_DISTAL_FINGER_BONES):
                    l_chains = len(info.get("left_finger_chains", []))
                    r_chains = len(info.get("right_finger_chains", []))
                    if info["left_distal_verts"] == 0 or info["right_distal_verts"] == 0 or l_chains < 4 or r_chains < 4:
                        fail(
                            f"Incomplete bare 5-finger distal coverage on body mesh: distal finger verts L/R = "
                            f"({info['left_distal_verts']}, {info['right_distal_verts']}), "
                            f"skinned finger chains L/R = ({l_chains}/5, {r_chains}/5; min 4/5)"
                        )
                    elif l_chains < 5 or r_chains < 5:
                        warn(
                            f"Partial bare 5-finger distal coverage on body mesh: skinned finger chains L/R = "
                            f"({l_chains}/5, {r_chains}/5; expected 5/5)"
                        )
            else:
                h_m = info["height_m"]
                if h_m > 0.45 and full_w > 0.35 * h_m and body_w < 0.30 * h_m:
                    fail(f"Incomplete bare arms/hands on body mesh: body X span={body_w:.3f} m < 30% of height ({h_m:.3f} m)")
                elif h_m > 0.45 and full_w > 0.50 * h_m and (full_w - body_w) > max(0.08, 0.06 * h_m):
                    warn(
                        f"Garments/accessories extend beyond bare body span (body={body_w:.3f} m vs full={full_w:.3f} m) — "
                        f"normal for wide sleeves/capes/wings/twintails; ensure full 5-finger bare hands exist inside gloves"
                    )
            if info["body_mesh_count"] > 2:
                warn(f"Base body split across {info['body_mesh_count']} separate meshes (prefer 1 continuous watertight Body mesh)")

    vrm_required = is_vrm_ext or bool(info.get("has_vrm1"))

    # --- Stage >= 4: Semantic UVs, Textures & De-Lit MToon + PBR ---
    if stage >= 4:
        if info["oversized_imgs"]:
            fail(f"Oversized textures (>2048px): {info['oversized_imgs']}")
        if info["est_bc7_mib"] > 45.0:
            fail(f"Estimated BC7+mip VRAM exceeds hard limit: {info['est_bc7_mib']:.2f} MiB (max 45 MiB; target <= 35 MiB)")
        elif info["est_bc7_mib"] > 35.0:
            warn(f"Estimated BC7+mip VRAM above target: {info['est_bc7_mib']:.2f} MiB (target <= 35 MiB)")
        if info["cross_atlas_meshes"]:
            fail(f"Meshes fragmented across >=3 baseColor atlases: {info['cross_atlas_meshes']}")
        if info.get("uv_zero_area_meshes"):
            severe_uv = [x for x in info["uv_zero_area_meshes"] if x[1] >= 25.0]
            if severe_uv:
                fail(f"Severe zero-area UV triangles (>=25% collapsed UVs): {severe_uv[:6]}")
            else:
                warn(f"Zero-area UV triangles (>5%) on meshes: {info['uv_zero_area_meshes'][:6]}")
        if info.get("uv_oob_meshes"):
            warn(f"UV coordinates out of [0,1] on CLAMP_TO_EDGE materials (may cause edge streak artifacts): {info['uv_oob_meshes'][:6]}")
        if info.get("low_fill_uv_atlases"):
            warn(f"Low UV atlas fill (<55%) on multi-mesh atlases (target >=75%): {info['low_fill_uv_atlases'][:6]}")
        if info.get("flat_normal_imgs"):
            warn(f"Flat neutral tangent-space Normal map(s) (>99.5% neutral 128,128,255 — bake fabric micro-weave, stitch grooves & seam relief): {info['flat_normal_imgs'][:6]}")
        if info.get("identical_shade_mats"):
            warn(f"MToon shadeMultiplyTexture nearly identical to baseColorTexture (bake hue-shifted shadow map; run check_textures.py): {info['identical_shade_mats'][:6]}")
        if info["missing_tangents_on_normalmap"] > 0:
            fail(f"{info['missing_tangents_on_normalmap']} normal-mapped primitives are missing TANGENT attribute")
        if info.get("invalid_mtoon_mats"):
            fail(f"Invalid VRMC_materials_mtoon extension (missing specVersion='1.0' or empty object): {info['invalid_mtoon_mats'][:6]}")
        if vrm_required and info["mtoon_materials"] == 0:
            fail("VRM 1.0 deliverable has 0 valid VRMC_materials_mtoon materials")
        elif vrm_required and info.get("non_mtoon_vrm_mats"):
            fail(f"VRM 1.0 deliverable has non-MToon materials (every material must include VRMC_materials_mtoon): {info['non_mtoon_vrm_mats'][:6]}")
        if info["unlit_only_materials"] > 0:
            fail(
                f"Pure unlit-only shading detected ({info['unlit_only_materials']} KHR_materials_unlit mats without VRMC_materials_mtoon: "
                f"{info['unlit_only_mat_names'][:6]}) — baked unlit lighting is forbidden"
            )
        if info["pbr_orm_materials"] == 0:
            warn("No metallicRoughnessTexture (ORM) found on materials; PBR channel support may be incomplete")
        if info["normal_mapped_materials"] == 0:
            warn("No normalTexture found on materials; micro-detail relief should use tangent-space normal maps")
        if info["flat_basecolor_imgs"]:
            warn(f"Suspiciously small/flat >=1K BaseColor PNGs (<90 KB — ensure bake.cu samples views/*.png & paints anime eye/cloth/hair details): {info['flat_basecolor_imgs']}")
        if info["harsh_skin_outlines"]:
            fail(f"Harsh/unharmonized MToon outlines on skin/light cloth (use per-material hue-tinted thin outlines, never universal pure black): {info['harsh_skin_outlines']}")
        if info["dark_skin_outline_warnings"]:
            warn(f"Dark MToon outlines on dark-skinned materials: {info['dark_skin_outline_warnings']}")
        if info["broken_mask_alpha_mats"]:
            fail(f"alphaMode='MASK' material bound to opaque PNG/JPEG/WebP without alpha channel (feathered tips will NOT work!): {info['broken_mask_alpha_mats']}")
        if info["unused_hair_alpha_mats"]:
            warn(f"Hair material uses alphaMode='OPAQUE' despite RGBA BaseColor texture (switch Hair_Cards to alphaMode='MASK' for soft feathered wisps): {info['unused_hair_alpha_mats']}")
        if info.get("hair_cards_mat_warnings"):
            warn(
                f"L3 open Hair_Cards primitive material missing doubleSided=true or alphaMode='MASK'/'BLEND' "
                f"(Slots 5..6 require doubleSided + alphaMode MASK + outlineMask=0!): {info['hair_cards_mat_warnings'][:6]}"
            )
        if len(info["outlined_colors"]) >= 4:
            unique_cols = {c[1] for c in info["outlined_colors"]}
            if len(unique_cols) == 1:
                warn(f"All {len(info['outlined_colors'])} outlined materials share one identical outlineColorFactor {next(iter(unique_cols))} — tint outlines per material!")
        if info["height_m"] > 1.2 and info["shoe_len_m"] > info["height_m"] * 0.155:
            warn(f"Footwear/foot Z-length looks oversized: {info['shoe_len_m'] * 100:.1f} cm ({100 * info['shoe_len_m'] / info['height_m']:.1f}% of height; anime female target ~12.5-14.5%)")
        if info["mtoon_materials"] > 0 and "VRMC_materials_mtoon" not in info["extensions_used"]:
            fail("VRMC_materials_mtoon is used by materials but missing from top-level extensionsUsed")

    # --- Stage >= 5: 54-Bone Humanoid Rig, Skinning & SpringBones ---
    if stage >= 5:
        if info["skins"] == 0 or info["skinned_verts"] == 0:
            fail("No skins or skinned vertices (JOINTS_0/WEIGHTS_0 missing)")
        if info["weight_bad_verts"] > 0:
            fail(f"Invalid or unnormalized skinning weights on {info['weight_bad_verts']} vertices (sum must equal 1.0 ± 1e-3)")
        if info.get("oob_joint_verts", 0) > 0:
            fail(f"Out-of-range JOINTS_0/JOINTS_1 skin joint indices on {info['oob_joint_verts']} vertices (must be within skin.joints)")
        if info.get("uses_extended_collider") and "VRMC_springBone_extended_collider" not in (info.get("extensions_used") or []):
            fail("VRMC_springBone_extended_collider is used by colliders but missing from top-level extensionsUsed")
        if vrm_required:
            if not info["has_vrm1"]:
                fail("Missing VRMC_vrm extension (must export VRM 1.0)")
            else:
                if "VRMC_vrm" not in info["extensions_used"]:
                    fail("VRMC_vrm is missing from top-level extensionsUsed")
                if info["vrm1_spec_version"] != "1.0":
                    fail(f"VRMC_vrm specVersion is {info['vrm1_spec_version']!r}, expected '1.0'")
            if info["missing_human_bones"]:
                fail(f"Missing {len(info['missing_human_bones'])}/54 VRM 1.0 Humanoid bones: {info['missing_human_bones'][:10]}")
            if info["invalid_human_bone_nodes"]:
                fail(f"Invalid VRMC_vrm.humanoid.humanBones node indices: {info['invalid_human_bone_nodes'][:10]}")
            if info["duplicate_human_bone_nodes"]:
                fail(f"Duplicate node indices assigned across VRMC_vrm.humanoid.humanBones: {info['duplicate_human_bone_nodes'][:10]}")
            if info.get("nonuniform_humanoid_scale_nodes"):
                fail(
                    f"Non-uniform or non-positive scale on VRM 1.0 humanoid bone ancestor chain (violates VRMC_vrm-1.0 uniform scale rule; "
                    f"never use non-uniform EyeSocket_Scale parent!): {info['nonuniform_humanoid_scale_nodes'][:6]}"
                )
            if info["has_springbone"] and "VRMC_springBone" not in info["extensions_used"]:
                fail("VRMC_springBone extension is present but missing from top-level extensionsUsed")
            if info.get("invalid_springbone"):
                fail(f"Invalid VRMC_springBone 1.0 schema/references: {info['invalid_springbone'][:8]}")
            if info["spring_chains"] == 0:
                warn("VRMC_springBone has 0 spring chains (hair/skirts/ribbons should have secondary physics)")
            if info["spring_colliders"] == 0 and info["spring_chains"] > 0:
                fail("VRMC_springBone defines springs but 0 colliders (hair/cloth will clip through body)")

    # --- Stage >= 6: 26 EA_* Keys -> 32 VRM Expressions (14 preset + 18 custom) + Override Blocks ---
    if stage >= 6:
        if info["missing_26_ea_morphs"]:
            fail(f"Missing {len(info['missing_26_ea_morphs'])}/26 EA_* facial morph targets: {info['missing_26_ea_morphs'][:10]}")
        if vrm_required and info["has_vrm1"]:
            presets = info["preset_expressions"]
            customs = info["custom_expressions"]
            missing_p = sorted(REQUIRED_PRESET_EXPRESSIONS - set(presets.keys()))
            if missing_p:
                fail(f"Missing required VRM 1.0 preset expressions: {missing_p}")
            missing_c = sorted(REQUIRED_CUSTOM_EXPRESSIONS - set(customs.keys()))
            if missing_c:
                fail(f"Missing required VRM 1.0 custom part expressions: {missing_c[:10]}")
            if info["empty_expr_binds"]:
                fail(f"Required VRM 1.0 expressions have empty morphTargetBinds/materialBinds: {info['empty_expr_binds'][:10]}")
            if info["invalid_expr_binds"]:
                fail(f"Invalid VRM 1.0 expressions/binds: {info['invalid_expr_binds'][:10]}")
            if info["lookat_type"] != "bone":
                fail(f"VRMC_vrm.lookAt.type is {info['lookat_type']!r} (required 'bone' for spherical/lens eyeballs)")
            if info.get("invalid_lookat"):
                fail(f"Invalid VRMC_vrm.lookAt configuration: {info['invalid_lookat'][:8]}")
            bad_overrides = []
            for emo in EMOTION_PRESETS:
                if emo in presets and isinstance(presets[emo], dict):
                    ex = presets[emo]
                    if ex.get("overrideBlink") != "block" or ex.get("overrideLookAt") != "block" or ex.get("overrideMouth") != "block":
                        bad_overrides.append(f"preset.{emo}")
            for cname, ex in customs.items():
                if not isinstance(ex, dict):
                    continue
                if (cname.endswith("_eye") or cname.startswith("blink_smile")) and (ex.get("overrideBlink") != "block" or ex.get("overrideLookAt") != "block"):
                    bad_overrides.append(f"custom.{cname}")
                if cname.endswith("_mouth") and ex.get("overrideMouth") != "block":
                    bad_overrides.append(f"custom.{cname}")
            if bad_overrides:
                fail(f"Missing mandatory override*='block' on expressions: {bad_overrides[:10]}")

    # --- Stage >= 7: Release Metadata ---
    if stage >= 7 and vrm_required and info["has_vrm1"]:
        meta = info["meta"]
        if not isinstance(meta.get("name"), str) or not meta.get("name").strip():
            fail("VRMC_vrm.meta.name is empty")
        authors = meta.get("authors")
        if not isinstance(authors, list) or not any(isinstance(a, str) and a.strip() for a in authors):
            fail("VRMC_vrm.meta.authors is empty (required by VRM 1.0 spec)")
        if not isinstance(meta.get("licenseUrl"), str) or not meta.get("licenseUrl").strip():
            fail("VRMC_vrm.meta.licenseUrl is empty")

    return failures, warnings
