#!/usr/bin/env python3
"""
Automated Face Interior, Front-Bangs, Eye/Mouth & Profile Contour Gate.

Closes the critical blind spot of outer-silhouette checking (`check_silhouette.py`):
outer head silhouettes are dominated by the outer hair canopy, allowing rigid V-mask
cheeks, bald forehead windows, giant single-triangle bangs, misplaced/bloated eyes,
and buried side-profile faces to pass unnoticed.

This gate aligns Reference (`views/head_{front,left,right}.png`) and Model renders
using crop-independent **Crown-to-Chin Isotropic Alignment** (immune to shoulder/bust
crop differences & headwear crowns) and evaluates:
  1. Front View (`head_front`):
     - Exposed Face Aperture IoU (entire face opening inside hair + jaw frame)
     - Forehead & Bangs Zone IoU (catches giant single-dagger bangs & bald forehead gaps)
     - Lower Jaw & Cheek Skin Contour Error in mm (strips outer hair completely!)
     - Face Width-to-Height Aspect Drift
     - Eye-Band Feature Alignment & Textured Eye Contrast / Structural Correlation (NCC)
  2. Profile Views (`head_left`, `head_right`):
     - Exposed Profile Face Aperture IoU & Area Ratio (catches side hair burying eye/cheek)
     - Anterior Profile Curve Shape Error in mm (forehead -> nose tip -> lips -> chin)
     - Side-View Eye Z-Depth & Exposed Ear Visibility (works in both batch & single-view)

Works on BOTH Stage 3 clay/grayscale renders AND Stage 4-7 textured renders, across
ALL skin tones and hair colors (including dark skin with bright eyes, bald/buzzcut,
silver/white/blonde hair, headwear, and monochrome textured illustrations). Optionally
consumes exact 3D semantic masks from `verify_avatar.mjs --mode ortho` (`--masks-dir`).

Usage:
  python check_face_likeness.py --views-dir views --renders-dir build/qa/ortho \
      [--masks-dir build/qa/ortho/masks] --head-height-m 0.26 --out-dir build/qa/face_likeness
  python check_face_likeness.py --ref views/head_front.png --render build/qa/ortho/head_front.png \
      --view front --head-height-m 0.26 --out build/qa/face_likeness_front.png --json build/qa/face_front.json
"""

import argparse
import json
import math
import os
import struct
import sys
import zlib

try:
    from PIL import Image
except ImportError:
    Image = None

_PIL_DECOMPRESSION_BOMB_ERROR = getattr(Image, "DecompressionBombError", ()) if Image is not None else ()
_CLI_INPUT_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    struct.error,
    zlib.error,
    EOFError,
    SyntaxError,
    *(
        _PIL_DECOMPRESSION_BOMB_ERROR
        if isinstance(_PIL_DECOMPRESSION_BOMB_ERROR, tuple)
        else (_PIL_DECOMPRESSION_BOMB_ERROR,)
    ),
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from _common_cv import configure_utf8_stdio, sanitize_json_obj
from qa_lib.reports import diagnostic, report_outputs, report_path
from qa_lib.cv.face_align import (
    _build_profile_dict,
    _estimate_front_eye_y_c,
    _estimate_profile_eye_y_c,
    _filter_runs_1d,
    _has_painted_monochrome_iris,
    _ref_has_open_iris,
    _resample_front_aligned,
    _scan_sclera_flanked_iris,
    calc_iou,
    crown_chin_align_front,
    crown_chin_align_profile,
    measure_side_eye_depth_mm,
    save_eye_closeup_sheet,
    save_triptych_diff,
)
from qa_lib.cv.face_anchors import (
    CHIN_Y_DST,
    CROWN_Y_DST,
    HEAD_SPAN_PX,
    OUT_H,
    OUT_W,
    _W_LAB,
    _compute_min_dist_to_labs,
    _detect_eye_y_prior,
    _extract_view_anchors,
    _filter_sampled_skins,
    _find_crown_from_mask,
    _get_lab,
    _is_colored_semantic_mask,
    _map_anchors_to_coarse,
    _sample_patch_labs,
    build_ref_view_prior,
    load_head_calibration,
    coarse_normalize,
    compute_feat_map,
    estimate_skull_crown_y_c,
    evaluate_headwear_coverage,
    hex_to_lab,
    load_face_anchors,
    load_rgb_fg_holefilled,
    load_semantic_mask_aligned,
    load_traits_palette,
    map_norm_box_to_aligned,
    map_norm_box_to_coarse,
    map_norm_pt_to_aligned,
    map_norm_pt_to_coarse,
    parse_semantic_mask,
)
from qa_lib.cv.face_eval_front import evaluate_front
from qa_lib.cv.face_eval_profile import evaluate_profile
from qa_lib.cv.face_seg_front import segment_front_face
from qa_lib.cv.face_seg_profile import segment_profile_face


def main():
    configure_utf8_stdio()

    ap = argparse.ArgumentParser(description="Automated Face Interior, Front-Bangs & Profile Likeness Gate.")
    ap.add_argument("--ref", help="Single reference PNG path (head_front/left/right.png)")
    ap.add_argument("--render", help="Single model render PNG path")
    ap.add_argument("--mask", help="Optional semantic mask PNG for single-view mode")
    ap.add_argument("--front-ref", help="Optional front reference PNG to anchor skin/hair Lab in single-view profile mode")
    ap.add_argument("--front-render", help="Optional front render PNG to anchor skin/hair Lab in single-view profile mode")
    ap.add_argument("--view", choices=["front", "left", "right"], default="front")
    ap.add_argument("--views-dir", help="Directory with views/head_{front,left,right}.png")
    ap.add_argument("--renders-dir", help="Directory with rendered ortho head_{front,left,right}.png")
    ap.add_argument("--masks-dir", help="Optional directory with semantic mask head_{front,left,right}.png")
    ap.add_argument("--anchors", help="Optional JSON file with normalized [0..1] face/eye/chin/skin/hair anchors (or 'none' to disable auto-discovery)")
    ap.add_argument("--traits", help="Optional path to config/traits.json for skin/hair palette priors (or 'none' to disable auto-discovery)")
    ap.add_argument("--ref-skin-hex", help="Explicit reference skin hex override (#RRGGBB)")
    ap.add_argument("--ref-masks-dir", help="Optional directory with pre-verified reference face masks (head_{front,left,right}.png)")
    ap.add_argument("--ref-mask", help="Optional pre-verified reference face mask PNG for single-view mode")
    ap.add_argument("--head-height-m", type=float, default=0.26, help="Physical crown-to-chin head height in metres")
    ap.add_argument("--allow-clay", action="store_true", help="Skip textured eye/iris color & contrast checks on clay renders")
    ap.add_argument("--strict-pixel-gates", action="store_true", help="Restore legacy strict 2D-vs-3D eye/lash/iris/headwear pixel hard-FAIL thresholds")
    ap.add_argument("--out", help="Output diff triptych PNG (single mode)")
    ap.add_argument("--out-dir", help="Output directory for diff triptychs & face_likeness_report.json (batch mode)")
    ap.add_argument("--json", dest="json_out", help="Optional path to write JSON report (single-pair or batch mode)")
    args = ap.parse_args()
    batch = not (args.ref and args.render) and args.views_dir and args.renders_dir
    out_dir = (args.out_dir or os.path.join(args.renders_dir, "face_likeness")) if batch else None
    primary = os.path.join(out_dir, "face_likeness_report.json") if batch else None
    with report_outputs(primary, args.json_out,
                        inputs=(args.ref, args.render, args.anchors, args.traits)) as publish:
        _run(ap, args, out_dir, publish)


def _run(ap, args, out_dir, publish):

    if not math.isfinite(args.head_height_m) or args.head_height_m <= 0.0:
        print(f"ERROR: --head-height-m must be finite and > 0 (got {args.head_height_m})", file=sys.stderr)
        sys.exit(2)
    head_mm = args.head_height_m * 1000.0
    all_results = {}
    all_failures = []
    all_warnings = []

    def _resolve_opt_path(raw_val, default_candidate=None):
        if raw_val is not None:
            if raw_val.strip().lower() == "none":
                return None, False
            return raw_val, True
        if default_candidate and os.path.isfile(default_candidate):
            return default_candidate, False
        return None, False

    if args.views_dir:
        cfg_dir = os.path.join(os.path.dirname(os.path.abspath(args.views_dir)), "config")
        anchors_file, anchors_explicit = _resolve_opt_path(args.anchors, os.path.join(cfg_dir, "face_anchors.json"))
        traits_file, traits_explicit = _resolve_opt_path(args.traits, os.path.join(cfg_dir, "traits.json"))
    else:
        anchors_file, anchors_explicit = _resolve_opt_path(args.anchors)
        traits_file, traits_explicit = _resolve_opt_path(args.traits)

    if anchors_explicit and anchors_file and not os.path.isfile(anchors_file):
        print(f"ERROR: --anchors file not found: {report_path(anchors_file)}", file=sys.stderr)
        sys.exit(2)
    if traits_explicit and traits_file and not os.path.isfile(traits_file):
        print(f"ERROR: --traits file not found: {report_path(traits_file)}", file=sys.stderr)
        sys.exit(2)

    try:
        anchors_data = load_face_anchors(anchors_file) if anchors_file else None
        traits_data = load_traits_palette(traits_file) if traits_file else None
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: Invalid anchors/traits JSON input: {diagnostic(exc)}", file=sys.stderr)
        sys.exit(2)

    try:
        if args.ref and args.render:
            rr, rf, _ = load_rgb_fg_holefilled(args.ref)
            mr, mf, _ = load_rgb_fg_holefilled(args.render)
            m_mask = load_semantic_mask_aligned(args.mask, mr.shape[:2])
            ref_mp = args.ref_mask
            if not ref_mp and args.ref_masks_dir:
                cand_rm = os.path.join(args.ref_masks_dir, f"head_{args.view}.png")
                if os.path.isfile(cand_rm):
                    ref_mp = cand_rm
            r_mask = load_semantic_mask_aligned(ref_mp, rr.shape[:2]) if ref_mp else None
            view_key = f"head_{args.view}"
            ref_prior = build_ref_view_prior(view_key, anchors_data, traits_data, ref_skin_hex=args.ref_skin_hex)
            if args.view == "front":
                ref_d = crown_chin_align_front(rr, rf, mask_raw=r_mask, ref_prior=ref_prior)
                frame = load_head_calibration(args.render, view_key, args.mask) if m_mask is not None else None
                ren_d = crown_chin_align_front(mr, mf, mask_raw=m_mask, ref_d=ref_d, calibration=frame)
                st, fl = evaluate_front(
                    ref_d, ren_d, head_mm, out_diff=args.out, allow_clay=args.allow_clay,
                    strict_pixel_gates=args.strict_pixel_gates,
                )
                all_warnings.extend(st.pop("_warnings", []))
                all_results["head_front"] = st
                all_failures.extend(fl)
            else:
                ref_skin_lab = ref_hair_lab = ren_skin_lab = ren_hair_lab = None
                fr_d = None
                if args.front_ref and os.path.exists(args.front_ref):
                    frr, frf, _ = load_rgb_fg_holefilled(args.front_ref)
                    fr_prior = build_ref_view_prior("head_front", anchors_data, traits_data, ref_skin_hex=args.ref_skin_hex)
                    fr_mask = None
                    if args.ref_masks_dir:
                        crm = os.path.join(args.ref_masks_dir, "head_front.png")
                        if os.path.isfile(crm):
                            fr_mask = load_semantic_mask_aligned(crm, frr.shape[:2])
                    fr_d = crown_chin_align_front(frr, frf, mask_raw=fr_mask, ref_prior=fr_prior)
                    ref_skin_lab, ref_hair_lab = fr_d["skin_lab"], fr_d["hair_lab"]
                if args.front_render and os.path.exists(args.front_render):
                    fmr, fmf, _ = load_rgb_fg_holefilled(args.front_render)
                    fmp = None
                    if args.masks_dir:
                        cand_fm = os.path.join(args.masks_dir, "head_front.png")
                        if os.path.isfile(cand_fm):
                            fmp = cand_fm
                    if fmp is None and args.mask:
                        cand_fm = os.path.join(os.path.dirname(os.path.abspath(args.mask)), "head_front.png")
                        if os.path.isfile(cand_fm):
                            fmp = cand_fm
                    if fmp is None:
                        cand_fm = os.path.join(os.path.dirname(os.path.abspath(args.front_render)), "masks", "head_front.png")
                        if os.path.isfile(cand_fm):
                            fmp = cand_fm
                    fm_mask = load_semantic_mask_aligned(fmp, fmr.shape[:2]) if fmp else None
                    fm_cal = load_head_calibration(args.front_render, "head_front", fmp) if fm_mask is not None else None
                    fm_d = crown_chin_align_front(fmr, fmf, mask_raw=fm_mask, ref_d=fr_d, calibration=fm_cal)
                    ren_skin_lab, ren_hair_lab = fm_d["skin_lab"], fm_d["hair_lab"]

                fl_bool = args.view == "left"
                ref_d = crown_chin_align_profile(
                    rr, rf, facing_left=fl_bool, ref_skin_lab=ref_skin_lab, mask_raw=r_mask, ref_prior=ref_prior,
                )
                ren_d = crown_chin_align_profile(mr, mf, facing_left=fl_bool, ref_skin_lab=ren_skin_lab, mask_raw=m_mask, ref_d=ref_d)
                st, fl = evaluate_profile(
                    view_key, ref_d, ren_d, head_mm,
                    ref_skin_lab=ref_skin_lab, ref_hair_lab=ref_hair_lab,
                    ren_skin_lab=ren_skin_lab, ren_hair_lab=ren_hair_lab,
                    out_diff=args.out, allow_clay=args.allow_clay,
                    strict_pixel_gates=args.strict_pixel_gates,
                )
                all_warnings.extend(st.pop("_warnings", []))
                all_results[view_key] = st
                all_failures.extend(fl)
        elif args.views_dir and args.renders_dir:
            os.makedirs(out_dir, exist_ok=True)
            masks_dir = args.masks_dir
            if not masks_dir and os.path.isdir(os.path.join(args.renders_dir, "masks")):
                masks_dir = os.path.join(args.renders_dir, "masks")
            ref_masks_dir = args.ref_masks_dir

            prof_pairs = []

            fp_ref = os.path.join(args.views_dir, "head_front.png")
            fp_ren = os.path.join(args.renders_dir, "head_front.png")
            rr, rf, _ = load_rgb_fg_holefilled(fp_ref)
            mr, mf, _ = load_rgb_fg_holefilled(fp_ren)
            mp = os.path.join(masks_dir, "head_front.png") if masks_dir else None
            m_mask = load_semantic_mask_aligned(mp, mr.shape[:2])
            rmp = os.path.join(ref_masks_dir, "head_front.png") if ref_masks_dir else None
            r_mask = load_semantic_mask_aligned(rmp, rr.shape[:2]) if rmp else None
            front_prior = build_ref_view_prior("head_front", anchors_data, traits_data, ref_skin_hex=args.ref_skin_hex)
            ref_d = crown_chin_align_front(rr, rf, mask_raw=r_mask, ref_prior=front_prior)
            frame = load_head_calibration(fp_ren, "head_front", mp) if m_mask is not None else None
            ren_d = crown_chin_align_front(mr, mf, mask_raw=m_mask, ref_d=ref_d, calibration=frame)
            ref_skin_lab, ref_hair_lab = ref_d["skin_lab"], ref_d["hair_lab"]
            ren_skin_lab, ren_hair_lab = ren_d["skin_lab"], ren_d["hair_lab"]
            front_aligned = {}
            st, fl = evaluate_front(
                ref_d, ren_d, head_mm,
                out_diff=os.path.join(out_dir, "face_diff_head_front.png"),
                allow_clay=args.allow_clay,
                out_aligned=front_aligned,
                strict_pixel_gates=args.strict_pixel_gates,
            )
            front_pair = (front_aligned.get("ref", ref_d), front_aligned.get("ren", ren_d))
            all_warnings.extend(st.pop("_warnings", []))
            all_results["head_front"] = st
            all_failures.extend(fl)

            for side, facing_left in (("left", True), ("right", False)):
                vname = f"head_{side}"
                rp = os.path.join(args.views_dir, f"{vname}.png")
                mp_ren = os.path.join(args.renders_dir, f"{vname}.png")
                rr, rf, _ = load_rgb_fg_holefilled(rp)
                mr, mf, _ = load_rgb_fg_holefilled(mp_ren)
                mkp = os.path.join(masks_dir, f"{vname}.png") if masks_dir else None
                m_mask = load_semantic_mask_aligned(mkp, mr.shape[:2])
                rmp = os.path.join(ref_masks_dir, f"{vname}.png") if ref_masks_dir else None
                r_mask = load_semantic_mask_aligned(rmp, rr.shape[:2]) if rmp else None
                prof_prior = build_ref_view_prior(vname, anchors_data, traits_data, ref_skin_hex=args.ref_skin_hex)
                ref_d = crown_chin_align_profile(
                    rr, rf, facing_left=facing_left, ref_skin_lab=ref_skin_lab, mask_raw=r_mask, ref_prior=prof_prior,
                )
                ren_d = crown_chin_align_profile(mr, mf, facing_left=facing_left, ref_skin_lab=ren_skin_lab, mask_raw=m_mask, ref_d=ref_d)
                prof_aligned = {}
                st, fl = evaluate_profile(
                    vname, ref_d, ren_d, head_mm,
                    ref_skin_lab=ref_skin_lab, ref_hair_lab=ref_hair_lab,
                    ren_skin_lab=ren_skin_lab, ren_hair_lab=ren_hair_lab,
                    out_diff=os.path.join(out_dir, f"face_diff_{vname}.png"),
                    allow_clay=args.allow_clay,
                    out_aligned=prof_aligned,
                    strict_pixel_gates=args.strict_pixel_gates,
                )
                prof_pairs.append((prof_aligned.get("ref", ref_d), prof_aligned.get("ren", ren_d), facing_left))
                all_warnings.extend(st.pop("_warnings", []))
                all_results[vname] = st
                all_failures.extend(fl)

            save_eye_closeup_sheet(front_pair[0], front_pair[1], prof_pairs, os.path.join(out_dir, "eye_closeup_diff.png"))

        else:
            ap.error("Provide either (--ref & --render) or (--views-dir & --renders-dir)")
    except _CLI_INPUT_ERRORS as exc:
        print(f"ERROR: Failed to process face likeness inputs: {diagnostic(exc)}", file=sys.stderr)
        sys.exit(2)

    status = "PASS" if not all_failures else "FAIL"
    publish(sanitize_json_obj({
        "status": status,
        "anchors_file": report_path(anchors_file),
        "traits_file": report_path(traits_file),
        "warnings": all_warnings,
        "failures": all_failures,
        "views": all_results,
    }))

    def _fmt_opt(val, suffix="", fmt=None):
        if val is None:
            return "n/a"
        return f"{format(val, fmt) if fmt else val}{suffix}"

    print(f"=== FACE INTERIOR & PROFILE LIKENESS GATE [{status}] ===")
    if anchors_file or traits_file:
        print(f"  Priors: anchors={report_path(anchors_file) or 'none'}  traits={report_path(traits_file) or 'none'}")
    if "head_front" in all_results:
        s = all_results["head_front"]
        extra = (
            f"  eyeNCC={_fmt_opt(s.get('eye_feature_ncc'))}  eyeFeatIoU={_fmt_opt(s.get('eye_feat_iou'))}  "
            f"lashIoU={_fmt_opt(s.get('upper_lash_iou'))}  lashArea={_fmt_opt(s.get('upper_lash_area_ratio'), 'x')}  wingΔY={_fmt_opt(s.get('upper_lash_wing_dy_mm'), 'mm')}  "
            f"irisIoU={_fmt_opt(s.get('iris_iou'))}  irisΔE={_fmt_opt(s.get('iris_lab_de'))}  irisPatNCC={_fmt_opt(s.get('iris_pattern_ncc'))}  "
            f"vergence={_fmt_opt(s.get('iris_vergence_error'))}  clDrift={_fmt_opt(s.get('catchlight_drift_px'), 'px')}"
            if s["is_textured_render"] else "  (clay/mono)"
        )
        if s.get("clay_eye_area_ratio") is not None:
            extra += (
                f"  clayEyeArea={_fmt_opt(s.get('clay_eye_area_ratio'), 'x')}  "
                f"clayEyeΔY={_fmt_opt(s.get('clay_eye_y_shift_mm'), 'mm', '+.1f')}  "
                f"clayEyeSpan={_fmt_opt(s.get('clay_eye_x_span_ratio'), 'x')}"
            )
        print(
            f"  head_front   ApertureIoU={s['face_aperture_iou']:.3f}  BangsIoU={s['bangs_forehead_iou']:.3f}  "
            f"JawMean={s['jaw_cheek_mean_mm']:.1f}mm  JawP95={s['jaw_cheek_p95_mm']:.1f}mm  WidthRatio={s['jaw_width_ratio']:.3f}{extra}"
        )
    for side in ("head_left", "head_right"):
        if side in all_results:
            s = all_results[side]
            se = (
                f"  SideEye={_fmt_opt(s.get('side_eye_ren_mm'))}/{_fmt_opt(s.get('side_eye_ref_mm'))}mm({_fmt_opt(s.get('side_eye_depth_ratio'), 'x')})"
                if s.get("side_eye_depth_ratio") is not None else ""
            )
            if s.get("side_eye_shape_iou") is not None:
                se += (
                    f"  SideEyeIoU={_fmt_opt(s.get('side_eye_shape_iou'))}  "
                    f"SideEyeNCC={_fmt_opt(s.get('side_eye_ncc'))}  "
                    f"SideLash={_fmt_opt(s.get('side_lash_dark_ratio'), 'x')}"
                )
            print(
                f"  {side:<12} ProfileIoU={s['profile_aperture_iou']:.3f}  AreaRatio={s['exposed_area_ratio']:.2f}  "
                f"CurveShapeMean={s['anterior_shape_mean_mm']:.1f}mm  P95={s['anterior_shape_p95_mm']:.1f}mm  NoseΔY={s['nose_tip_dy_mm']:.1f}mm{se}"
            )
    if all_warnings:
        print(f"\nWARNINGS ({len(all_warnings)}):")
        for wmsg in all_warnings:
            print(f"  [WARN] {wmsg}")
    if all_failures:
        print(f"\nFAILURES ({len(all_failures)}):")
        for fmsg in all_failures:
            print(f"  [FAIL] {fmsg}")
    else:
        print("\nAll face interior, bangs, jaw contour, and profile gates passed.")
    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
