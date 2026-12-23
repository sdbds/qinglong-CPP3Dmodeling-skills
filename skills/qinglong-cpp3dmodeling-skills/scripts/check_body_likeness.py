#!/usr/bin/env python3
"""
Automated Back-Hair & Full-Body Garment Appearance, Color & Pattern Fidelity Gate.

Closes the critical interior-appearance blind spot of binary outer-silhouette checks
(`check_silhouette.py`) and frontal-head checks (`check_face_likeness.py`):
outer silhouettes cannot detect accidental back-hair dyeing (e.g., peekaboo/inner-layer
color bleeding onto outer back locks), missing back-hair ombres or ornaments, back hair
improperly covering visible collars, missing garment stripes/piping/buttons/emblems,
misplaced or shrunken ribbons/bows, flat featureless sleeves or skirts lacking folds/cuffs,
crushed dark fabrics, or missing/reversed contrasting garment linings.

100% general-purpose & character-agnostic (works across all hair colors, solid or ombre,
and all garment types: skirts, dresses, trousers, shorts, jackets, armor, kimonos,
achromatic black/white outfits, 50/50 split garments, or bare skin). All pattern &
detail checks self-adapt to the reference view's actual local interior gradient energy
and contrast so genuinely smooth/plain garments never false-fail.

Evaluates Stage 4-7 textured orthographic renders against Stage 2 `views/`:
  1. `head_back`:
     - 3 horizontal bands (Upper_Back, Mid_Back, Lower_Back) with automatic T-pose
       shoulder-flare masking: CIELAB chromaticity error (mean & p90 ΔCab), exposure-
       and gentle WB-adjusted color error (ΔE_adj), raw luminance drift, and
       Lower-vs-Upper Vertical_Chroma_Shift.
  2. `body_front` & `body_back`:
     - 7 universal anatomical zones (Upper_Neck_Chest, Arms_Sleeves, Mid_Torso_Waist,
       Hips_Upper_Bottoms, Thighs_Mid_Legs, Calves_Lower_Legs, Footwear):
       CIELAB color & chromaticity fidelity (ΔE_adj, ΔCab), interior color-sensitive
       gradient correlation (Pattern_Edge_NCC), interior detail richness ratio
       (Detail_Density_Ratio), high-contrast value layout (L_NCC), AND full-Lab
       2-to-3 cluster accent recall (Accent_Color_Recall — catches missing chromatic
       ribbons/linings AND achromatic white collars/black belts, immune to 50/50 split!).
     - On `body_back`: crown-seeded downward Back_Hair_Hem_Extent check (up to 0.92 H,
       with headwear brim guard & twintail/curl support).
  3. `body_left` & `body_right`:
     - Unobstructed side garment zones (Mid_Torso_Waist through Footwear).

Outputs `body_likeness_report.json` plus multi-panel diagnostic heatmaps:
  - `back_hair_diff.png`
  - `body_likeness_diff_{front,back,left,right}.png`

Usage:
  python check_body_likeness.py --views-dir views --renders-dir build/qa/stage4/ortho \
      --out-dir build/qa/stage4/body_likeness
  python check_body_likeness.py --ref views/head_back.png --render build/qa/stage4/ortho/head_back.png \
      --view head_back --out build/qa/stage4/back_hair_diff.png --json build/qa/stage4/head_back.json
"""

import argparse
import math
import os
import struct
import sys
import zlib

import numpy as np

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
    np.linalg.LinAlgError,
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

from qa_lib.reports import diagnostic, report_outputs, report_path
from qa_lib.cv import (  # noqa: E402,F401
    configure_utf8_stdio,
    erode,
    flood_from_seeds,
    gaussian_blur,
    load_rgb_fg,
    resample_array,
    rgb_to_lab,
    row_bounds_vectorized,
    sanitize_json_obj,
)
from qa_lib.cv.body_eval import (  # noqa: E402,F401
    _central_row_widths,
    _estimate_head_frac_body,
    align_rgb_mask,
    build_adaptive_likeness_bands,
    compute_adaptive_body_width,
    evaluate_body_view,
    evaluate_head_back,
    load_rgb_fg_holefilled,
)
from qa_lib.cv.body_hair_color import (  # noqa: E402,F401
    BODY_BANDS_FRONT_BACK,
    BODY_BANDS_SIDE,
    HEAD_BACK_BANDS,
    _cluster_lab_points,
    _hue_label,
    _masked_blur,
    check_band_accent_recall,
    extract_crown_back_hair_mask,
    heat_color_map,
    is_monochrome_clay,
    lab_gradient_mag,
    masked_ncc,
    save_back_hair_diff,
    save_body_diff,
)


def _sanitize_json_obj(obj):
    return sanitize_json_obj(obj)


def main():
    configure_utf8_stdio()

    ap = argparse.ArgumentParser(
        description="Automated Back-Hair & Full-Body Garment Appearance, Color & Pattern Fidelity Gate."
    )
    ap.add_argument("--views-dir", help="Directory containing Stage 2 views (head_back.png, body_*.png)")
    ap.add_argument("--renders-dir", help="Directory containing matching Stage 4-7 ortho renders")
    ap.add_argument("--out-dir", help="Output directory for diff sheets and body_likeness_report.json")
    ap.add_argument("--ref", help="Single reference PNG path")
    ap.add_argument("--render", help="Single rendered orthographic PNG path")
    ap.add_argument(
        "--view",
        choices=["head_back", "body_front", "body_back", "body_left", "body_right"],
        default="body_front",
        help="View type for single-pair mode",
    )
    ap.add_argument("--out", help="Output diff sheet PNG path (single-pair mode)")
    ap.add_argument("--json", dest="json_out", help="Optional path to write JSON report (single-pair or batch mode)")
    ap.add_argument("--height-m", type=float, default=1.68, help="Full character standing height in metres (for mm hair-hem bounds)")
    ap.add_argument("--head-height-m", type=float, default=None, help="Optional head crown-to-chin height in metres (enables Chibi band scaling)")
    ap.add_argument("--pose", choices=["auto", "tpose", "apose"], default="auto", help="Arm pose mode (default: auto)")
    ap.add_argument("--allow-clay", action="store_true", help="Skip color/chroma checks on clay renders")
    ap.add_argument("--strict-pixel-gates", action="store_true", help="Restore legacy strict 2D-vs-3D ΔCab/Pattern_Edge_NCC hard-FAIL thresholds")
    args = ap.parse_args()
    batch = not (args.ref and args.render) and args.views_dir and args.renders_dir
    out_dir = (args.out_dir or args.renders_dir) if batch else None
    primary = os.path.join(out_dir, "body_likeness_report.json") if batch else None
    with report_outputs(primary, args.json_out, inputs=(args.ref, args.render)) as publish:
        _run(ap, args, out_dir, publish)


def _run(ap, args, out_dir, publish):

    if not math.isfinite(args.height_m) or args.height_m <= 0.0:
        print(f"ERROR: --height-m must be finite and > 0 (got {args.height_m})", file=sys.stderr)
        sys.exit(2)
    head_frac_hint = None
    if args.head_height_m is not None:
        if not math.isfinite(args.head_height_m) or args.head_height_m <= 0.0 or args.head_height_m >= args.height_m:
            print(
                f"ERROR: --head-height-m must be finite, > 0, and < --height-m ({args.height_m}) (got {args.head_height_m})",
                file=sys.stderr,
            )
            sys.exit(2)
        head_frac_hint = args.head_height_m / args.height_m

    results = {}
    all_failures = []

    if args.ref and args.render:
        try:
            if args.view == "head_back":
                st, fails = evaluate_head_back(
                    args.ref, args.render, out_diff=args.out, allow_clay=args.allow_clay,
                    strict_pixel_gates=args.strict_pixel_gates,
                )
            else:
                st, fails = evaluate_body_view(
                    args.ref, args.render, args.view,
                    out_diff=args.out, allow_clay=args.allow_clay, height_m=args.height_m,
                    pose=args.pose, head_frac_hint=head_frac_hint,
                    strict_pixel_gates=args.strict_pixel_gates,
                )
        except _CLI_INPUT_ERRORS as exc:
            print(f"ERROR: Failed to evaluate {args.view} ({report_path(args.ref)}, {report_path(args.render)}): {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)
        results[args.view] = st
        all_failures.extend(fails)
    elif args.views_dir and args.renders_dir:
        os.makedirs(out_dir, exist_ok=True)
        hb_ref = os.path.join(args.views_dir, "head_back.png")
        hb_ren = os.path.join(args.renders_dir, "head_back.png")
        try:
            st, fails = evaluate_head_back(
                hb_ref, hb_ren,
                out_diff=os.path.join(out_dir, "back_hair_diff.png"),
                allow_clay=args.allow_clay,
                strict_pixel_gates=args.strict_pixel_gates,
            )
        except _CLI_INPUT_ERRORS as exc:
            print(f"ERROR: Failed to evaluate head_back ({report_path(hb_ref)}, {report_path(hb_ren)}): {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)
        results["head_back"] = st
        all_failures.extend(fails)

        for side in ("front", "back", "left", "right"):
            vname = f"body_{side}"
            rp = os.path.join(args.views_dir, f"{vname}.png")
            mp = os.path.join(args.renders_dir, f"{vname}.png")
            try:
                st, fails = evaluate_body_view(
                    rp, mp, vname,
                    out_diff=os.path.join(out_dir, f"body_likeness_diff_{side}.png"),
                    allow_clay=args.allow_clay, height_m=args.height_m,
                    pose=args.pose, head_frac_hint=head_frac_hint,
                    strict_pixel_gates=args.strict_pixel_gates,
                )
            except _CLI_INPUT_ERRORS as exc:
                print(f"ERROR: Failed to evaluate {vname} ({report_path(rp)}, {report_path(mp)}): {diagnostic(exc)}", file=sys.stderr)
                sys.exit(2)
            results[vname] = st
            all_failures.extend(fails)
    else:
        ap.error("Provide either (--ref & --render) or (--views-dir & --renders-dir)")

    total_bands_checked = sum(len(st.get("bands", [])) for st in results.values())
    if total_bands_checked == 0 and not all_failures:
        all_failures.append("body_likeness: zero evaluable bands across all views (empty/tiny overlap mask)")

    all_warnings = []
    for st in results.values():
        all_warnings.extend(st.get("warnings", []))

    status = "PASS" if not all_failures else "FAIL"
    report_payload = _sanitize_json_obj({
        "status": status,
        "warnings": all_warnings,
        "failures": all_failures,
        "views": results,
    })
    publish(report_payload)

    print(f"=== BACK-HAIR & BODY GARMENT LIKENESS GATE [{status}] ===")
    for vname, st in results.items():
        if vname == "head_back":
            b_summary = ", ".join(
                f"{b['band']}:ΔCab={b['dCab_mean']}(p90={b['dCab_p90']})"
                for b in st["bands"]
            )
            print(
                f"  head_back    VertChromaShift={st['vertical_chroma_shift']:.2f} "
                f"(ref={st['ref_vertical_grad']:.2f}/ren={st['model_vertical_grad']:.2f}) | {b_summary}"
            )
        else:
            worst_e = min(
                (b for b in st["bands"] if b["ref_detail"] >= 2.45 and b["pixels"] >= 1200),
                key=lambda b: b["pattern_edge_ncc"],
                default=None,
            )
            worst_d = min(
                (b for b in st["bands"] if b["ref_detail"] >= 2.20),
                key=lambda b: b["detail_ratio"],
                default=None,
            )
            worst_c = max(st["bands"], key=lambda b: b["dCab_mean"], default=None)
            worst_acc = min(
                (
                    (b["band"], a)
                    for b in st["bands"]
                    for a in b.get("accents", [])
                ),
                key=lambda pair: pair[1]["area_ratio"],
                default=None,
            )
            parts = []
            if worst_c:
                parts.append(f"maxΔCab={worst_c['band']}:{worst_c['dCab_mean']:.1f}")
            if worst_e:
                parts.append(f"minEdgeNCC={worst_e['band']}:{worst_e['pattern_edge_ncc']:.3f}")
            if worst_d:
                parts.append(f"minDetR={worst_d['band']}:{worst_d['detail_ratio']:.2f}")
            if worst_acc:
                parts.append(f"minAccentR={worst_acc[0]}:{worst_acc[1]['area_ratio']:.2f}")
            if "back_hair_hem" in st:
                bh = st["back_hair_hem"]
                parts.append(f"hairHem={bh['max_hem_diff_mm']:+.1f}mm/over={bh['col_max_overhang_mm']:+.1f}mm")
            print(f"  {vname:<12} {' | '.join(parts)}")

    if all_warnings:
        print(f"\nWARNINGS ({len(all_warnings)}):")
        for msg in all_warnings:
            print(f"  [WARN] {msg}")

    if all_failures:
        print(f"\nFAILURES ({len(all_failures)}):")
        for msg in all_failures:
            print(f"  [FAIL] {msg}")
    else:
        print("\nAll back-hair color, garment palette, interior pattern, and detail richness gates passed.")
    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
