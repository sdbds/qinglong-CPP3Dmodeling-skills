#!/usr/bin/env python3
"""
Automated Texture Atlas, UV Forensics & High-Resolution Garment Detail Fidelity Gate.

Closes both the embedded-texture blind spot of `audit_avatar.py` and the 512px/sigma=2.0
fine-detail blind spot of `check_body_likeness.py`:

  Layer A (--model <vrm|glb>):
    - Per-atlas UV island overlap detection (exempts intentional shared hair & eye charts;
      distinguishes L/R mirror twins [WARN] from colliding distinct garments [FAIL]).
    - Area-weighted UV-to-3D anisotropic stretch distortion (`uv_stretch_p95`) & texel
      density (`px/m`) imbalance across garments.
    - UV seam gutter bleed check (catches forgotten `dilateAtlasSeams` dilation halos).
    - Per-mesh BaseColor flat-fill & dark-cloth black-crush (`< sRGB 24`) checks.
    - Tangent-space Normal map (`nz <= 0` FAIL, >99.5% flat neutral WARN), ORM channel
      sanity (crushed AO, plastic cloth roughness, metallic fabric), Shade vs BaseColor
      differentiation, and OutlineMask zero-masking on Hair_Cards / eyes.
    - Emits `texture_atlas_review.png` (BaseColor+UV wireframe+overlap | Shade | Normal | ORM).

  Layer B (--views-dir <views> --renders-dir <ortho>):
    - Aligns `body_{front,back,left,right}.png` at full `1024px` height (`sigma=0.85`,
      `erode=1px color/SSIM, 3px HF edges`) so 1-3px cross-stitches, buttons, lapels, lace, and straps survive.
    - Localized sub-band scoring: shift-tolerant `HF_Edge_Recall`, structure-tensor
      `GradDir_Cos`, masked `Local_SSIM`, and `Worst_Patch_dE`.
    - Emits `texture_detail_diff_{front,back,left,right}.png`.

  Layer C (--details config/garment_details.json, auto-discovered next to --views-dir):
    - Evaluates every LLM-anchored garment motif ROI with +-6px local registration:
      `Motif_dE`, `Motif_HF_Recall`, `Motif_SSIM`, `expected_colors_hex` area recall,
      and Left/Right asymmetry mirror detection (`asymmetric: true`).
    - Under `--allow-clay` (Stage 3), verifies `geometry_and_texture` motifs structurally
      so missing 3D collars/belts/straps/emblems are caught before Stage 4 texturing.
    - Emits zoomed `garment_details_sheet.png`.

Usage:
  python check_textures.py --model build/stage4.vrm --views-dir views \
      --renders-dir build/qa/stage4 --out-dir build/qa/stage4/textures
  python check_textures.py --model build/stage4.vrm --out-dir build/qa/stage4/textures
  python check_textures.py --views-dir views --renders-dir build/qa/stage3 \
      --details config/garment_details.json --allow-clay --out-dir build/qa/stage3/textures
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
from qa_lib.cv import configure_utf8_stdio, sanitize_json_obj  # noqa: E402
from qa_lib.textures import (  # noqa: E402
    evaluate_model_textures,
    evaluate_views_and_motifs,
)


def main():
    configure_utf8_stdio()

    ap = argparse.ArgumentParser(
        description="Automated Texture Atlas, UV Forensics & High-Resolution Garment Detail Gate."
    )
    ap.add_argument("--model", help="Path to GLB/VRM model for Layer A UV/atlas/channel forensics")
    ap.add_argument("--texture-root", help="Explicit base directory for relative external image URIs (default: embedded only)")
    ap.add_argument("--views-dir", help="Directory containing Stage 2 reference views (body_*.png)")
    ap.add_argument("--renders-dir", help="Directory containing matching rendered orthographic views")
    ap.add_argument("--details", help="Optional path to config/garment_details.json (auto-discovered from --views-dir/../config/ if omitted)")
    ap.add_argument("--out-dir", help="Output directory for diagnostic sheets and texture_report.json")
    ap.add_argument("--json", dest="json_out", help="Optional explicit JSON report output path")
    ap.add_argument("--stage", type=int, default=4, help="Pipeline stage (default: 4)")
    ap.add_argument("--height-m", type=float, default=1.68, help="Character height in metres (used with --head-height-m)")
    ap.add_argument("--head-height-m", type=float, default=None, help="Optional head crown-to-chin height in metres")
    ap.add_argument("--pose", choices=["auto", "tpose", "apose"], default="auto", help="Arm pose mode (default: auto)")
    ap.add_argument("--allow-clay", action="store_true", help="Stage 3 clay mode: skip color gates, audit geometry_and_texture motifs")
    ap.add_argument("--strict-pixel-gates", action="store_true", help="Restore legacy strict pixel-SSIM/GradDir hard-FAIL thresholds on 3D-lit renders")
    args = ap.parse_args()
    out_dir = args.out_dir
    if not out_dir:
        if args.renders_dir:
            out_dir = os.path.join(args.renders_dir, "textures")
        elif args.model:
            out_dir = os.path.join(os.path.dirname(os.path.abspath(args.model)), "textures_qa")
    json_path = args.json_out or (os.path.join(out_dir, "texture_report.json") if out_dir else None)
    with report_outputs(json_path, inputs=(args.model, args.details)) as publish:
        _run(ap, args, out_dir, publish)


def _run(ap, args, out_dir, publish):

    if bool(args.views_dir) != bool(args.renders_dir):
        ap.error("--views-dir and --renders-dir must be provided together")
    if not args.model and not (args.views_dir and args.renders_dir):
        ap.error("Provide --model and/or (--views-dir & --renders-dir)")
    if args.details is not None and not args.views_dir:
        ap.error("--details requires --views-dir and --renders-dir")
    if args.texture_root is not None and (not args.model or not os.path.isdir(args.texture_root)):
        ap.error("--texture-root requires --model and an existing directory")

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

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    all_failures = []
    all_warnings = []
    report = {}

    if args.model:
        try:
            m_rep, m_fails = evaluate_model_textures(args.model, out_dir=out_dir, stage=args.stage,
                                                     texture_root=args.texture_root)
        except _CLI_INPUT_ERRORS as exc:
            print(f"ERROR: Failed to inspect model textures ({report_path(args.model)}): {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)
        report["model_forensics"] = m_rep
        all_failures.extend(m_fails)
        all_warnings.extend(m_rep.get("warnings", []))

    if args.views_dir and args.renders_dir:
        try:
            v_rep, v_fails = evaluate_views_and_motifs(
                args.views_dir,
                args.renders_dir,
                out_dir=out_dir,
                details_path=args.details,
                allow_clay=args.allow_clay,
                pose=args.pose,
                head_frac_hint=head_frac_hint,
                strict_pixel_gates=args.strict_pixel_gates,
            )
        except _CLI_INPUT_ERRORS as exc:
            print(f"ERROR: Failed to evaluate high-res garment views: {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)
        if not v_rep["views"]:
            print("ERROR: No matching body_{front,back,left,right}.png pairs found", file=sys.stderr)
            sys.exit(2)
        report["highres_views"] = v_rep["views"]
        if v_rep["motifs"] is not None:
            report["garment_motifs"] = v_rep["motifs"]
        all_failures.extend(v_fails)
        all_warnings.extend(v_rep.get("warnings", []))

    status = "PASS" if not all_failures else "FAIL"
    full_payload = sanitize_json_obj({
        "status": status,
        "strict_pixel_gates": bool(args.strict_pixel_gates),
        "failures": all_failures,
        "warnings": all_warnings,
        **report,
    })

    publish(full_payload)

    print(f"=== TEXTURE ATLAS & GARMENT DETAIL GATE [{status}] ===")
    if "model_forensics" in report:
        mf = report["model_forensics"]
        print(f"  [Layer A] Atlases: {len(mf['atlases'])} | Normals: {len(mf['normals'])} | Shades: {len(mf['shades'])}")
        for a in mf["atlases"]:
            print(
                f"    Atlas {a['atlas']:<24} {a['size'][0]}x{a['size'][1]} "
                f"fill={a['uv_fill_pct']:5.1f}% maxOv={a['max_overlap_pct']:4.1f}% "
                f"maxStretch={a['max_stretch_p95']:4.2f}x gutterJump90={a['seam_gutter_jump_p90']:4.1f}"
            )
    if "highres_views" in report:
        print("  [Layer B] High-Res 1024px Sub-Band Garment Details:")
        for vname, st in report["highres_views"].items():
            bands = st.get("bands", [])
            w_hf = min((b for b in bands if b["ref_hf_edges"] >= 180), key=lambda b: b["hf_edge_recall"], default=None)
            w_cos = min((b for b in bands if b["ref_hf_edges"] >= 180), key=lambda b: b["grad_dir_cos"], default=None)
            w_ss = min(bands, key=lambda b: b["local_ssim"], default=None)
            w_de = max(bands, key=lambda b: b["worst_patch_dE"], default=None)
            parts = []
            if w_hf:
                parts.append(f"minHF={w_hf['band']}:{w_hf['hf_edge_recall']:.3f}")
            if w_cos:
                parts.append(f"minDir={w_cos['band']}:{w_cos['grad_dir_cos']:.3f}")
            if w_ss:
                parts.append(f"minSSIM={w_ss['band']}:{w_ss['local_ssim']:.3f}")
            if w_de:
                parts.append(f"maxPatchΔE={w_de['band']}:{w_de['worst_patch_dE']:.1f}")
            print(f"    {vname:<12} {' | '.join(parts)}")
    if "garment_motifs" in report:
        gm = report["garment_motifs"]
        n_pass = sum(1 for m in gm["motifs"] if m["status"] == "PASS")
        n_fail = sum(1 for m in gm["motifs"] if m["status"] == "FAIL")
        n_skip = sum(1 for m in gm["motifs"] if m["status"] == "SKIP_CLAY")
        print(f"  [Layer C] Garment Motifs ({gm['motif_count']}): PASS={n_pass}, FAIL={n_fail}, SKIP_CLAY={n_skip}")
        for m in gm["motifs"]:
            print(
                f"    [{m['status']:<9}] {m['id']:<26} ({m['view']}) "
                f"dE={m.get('motif_dE', 0.0):4.1f} HF={m.get('motif_hf_recall', 0.0):.2f} "
                f"SSIM={m.get('motif_ssim', 0.0):.2f} shift={m.get('shift_px', [0, 0])}"
            )

    if all_warnings:
        print(f"\nWARNINGS ({len(all_warnings)}):")
        for msg in all_warnings:
            print(f"  [WARN] {msg}")
    if all_failures:
        print(f"\nFAILURES ({len(all_failures)}):")
        for msg in all_failures:
            print(f"  [FAIL] {msg}")
    else:
        print("\nAll texture atlas, UV, channel, and high-res garment detail gates passed.")
    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
