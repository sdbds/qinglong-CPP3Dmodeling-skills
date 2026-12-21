#!/usr/bin/env python3
"""
Automated 8-View Orthographic Silhouette & Regional Band-Error Gate.

Compares rendered orthographic model views (head_{front,left,right,back} and/or
body_{front,left,right,back}) against Stage 2 reference turnaround sheets in views/.
Computes IoU (preserving interior leg/arm gaps), overall mean/P95 horizontal edge
contour error (in mm), AND per-band regional P95 errors so agents immediately see
WHICH exact body/head region drifted.

Also writes a color-coded Silhouette Diff Heatmap PNG (cyan = reference only,
red = model overhang only, grey = matched overlap; amber outline/tint = user-approved
pre-supplied reference conflict region when --conflicts is provided).

Usage:
  python check_silhouette.py --ref views/body_front.png --render build/qa/body_front.png --kind body --height-m 1.68 --out build/qa/diff_body_front.png
  python check_silhouette.py --views-dir views --renders-dir build/qa/ortho --height-m 1.68 --head-height-m 0.26 --out-dir build/qa/silhouette
  python check_silhouette.py --views-dir views --renders-dir build/qa/ortho --pose auto --conflicts config/traits.json --out-dir build/qa/silhouette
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
    extract_fg_mask,
    resample_array,
    row_bounds_vectorized,
    sanitize_json_obj,
)
from qa_lib.cv.silhouette_core import (  # noqa: E402,F401
    BODY_BANDS,
    GRID_H,
    GRID_W,
    GRID_W_BODY,
    HEAD_BANDS,
    _CANONICAL_VIEWS,
    _central_interval_bounds,
    _detect_arm_and_cliff_rows,
    _estimate_body_head_frac,
    _row_interval_counts,
    build_adaptive_body_bands,
    build_conflict_masks,
    compare_pair,
    compute_adaptive_grid_width,
    crop_to_vertical_bounds,
    evaluate_view,
    extract_foreground_mask,
    horizontal_edge_errors_mm,
    load_reference_conflicts,
    resample_mask_aligned,
    save_diff_heatmap,
)


def main():
    configure_utf8_stdio()

    ap = argparse.ArgumentParser(description="Automated orthographic silhouette & regional band-error gate.")
    ap.add_argument("--ref", help="Single reference PNG path")
    ap.add_argument("--render", help="Single rendered orthographic PNG path")
    ap.add_argument("--kind", choices=["head", "body"], default="body")
    ap.add_argument("--view", default=None, help="Explicit view name for single-pair mode (e.g. body_front, head_left, or short front/back/left/right; inferred from --ref if omitted)")
    ap.add_argument("--pose", choices=["auto", "tpose", "apose"], default="auto", help="Arm pose mode for front/back body arm-band detection (default: auto)")
    ap.add_argument("--views-dir", help="Directory containing head_{front,left,right,back}.png & body_*.png")
    ap.add_argument("--renders-dir", help="Directory containing matching orthographic render PNGs")
    ap.add_argument("--height-m", type=float, default=1.68, help="Full character height in metres")
    ap.add_argument("--head-height-m", type=float, default=None, help="Head view crown-to-chin height in metres (default 0.26 for head; enables explicit Chibi/normal head_frac hint for body)")
    ap.add_argument("--out", help="Output heatmap PNG (single mode) or optional JSON report path (batch mode)")
    ap.add_argument("--out-dir", help="Output directory for diff heatmaps & silhouette_report.json (batch mode)")
    ap.add_argument("--json", dest="json_out", help="Optional path to write JSON report (single-pair or batch mode)")
    ap.add_argument("--conflicts", help="Optional JSON (e.g. config/traits.json) declaring user-approved pre-supplied reference_conflicts")
    args = ap.parse_args()
    batch = not (args.ref and args.render) and args.views_dir and args.renders_dir
    out_dir = (args.out_dir or args.renders_dir) if batch else None
    primary = os.path.join(out_dir, "silhouette_report.json") if batch else None
    with report_outputs(primary, args.out if batch else None, args.json_out,
                        inputs=(args.ref, args.render, args.conflicts)) as publish:
        _run(ap, args, out_dir, publish)


def _run(ap, args, out_dir, publish):

    if not math.isfinite(args.height_m) or args.height_m <= 0.0:
        print(f"ERROR: --height-m must be finite and > 0 (got {args.height_m})", file=sys.stderr)
        sys.exit(2)
    head_frac_hint = None
    if args.head_height_m is not None:
        if not math.isfinite(args.head_height_m) or args.head_height_m <= 0.0:
            print(f"ERROR: --head-height-m must be finite and > 0 (got {args.head_height_m})", file=sys.stderr)
            sys.exit(2)
        head_frac_hint = args.head_height_m / args.height_m
    else:
        args.head_height_m = 0.26

    conflicts_by_view = {}
    if args.conflicts:
        try:
            conflicts_by_view = load_reference_conflicts(args.conflicts)
        except Exception as exc:
            print(f"ERROR: Invalid --conflicts specification ({report_path(args.conflicts)}): {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)

    all_results = {}
    all_failures = []
    any_conflicts_applied = False

    if args.ref and args.render:
        vname = (args.view or os.path.splitext(os.path.basename(args.ref))[0]).strip().lower()
        if vname in ("front", "back", "left", "right"):
            vname = f"{args.kind}_{vname}"
        h_mm = (args.head_height_m if args.kind == "head" else args.height_m) * 1000.0
        v_conf = conflicts_by_view.get(vname)
        if v_conf:
            any_conflicts_applied = True
        try:
            st = compare_pair(args.ref, args.render, args.kind, h_mm, vname, out_diff=args.out, conflicts=v_conf, pose=args.pose, head_frac_hint=head_frac_hint)
        except _CLI_INPUT_ERRORS as exc:
            print(f"ERROR: Failed to process silhouette pair ({report_path(args.ref)}, {report_path(args.render)}): {diagnostic(exc)}", file=sys.stderr)
            sys.exit(2)
        all_results[vname] = st
        all_failures.extend(evaluate_view(vname, args.kind, st))
    elif args.views_dir and args.renders_dir:
        os.makedirs(out_dir, exist_ok=True)
        for kind, prefix, h_m in [("head", "head_", args.head_height_m), ("body", "body_", args.height_m)]:
            for side in ("front", "left", "right", "back"):
                vname = f"{prefix}{side}"
                rp = os.path.join(args.views_dir, f"{vname}.png")
                mp = os.path.join(args.renders_dir, f"{vname}.png")
                v_conf = conflicts_by_view.get(vname)
                if v_conf:
                    any_conflicts_applied = True
                try:
                    st = compare_pair(
                        rp, mp, kind, h_m * 1000.0, vname,
                        out_diff=os.path.join(out_dir, f"diff_{vname}.png"),
                        conflicts=v_conf, pose=args.pose, head_frac_hint=head_frac_hint,
                    )
                except _CLI_INPUT_ERRORS as exc:
                    print(f"ERROR: Failed to process view {vname} ({report_path(rp)}, {report_path(mp)}): {diagnostic(exc)}", file=sys.stderr)
                    sys.exit(2)
                all_results[vname] = st
                all_failures.extend(evaluate_view(vname, kind, st))
    else:
        ap.error("Provide either (--ref & --render) or (--views-dir & --renders-dir)")

    status = "FAIL" if all_failures else ("PASS_WITH_APPROVED_CONFLICTS" if any_conflicts_applied else "PASS")
    publish(sanitize_json_obj({"status": status, "pose": args.pose, "failures": all_failures,
                               "conflicts_file": report_path(args.conflicts), "views": all_results}))

    print(f"=== SILHOUETTE REGISTRATION GATE [{status}] ===")
    for vname, st in all_results.items():
        valid_bands = [b for b in st["bands"] if b.get("status") != "insufficient_rows" and b["p95_mm"] is not None]
        worst = sorted(valid_bands, key=lambda b: -max(b["p95_mm"], b.get("max_side_p95_mm") or 0.0))[:3]
        worst_str = ", ".join(f"{b['band']}:{b['p95_mm']}/{b.get('max_side_p95_mm', 0.0)}mm" for b in worst)
        insuff = [b["band"] for b in st["bands"] if b.get("status") == "insufficient_rows" and not b.get("exempted", False)]
        if insuff:
            worst_str = (worst_str + " | " if worst_str else "") + f"missing={','.join(insuff)}"
        raw_note = ""
        if "raw_unmasked" in st:
            ru = st["raw_unmasked"]
            raw_note = f"  [raw unmasked: IoU={ru['iou']:.3f}, p95={ru['p95_abs_edge_mm']:.1f}mm]"
        print(f"  {vname:<12} IoU={st['iou']:.3f}  mean={st['mean_abs_edge_mm']:5.1f}mm  p95={st['p95_abs_edge_mm']:5.1f}mm  | worst bands: {worst_str}{raw_note}")
    if any_conflicts_applied:
        print("\nAPPROVED USER-SUPPLIED REFERENCE CONFLICTS APPLIED (non-conflicting regions strictly checked):")
        for vname, st in all_results.items():
            for c in st.get("conflicts_applied", []):
                print(f"  [CONFLICT] {vname} y={c['y_range']} edge={c['edge']} vs {c['authoritative_view']} ({c['measured_delta_mm']} mm): {c['feature']}")
    if all_failures:
        print(f"\nFAILURES ({len(all_failures)}):")
        for fmsg in all_failures:
            print(f"  [FAIL] {fmsg}")
    else:
        print("\nAll silhouette & regional band-error gates passed.")
    sys.exit(0 if not all_failures else 1)


if __name__ == "__main__":
    main()
