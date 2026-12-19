#!/usr/bin/env python3
"""
Automated Production Topology Quality Gate for C++/CUDA VRM 1.0 & glTF 2.0 Avatars.

100% character-agnostic & style-scalable (works on Stage 3 decoupled head/body clay GLBs
and Stage 4-7 full VRM/GLB releases). Closes the gap between naive parametric UV grids
and production human-authored character topology across 6 automated gates:

  T1. Zero High-Valence Star Poles (reconstructed quad-edge valence; catches UV-sphere caps
      on Face, Body, Hair_Base, Shoes, Socks, Headwear, Eyes -> enforce gridCap / Cube-Sphere)
  T2. Base Body Isotropy & Edge-Length Uniformity (catches stretched shin/arm strip quads)
  T3. Face Isotropy, Zero Crown Pinch & Anatomical Loop Flow (jawline + nasolabial/mask
      redirection flow; catches raw UV-sphere faces and hyper-sliver lash/brow ribbons)
  T4. Deforming Cloth & Drape Isotropy (MagicaCloth 2 / XPBD readiness: catches long vertical
      sliver skirts/collars/drapes and enforces near-isotropic quads)
  T5. Joint Loop Density & Shoulder/Pelvis Anatomical Redirect Flow (verifies >=3 cross-section
      rings at elbows/knees/wrists/ankles + oblique deltoid-pectoral & pelvic briefs loops)
  T6. Density Allocation & Vertex-Attribute Readiness (catches bloated hidden Hair_Base shells
      and verifies NORMAL / TANGENT / TEXCOORD_0 availability in Stage >= 4)

Usage:
  python check_topology.py build/stage3_head.glb --stage 3
  python check_topology.py build/stage3_body.glb --stage 3
  python check_topology.py output/Avatar.vrm --stage 7 --profile anime --json build/qa/topology.json
"""

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

try:
    from _common_cv import configure_utf8_stdio
except ImportError:
    def configure_utf8_stdio():
        for _s in (sys.stdout, sys.stderr):
            try:
                _s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

from qa_lib.reports import diagnostic, report_outputs, report_path
from qa_lib.gltf_io import (
    _is_int,
    _node_local_mat4,
    build_skin_joint_mats,
    compute_lbs_matrices as _compute_lbs_matrices,
    compute_scene_transforms as _compute_scene_transforms,
    extract_triangles,
    load_glb,
    quat_to_mat4,
    read_accessor,
    sanitize_json_obj,
)
from qa_lib.mesh_geom import (
    _detect_anterior_chin_y,
    _find_chin_bin_open_mouth_safe,
)
from qa_lib.mesh_roles import (
    _role_from_tokens,
    _tokenize,
    classify_primitive,
)
from qa_lib.topology import (
    _count_topological_joint_rings,
    _estimate_torso_bands_via_edges,
    _unit_vec,
    analyze_body_topology,
    analyze_face_topology,
    compute_closed_shell_metrics,
    compute_triangle_quality,
    count_cross_section_rings,
    evaluate_topology_gates,
    extract_quad_edges,
    inspect_topology,
)


def compute_scene_transforms(gltf):
    """Compatibility wrapper returning 4-tuple `(node_idx, mesh_idx, world_mat, skin_idx)` instances."""
    return _compute_scene_transforms(gltf, include_skin=True)


def _build_skin_joint_mats(gltf, bin_data, skins, skin_idx, world_mats, acc_cache=None):
    """Compatibility wrapper matching the legacy 5-argument `_build_skin_joint_mats` signature."""
    return build_skin_joint_mats(gltf, bin_data, skin_idx, world_mats, acc_cache=acc_cache, skins=skins)


def main():
    configure_utf8_stdio()
    ap = argparse.ArgumentParser(description="Automated Topology Quality Gate for C++/CUDA VRM 1.0 / glTF 2.0 Avatars.")
    ap.add_argument("model", help="Path to .vrm or .glb model")
    ap.add_argument("--stage", type=int, default=3, choices=[3, 4, 5, 6, 7], help="Pipeline stage (default: 3)")
    ap.add_argument("--profile", default="anime", choices=["anime", "realistic"], help="Topology strictness profile (default: anime)")
    ap.add_argument("--anatomy-mode", dest="anatomy_mode", default="full", choices=["full", "culled"], help="Anatomy coverage mode (default: full)")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional path to write JSON report")
    args = ap.parse_args()
    with report_outputs(args.json_out, inputs=(args.model,), ensure_ascii=False) as publish:
        _run(args, publish)


def _run(args, publish):

    try:
        report = inspect_topology(args.model)
    except Exception as exc:
        print(f"[ERROR] Failed to inspect topology of {report_path(args.model)}: {diagnostic(exc)}", file=sys.stderr)
        sys.exit(2)
    failures, warnings = evaluate_topology_gates(report, args.stage, args.profile, anatomy_mode=args.anatomy_mode)
    status = "PASS" if not failures else "FAIL"

    print(f"=== TOPOLOGY GATE [{status}] | {report['file']} (Stage {args.stage}, profile={args.profile}, H={report['height_m']}m) ===")
    for pr in report["primitives"]:
        extra = []
        if "face_flow" in pr and pr["face_flow"]:
            ff = pr["face_flow"]
            extra.append(f"crownDeg={ff.get('crown_max_quad_deg')}, jaw={ff.get('jawline_align')}, nl={ff.get('nasolabial_oblique')}")
        if "body_flow" in pr and pr["body_flow"]:
            bf = pr["body_flow"]
            extra.append(f"shObl={bf.get('shoulder_oblique')}, hipObl={bf.get('hip_oblique')}, rings={bf.get('joint_rings')}")
        ex_str = f" | {'; '.join(extra)}" if extra else ""
        print(
            f"  {pr['mesh']}[{pr['prim']}] ({pr['role']:11s}): tris={pr['tris']:6,} "
            f"qMaxDeg={pr['quad_max_deg']:2d} eP95={pr['edge_p95_mm']:5.1f}mm "
            f"aspP95={pr['aspect_p95']:5.2f} sliv={pr['sliver_pct']:5.1f}% nm={pr['nonmanifold_edges']}{ex_str}"
        )

    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"  [WARN] {w}")
    if failures:
        print(f"\nFAILURES ({len(failures)}):")
        for fmsg in failures:
            print(f"  [FAIL] {fmsg}")
    else:
        print("\nAll production topology gates passed.")

    if args.json_out:
        out_doc = {
            "status": status,
            "stage": args.stage,
            "profile": args.profile,
            "anatomy_mode": args.anatomy_mode,
            "failures": failures,
            "warnings": warnings,
            "report": report,
        }
        publish(sanitize_json_obj(out_doc))

    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
