"""Advisory Stage 3 comparison of registered head camera-space normals, in degrees."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import prepare_reference_normals as priors
from qa_lib.cv.image_ops import erode1, resample_array
from qa_lib.cv.silhouette_core import _portrait_landmarks, crop_to_vertical_bounds
from qa_lib.reports import diagnostic, report_outputs, report_path


VIEWS = ("head_front", "head_left", "head_right", "head_back")
INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError)
REF_ONLY, CLAY_ONLY = (32, 203, 190), (214, 96, 218)
STOPS = [0, 15, 30, 60, 90, 180]
COLORS = [(22, 48, 100), (65, 138, 226), (255, 226, 120), (255, 121, 56), (215, 46, 36), (102, 12, 20)]


def compare_pair(ref, clay, name, landmarks=None, head_mm=None):
    """Place reference vectors on the original clay pixel grid. Never optimize against the angles."""
    h, w = clay.shape[:2]
    rf, cf = ref.any(axis=2), clay.any(axis=2)
    kind, side = name.split("_")
    profile = side in ("left", "right")
    ry, bottom, rx = crop_to_vertical_bounds(rf, kind, profile)
    my, end, mx = crop_to_vertical_bounds(cf, kind, profile)
    if bottom <= ry or end <= my:
        raise ValueError("Insufficient foreground for registration")
    scale = (end - my) / (bottom - ry)
    registration = "silhouette"
    if landmarks and head_mm:
        cx, cy, crown, chin_x, chin_y, span_mm = landmarks
        head_px = (cy - crown) * rf.shape[0]
        if head_px >= 10 and ry <= cy * rf.shape[0] <= bottom:
            if not (span_mm and span_mm > 0 and math.isfinite(span_mm)):
                raise ValueError("Invalid calibrated portrait span")
            rx, ry = cx * rf.shape[1], cy * rf.shape[0]
            mx, my = chin_x * w, chin_y * h
            scale = head_mm / head_px * h / span_mm
            registration = "chin"
    if not (scale > 0 and math.isfinite(scale)):
        raise ValueError("Invalid registration scale")

    # Zero outside the support before filtering. Re-normalize interpolated vectors, not RGB.
    transform = (ry, scale, rx + (w * .5 - mx) / scale, h, w)
    aligned = resample_array(ref, *transform, y_dst=my, interp="bilinear")
    support = resample_array(rf, *transform, y_dst=my, fill_val=False, interp="nearest")
    length = np.linalg.norm(aligned, axis=2)
    support &= length > 1e-5
    aligned[~support] = 0
    aligned[support] /= length[support, None]
    common = support & cf
    valid = erode1(common)
    if not valid.any():
        raise ValueError("No valid interior overlap")
    a, b = aligned[valid], clay[valid]
    # atan2 retains direction (opposite normals are 180 degrees) and precision near zero.
    degrees = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))
    angles = np.full((h, w), np.nan, dtype=np.float32)
    angles[valid] = degrees
    median, p95 = np.percentile(degrees, [50, 95])
    stats = {
        "status": "REVIEW", "registration": registration, "scale": scale,
        "translation_px": [mx - scale * rx, my - scale * ry],
        "reference_only_px": int((support & ~cf).sum()), "clay_only_px": int((cf & ~support).sum()),
        "overlap_px": int(common.sum()), "compared_px": len(degrees),
        "coverage": float(valid.sum() / (support | cf).sum()),
        "mean_deg": round(float(degrees.mean()), 3), "median_deg": round(float(median), 3),
        "p95_deg": round(float(p95), 3),
    }
    return stats, aligned, angles


def ramp(values):
    return np.stack([np.interp(values, STOPS, channel) for channel in zip(*COLORS)], axis=-1).astype(np.uint8)


def save_maps(out, name, aligned, clay, angles):
    valid = np.isfinite(angles)
    raw = np.full(angles.shape, 65535, dtype=np.uint16)
    raw[valid] = np.rint(angles[valid] * 100).astype(np.uint16)
    Image.fromarray(raw).save(out / "angles" / f"{name}.png")
    rf, cf = aligned.any(axis=2), clay.any(axis=2)
    heat = np.zeros(clay.shape, dtype=np.uint8)
    heat[rf & ~cf] = REF_ONLY
    heat[cf & ~rf] = CLAY_ONLY
    heat[rf & cf] = (135, 139, 147)
    heat[valid] = ramp(angles[valid])
    image = Image.fromarray(heat)
    image.save(out / "heatmaps" / f"{name}.png")
    return image


def normal_image(vectors):
    pixels = np.rint((vectors + 1) * 127.5).astype(np.uint8)
    pixels[~vectors.any(axis=2)] = 0
    return Image.fromarray(pixels)


def review_sheet(results, panels):
    tile, gap, header = 256, 20, 86
    width = 6 * tile + 3 * gap
    sheet = Image.new("RGB", (width, header + 2 * (tile + 44) + gap), "#f6f8fa")
    draw = ImageDraw.Draw(sheet)
    font, bold = ImageFont.load_default(size=17), ImageFont.load_default(size=22)
    draw.text((gap, 12), "Stage 3   /   Surface normals", fill="#142b38", font=bold)
    for i, (angle, color) in enumerate(zip(STOPS, COLORS)):
        x = 490 + 100 * i
        draw.rectangle((x, 17, x + 20, 35), fill=color)
        draw.text((x + 27, 16), f"{angle} deg", fill="#142b38", font=font)
    for x, color, label in [(1110, REF_ONLY, "Reference only"), (1320, CLAY_ONLY, "Clay only")]:
        draw.rectangle((x, 17, x + 20, 35), fill=color)
        draw.text((x + 27, 16), label, fill="#142b38", font=font)
    for i, name in enumerate(VIEWS):
        x = gap + (i % 2) * (3 * tile + gap)
        y = header + (i // 2) * (tile + 44)
        if i < 2:
            for j, title in enumerate(("Aligned reference", "Clay render", "Angular error")):
                draw.text((x + j * tile, 57), title, fill="#456070", font=font)
        stats = results[name]
        label = name.replace("_", " ").title()
        if name not in panels:
            draw.text((x, y + 7), f"{label}    /    Unavailable", fill="#774532", font=font)
            continue
        label += (f"     Mean {stats['mean_deg']:.1f} deg     P95 {stats['p95_deg']:.1f} deg"
                  f"     Coverage {stats['coverage']:.1%}")
        draw.text((x, y + 7), label, fill="#142b38", font=font)
        for j, image in enumerate(panels[name]):
            sheet.paste(image, (x + j * tile, y + 36))
    return sheet


def measure(args, out, results, panels):
    inputs = priors.reference_inputs(args.source, args.views_dir)
    reference = priors.check(args, inputs)
    renders = args.renders_dir
    verify = json.loads((renders / "verify_report.json").read_text(encoding="utf-8-sig"))
    evidence = verify.get("clayNormals")
    if not evidence or evidence["modelSha256"] != priors.sha(args.model):
        raise ValueError("Missing or stale clay normals; render this GLB with --mode clay,ortho")
    refs = priors.artifacts(priors.OUT)
    for name in VIEWS:
        path = renders / "normals" / f"{name}.png"
        try:
            if evidence["views"].get(name) != priors.sha(path):
                raise ValueError(f"{name}: missing or stale clay normal map")
            ref, clay = priors.read_normals(refs[name]), priors.read_normals(path)
            landmarks = None
            if name.startswith("head_") and args.head_height_m:
                bounds = crop_to_vertical_bounds(ref.any(axis=2), "head")
                landmarks = _portrait_landmarks(inputs[name], renders / path.name, name, ref.shape[:2], bounds)
            stats, aligned, angles = compare_pair(ref, clay, name, landmarks, (args.head_height_m or 0) * 1000)
            heat = save_maps(out, name, aligned, clay, angles)
            panels[name] = [ImageOps.pad(im, (256, 256), color="black")
                            for im in (normal_image(aligned), normal_image(clay), heat)]
            results[name] = stats
        except INPUT_ERRORS as exc:
            results[name] = {"status": "UNAVAILABLE", "reason": diagnostic(exc)}
    return {"model_sha256": evidence["modelSha256"], "clay_sha256": {k: evidence["views"][k] for k in VIEWS if k in evidence["views"]},
            "reference_sha256": reference["output_sha256"]}


def _validate_output_dir(out, files):
    cwd = Path.cwd().resolve()
    if out.is_absolute():
        lex_cwd = Path(os.path.abspath(Path.cwd()))
        lex_out = Path(os.path.abspath(out))
        if lex_out.is_relative_to(lex_cwd):
            rel = lex_out.relative_to(lex_cwd)
        elif lex_out.is_relative_to(cwd):
            rel = lex_out.relative_to(cwd)
        else:
            return False
    else:
        if ".." in out.parts:
            return False
        rel = out
    root = out.resolve()
    if root != cwd / rel:
        return False
    if any((out / sub).resolve() != root / sub for sub in ("angles", "heatmaps")):
        return False
    return not any(p.resolve().is_relative_to(root) for p in files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--views-dir", type=Path, default=Path("views"))
    parser.add_argument("--model", type=Path, default=Path("build/stage3_assembled.glb"))
    parser.add_argument("--renders-dir", type=Path, default=Path("build/qa/stage3"))
    parser.add_argument("--head-height-m", type=float, help="Approved crown-to-chin height for calibrated portraits")
    args = parser.parse_args()
    if args.head_height_m is not None and not (0 < args.head_height_m < math.inf):
        parser.error("--head-height-m must be finite and positive")
    out = args.renders_dir / "normal_comparison"
    inputs = priors.reference_inputs(args.source, args.views_dir)
    files = [*inputs.values(), *priors.artifacts(priors.OUT).values(), args.model,
             args.renders_dir / "verify_report.json",
             *(args.renders_dir / "normals" / f"{name}.png" for name in VIEWS)]
    if not _validate_output_dir(out, files):
        parser.error("Use an unlinked workspace output directory distinct from inputs")
    results, panels = {}, {}
    with report_outputs(out / "normal_comparison.json", inputs=files) as publish:
        for folder in ("angles", "heatmaps"):
            (out / folder).mkdir(parents=True, exist_ok=True)
        report = {"advisory": True, "views": results, "angle_png": {"degrees_per_unit": .01, "invalid": 65535}}
        try:
            report.update(measure(args, out, results, panels))
        except INPUT_ERRORS as exc:
            report["reason"] = diagnostic(exc)
            for name in VIEWS:
                results[name] = {"status": "UNAVAILABLE", "reason": report["reason"]}
        report["status"] = "REVIEW" if panels else "UNAVAILABLE"
        report["measured_views"] = len(panels)
        review_sheet(results, panels).save(out / "normal_comparison.png")
        publish(report)
    print(f"Stage 3 normals: {report['status']} ({len(panels)}/4, advisory) {report_path(out)}")
    for name, stats in results.items():
        if name in panels:
            print(f"  {name}: mean {stats['mean_deg']} deg, P95 {stats['p95_deg']} deg, coverage {stats['coverage']:.1%}")
        elif not report.get("reason"):
            print(f"  {name}: {stats['reason']}")
    if "reason" in report:
        print(report["reason"])


if __name__ == "__main__":
    main()
