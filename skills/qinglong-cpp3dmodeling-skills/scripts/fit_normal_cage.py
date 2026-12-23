"""Propose bounded edits on a driver's neutral head quad cages. Never edits a model or a QA gate."""
import argparse
import contextlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import prepare_reference_normals as priors
from build_normal_draft import CAMERAS, registration
from qa_lib.cv.face_anchors import load_face_anchors, load_traits_palette
from qa_lib.cv.normal_regions import visible_regions
from qa_lib.normal_cage import Cage, Projection, dot, unit
from qa_lib.reports import diagnostic, report_outputs, write_json


OUTPUT = Path("build/normal_fit")
COLORS = [(56, 186, 158), (111, 145, 252), (244, 169, 71), (213, 123, 180), (112, 202, 235)]


def collect(cage, views, holdout):
    votes, weight = np.zeros_like(cage.p), np.zeros(len(cage.p))
    observations = {}
    for side, view in views.items():
        if side == holdout:
            continue
        direction, confidence = view["seed"].observe(view["ref"], view["masks"])
        votes += direction
        weight += confidence
        observations[side] = int(np.count_nonzero((confidence > .03) & (cage.limit > 0)))
    return cage.solve(votes, weight), observations


def compare(cage, view, fitted):
    ref, masks = view["ref"], view["masks"]
    a, old = view["seed"].pixels()
    b, new = fitted.pixels()
    before, after = np.zeros_like(old, dtype=bool), np.zeros_like(old, dtype=bool)
    for i, (part, _) in enumerate(cage.parts):
        region = masks.get(part["region"])
        if region is not None:
            before |= (old == i) & region
            after |= (new == i) & region
    # Keep the pixel support identical, including difficult fits not used by the solver.
    common = before & after & (old == new)
    result = {"before_px": int(before.sum()), "after_px": int(after.sum()), "common_px": int(common.sum()),
              "silhouette_xor_px": int(np.count_nonzero((old >= 0) != (new >= 0))),
              "owner_changed_px": int(np.count_nonzero((old >= 0) & (new >= 0) & (old != new))), "meshes": {}}
    heat = np.full(a.shape, 26, dtype=np.uint8)
    heat[old >= 0] = (58, 66, 75)
    heat[common] = (155, 161, 168)
    if common.any():
        def angle(n):
            p, q = n[common], ref[common]
            return np.degrees(np.arctan2(np.linalg.norm(np.cross(p, q), axis=1), dot(p, q)))
        def stats(x, y):
            return {"mean_before_deg": float(x.mean()), "mean_after_deg": float(y.mean()),
                    "p95_before_deg": float(np.percentile(x, 95)), "p95_after_deg": float(np.percentile(y, 95)),
                    "changed_px": int(np.count_nonzero(np.abs(x-y) > .01))}
        x, y = angle(a), angle(b)
        result.update(stats(x, y))
        owners = old[common]
        for i, (part, _) in enumerate(cage.parts):
            select = owners == i
            if select.any():
                result["meshes"][part["name"]] = {"common_px": int(select.sum()), **stats(x[select], y[select])}
        color = np.where((x > y)[:, None], [25, 211, 148], [252, 101, 69])
        t = np.minimum(1, np.abs(x-y)[:, None] / 3)
        heat[common] = (1-t)*heat[common] + t*color
    heat[(before | after) & ~common] = (255, 213, 61)

    def clay(n, mesh):
        light = unit(np.array([-.55, .75, 1.]))
        gray = np.clip(137 + 98 * (n @ light), 35, 239).astype(np.uint8)
        image = np.repeat(gray[:, :, None], 3, axis=2)
        image[mesh < 0] = (36, 43, 51)
        return image

    regions = np.full(a.shape, 26, dtype=np.uint8)
    regions[ref.any(axis=2)] = (68, 74, 82)
    for i, region in enumerate(masks.values()):
        regions[region] = COLORS[i % len(COLORS)]
    return result, [view["rgb"], regions, clay(a, old), clay(b, new), heat]


def review(cage, views, delta, holdout, dest):
    points = cage.p + delta
    normals = cage.normals(points)
    tile, gap = 274, 14
    sheet = Image.new("RGB", (5 * tile + gap*2, 92 + len(views)*(tile+42)), "#f1f5f7")
    draw = ImageDraw.Draw(sheet)
    title, small = ImageFont.load_default(size=21), ImageFont.load_default(size=16)
    draw.text((gap, 10), "Cage fit   /   fixed seed triangles, common pixels only", "#17303f", font=title)
    draw.text((gap, 39), "Angle change: green improved, red worsened (saturated at 3 deg), yellow changed support. Gray regions are not fitted.",
              "#415463", font=small)
    for i, text in enumerate(("Reference", "Visible regions", "Base", "Candidate", "Angle change")):
        draw.text((gap + i*tile, 67), text, "#17303f", font=small)
    results = {}
    for row, (side, view) in enumerate(views.items()):
        fitted = Projection(cage, points, normals, *view["camera"])
        result, panels = compare(cage, view, fitted)
        result.update(role="holdout" if side == holdout else "fit", suspect_skin=view["suspect"],
                      regions_px={k: int(v.sum()) for k, v in view["masks"].items()})
        results[side] = result
        y = 90 + row*(tile+42)
        for i, panel in enumerate(panels):
            sheet.paste(ImageOps.pad(Image.fromarray(panel), (tile-3, tile), color="#242b33"), (gap+i*tile, y))
        info = f"{side.title()}  /  {result['role']}     {result['common_px']} common px"
        if result["common_px"]:
            info += f"     {result['mean_before_deg']:.3f} to {result['mean_after_deg']:.3f} deg"
        draw.text((gap, y + tile + 7), info, "#17303f", font=small)
        x = gap + 640
        for i, name in enumerate(view["masks"]):
            draw.rectangle([x, y+tile+11, x+12, y+tile+23], COLORS[i % len(COLORS)])
            draw.text((x+19, y+tile+7), name, "#17303f", font=small)
            x += int(draw.textlength(name, font=small)) + 38
    sheet.save(dest)
    return results


def load_views(args, config):
    paths = priors.artifacts(priors.OUT)
    anchors = load_face_anchors(args.anchors) if args.part == "head" else None
    traits = load_traits_palette(args.traits)
    colors = (config.get("regions") or {}).get(args.part) or {}
    views = {}
    for side in ("front", "left", "right", "back"):
        right, eye = CAMERAS[side]
        name = f"{args.part}_{side}"
        image, _ = priors.reference(args.views_dir / f"{name}.png", None)
        rgb = np.asarray(image)
        ref = unit(priors.read_normals(paths[name], image.size))
        fg = ref.any(axis=2)
        if not fg.any() or (views and ref.shape != views["front"]["ref"].shape):
            raise ValueError(f"{name}: expected four registered views of equal dimensions")
        masks, suspect = visible_regions(rgb, fg, name, colors, anchors, traits)
        _, _, floor, scale = registration(config, args.part, len(ref))
        camera = (fg.shape, np.array([right, (0, 1, 0), eye]), floor, scale/1000)
        views[side] = dict(rgb=rgb, ref=ref, masks=masks, camera=camera, suspect=suspect)
    return views


def fit(args, out, temp, signature, publish, report_file, patch_file):
    initial = signature()
    snapshot = args.cage.read_bytes().decode("utf-8")
    cage = Cage(json.loads(snapshot))
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    views = load_views(args, config)
    for view in views.values():
        view["seed"] = Projection(cage, cage.p, cage.n, *view["camera"])
    delta, observations = collect(cage, views, args.holdout)
    delta[np.linalg.norm(delta, axis=1) <= 1e-9] = 0
    changes, offsets = {}, {}
    for mesh, section in cage.parts:
        name, region = mesh["name"], mesh["region"]
        if region and not any(region in view["masks"] for side, view in views.items() if side != args.holdout):
            raise ValueError(f"{name}: no reference color for region {region}")
        size = np.linalg.norm(delta[section], axis=1)
        ids = np.flatnonzero(size > 1e-9)
        changes[name] = {"vertices": len(size), "quads": len(mesh["quads"]), "moved": len(ids),
                         "max_mm": float(size.max()), "rms_mm": float(np.sqrt(np.mean(size**2)))}
        offsets[name] = [[int(i), *delta[section][i].tolist()] for i in ids]
    results = review(cage, views, delta, args.holdout, temp / "review.png")
    write_json(temp / "patch.json", {"status": "REVIEW", "cage": snapshot, "offsets_mm": offsets})
    if signature() != initial:
        raise ValueError("Inputs changed during normal fitting")
    try:
        priors.replace_file(temp / "review.png", out / "review.png")
        priors.replace_file(temp / "patch.json", patch_file)
        report = {
            "status": "REVIEW", "inputs": initial,
            "outputs": priors.fingerprints({"patch.json": patch_file, "review.png": out / "review.png"}),
            "training_vertices": observations, "meshes": changes, "views": results,
        }
        publish(report)
    except BaseException as exc:
        if patch_file.exists():
            try:
                write_json(patch_file, {"status": "INVALID"})
            except OSError:
                with contextlib.suppress(OSError):
                    patch_file.unlink(missing_ok=True)
        write_json(report_file, {"status": "ERROR", "failures": [diagnostic(exc)], "warnings": []})
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4)
    parser.add_argument("--views-dir", type=Path, default=Path("views"))
    parser.add_argument("--part", choices=("head",), default="head")
    parser.add_argument("--cage", type=Path)
    parser.add_argument("--job", help="Separate review directory for another cage, e.g. hair")
    parser.add_argument("--config", type=Path, default=Path("config/normal_draft.json"))
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--traits", type=Path)
    parser.add_argument("--holdout", choices=(*CAMERAS, "none"), default="right")
    parser.add_argument("--check", action="store_true", help="Check the input and candidate hashes before applying")
    args = parser.parse_args()
    if args.job is not None and not (args.job.isascii() and args.job.isidentifier()):
        parser.error("--job must be a single ASCII identifier")
    requested = [p for p in (args.anchors, args.traits) if p is not None]
    args.anchors = args.anchors or Path("config/face_anchors.json")
    args.traits = args.traits or Path("config/traits.json")
    args.cage = args.cage or Path(f"build/{args.part}_cage.json")
    out = OUTPUT / args.part
    if args.job:
        out /= args.job
    report = out / "fit_report.json"
    patch = out / "patch.json"
    sources = priors.reference_inputs(args.source, args.views_dir)
    files = [*sources.values(), args.config, args.cage, args.traits, args.anchors]
    if out.resolve() != Path.cwd().resolve() / out or any(p.resolve().is_relative_to(out.resolve()) for p in files):
        parser.error("Use an unlinked output directory distinct from inputs")

    def signature():
        for path in requested:
            if not path.is_file():
                raise ValueError(f"Missing input: {path.name}")
        evidence = priors.check(args, sources)
        return {"part": args.part, "job": args.job, "holdout": args.holdout, "source_crop": args.crop,
                "reference": evidence["output_sha256"], "rgb": evidence["input_sha256"],
                "config": priors.sha(args.config), "cage": priors.sha(args.cage),
                "traits": priors.sha(args.traits) if args.traits.is_file() else None,
                "anchors": priors.sha(args.anchors) if args.part == "head" and args.anchors.is_file() else None}

    try:
        if args.check:
            current = json.loads(report.read_text(encoding="utf-8"))
            if (current["status"] != "REVIEW" or current["inputs"] != signature()
                    or current["outputs"] != priors.fingerprints({n: out/n for n in ("patch.json", "review.png")})):
                raise ValueError("Stale fit; review the references and re-fit the unchanged cage")
        else:
            out.mkdir(parents=True, exist_ok=True)
            with report_outputs(report, inputs=files) as publish, TemporaryDirectory(dir=out) as temp:
                if patch.exists():
                    write_json(patch, {"status": "INVALID"})
                current = fit(args, out, Path(temp), signature, publish, report, patch)
    except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError) as exc:
        parser.error(diagnostic(exc))
    print("REVIEW:", out / "review.png", report)
    for name, stats in current["meshes"].items():
        print(f"{name}: {stats['moved']}/{stats['vertices']} moved, max {stats['max_mm']:.4f} mm")
    if not any(stats["moved"] for stats in current["meshes"].values()):
        print("No edits. Check registration, visible regions and pins; keep the base.")
    if args.holdout != "none":
        results = current["views"][args.holdout]["meshes"]
        for name, stats in current["meshes"].items():
            if not stats["moved"]:
                continue
            change = "no common pixels"
            if name in results:
                row = results[name]
                change = f"{row['mean_before_deg']:.3f} to {row['mean_after_deg']:.3f} deg ({row['common_px']} px)"
            print(f"  {args.holdout} holdout / {name}: {change}")


if __name__ == "__main__":
    main()
