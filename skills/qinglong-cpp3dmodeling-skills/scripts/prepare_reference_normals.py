"""Stage 2.5: estimate camera-space normals from the concept and four approved head views."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from qa_lib.cv.fg_extract import extract_fg_mask
from qa_lib.reports import diagnostic, report_outputs, report_path


OUT = Path("build/qa/stage2_5")
REPORT = OUT / "normal_report.json"
SHEET = "normal_review.png"
NAMES = ("source", "head_front", "head_left", "head_right", "head_back")
MODEL = Path("build/models/normal-model-vitb16_384.onnx")
MODEL_SHA256 = "3d37ecc812b6b50a09c514f3c8c8ad95da5cd6ae9b68c425bc52f1c9cd78c344"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_file(src, dst):
    src, dst = Path(src), Path(dst)
    for attempt in range(8):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.02 + 0.005 * attempt)


def load_model(path):
    if not path.is_file():
        raise ValueError("Missing DAViD normal model; see references/reference-normals.md or use --normals-dir")
    if sha(path) != MODEL_SHA256:
        raise ValueError("Expected the DAViD Base surface normal model; checksum mismatch")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("Local inference requires onnxruntime; see references/reference-normals.md") from exc
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def predict(rgb, session):
    # DAViD takes square BGR floats. Undo only our padding, never reframe the subject.
    fit = ImageOps.contain(rgb, (512, 512), Image.Resampling.BILINEAR)
    w, h = fit.size
    x, y = (512 - w) // 2, (512 - h) // 2
    padded = np.pad(np.asarray(fit), ((y, 512 - h - y), (x, 512 - w - x), (0, 0)), mode="edge")
    batch = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    result, = session.run(["output"], {"input": batch})
    if result.shape != (1, 3, 512, 512) or not np.isfinite(result).all():
        raise ValueError("Invalid surface normal prediction")
    planes = result[0, :, y:y + h, x:x + w]
    return np.stack([np.asarray(Image.fromarray(p).resize(rgb.size, Image.Resampling.BICUBIC))
                     for p in planes], axis=-1)


def read_normals(path, size=None, mask=None):
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode not in ("RGB", "RGBA") or (size and im.size != size):
            raise ValueError(f"{path.name}: expected an aligned RGB or RGBA normal PNG")
        pixels = np.asarray(im.convert("RGBA"))
    xyz = pixels[:, :, :3].astype(np.float32) / 127.5 - 1
    # Reject arbitrary color images rather than projecting their colors onto a sphere.
    valid = (pixels[:, :, 3] >= 128) & (np.abs(np.linalg.norm(xyz, axis=2) - 1) <= .1)
    if mask is not None:
        valid &= mask
    xyz[~valid] = 0
    return xyz


def encode(xyz, foreground, name):
    # Keep invalid samples black; normalizing a zero vector would invent a direction.
    length = np.linalg.norm(xyz, axis=2)
    valid = foreground & (length > 1e-5)
    if not valid.any() or valid.sum() < .8 * foreground.sum():
        raise ValueError(f"{name}: missing foreground or insufficient valid normal coverage")
    vectors = xyz[valid] / length[valid, None]
    if np.median(vectors[:, 2]) <= 0 or np.max(np.ptp(vectors, axis=0)) < .05:
        raise ValueError(f"{name}: reversed Z or flat normal field")
    result = np.zeros(xyz.shape, dtype=np.uint8)
    result[valid] = np.rint((vectors + 1) * 127.5).astype(np.uint8)
    return Image.fromarray(result)


def reference(path, crop):
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im)
        if crop:
            x0, y0, x1, y1 = crop
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise ValueError("Crop must be inside the oriented source illustration")
            image = image.crop(crop)
        rgba = image.convert("RGBA")
    mask = extract_fg_mask(rgba, detect_interior_pockets=True)
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb, mask


def fingerprints(paths):
    return {name: sha(path) for name, path in paths.items()}


def artifacts(root):
    return {**{n: root / "normals" / f"{n}.png" for n in NAMES}, "review": root / SHEET}


def prepare(args, inputs, supplied, temp):
    signature = fingerprints(inputs)
    if supplied:
        method = {"provided_sha256": fingerprints(supplied)}
        session = None
    else:
        session = load_model(args.model or MODEL)
        method = {"model": "DAViD Base surface normals", "sha256": MODEL_SHA256}

    size, header = 320, 36
    rows = (len(NAMES) + 2) // 3
    sheet = Image.new("RGB", (6 * size, rows * (size + header)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    outputs = artifacts(temp)
    (temp / "normals").mkdir()
    for i, (name, path) in enumerate(inputs.items()):
        rgb, mask = reference(path, args.crop if name == "source" else None)
        xyz = read_normals(supplied[name], rgb.size, mask) if supplied else predict(rgb, session)
        normal = encode(xyz, mask, name)
        normal.save(outputs[name])
        x, y = (i % 3) * 2 * size, (i // 3) * (size + header)
        draw.text((x + 10, y + 6), name.replace("_", " ").title(), fill="#183447", font=font)
        for dx, tile, bg in ((0, rgb, "white"), (size, normal, "black")):
            sheet.paste(ImageOps.pad(tile, (size, size), color=bg), (x + dx, y + header))
    sheet.save(outputs["review"])
    if signature != fingerprints(inputs) or (supplied and method["provided_sha256"] != fingerprints(supplied)):
        raise ValueError("Reference changed during normal estimation")
    report = {"status": "REVIEW", "space": "camera: +X right, +Y up, +Z toward viewer",
              "source": report_path(args.source), "source_crop": args.crop, "method": method,
              "input_sha256": signature, "output_sha256": fingerprints(outputs)}
    (OUT / "normals").mkdir(exist_ok=True)
    for path in outputs.values():
        replace_file(path, OUT / path.relative_to(temp))
    return report


def reference_inputs(source, views_dir):
    return {n: source if n == "source" else views_dir / f"{n}.png" for n in NAMES}


def check(args, inputs):
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if (report.get("status") != "REVIEW" or report.get("source_crop") != args.crop
            or report.get("input_sha256") != fingerprints(inputs)
            or report.get("output_sha256") != fingerprints(artifacts(OUT))):
        raise ValueError("Stale normal references; prepare and review again")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original concept illustration")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Select one panel of the original only")
    parser.add_argument("--views-dir", type=Path, default=Path("views"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model", type=Path, help=f"Local DAViD Base ONNX file (default: {MODEL})")
    mode.add_argument("--normals-dir", type=Path, help="Import matching camera-space normals instead")
    mode.add_argument("--check", action="store_true", help="Check current reference and output hashes only")
    args = parser.parse_args()
    inputs = reference_inputs(args.source, args.views_dir)
    supplied = {n: args.normals_dir / f"{n}.png" for n in NAMES} if args.normals_dir else {}
    files = [*inputs.values(), *supplied.values()]
    if not args.normals_dir:
        files.append(args.model or MODEL)
    root = OUT.resolve()
    if (root != Path.cwd().resolve() / OUT
            or (OUT / "normals").resolve() != root / "normals"
            or any(p.resolve().is_relative_to(root) for p in files)):
        parser.error("Keep the reference inputs separate from the Stage 2.5 outputs")
    try:
        if args.check:
            check(args, inputs)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            with report_outputs(REPORT, inputs=files) as publish, TemporaryDirectory(dir=OUT) as temp:
                publish(prepare(args, inputs, supplied, Path(temp)))
    except Exception as exc:
        parser.error(diagnostic(exc))
    print("REVIEW:", OUT / SHEET, REPORT)


if __name__ == "__main__":
    main()
