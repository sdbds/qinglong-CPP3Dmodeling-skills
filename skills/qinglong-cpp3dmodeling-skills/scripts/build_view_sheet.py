"""Portable eight-view review plate. Guide lines aid inspection; they are not a verdict."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qa_lib.cv.fg_extract import load_rgb_fg
from qa_lib.reports import report_path


def make_sheet(views, anchors):
    size, header = 512, 42
    sheet = Image.new("RGB", (size * 4, (size + header) * 2), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for row, part in enumerate(("head", "body")):
        y = row * (size + header)
        guides = []
        for col, side in enumerate(("front", "left", "right", "back")):
            name = f"{part}_{side}"
            x = col * size
            rgb, fg, _ = load_rgb_fg(views / (name + ".png"))
            h, w = fg.shape
            if h != w or not fg.any():
                raise ValueError(f"{name}: expected a square view with a visible subject")
            tile = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
            sheet.paste(tile.resize((size, size), Image.Resampling.LANCZOS), (x, y + header))
            draw.text((x + 12, y + 9), f"{part.title()} / {side.title()}", fill="#183447", font=font)
            if col == 0:
                top, bottom = np.flatnonzero(fg.any(axis=1))[[0, -1]]
                guides = [top / h, (bottom + 1) / h]
                if part == "head":
                    if "chin_xy" in anchors:
                        guides.append(anchors["chin_xy"][1])
                    for box in anchors.get("eye_boxes", []):
                        guides.append((box[1] + box[3]) / 2)
        # One common registration per row. Do not recenter individual views.
        for v in guides:
            level = y + header + min(size - 1, round(v * size))
            for x in range(0, sheet.width, 12):
                draw.line((x, level, x + 6, level), fill="#00857c")
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=Path("views"))
    parser.add_argument("--anchors", type=Path, default=Path("config/face_anchors.json"))
    args = parser.parse_args()
    anchors = {}
    if args.anchors.is_file():
        anchors_doc = json.loads(args.anchors.read_text(encoding="utf-8-sig"))
        views = anchors_doc.get("views") if isinstance(anchors_doc, dict) else None
        front = None
        if isinstance(views, dict):
            for key in ("head_front", "front"):
                if isinstance(views.get(key), dict):
                    front = views[key]
                    break
        if front is None:
            raise ValueError(f"{report_path(args.anchors)} missing views.head_front (or views.front)")
        anchors = front
    sheet = make_sheet(args.views, anchors)
    output = args.views / "stage2_8views_review.png"
    sheet.save(output)
    print(report_path(output))


if __name__ == "__main__":
    main()
