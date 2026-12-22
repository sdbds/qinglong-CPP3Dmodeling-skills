"""Extract the eight panels of docs/workflow/02-views.png for the normal draft experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


BOARD = Path(__file__).resolve().parents[1] / "docs/workflow/02-views.png"


def panel(board, left, right, center, is_head):
    # Locations in the published board, not in arbitrary user artwork.
    top, bottom, size = (177, 662, 512) if is_head else (781, 1608, 864)
    lines = (202, 438, 556) if is_head else (798, 879, 919, 936, 996, 1068, 1099, 1140, 1324, 1448, 1533, 1592)
    rgb = board[top:bottom, left:right].astype(np.float32)
    for line in lines:
        y = line - top
        for dy in (-1, 0, 1):
            rgb[y + dy] = ((2 - dy) * rgb[y - 2] + (2 + dy) * rgb[y + 2]) / 4
    bg = np.median(rgb[:10], axis=(0, 1))
    mask = np.max(np.abs(rgb - bg), axis=2) > (24 if is_head else 12)
    if not is_head:
        mask[1594 - top:] = False
    labels, _ = ndi.label(ndi.binary_closing(mask, iterations=1 if is_head else 2))
    subject = labels == (1 + np.argmax(np.bincount(labels.ravel())[1:]))
    subject = ndi.binary_fill_holes(subject)
    rgba = np.zeros((size, size, 4), np.uint8)
    y0, x0 = (size - len(rgb)) // 2, size // 2 - (center - left)
    tile = rgba[y0:y0 + len(rgb), x0:x0 + rgb.shape[1]]
    tile[:, :, :3] = rgb
    tile[:, :, 3] = subject * 255
    return Image.fromarray(rgba)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="New experiment directory, not an avatar project")
    work = parser.parse_args().workspace
    if any((work / name).exists() for name in ("config", "views")):
        parser.error("Use a fresh experiment directory; existing config/views are read-only")
    with Image.open(BOARD) as image:
        if image.size != (2368, 1752):
            parser.error("Unexpected board layout")
        board = np.asarray(image.convert("RGB"))
    cells = {
        "head": [(153, 649, 401), (699, 1169, 951), (1193, 1663, 1411), (1713, 2209, 1961)],
        "body": [(147, 855, 501), (867, 1175, 1003), (1187, 1495, 1359), (1507, 2215, 1861)],
    }
    (work / "views").mkdir(parents=True)
    (work / "config").mkdir()
    for part, frames in cells.items():
        for side, frame in zip(("front", "left", "right", "back"), frames):
            panel(board, *frame, part == "head").save(work / "views" / f"{part}_{side}.png")
    # Only the printed registration measurements; these are not approved anatomy/face traces.
    registration = {"standing_height_m": 1.68, "head_height_crown_to_chin_m": .2567,
                    "head_top_px": 38, "head_chin_px": 392, "body_top_px": 35, "body_sole_px": 829}
    layers = json.loads(Path(__file__).with_name("normal-demo-layers.json").read_text(encoding="utf-8"))
    for part, items in layers.items():
        half, dy = (256, -164) if part == "head" else (432, -763)
        for layer in items:
            for field in ("front", "left", "opening"):
                if field in layer:
                    dx = half - cells[part][int(field == "left")][2]
                    layer[field] = [[x + dx, y + dy] for x, y in layer[field]]
    registration["layers"] = layers
    with (work / "config/normal_draft.json").open("x", encoding="utf-8") as file:
        json.dump(registration, file)


if __name__ == "__main__":
    main()
