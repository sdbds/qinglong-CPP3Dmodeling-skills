"""Extract the four head panels of docs/workflow/02-views.png for the normal draft experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


BOARD = Path(__file__).resolve().parents[1] / "docs/workflow/02-views.png"


def panel(board, left, right, center):
    # Locations in the published board, not in arbitrary user artwork.
    top, bottom, size = 177, 662, 512
    lines = (202, 438, 556)
    rgb = board[top:bottom, left:right].astype(np.float32)
    for line in lines:
        y = line - top
        for dy in (-1, 0, 1):
            rgb[y + dy] = ((2 - dy) * rgb[y - 2] + (2 + dy) * rgb[y + 2]) / 4
    bg = np.median(rgb[:10], axis=(0, 1))
    mask = np.max(np.abs(rgb - bg), axis=2) > 24
    labels, _ = ndi.label(ndi.binary_closing(mask, iterations=1))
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
    parser.add_argument("--cage", action="store_true", help="Use visible face samples instead of hand-traced layer polygons")
    args = parser.parse_args()
    work = args.workspace
    if any((work / name).exists() for name in ("config", "views")):
        parser.error("Use a fresh experiment directory; existing config/views are read-only")
    with Image.open(BOARD) as image:
        if image.size != (2368, 1752):
            parser.error("Unexpected board layout")
        board = np.asarray(image.convert("RGB"))
    head_frames = [(153, 649, 401), (699, 1169, 951), (1193, 1663, 1411), (1713, 2209, 1961)]
    (work / "views").mkdir(parents=True)
    (work / "config").mkdir()
    for side, frame in zip(("front", "left", "right", "back"), head_frames):
        panel(board, *frame).save(work / "views" / f"head_{side}.png")
    # Only the printed head registration measurements; these are not approved anatomy/face traces.
    registration = {"standing_height_m": 1.68, "head_height_crown_to_chin_m": .2567,
                    "head_top_px": 38, "head_chin_px": 392}
    if args.cage:
        # The crown and chin trace excludes the beret. The map coordinates above include it.
        anchors = json.loads(Path(__file__).with_name("normal-demo-anchors.json").read_text(encoding="utf-8"))
        registration["regions"] = {"head": {"hat": ["#3D4C7F", "#252437"]}}
        anatomy = {"head_height_crown_to_chin_m": .2567 * (391 - 62) / (392 - 38),
                   "head_params_mm": {"chinY": 1423.3}}
        traits = {"palette_srgb": {"skin": "#FDE9E5", "hair": "#BD3D35",
                                   "hair_shadow": "#88212A", "hair_highlight": "#EC7261"}}
        for key, data in {"face_anchors": anchors, "anatomy": anatomy, "traits": traits,
                          "normal_draft": registration}.items():
            with (work / f"config/{key}.json").open("x", encoding="utf-8") as file:
                json.dump(data, file, indent=2)
        return
    head_layers = json.loads(Path(__file__).with_name("normal-demo-layers.json").read_text(encoding="utf-8"))["head"]
    half, dy = 256, -164
    for layer in head_layers:
        for field in ("front", "left", "opening"):
            if field in layer:
                dx = half - head_frames[int(field == "left")][2]
                layer[field] = [[x + dx, y + dy] for x, y in layer[field]]
    registration["layers"] = {"head": head_layers}
    with (work / "config/normal_draft.json").open("x", encoding="utf-8") as file:
        json.dump(registration, file)


if __name__ == "__main__":
    main()
