"""Estimate conservative *visible* material regions from the approved RGB views only."""
import numpy as np
from scipy import ndimage as ndi

from .face_align import _aperture_to_raw
from .face_anchors import build_ref_view_prior, coarse_normalize, hex_to_lab
from .face_seg_front import segment_front_face
from .face_seg_profile import segment_profile_face
from .image_ops import rgb_to_lab


def _skin(rgb, fg, side, prior):
    coarse, mask, _, y0, scale, cx = coarse_normalize(rgb, fg)
    kwargs = dict(ref_prior=prior, coarse_meta=(*fg.shape, y0, scale, cx))
    if side == "front":
        seg = segment_front_face(coarse, mask, **kwargs)
        exposed = seg["exposed_skin"]
    else:
        seg = segment_profile_face(coarse, mask, facing_left=side == "left", **kwargs)
        exposed = seg["prof_skin"]
    if seg["ref_skin_seg_suspect"]:
        return np.zeros_like(fg), True
    return _aperture_to_raw(exposed, fg.shape, y0, scale, cx)[0], False


def _swatches(rgb, fg, colors, prior):
    if not isinstance(colors, dict):
        raise ValueError("Expected a region name to RGB swatches mapping")
    samples = {}
    for label, swatches in colors.items():
        if not label.isascii() or not label.isidentifier() or not isinstance(swatches, list) or not swatches:
            raise ValueError("Expected a named region with one or more RGB hex swatches")
        samples[label] = [hex_to_lab(c) for c in swatches]
        if any(c is None for c in samples[label]):
            raise ValueError(f"Invalid RGB swatch for {label}")
    if prior.get("skin_lab_prior") is not None:
        samples.setdefault("skin", []).append(prior["skin_lab_prior"])
    if prior.get("hair_labs_prior"):
        samples.setdefault("hair", []).extend(prior["hair_labs_prior"])
    anchors = prior.get("anchors") or {}
    h, w = fg.shape
    for label in ("skin", "hair"):
        for x, y in anchors.get(f"{label}_samples_xy") or []:
            i, j = int(y * h), int(x * w)
            if 0 <= i < h and 0 <= j < w and fg[i, j]:
                window = np.s_[max(0, i-2):i+3, max(0, j-2):j+3]
                color = np.median(rgb_to_lab(rgb[window][fg[window]][None])[0], axis=0)
                samples.setdefault(label, []).append(color)
    return samples


def visible_regions(rgb, fg, name, colors, anchors=None, traits=None):
    """Keep uncertain colors unassigned, not in whichever layer happens to lie underneath."""
    part, side = name.split("_")
    prior = build_ref_view_prior(name, anchors if part == "head" else None, traits) or {}
    samples = _swatches(rgb, fg, colors, prior)
    if not samples:
        # Per-view anchors need not exist on a rear or occluded view. Never borrow
        # an unlabelled camera's colors (in particular, the held-out camera's).
        return {}, False
    lab = rgb_to_lab(rgb[fg][None])[0]
    best = np.full(len(lab), np.inf)
    second = best.copy()
    winner = np.full(len(lab), -1)
    # Compare hues more strongly than painted shading. Don't resolve a tie by label order.
    weight2 = np.array([.36, 1., 1.], dtype=np.float32)
    for index, swatches in enumerate(samples.values()):
        dist2 = np.full(len(lab), np.inf)
        for swatch in swatches:
            diff = lab - swatch
            dist2 = np.minimum(dist2, np.sum(diff * diff * weight2, axis=1))
        dist = np.sqrt(dist2)
        second = np.minimum(second, np.maximum(best, dist))
        winner[dist < best] = index
        best = np.minimum(best, dist)
    winner[(best > 21) | (second - best < 4)] = -1
    labels = np.full(fg.shape, -1)
    labels[fg] = winner
    if part == "head":
        for x0, y0, x1, y1 in (prior.get("anchors") or {}).get("eye_boxes") or []:
            h, w = fg.shape
            labels[max(0, int(y0*h)):int(np.ceil(max(0, y1*h))),
                   max(0, int(x0*w)):int(np.ceil(max(0, x1*w)))] = -1
    masks = {}
    suspect = False
    for index, label in enumerate(samples):
        mask = labels == index
        if label == "skin" and part == "head":
            if side == "back":
                mask[:] = False
            elif mask.any():
                exposed, suspect = _skin(rgb, fg, side, prior)
                mask &= exposed
        # A mixed pixel on the border of a bang is neither cheek nor reliable hair evidence.
        masks[label] = ndi.binary_erosion(mask, iterations=max(1, round(min(mask.shape) / 400)))
    return masks, suspect
