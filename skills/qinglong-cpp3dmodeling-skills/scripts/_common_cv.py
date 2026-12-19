#!/usr/bin/env python3
"""Backward-compatible re-export facade for shared computer-vision utilities.

All implementations live in `qa_lib.cv.image_ops` and `qa_lib.cv.fg_extract`.
"""

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qa_lib.cv import (  # noqa: E402,F401
    _CONN4,
    _CONN8,
    _HAS_SCIPY,
    _estimate_backdrop_field,
    _estimate_backdrop_rgb,
    _flood_border_bg,
    _has_large_fg_component,
    _has_meaningful_alpha_border,
    _ndi,
    _ndimage,
    _rgb_max_grad,
    _strip_fg_specks,
    _strip_small_fg_specks_numpy,
    _validate_pocket_components,
    configure_utf8_stdio,
    dilate1,
    erode,
    erode1,
    extract_fg_mask,
    fill_internal_holes,
    flood_from_seeds,
    gaussian_blur,
    keep_significant_components,
    label_components,
    largest_component,
    load_rgb_fg,
    resample_array,
    rgb_to_lab,
    row_bounds_vectorized,
    sanitize_json_obj,
    sobel_grad,
)

__all__ = [
    "_CONN4",
    "_CONN8",
    "_HAS_SCIPY",
    "_ndi",
    "_ndimage",
    "_rgb_max_grad",
    "_estimate_backdrop_rgb",
    "_flood_border_bg",
    "_has_meaningful_alpha_border",
    "_validate_pocket_components",
    "_has_large_fg_component",
    "_strip_small_fg_specks_numpy",
    "_strip_fg_specks",
    "_estimate_backdrop_field",
    "configure_utf8_stdio",
    "rgb_to_lab",
    "sobel_grad",
    "gaussian_blur",
    "dilate1",
    "erode1",
    "erode",
    "label_components",
    "flood_from_seeds",
    "largest_component",
    "keep_significant_components",
    "fill_internal_holes",
    "extract_fg_mask",
    "load_rgb_fg",
    "resample_array",
    "row_bounds_vectorized",
    "sanitize_json_obj",
]
