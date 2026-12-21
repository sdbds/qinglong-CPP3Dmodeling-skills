"""Shared constants, reference prior/anchor loading, crown estimation, and headwear coverage for face likeness QA."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from ..reports import report_path

from .fg_extract import load_rgb_fg
from .image_ops import (
    dilate1,
    erode1,
    fill_internal_holes,
    label_components,
    largest_component,
    resample_array,
    rgb_to_lab,
    row_bounds_vectorized,
)

OUT_H = 512
OUT_W = 512
CROWN_Y_DST = 76.0
CHIN_Y_DST = 412.0
HEAD_SPAN_PX = CHIN_Y_DST - CROWN_Y_DST  # 336 px == physical crown-to-chin height (76px headroom preserves tall hats/berets!)
_W_LAB = np.array([1.0, 2.0, 2.0], dtype=np.float32)


def calc_iou(a, b):
    u = int((a | b).sum())
    return float((a & b).sum()) / float(u) if u > 0 else 0.0


def load_rgb_fg_holefilled(path, bg_tol=16.0):
    return load_rgb_fg(path, bg_tol=bg_tol, detect_interior_pockets=False)


def load_head_calibration(render_path, view, mask_path=None):
    """Use projected landmarks only for the exact pixels recorded by the verifier."""
    report = Path(render_path).parent / "verify_report.json"
    if not report.is_file():
        return None
    try:
        camera = json.loads(report.read_text(encoding="utf-8-sig"))["headCalibration"][view]
        x, y, span = (float(camera[k]) for k in ("chinX", "chinY", "spanMm"))
        if not (0 < x < 1 and 0 < y < 1 and 0 < span < math.inf):
            return None
        for key, file in (("sha256", render_path), ("maskSha256", mask_path)):
            if file and camera[key] != hashlib.sha256(Path(file).read_bytes()).hexdigest():
                return None
        return x, y, span
    except (OSError, KeyError, TypeError, ValueError):
        return None


def load_semantic_mask_aligned(mask_path, target_hw):
    """Load semantic mask PNG and resize with NEAREST if dimensions differ from target render."""
    if not mask_path or not os.path.exists(mask_path):
        return None
    with Image.open(mask_path) as raw_im:
        img = raw_im.convert("RGB")
    th, tw = target_hw
    if img.height != th or img.width != tw:
        img = img.resize((tw, th), Image.Resampling.NEAREST)
    return np.asarray(img, dtype=np.float32)


def hex_to_lab(hex_str):
    """Parse #RRGGBB or #RGB sRGB hex string into CIELAB float32 array, or None if invalid."""
    if not isinstance(hex_str, str):
        return None
    s = hex_str.strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        return None
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
    except ValueError:
        return None
    rgb = np.array([[[float(r), float(g), float(b)]]], dtype=np.float32)
    return rgb_to_lab(rgb)[0, 0]


def load_traits_palette(traits_path):
    """Load skin and hair Lab prototypes from config/traits.json palette_srgb."""
    if not traits_path or not os.path.isfile(traits_path):
        return None
    with open(traits_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    pal = data.get("palette_srgb") if isinstance(data, dict) else None
    if not isinstance(pal, dict):
        return None

    skin_hex = pal.get("skin")
    skin_lab = hex_to_lab(skin_hex) if isinstance(skin_hex, str) else None

    hair_keys = (
        "hair", "hair_outer", "hair_inner", "hair_base", "hair_tip",
        "hair_highlight", "hair_mid", "hair_shadow", "hair_accent",
        "forelock", "bangs",
    )
    acc_words = frozenset((
        "ribbon", "clip", "pin", "band", "bow", "tie",
        "ornament", "flower", "acc", "accessory", "bell", "cuff",
    ))

    def _is_hair_accessory_key(kl_str):
        toks = [t for t in kl_str.replace("-", "_").replace(" ", "_").split("_") if t]
        for t in toks:
            if t in acc_words or (t.endswith("s") and t[:-1] in acc_words):
                return True
        if kl_str.startswith("hair"):
            rem = kl_str[4:].lstrip("_- ")
            if rem in acc_words or (rem.endswith("s") and rem[:-1] in acc_words):
                return True
        return False

    hair_labs = []
    bridge_candidates = []
    seen_hex = set()
    for k, v in pal.items():
        if not isinstance(v, str):
            continue
        kl = k.lower()
        if (kl in hair_keys or kl.startswith("hair")) and not _is_hair_accessory_key(kl):
            hl = hex_to_lab(v)
            if hl is not None:
                hx = v.strip().upper()
                if hx not in seen_hex:
                    seen_hex.add(hx)
                    hair_labs.append(hl)
                    is_white_highlight = (
                        kl in ("forelock", "hair_highlight", "hair_accent", "hair_inner")
                        and float(hl[0]) > 90.0
                        and float(np.hypot(hl[1], hl[2])) < 6.0
                    )
                    bridge_candidates.append((hl, is_white_highlight))

    non_white = [hl for hl, is_wh in bridge_candidates if not is_wh]
    bridge_hair_labs = non_white if non_white else [hl for hl, _ in bridge_candidates]
    return {
        "path": report_path(traits_path),
        "skin_hex": skin_hex,
        "skin_lab": skin_lab,
        "hair_labs": hair_labs,
        "bridge_hair_labs": bridge_hair_labs,
    }


def load_face_anchors(anchors_path):
    """Load & validate LLM-authored normalized [0..1] semantic face/eye/chin/skin/hair anchors."""
    if not anchors_path or not os.path.isfile(anchors_path):
        return None
    with open(anchors_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("face_anchors JSON root must be an object")

    def _chk_pt(pt, label):
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            raise ValueError(f"Invalid anchor point {label}: expected [x, y]")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y) and -0.05 <= x <= 1.05 and -0.05 <= y <= 1.05):
            raise ValueError(f"Anchor point {label} out of [0..1] bounds: [{x}, {y}]")
        return x, y

    def _chk_box(bx, label):
        if not isinstance(bx, (list, tuple)) or len(bx) < 4:
            raise ValueError(f"Invalid anchor box {label}: expected [x0, y0, x1, y1]")
        vals = [float(v) for v in bx[:4]]
        if not all(math.isfinite(v) and -0.05 <= v <= 1.05 for v in vals):
            raise ValueError(f"Anchor box {label} out of [0..1] bounds: {vals}")

    def _chk_view(vd, vlabel):
        if not isinstance(vd, dict):
            return
        chin_y = crown_y = None
        if vd.get("chin_xy") is not None:
            _, chin_y = _chk_pt(vd["chin_xy"], f"{vlabel}.chin_xy")
        if vd.get("crown_xy") is not None:
            _, crown_y = _chk_pt(vd["crown_xy"], f"{vlabel}.crown_xy")
        if chin_y is not None and crown_y is not None and chin_y <= crown_y:
            raise ValueError(f"Invalid {vlabel} anchors: chin_xy.y ({chin_y}) <= crown_xy.y ({crown_y})")
        if vd.get("nose_tip_xy") is not None:
            _chk_pt(vd["nose_tip_xy"], f"{vlabel}.nose_tip_xy")
        if vd.get("face_box") is not None:
            _chk_box(vd["face_box"], f"{vlabel}.face_box")
        for k in ("eye_boxes", "non_face_boxes"):
            if vd.get(k) is not None:
                if not isinstance(vd[k], list):
                    raise ValueError(f"Invalid {vlabel}.{k}: expected list")
                for bi, b in enumerate(vd[k]):
                    _chk_box(b, f"{vlabel}.{k}[{bi}]")
        for k in ("skin_samples_xy", "hair_samples_xy"):
            if vd.get(k) is not None:
                if not isinstance(vd[k], list):
                    raise ValueError(f"Invalid {vlabel}.{k}: expected list")
                for pi, p in enumerate(vd[k]):
                    _chk_pt(p, f"{vlabel}.{k}[{pi}]")

    for k, v in data.items():
        if k == "views" and isinstance(v, dict):
            for vk, vv in v.items():
                _chk_view(vv, f"views.{vk}")
        elif isinstance(v, dict):
            _chk_view(v, k)
    return data


def _extract_view_anchors(anchors_data, view_name):
    if not isinstance(anchors_data, dict):
        return None
    short_name = view_name.replace("head_", "", 1) if view_name.startswith("head_") else view_name
    long_name = view_name if view_name.startswith("head_") else f"head_{short_name}"
    cand_keys = (view_name, short_name, long_name)
    for k in cand_keys:
        v = anchors_data.get(k)
        if isinstance(v, dict):
            return v
    views_sub = anchors_data.get("views")
    if isinstance(views_sub, dict):
        for k in cand_keys:
            v = views_sub.get(k)
            if isinstance(v, dict):
                return v
    return None


def build_ref_view_prior(view_name, anchors_data=None, traits_data=None, ref_skin_hex=None):
    """Merge per-view anchors, traits.json palette, and --ref-skin-hex into a clean reference prior."""
    view_a = _extract_view_anchors(anchors_data, view_name)
    has_spatial = False
    if isinstance(view_a, dict):
        for k in ("face_box", "eye_boxes", "chin_xy", "crown_xy", "nose_tip_xy", "skin_samples_xy", "hair_samples_xy", "non_face_boxes"):
            val = view_a.get(k)
            if isinstance(val, (list, tuple)) and len(val) > 0:
                has_spatial = True
                break

    skin_lab_prior = None
    if ref_skin_hex:
        skin_lab_prior = hex_to_lab(ref_skin_hex)
    if skin_lab_prior is None and isinstance(view_a, dict) and isinstance(view_a.get("skin_hex"), str):
        skin_lab_prior = hex_to_lab(view_a["skin_hex"])
    if skin_lab_prior is None and isinstance(anchors_data, dict) and isinstance(anchors_data.get("skin_hex"), str):
        skin_lab_prior = hex_to_lab(anchors_data["skin_hex"])
    if skin_lab_prior is None and isinstance(traits_data, dict) and traits_data.get("skin_lab") is not None:
        skin_lab_prior = traits_data["skin_lab"]

    hair_labs_prior = []
    bridge_hair_labs_prior = []
    for src in (view_a, anchors_data):
        if isinstance(src, dict) and isinstance(src.get("hair_hexes"), list):
            for hx in src["hair_hexes"]:
                hl = hex_to_lab(hx)
                if hl is not None:
                    hair_labs_prior.append(hl)
                    if not (float(hl[0]) > 92.0 and float(np.hypot(hl[1], hl[2])) < 5.0):
                        bridge_hair_labs_prior.append(hl)
    if isinstance(traits_data, dict):
        hair_labs_prior.extend(traits_data.get("hair_labs") or [])
        bridge_hair_labs_prior.extend(traits_data.get("bridge_hair_labs") or [])
    if not bridge_hair_labs_prior and hair_labs_prior:
        bridge_hair_labs_prior = list(hair_labs_prior)

    if not has_spatial and skin_lab_prior is None and not hair_labs_prior:
        return None
    return {
        "view_name": view_name,
        "anchors": view_a,
        "has_anchors": has_spatial,
        "skin_lab_prior": skin_lab_prior,
        "hair_labs_prior": hair_labs_prior,
        "bridge_hair_labs_prior": bridge_hair_labs_prior,
    }


def map_norm_pt_to_coarse(nx, ny, orig_h, orig_w, y0, scale, cx):
    """Map normalized [0..1] original-image coordinates into 512x512 coarse_normalize coordinates."""
    ox = float(nx) * float(orig_w)
    oy = float(ny) * float(orig_h)
    cx_c = (ox - float(cx)) * float(scale) + float(OUT_W) * 0.5
    cy_c = (oy - float(y0)) * float(scale)
    return float(cx_c), float(cy_c)


def map_norm_box_to_coarse(box_norm, orig_h, orig_w, y0, scale, cx, pad_frac=0.0, max_h=OUT_H, max_w=OUT_W):
    """Map normalized [x0, y0, x1, y1] box into clamped integer [ix0, iy0, ix1, iy1] in 512x512 coarse space."""
    if not isinstance(box_norm, (list, tuple)) or len(box_norm) < 4:
        return None
    x0, y0_c = map_norm_pt_to_coarse(box_norm[0], box_norm[1], orig_h, orig_w, y0, scale, cx)
    x1, y1_c = map_norm_pt_to_coarse(box_norm[2], box_norm[3], orig_h, orig_w, y0, scale, cx)
    lo_x, hi_x = min(x0, x1), max(x0, x1)
    lo_y, hi_y = min(y0_c, y1_c), max(y0_c, y1_c)
    if pad_frac > 0.0:
        px = (hi_x - lo_x) * pad_frac
        py = (hi_y - lo_y) * pad_frac
        lo_x -= px
        hi_x += px
        lo_y -= py
        hi_y += py
    ix0 = max(0, min(max_w, int(round(lo_x))))
    iy0 = max(0, min(max_h, int(round(lo_y))))
    ix1 = max(0, min(max_w, int(round(hi_x))))
    iy1 = max(0, min(max_h, int(round(hi_y))))
    if ix1 <= ix0 + 1 or iy1 <= iy0 + 1:
        return None
    return ix0, iy0, ix1, iy1


def map_norm_pt_to_aligned(nx, ny, orig_h, orig_w, anchor_raw, iso_scale, cx_raw, y_dst=CROWN_Y_DST):
    """Map normalized [0..1] original-image coordinates into crown-to-chin aligned 512x512 coordinates."""
    ox = float(nx) * float(orig_w)
    oy = float(ny) * float(orig_h)
    ax = (ox - float(cx_raw)) * float(iso_scale) + float(OUT_W) * 0.5
    ay = (oy - float(anchor_raw)) * float(iso_scale) + float(y_dst)
    return float(ax), float(ay)


def map_norm_box_to_aligned(box_norm, orig_h, orig_w, anchor_raw, iso_scale, cx_raw, y_dst=CROWN_Y_DST):
    if not isinstance(box_norm, (list, tuple)) or len(box_norm) < 4:
        return None
    x0, y0_a = map_norm_pt_to_aligned(box_norm[0], box_norm[1], orig_h, orig_w, anchor_raw, iso_scale, cx_raw, y_dst=y_dst)
    x1, y1_a = map_norm_pt_to_aligned(box_norm[2], box_norm[3], orig_h, orig_w, anchor_raw, iso_scale, cx_raw, y_dst=y_dst)
    ix0 = max(0, min(OUT_W, int(round(min(x0, x1)))))
    iy0 = max(0, min(OUT_H, int(round(min(y0_a, y1_a)))))
    ix1 = max(0, min(OUT_W, int(round(max(x0, x1)))))
    iy1 = max(0, min(OUT_H, int(round(max(y0_a, y1_a)))))
    if ix1 <= ix0 + 1 or iy1 <= iy0 + 1:
        return None
    return ix0, iy0, ix1, iy1


def _is_colored_semantic_mask(mask_rgb):
    if mask_rgb is None:
        return False
    d01 = np.abs(mask_rgb[..., 0] - mask_rgb[..., 1])
    d12 = np.abs(mask_rgb[..., 1] - mask_rgb[..., 2])
    d02 = np.abs(mask_rgb[..., 0] - mask_rgb[..., 2])
    return bool(np.sum(np.maximum(d01, np.maximum(d12, d02)) > 40.0) >= 20)


def _compute_min_dist_to_labs(lab, labs_list):
    if not labs_list:
        return np.full(lab.shape[:2], 999.0, dtype=np.float32)
    best = None
    for hl in labs_list:
        d = np.linalg.norm((lab - hl[None, None, :]) * _W_LAB[None, None, :], axis=2)
        best = d if best is None else np.minimum(best, d)
    return best


def _sample_patch_labs(fg, lab, grad, pts_coarse, non_face_mask=None, max_grad=8.0, radius=2):
    """Sample per-point median CIELAB in a (2*radius+1)^2 patch, preferring smooth low-gradient hits."""
    H, W = fg.shape
    clean_out = []
    dirty_out = []
    valid_dom = fg & (~non_face_mask) if non_face_mask is not None else fg
    for px, py in pts_coarse:
        ix = int(round(px))
        iy = int(round(py))
        x0, x1 = max(0, ix - radius), min(W, ix + radius + 1)
        y0, y1 = max(0, iy - radius), min(H, iy + radius + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        m_g = valid_dom[y0:y1, x0:x1] & (grad[y0:y1, x0:x1] < max_grad)
        pix = lab[y0:y1, x0:x1][m_g]
        if len(pix) >= 3:
            clean_out.append(np.median(pix, axis=0).astype(np.float32))
        else:
            pix_fb = lab[y0:y1, x0:x1][valid_dom[y0:y1, x0:x1]]
            if len(pix_fb) > 0:
                dirty_out.append(np.median(pix_fb, axis=0).astype(np.float32))
    return clean_out if clean_out else dirty_out


def _filter_sampled_skins(sampled_skins, skin_lab_prior, hair_labs, explicit_hair):
    """Reject noisy skin anchor samples that landed on hair/outlines when a skin prior exists."""
    if not sampled_skins:
        return []
    if skin_lab_prior is None:
        return sampled_skins
    kept = []
    for sl in sampled_skins:
        d_p = float(np.linalg.norm((sl - skin_lab_prior) * _W_LAB))
        if d_p > 22.0:
            continue
        if explicit_hair and hair_labs:
            d_h = min(float(np.linalg.norm((sl - hl) * _W_LAB)) for hl in hair_labs)
            if d_h < d_p * 0.90:
                continue
        kept.append(sl)
    return kept


def _detect_eye_y_prior(fg, lab, grad, view_mode="front", facing_left=True, non_face_mask=None):
    """Scan H*0.16..0.72 for dark/high-contrast eye pockets to avoid chest-hair/lower-mane lock-on."""
    H, W = fg.shape
    L = lab[..., 0]
    fg_int = erode1(erode1(fg))
    if non_face_mask is not None:
        fg_int = fg_int & (~non_face_mask)
    if not np.any(fg_int):
        return None
    win_h = max(16, int(0.06 * H))
    y_lo = int(H * 0.16)
    y_scan_end = int(H * 0.72)
    y_hi = y_scan_end - win_h + 1
    if y_hi <= y_lo:
        return None

    dark = fg_int & (L < 35.0)
    hgrad = fg_int & (grad > 18.0)

    if view_mode == "front":
        scan_box = fg_int[y_lo:y_scan_end, int(W * 0.24):int(W * 0.76)]
        dark_frac = (
            float(np.mean(L[y_lo:y_scan_end, int(W * 0.24):int(W * 0.76)][scan_box] < 35.0))
            if np.any(scan_box) else 0.0
        )
        if dark_frac < 0.40:
            cue = dark.astype(np.float32) + 0.30 * hgrad.astype(np.float32)
        else:
            cue = hgrad.astype(np.float32) + 0.35 * (fg_int & (L > 58.0)).astype(np.float32)
        lx0, lx1 = int(W * 0.22), int(W * 0.48)
        rx0, rx1 = int(W * 0.52), int(W * 0.78)
        best_bi_y, best_bi_sc = None, -1.0
        best_avg_y, best_avg_sc = None, -1.0
        for y in range(y_lo, y_hi, 4):
            cl = float(cue[y:y + win_h, lx0:lx1].sum())
            cr = float(cue[y:y + win_h, rx0:rx1].sum())
            sc_bi = min(cl, cr)
            sc_avg = 0.5 * (cl + cr)
            if sc_bi > best_bi_sc:
                best_bi_sc = sc_bi
                best_bi_y = y + win_h * 0.5
            if sc_avg > best_avg_sc:
                best_avg_sc = sc_avg
                best_avg_y = y + win_h * 0.5
        if best_bi_sc >= 20.0:
            return float(best_bi_y)
        if best_avg_sc >= 25.0:
            return float(best_avg_y)
        return None

    ant_depth = max(24, int(W * 0.20))
    eff_fg = fg & (~non_face_mask) if non_face_mask is not None else fg
    has_r, xmin_r, xmax_r, cnt_r = row_bounds_vectorized(eff_fg)
    if facing_left:
        ax0 = xmin_r
        ax1 = np.minimum(W, xmin_r + ant_depth)
    else:
        ax1 = xmax_r + 1
        ax0 = np.maximum(0, ax1 - ant_depth)
    valid_r = has_r & (cnt_r > 4) & (ax1 > ax0)
    # Compute profile dark_frac strictly over the anterior facial band (not dark rear hair!)
    x_idx = np.arange(W)[None, :]
    ant_band_sub = (
        valid_r[y_lo:y_scan_end, None]
        & (x_idx >= ax0[y_lo:y_scan_end, None])
        & (x_idx < ax1[y_lo:y_scan_end, None])
    )
    ant_scan = fg_int[y_lo:y_scan_end, :] & ant_band_sub
    dark_frac = float(np.mean(L[y_lo:y_scan_end, :][ant_scan] < 35.0)) if np.any(ant_scan) else 0.0
    if dark_frac < 0.40:
        cue = dark.astype(np.float32) + 0.30 * hgrad.astype(np.float32)
    else:
        cue = hgrad.astype(np.float32) + 0.35 * (fg_int & (L > 58.0)).astype(np.float32)

    # Vectorized row cue sum via prefix sum along X (eliminates nested per-row Python np.where loops)
    cue_cs = np.pad(np.cumsum(cue, axis=1, dtype=np.float64), ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    rows_arange = np.arange(H)
    row_scores = np.where(valid_r, cue_cs[rows_arange, np.clip(ax1, 0, W)] - cue_cs[rows_arange, np.clip(ax0, 0, W)], 0.0)
    row_cs = np.pad(np.cumsum(row_scores, dtype=np.float64), (1, 0), mode="constant", constant_values=0.0)
    ys_cand = np.arange(y_lo, y_hi, 4)
    if len(ys_cand) == 0:
        return None
    win_scores = row_cs[ys_cand + win_h] - row_cs[ys_cand]
    best_i = int(np.argmax(win_scores))
    best_sc = float(win_scores[best_i])
    best_y = float(ys_cand[best_i]) + win_h * 0.5
    return float(best_y) if best_sc >= 25.0 else None


def _map_anchors_to_coarse(ref_prior, coarse_meta, H, W):
    """Map optional normalized anchors from ref_prior into 512x512 coarse working coordinates."""
    out = {
        "has_anchors": False,
        "face_box": None,
        "eye_boxes": [],
        "non_face_mask": np.zeros((H, W), dtype=bool),
        "chin_y": None,
        "crown_y": None,
        "nose_tip": None,
        "skin_samples": [],
        "hair_samples": [],
    }
    if not ref_prior or not ref_prior.get("anchors") or coarse_meta is None:
        return out
    orig_h, orig_w, y0_c, scale_c, cx_c = coarse_meta
    anc = ref_prior["anchors"]
    out["has_anchors"] = bool(ref_prior.get("has_anchors", False))
    if anc.get("face_box"):
        out["face_box"] = map_norm_box_to_coarse(anc["face_box"], orig_h, orig_w, y0_c, scale_c, cx_c, pad_frac=0.04, max_h=H, max_w=W)
    for eb in (anc.get("eye_boxes") or []):
        mb = map_norm_box_to_coarse(eb, orig_h, orig_w, y0_c, scale_c, cx_c, pad_frac=0.0, max_h=H, max_w=W)
        if mb is not None:
            out["eye_boxes"].append(mb)
    for nfb in (anc.get("non_face_boxes") or []):
        mb = map_norm_box_to_coarse(nfb, orig_h, orig_w, y0_c, scale_c, cx_c, pad_frac=0.0, max_h=H, max_w=W)
        if mb is not None:
            out["non_face_mask"][mb[1]:mb[3], mb[0]:mb[2]] = True
    if isinstance(anc.get("chin_xy"), (list, tuple)) and len(anc["chin_xy"]) >= 2:
        _, cy = map_norm_pt_to_coarse(anc["chin_xy"][0], anc["chin_xy"][1], orig_h, orig_w, y0_c, scale_c, cx_c)
        out["chin_y"] = max(20, min(H - 1, int(round(cy))))
    if isinstance(anc.get("crown_xy"), (list, tuple)) and len(anc["crown_xy"]) >= 2:
        _, kry = map_norm_pt_to_coarse(anc["crown_xy"][0], anc["crown_xy"][1], orig_h, orig_w, y0_c, scale_c, cx_c)
        out["crown_y"] = max(0.0, min(float(H - 1), float(kry)))
    if isinstance(anc.get("nose_tip_xy"), (list, tuple)) and len(anc["nose_tip_xy"]) >= 2:
        nx, ny = map_norm_pt_to_coarse(anc["nose_tip_xy"][0], anc["nose_tip_xy"][1], orig_h, orig_w, y0_c, scale_c, cx_c)
        out["nose_tip"] = (nx, ny)
    for pt in (anc.get("skin_samples_xy") or []):
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out["skin_samples"].append(map_norm_pt_to_coarse(pt[0], pt[1], orig_h, orig_w, y0_c, scale_c, cx_c))
    for pt in (anc.get("hair_samples_xy") or []):
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out["hair_samples"].append(map_norm_pt_to_coarse(pt[0], pt[1], orig_h, orig_w, y0_c, scale_c, cx_c))
    return out


def compute_feat_map(lab, skin_lab, mask):
    """Combined L-contrast & chroma distance map preserving sclera/iris/lash separation across all skin tones."""
    L = lab[..., 0]
    skin_L = float(skin_lab[0])
    l_scale = max(50.0, skin_L * 0.75, (100.0 - skin_L) * 0.75)
    l_diff = np.abs(L - skin_L) / l_scale
    c_diff = np.hypot(lab[..., 1] - float(skin_lab[1]), lab[..., 2] - float(skin_lab[2])) / 35.0
    strength = np.clip(np.maximum(l_diff, 0.75 * c_diff), 0.0, 1.0)
    return np.where(mask, strength, 0.0).astype(np.float32)


def coarse_normalize(rgb, fg, mask_rgb=None):
    """Initial foreground normalization into 512x512 working space for clean landmark & skin extraction."""
    ys, xs = np.where(fg)
    if len(ys) == 0:
        raise ValueError("Empty foreground mask")
    y0, y1 = int(ys.min()), int(ys.max())
    top = fg[y0:y0 + max(10, int((y1 - y0) * 0.55)), :]
    _, txs = np.where(top)
    cx = float(np.median(txs)) if len(txs) else float(np.median(xs))
    scale = (OUT_H - 1) / float(max(1, y1 - y0))
    rgb_n = resample_array(rgb, float(y0), scale, cx, OUT_H, OUT_W, y_dst=0.0, fill_val=238.0, interp="bilinear").astype(np.float32)
    fg_n = resample_array(fg, float(y0), scale, cx, OUT_H, OUT_W, y_dst=0.0, fill_val=False, interp="nearest").astype(bool)
    mask_n = None
    if mask_rgb is not None:
        mask_n = resample_array(mask_rgb, float(y0), scale, cx, OUT_H, OUT_W, y_dst=0.0, fill_val=0.0, interp="nearest").astype(np.float32)
    return rgb_n, fg_n, mask_n, y0, scale, cx


def parse_semantic_mask(mask_rgb, fg):
    """
    Parse optional ground-truth semantic ID render from verify_avatar.mjs --mode ortho:
      Green   (G>140, R<110, B<110) = Face skin
      Blue    (B>130, R<110, G<140) = Eyes / Lashes / Brows
      Yellow  (R>150, G>150, B<110) = Mouth
      Red     (R>140, G<110, B<110) = Hair
      Magenta (R>140, G<110, B>140) = Headwear (beret, hat, cap, crown, headband)
    """
    r, g, b = mask_rgb[..., 0], mask_rgb[..., 1], mask_rgb[..., 2]
    face_skin = fg & (g > 140) & (r < 110) & (b < 110)
    eye_feat = fg & (b > 130) & (r < 110) & (g < 140)
    mouth_feat = fg & (r > 150) & (g > 150) & (b < 110)
    hair = fg & (r > 140) & (g < 110) & (b < 110)
    headwear = fg & (r > 140) & (g < 110) & (b > 140)
    occluder = hair | headwear
    aperture = fill_internal_holes(face_skin | eye_feat | mouth_feat) & (~occluder)
    return face_skin, aperture, eye_feat | mouth_feat, occluder


def _get_lab(d):
    """Return cached CIELAB array for an aligned view dict (`ref_d`/`ren_d`), computing once on demand."""
    lab = d.get("_lab")
    if lab is None:
        lab = rgb_to_lab(d["rgb"])
        d["_lab"] = lab
    return lab


def _find_crown_from_mask(skull_mask, chin_y_c):
    """Find first solid skull row (>=16 px for 3 consecutive rows) and strip tall narrow ears/horns/ahoge."""
    crown_y = 0
    row_cnts = skull_mask.sum(axis=1)
    search_lim = int(0.45 * chin_y_c)
    consec = 0
    for y in range(0, search_lim):
        if int(row_cnts[y]) >= 16:
            consec += 1
            if consec >= 3:
                crown_y = y - 2
                break
        else:
            consec = 0

    mid_lo = max(crown_y + 1, int(0.32 * chin_y_c))
    mid_hi = int(0.60 * chin_y_c)
    mid_cnt = row_cnts[mid_lo:mid_hi]
    dome_w = float(np.median(mid_cnt[mid_cnt > 0])) if np.any(mid_cnt > 0) else 0.0
    if dome_w > 30.0:
        consec = 0
        for y in range(crown_y, search_lim):
            if float(row_cnts[y]) >= dome_w * 0.42:
                consec += 1
                if consec >= 8:
                    cand = y - 7
                    if cand >= crown_y + 6 and float(np.max(row_cnts[crown_y:cand])) < dome_w * 0.34:
                        crown_y = cand
                    break
            else:
                consec = 0
    return float(crown_y)


def estimate_skull_crown_y_c(rgb_c, fg_c, chin_y_c, mask_c=None, ap_mask=None, allow_hw_trim=True, return_info=False, lab_c=None):
    """Estimate hair/head skull crown row symmetrically on BOTH reference and render.

    Excludes tall narrow ears/horns/ahoge AND upper-crown contrasting headwear without letting
    background AA bleed or neck/collar pixels trigger false crown trimming on highlights/ombres.
    """
    if chin_y_c < 30:
        info = {"trimmed_hw": False, "hw_covers_top": False, "crown_no_trim": 0.0, "crown_trimmed": 0.0}
        return (0.0, info) if return_info else 0.0

    crown_no_trim = _find_crown_from_mask(fg_c, chin_y_c)

    if mask_c is not None and _is_colored_semantic_mask(mask_c):
        r, g, b = mask_c[..., 0], mask_c[..., 1], mask_c[..., 2]
        hw = fg_c & (r > 140) & (g < 110) & (b > 140)
    else:
        if lab_c is None:
            lab_c = rgb_to_lab(rgb_c)
        # Erode away from background by 2px so AA border pixels never trigger false headwear trimming
        fg_core = erode1(erode1(fg_c))
        non_ap_fg = fg_core & (~ap_mask) if ap_mask is not None else fg_core
        mid_hair_y0 = max(int(0.28 * chin_y_c), 10)
        mid_hair_y1 = int(0.65 * chin_y_c)
        hw = np.zeros_like(fg_c)
        if mid_hair_y1 > mid_hair_y0 + 10:
            mid_zone = np.zeros_like(fg_c)
            mid_zone[mid_hair_y0:mid_hair_y1, :] = True
            mid_samples = lab_c[non_ap_fg & mid_zone]
            if len(mid_samples) >= 120:
                hair_med = np.median(mid_samples, axis=0)
                d_hair = np.linalg.norm(
                    (lab_c - hair_med[None, None, :]) * np.array([1.0, 1.5, 1.5], dtype=np.float32)[None, None, :],
                    axis=2,
                )
                crown_zone = np.zeros_like(fg_c)
                crown_zone[:int(0.55 * chin_y_c), :] = True
                cand = non_ap_fg & crown_zone & (d_hair >= 24.0)
                if int(cand.sum()) >= 300:
                    hw_c = fill_internal_holes(largest_component(cand))
                    if int(hw_c[:12].sum()) >= 20:
                        hw = hw_c

    skull = fg_c & (~hw)
    if int(skull.sum()) < 200:
        skull = fg_c

    crown_trimmed = _find_crown_from_mask(skull, chin_y_c)
    hw_ys = np.where(hw)[0]
    hw_top = int(hw_ys.min()) if len(hw_ys) else int(crown_trimmed)
    hw_covers_top = bool(len(hw_ys) > 0 and ((crown_trimmed > crown_no_trim + 3.0) or (hw_top < crown_trimmed - 2.0)))

    if allow_hw_trim and hw_covers_top:
        crown_y = crown_trimmed
        trimmed_hw = True
    else:
        crown_y = crown_no_trim
        trimmed_hw = False

    info = {
        "trimmed_hw": trimmed_hw,
        "hw_covers_top": hw_covers_top,
        "crown_no_trim": float(crown_no_trim),
        "crown_trimmed": float(crown_trimmed),
    }
    return (float(crown_y), info) if return_info else float(crown_y)


def evaluate_headwear_coverage(view_name, ref_d, ren_d, strict_pixel_gates=False):
    """Compare model Magenta headwear mask against reference upper-crown contrasting headwear."""
    mask_rgb = ren_d.get("mask")
    if mask_rgb is None or not _is_colored_semantic_mask(mask_rgb):
        return None, []
    r, g, b = mask_rgb[..., 0], mask_rgb[..., 1], mask_rgb[..., 2]
    ren_hw = ren_d["fg"] & (r > 140) & (g < 110) & (b > 140)
    if int(ren_hw.sum()) < 400:
        return None, []

    ref_mask = ref_d.get("mask")
    if ref_mask is not None and _is_colored_semantic_mask(ref_mask):
        rr_m, rg_m, rb_m = ref_mask[..., 0], ref_mask[..., 1], ref_mask[..., 2]
        ref_hw = ref_d["fg"] & (rr_m > 140) & (rg_m < 110) & (rb_m > 140)
        if int(ref_hw.sum()) < 400:
            return None, []
    else:
        ref_lab = _get_lab(ref_d)
        ref_fg = ref_d["fg"]
        ref_fg_core = erode1(erode1(ref_fg))
        if not np.any(ref_fg_core):
            ref_fg_core = ref_fg
        ref_ap = ref_d["aperture"]
        ref_skin_lab = ref_d.get("skin_lab")
        if ref_skin_lab is not None:
            d_skin = np.linalg.norm(ref_lab - ref_skin_lab[None, None, :], axis=2)
            not_skin = d_skin >= 18.0
        else:
            not_skin = np.ones_like(ref_fg)

        mid_hair_zone = np.zeros_like(ref_fg)
        mid_hair_zone[int(CROWN_Y_DST + 0.36 * HEAD_SPAN_PX):int(CROWN_Y_DST + 0.68 * HEAD_SPAN_PX), :] = True
        hair_samples = ref_lab[ref_fg_core & (~ref_ap) & not_skin & mid_hair_zone]
        if len(hair_samples) < 120:
            hair_samples = ref_lab[ref_fg_core & (~ref_ap) & mid_hair_zone]
        if len(hair_samples) < 120:
            return None, []
        ref_hair_lab = np.median(hair_samples, axis=0)

        crown_zone = np.zeros_like(ref_fg)
        crown_zone[:int(CROWN_Y_DST + 0.62 * HEAD_SPAN_PX), :] = True
        d_hair = np.linalg.norm((ref_lab - ref_hair_lab[None, None, :]) * np.array([1.0, 1.5, 1.5])[None, None, :], axis=2)
        cand = ref_fg_core & (~ref_ap) & crown_zone & (d_hair >= 22.0) & not_skin
        if int(cand.sum()) < 400:
            return None, []

        ren_hw_dil = dilate1(dilate1(dilate1(ren_hw)))
        crown_top_lim = CROWN_Y_DST + 0.25 * HEAD_SPAN_PX
        lbl_hw, cnt_hw = label_components(cand, conn8=False)
        counts = np.bincount(lbl_hw.ravel(), minlength=cnt_hw + 1)
        best_hw = None
        best_area = 0
        for ci in range(1, cnt_hw + 1):
            area = int(counts[ci])
            if area < 400 or area <= best_area:
                continue
            cm = lbl_hw == ci
            c_ys = np.where(cm)[0]
            if float(c_ys.min()) <= crown_top_lim or bool(np.any(cm & ren_hw_dil)):
                best_hw = cm
                best_area = area
        if best_hw is None:
            return None, []
        ref_hw = fill_internal_holes(best_hw)
        if int(ref_hw.sum()) < 400:
            return None, []

    hw_iou = calc_iou(ref_hw, ren_hw)
    hw_ratio = float(ren_hw.sum()) / float(ref_hw.sum())
    stats = {
        "headwear_iou": round(hw_iou, 3),
        "headwear_area_ratio": round(hw_ratio, 3),
        "headwear_ref_px": int(ref_hw.sum()),
        "headwear_ren_px": int(ren_hw.sum()),
    }
    fails = []
    warns = []
    min_ratio = 0.55 if strict_pixel_gates else 0.45
    max_ratio = 1.55 if strict_pixel_gates else 1.75
    min_iou = 0.45 if strict_pixel_gates else 0.25
    if hw_ratio < min_ratio or hw_ratio > max_ratio:
        fails.append(
            f"{view_name} [Headwear_Coverage]: headwear area ratio {hw_ratio:.2f} outside [{min_ratio:.2f}, {max_ratio:.2f}] "
            f"(ref={int(ref_hw.sum())}px, model={int(ren_hw.sum())}px — hat/beret oversized or swallowing hair!)"
        )
    elif hw_ratio < 0.55 or hw_ratio > 1.55:
        warns.append(
            f"{view_name} [Headwear_Coverage]: moderate headwear area drift {hw_ratio:.2f} (advisory)"
        )
    if hw_iou < min_iou:
        fails.append(
            f"{view_name} [Headwear_Coverage]: headwear silhouette IoU {hw_iou:.3f} < {min_iou:.3f} "
            f"(hat/beret tilt, thickness, or placement drifts severely from views/{view_name}.png!)"
        )
    elif hw_iou < 0.45:
        warns.append(
            f"{view_name} [Headwear_Coverage]: moderate headwear silhouette IoU {hw_iou:.3f} < 0.450 (advisory; check dark-headwear alignment)"
        )
    if warns:
        stats["_hw_warnings"] = warns
    return stats, fails
