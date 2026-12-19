"""Silhouette anatomical band definitions, conflict masks, and arm/cliff row detection."""

import json
import math

import numpy as np

from .image_ops import row_bounds_vectorized

_CANONICAL_VIEWS = {
    "head_front", "head_left", "head_right", "head_back",
    "body_front", "body_left", "body_right", "body_back",
}

HEAD_BANDS = [
    ("Crown", 0.00, 0.20),
    ("Forehead_Bangs", 0.20, 0.42),
    ("Eyes_Cheeks", 0.42, 0.68),
    ("Jaw_Chin", 0.68, 0.88),
    ("Neck_LowerHair", 0.88, 1.00),
]

# Top (0.0) to Sole (1.0). Extended arm rows are masked out so natural 2D arm-slope
# variation in reference drawings does not mask or falsely trigger torso/skirt/shoe gates.
BODY_BANDS = [
    ("Head", 0.00, 0.16),
    ("Collar_Shoulders", 0.16, 0.24),
    ("Torso_Blouse", 0.24, 0.36),
    ("Waist_Belt", 0.36, 0.43),
    ("Skirt_Hips", 0.43, 0.56),
    ("Thighs_Drape", 0.56, 0.76),
    ("Calves_Socks", 0.76, 0.91),
    ("Shoes_Feet", 0.91, 1.00),
]


def build_adaptive_body_bands(head_frac=0.16):
    """Return BODY_BANDS scaled smoothly for Chibi / stylized head-to-body ratios (standard <= 0.19 unchanged)."""
    hf = float(head_frac)
    if (not math.isfinite(hf)) or hf <= 0.19:
        return BODY_BANDS
    hf = min(0.52, max(0.16, hf))
    rem = 1.0 - hf
    base_rem = 1.0 - 0.16
    out = [("Head", 0.0, round(hf, 4))]
    for bname, f0, f1 in BODY_BANDS[1:]:
        nf0 = hf + ((f0 - 0.16) / base_rem) * rem
        nf1 = hf + ((f1 - 0.16) / base_rem) * rem
        out.append((bname, round(nf0, 4), round(min(1.0, nf1), 4)))
    return out


def _row_interval_counts(mask):
    """Count >=2px horizontal foreground intervals separated by >=2px gaps per row."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or m.shape[1] < 3:
        return np.zeros(m.shape[0], dtype=np.int32)
    m_g = m.copy()
    m_g[:, 1:-1] |= m[:, :-2] & m[:, 2:]
    m_c = m_g.copy()
    m_c[:, 1:-1] &= m_g[:, :-2] | m_g[:, 2:]
    m_c[:, 0] &= m_g[:, 1]
    m_c[:, -1] &= m_g[:, -2]
    padded = np.pad(m_c, ((0, 0), (1, 0)), mode="constant", constant_values=False)
    starts = (~padded[:, :-1]) & padded[:, 1:]
    return starts.sum(axis=1).astype(np.int32)


def _central_interval_bounds(mask, row_mask):
    """For rows in `row_mask`, extract the central foreground interval covering/closest to the head/torso midline."""
    h, w = mask.shape
    head_band = mask[int(h * 0.04):max(int(h * 0.04) + 1, int(h * 0.15)), :]
    _, hxs = np.where(head_band)
    cx = float(np.median(hxs)) if len(hxs) >= 20 else 0.5 * float(w)
    has_c = np.zeros(h, dtype=bool)
    xmin_c = np.zeros(h, dtype=np.int32)
    xmax_c = np.zeros(h, dtype=np.int32)
    rows = np.flatnonzero(row_mask)
    if len(rows) == 0 or w < 4:
        return has_c, xmin_c, xmax_c

    sub_orig = np.asarray(mask[rows], dtype=bool)
    # Bridge 1px gaps inside torso along axis=1
    if w >= 3:
        sub = sub_orig.copy()
        sub[:, 1:-1] |= sub_orig[:, :-2] & sub_orig[:, 2:]
    else:
        sub = sub_orig

    p = np.pad(sub, ((0, 0), (1, 1)), mode="constant", constant_values=False)
    st_r, st_c = np.nonzero((~p[:, :-1]) & p[:, 1:])
    _, en_c = np.nonzero(p[:, :-1] & (~p[:, 1:]))
    en_c = en_c - 1
    valid = (en_c - st_c + 1) >= 4
    if not np.any(valid):
        return has_c, xmin_c, xmax_c

    st_r = st_r[valid]
    st_c = st_c[valid].astype(np.int32)
    en_c = en_c[valid].astype(np.int32)

    n_rows = len(rows)
    has_r = np.zeros(n_rows, dtype=bool)
    xl_r = np.zeros(n_rows, dtype=np.int32)
    xr_r = np.zeros(n_rows, dtype=np.int32)

    # 1. Pick the interval covering cx (intervals per row are disjoint, so at most one covers cx)
    cov = (st_c <= cx) & (en_c >= cx)
    if np.any(cov):
        cr = st_r[cov]
        has_r[cr] = True
        xl_r[cr] = st_c[cov]
        xr_r[cr] = en_c[cov]

    # 2. Merge two narrow split-jacket/skirt inner panels straddling cx within max(12, int(0.025 * h))
    not_cov_int = ~has_r[st_r]
    if np.any(not_cov_int):
        is_l = not_cov_int & (en_c < cx)
        is_r = not_cov_int & (st_c > cx)
        if np.any(is_l) and np.any(is_r):
            has_l = np.zeros(n_rows, dtype=bool)
            left_st = np.zeros(n_rows, dtype=np.int32)
            left_en = np.zeros(n_rows, dtype=np.int32)
            lr = st_r[is_l]
            # Sorted ascending by col -> forward write retains rightmost left interval per row
            has_l[lr] = True
            left_st[lr] = st_c[is_l]
            left_en[lr] = en_c[is_l]

            has_ri = np.zeros(n_rows, dtype=bool)
            right_st = np.zeros(n_rows, dtype=np.int32)
            right_en = np.zeros(n_rows, dtype=np.int32)
            rr_i = st_r[is_r]
            # Reverse write retains leftmost right interval per row
            has_ri[rr_i[::-1]] = True
            right_st[rr_i[::-1]] = st_c[is_r][::-1]
            right_en[rr_i[::-1]] = en_c[is_r][::-1]

            merge_gap = max(12, int(0.025 * h))
            can_merge = (~has_r) & has_l & has_ri & ((right_st - left_en) <= merge_gap)
            if np.any(can_merge):
                has_r[can_merge] = True
                xl_r[can_merge] = left_st[can_merge]
                xr_r[can_merge] = right_en[can_merge]

    # 3. Fallback: pick interval whose midpoint is closest to cx (first on tie, matching np.argmin)
    rem = ~has_r[st_r]
    if np.any(rem):
        rr = st_r[rem]
        rst = st_c[rem]
        ren = en_c[rem]
        dist = np.abs(0.5 * (rst + ren) - cx)
        order = np.lexsort((np.arange(len(rr)), dist, rr))
        rr_s = rr[order]
        first = np.empty(len(rr_s), dtype=bool)
        first[0] = True
        first[1:] = rr_s[1:] != rr_s[:-1]
        pick = order[first]
        pr = rr[pick]
        has_r[pr] = True
        xl_r[pr] = rst[pick]
        xr_r[pr] = ren[pick]

    has_c[rows] = has_r
    xmin_c[rows] = xl_r
    xmax_c[rows] = xr_r
    return has_c, xmin_c, xmax_c


def _estimate_body_head_frac(ref_widths, hint_head_frac=None, ref_m=None):
    """Estimate head-to-body vertical fraction using explicit hint or central-interval neck constriction.

    Searches from 0.11 H upward so normal 6.5-8 head silhouettes lock onto their true neck (0.14-0.19 H)
    instead of skipping to the waist, while measuring candidate Chibi head width over [0.25..0.85]*neck_r
    so tall bunny/cat ears above the skull do not falsely reject genuine Chibi proportions.
    """
    if hint_head_frac is not None and math.isfinite(float(hint_head_frac)) and 0.12 <= float(hint_head_frac) <= 0.55:
        return float(hint_head_frac)
    h = len(ref_widths)
    if h < 64:
        return 0.16
    n_int_all = None
    if ref_m is not None and ref_m.shape[0] == h:
        hc, xl, xr = _central_interval_bounds(ref_m, np.ones(h, dtype=bool))
        w_use = np.where(hc, (xr - xl + 1).astype(np.float64), ref_widths)
        n_int_all = _row_interval_counts(ref_m)
    else:
        w_use = ref_widths

    # 1. Check normal-proportion anatomical neck constriction in [0.11..0.21] H first so 7-head fluffy bobs,
    # wide-brimmed hats, and tall-bunny-ear adults lock onto their true neck instead of skipping to the waist.
    norm_lo, norm_hi = int(h * 0.11), int(h * 0.21)
    step1_nr = None
    step1_nw = 0.0
    step1_peak = 0.0
    step1_upper_med = 0.0
    step1_sh_flare = 0.0
    if norm_lo < norm_hi:
        sub_n = w_use[norm_lo:norm_hi]
        nz_n = np.flatnonzero(sub_n > 4.0)
        if len(nz_n) > 0:
            nr = norm_lo + int(nz_n[np.argmin(sub_n[nz_n])])
            nw = float(w_use[nr])
            # Evaluate peak_n over cranium/jaw right above the neck (below high wide-brimmed hats)
            cr_lo = min(max(0, nr - 4), max(int(round(h * 0.08)), nr - int(h * 0.08)))
            above_n = w_use[cr_lo:nr]
            below_n = w_use[nr + 2:min(h, nr + int(h * 0.10))]
            if len(above_n) >= 4 and len(below_n) > 0:
                peak_n = float(np.max(above_n))
                # Evaluate upper_med_n over cranial band [max(0.06 H, nr - 0.10 H) : nr], excluding thin
                # separated ear rows (n_int >= 2 and w_use < 0.60 * peak_n) so tall bunny/cat ears above
                # an adult skull never drag upper_med_n down and break solid_cranium_n.
                u0_n = max(int(h * 0.06), nr - int(h * 0.10))
                u1_n = max(u0_n + 2, nr)
                upper_n = w_use[u0_n:u1_n]
                valid_u = upper_n > 4.0
                if n_int_all is not None:
                    sep_ear_u = (n_int_all[u0_n:u1_n] >= 2) & (upper_n < 0.60 * peak_n)
                    if np.any(valid_u & (~sep_ear_u)):
                        valid_u = valid_u & (~sep_ear_u)
                upper_med_n = float(np.median(upper_n[valid_u])) if np.any(valid_u) else peak_n
                peak_eff = peak_n
                if peak_n > upper_med_n * 1.55:
                    low_cr_lo = max(cr_lo, nr - max(4, int(h * 0.06)))
                    low_cr = w_use[low_cr_lo:nr]
                    if len(low_cr) >= 4:
                        low_peak = float(np.max(low_cr))
                        if low_peak >= 20.0 and low_peak <= upper_med_n * 1.55:
                            peak_eff = low_peak
                solid_cranium_n = (peak_eff <= upper_med_n * 1.55) and (nw < upper_med_n * 0.72)
                below_max_n = float(np.max(below_n))
                if (
                    solid_cranium_n
                    and peak_eff >= 20.0
                    and nw < peak_eff * 0.65
                    and below_max_n > nw * 1.25
                ):
                    step1_nr = nr
                    step1_nw = nw
                    step1_peak = peak_eff
                    step1_upper_med = upper_med_n
                    step1_sh_flare = below_max_n
                    if nr > int(h * 0.19):
                        return 0.16

    # 2. Chibi / large-head neck constriction search in [0.21..0.44] H
    search_lo = int(h * 0.21)
    search_hi = min(h - 1, int(h * 0.44))
    if search_lo < search_hi:
        sub = w_use[search_lo:search_hi]
        nz = np.flatnonzero(sub > 4.0)
        if len(nz) > 0:
            neck_r = search_lo + int(nz[np.argmin(sub[nz])])
            neck_w = float(w_use[neck_r])
            head_slice_hi = max(int(h * 0.08), neck_r - int(h * 0.02))
            w_head = w_use[int(h * 0.04):head_slice_hi]
            if len(w_head) > 0 and float(np.max(w_head)) >= 20.0:
                peak_r = int(h * 0.04) + int(np.argmax(w_head))
                peak_w = float(w_use[peak_r])
                # Measure head solidity across [0.25..0.85] of candidate head span so tall ears above skull
                # do not deflate upper_med while thin horizontal T-pose arm shelves still fail solidity.
                u0 = max(int(h * 0.03), int(round(0.25 * neck_r)))
                u1 = max(u0 + 2, int(round(0.85 * neck_r)))
                upper_w = w_use[u0:u1]
                upper_med = float(np.median(upper_w[upper_w > 4.0])) if np.any(upper_w > 4.0) else peak_w
                if peak_r >= int(h * 0.15) and peak_w > upper_med * 1.55:
                    return 0.16
                if neck_w < peak_w * 0.60 and neck_r >= int(h * 0.22):
                    below = w_use[neck_r + 2:min(h, neck_r + int(h * 0.14))]
                    if len(below) > 0 and float(np.max(below)) > neck_w * 1.25:
                        if step1_nr is not None:
                            # Compare Step 1 vs Step 2 when step1_nr <= 0.19 H: override to Chibi only when
                            # a genuine massive solid Chibi skull dome (neck_r >= 0.28 H, dome_med >= 0.22 H,
                            # single-interval >= 85%) sits below twin-buns/ears/crown-ribbon with stronger
                            # neck constriction than Step 1, never overriding a normal adult neck + puffy cape.
                            d0 = min(neck_r - 1, step1_nr + max(2, int(h * 0.02)))
                            d1 = max(d0 + 2, neck_r - max(2, int(h * 0.02)))
                            dome_w = w_use[d0:d1]
                            dome_med = float(np.median(dome_w[dome_w > 4.0])) if np.any(dome_w > 4.0) else 0.0
                            dome_solid = True
                            has_sep_ears = False
                            if n_int_all is not None:
                                dome_solid = (d1 > d0) and (float(np.mean(n_int_all[d0:d1] <= 1)) >= 0.85)
                                ear_lo = max(int(h * 0.02), step1_nr - max(8, int(h * 0.06)))
                                if step1_nr > ear_lo:
                                    ear_ints = n_int_all[ear_lo:step1_nr]
                                    ear_ws = w_use[ear_lo:step1_nr]
                                    ear_like = (ear_ints == 2) | ((ear_ints >= 2) & (ear_ws < 0.55 * max(dome_med, 1.0)))
                                    has_sep_ears = float(np.mean(ear_like)) >= 0.30
                            is_narrow_ribbon = (
                                step1_upper_med < 0.082 * h
                                and step1_upper_med < 0.55 * dome_med
                            )
                            step1_ratio = step1_nw / max(step1_peak, 1e-6)
                            step2_ratio = neck_w / max(dome_med, 1e-6)
                            step2_stronger = (
                                (step2_ratio < step1_ratio)
                                or (dome_med > step1_peak * 1.25 and neck_w < dome_med * 0.52)
                            )
                            # Distinguish touching wide puffy twin-buns above step1_nr from a narrow adult neck
                            # (< 0.095 H, normal skull < 0.22 H) sitting above a wider adult waist (> 1.15 * nw1),
                            # and reject Chibi override when step1_nr already shows clear adult shoulder-to-torso
                            # flare (> 1.45 * step1_nw) with sustained upper-torso width across [nr+0.02H..nr+0.10H]
                            # (prevents 7.5-head wasp-waist fluffy-hair adults from being misclassified as Chibi!).
                            t0_s = min(h, step1_nr + max(2, int(h * 0.02)))
                            t1_s = min(h, step1_nr + max(4, int(h * 0.10)))
                            torso_band = w_use[t0_s:t1_s]
                            torso_nz = torso_band[torso_band > 4.0]
                            has_sustained_torso = (
                                len(torso_nz) >= max(4, int(0.60 * max(1, t1_s - t0_s)))
                                and float(np.median(torso_nz)) > step1_nw * 1.30
                                and float(np.percentile(torso_nz, 25)) > step1_nw * 1.15
                            )
                            is_adult_neck_torso = (
                                (not has_sep_ears)
                                and (not is_narrow_ribbon)
                                and (step1_sh_flare > step1_nw * 1.45)
                                and has_sustained_torso
                            )
                            is_touching_buns_pinch = (
                                (step1_nw >= 0.095 * h)
                                or (neck_w <= step1_nw * 1.15)
                                or (step1_peak >= 0.22 * h and step2_ratio < step1_ratio)
                            )
                            allow_override = (
                                (not is_adult_neck_torso)
                                and neck_r >= int(h * 0.28)
                                and dome_med >= 0.22 * h
                                and dome_solid
                                and step2_stronger
                                and (has_sep_ears or is_narrow_ribbon or is_touching_buns_pinch)
                            )
                            if not allow_override:
                                return 0.16
                        return float(neck_r) / float(h)
    return 0.16


def load_reference_conflicts(path):
    """Load & strictly validate user-approved 2D reference conflicts from traits.json or a conflicts JSON."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    entries = raw.get("reference_conflicts", []) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError("reference_conflicts must be a JSON list")

    by_view = {}
    for idx, c in enumerate(entries):
        if not isinstance(c, dict):
            raise ValueError(f"conflict[{idx}] must be an object")
        if c.get("user_approved") is not True:
            raise ValueError(f"conflict[{idx}] rejected: user_approved must be explicitly true (requires user sign-off)")
        if c.get("source") != "user_supplied":
            raise ValueError(
                f"conflict[{idx}] rejected: source must be 'user_supplied' "
                "(AI-generated Stage 2 views must be regenerated, never waived)"
            )
        view = str(c.get("view", "")).strip()
        auth = str(c.get("authoritative_view", "")).strip()
        feat = str(c.get("feature", "")).strip()
        delta = float(c.get("measured_delta_mm", 0.0))
        if not view or not auth or auth == view:
            raise ValueError(f"conflict[{idx}] rejected: require distinct non-empty view & authoritative_view")
        if view not in _CANONICAL_VIEWS or auth not in _CANONICAL_VIEWS:
            raise ValueError(
                f"conflict[{idx}] rejected: view={view!r} and authoritative_view={auth!r} must be one of {sorted(_CANONICAL_VIEWS)}"
            )
        if not feat:
            raise ValueError(f"conflict[{idx}] rejected: feature description is required")
        if not math.isfinite(delta) or delta < 20.0:
            raise ValueError(f"conflict[{idx}] rejected: measured_delta_mm={delta} must be finite >= 20.0 mm")
        yr = c.get("y_range")
        if not (isinstance(yr, list) and len(yr) == 2):
            raise ValueError(f"conflict[{idx}] rejected: y_range must be [y0, y1] in [0, 1]")
        y0, y1 = float(yr[0]), float(yr[1])
        if not (math.isfinite(y0) and math.isfinite(y1) and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"conflict[{idx}] rejected: invalid y_range [{y0}, {y1}]")
        edge = str(c.get("edge", "")).strip().lower()
        if edge not in ("left", "right", "both"):
            raise ValueError(f"conflict[{idx}] rejected: edge must be 'left', 'right', or 'both'")
        xr = c.get("x_range")
        if xr is not None:
            if not (isinstance(xr, list) and len(xr) == 2):
                raise ValueError(f"conflict[{idx}] rejected: invalid x_range {xr}")
            x0, x1 = float(xr[0]), float(xr[1])
            if not (math.isfinite(x0) and math.isfinite(x1) and 0.0 <= x0 < x1 <= 1.0):
                raise ValueError(f"conflict[{idx}] rejected: invalid x_range {xr}")
            if edge == "left" and x1 > 0.55:
                raise ValueError(
                    f"conflict[{idx}] rejected: single-edge 'left' x_range [{x0}, {x1}] exceeds left half (x1 <= 0.55)"
                )
            if edge == "right" and x0 < 0.45:
                raise ValueError(
                    f"conflict[{idx}] rejected: single-edge 'right' x_range [{x0}, {x1}] exceeds right half (x0 >= 0.45)"
                )
            xr = [x0, x1]
        by_view.setdefault(view, []).append({
            "view": view,
            "authoritative_view": auth,
            "feature": feat,
            "measured_delta_mm": round(delta, 1),
            "y_range": [y0, y1],
            "x_range": xr,
            "edge": edge,
            "source": "user_supplied",
            "user_approved": True,
        })

    if len(by_view) > 2:
        raise ValueError(f"Too many views with approved conflicts ({len(by_view)} > 2); fix Stage 2 reference sheets instead")
    for view, clist in by_view.items():
        is_head = view.startswith("head_")
        cap = 0.35 if is_head else 0.14
        cov = np.zeros(512, dtype=bool)
        for c in clist:
            r0, r1 = int(round(c["y_range"][0] * 512)), int(round(c["y_range"][1] * 512))
            cov[max(0, r0):min(512, r1)] = True
        frac = float(np.mean(cov))
        if frac > cap + 1e-6:
            raise ValueError(
                f"Conflict coverage on {view} is {frac:.2f} > max allowed {cap:.2f}; "
                "conflicts must be tightly localized to the single contradictory feature"
            )
    return by_view


def build_conflict_masks(h, w, conflicts):
    """Build per-row left/right edge exemption masks and 2D IoU exemption mask."""
    exempt_left = np.zeros(h, dtype=bool)
    exempt_right = np.zeros(h, dtype=bool)
    exempt_iou = np.zeros((h, w), dtype=bool)
    for c in (conflicts or []):
        r0 = max(0, int(round(c["y_range"][0] * h)))
        r1 = min(h, int(round(c["y_range"][1] * h)))
        edge = c["edge"]
        if edge in ("left", "both"):
            exempt_left[r0:r1] = True
        if edge in ("right", "both"):
            exempt_right[r0:r1] = True
        xr = c.get("x_range")
        if xr is not None:
            c0 = max(0, int(round(xr[0] * w)))
            c1 = min(w, int(round(xr[1] * w)))
            if edge == "left":
                c1 = min(c1, int(round(0.55 * w)))
            elif edge == "right":
                c0 = max(c0, int(round(0.45 * w)))
        elif edge == "left":
            c0, c1 = 0, w // 2
        elif edge == "right":
            c0, c1 = w // 2, w
        else:
            c0, c1 = 0, w
        exempt_iou[r0:r1, c0:c1] = True
    return exempt_left, exempt_right, exempt_iou


def _detect_arm_and_cliff_rows(h, ref_m, ren_m, ref_widths, ren_widths, widths, mm_per_px, physical_height_mm, pose="auto", head_frac=0.16):
    """Detect extended T-pose / A-pose arm rows and neck->shoulder cliff rows from REFERENCE only (never self-exempting model spikes)."""
    arm_dil = np.zeros(h, dtype=bool)
    cliff_rows = np.zeros(h, dtype=bool)
    hf = max(0.16, min(0.52, float(head_frac)))
    body_rem = 1.0 - hf

    def _bf(std_f):
        if hf <= 0.19:
            return std_f
        if std_f <= 0.16:
            return std_f * (hf / 0.16)
        return hf + ((std_f - 0.16) / 0.84) * body_rem

    n_int_ref = _row_interval_counts(ref_m)
    n_int_ren = _row_interval_counts(ren_m)
    has_arm_gaps_ref = n_int_ref >= 3
    has_arm_gaps_ren = n_int_ren >= 3

    sl0, sl1 = int(h * _bf(0.26)), int(h * _bf(0.60))
    non_gap_nz = ref_widths[sl0:sl1][(ref_widths[sl0:sl1] > 0) & (~has_arm_gaps_ref[sl0:sl1])]
    if len(non_gap_nz) >= 8:
        torso_ref_w = float(np.percentile(non_gap_nz, 30))
    else:
        mid_slice = ref_widths[int(h * _bf(0.26)):int(h * _bf(0.56))]
        nz = mid_slice[mid_slice > 0]
        if len(nz) == 0:
            return arm_dil, cliff_rows, has_arm_gaps_ref, has_arm_gaps_ren
        torso_ref_w = float(np.percentile(nz, 30))
    if torso_ref_w <= 10.0:
        return arm_dil, cliff_rows, has_arm_gaps_ref, has_arm_gaps_ren

    rows_idx = np.arange(h)
    below_cap = min(h, int(h * _bf(0.38)) + 1)

    def _find_arm_rows_for_side(side_m, side_widths, side_gaps):
        rows_out = np.zeros(h, dtype=bool)
        r_has_s, r_xmin_s, r_xmax_s, _ = row_bounds_vectorized(side_m)

        # Identify head-originating twintails/ribbons starting in 0.05..0.13 H (scaled by head_frac)
        head_gap_lo, head_gap_hi = int(h * _bf(0.05)), int(h * _bf(0.13))
        head_w_slice = side_widths[int(h * _bf(0.06)):int(h * _bf(0.14))]
        head_max_w = float(np.max(head_w_slice)) if len(head_w_slice) else 0.0
        has_head_twintails = (
            int(np.sum(side_gaps[head_gap_lo:int(h * _bf(0.14))])) >= 4
            and int(np.sum(side_gaps[int(h * _bf(0.11)):int(h * _bf(0.14))])) >= 2
        )
        twintail_cont = np.zeros(h, dtype=bool)
        for r in range(head_gap_lo, head_gap_hi):
            if side_gaps[r]:
                twintail_cont[r] = True
        for r in range(head_gap_hi, min(h, int(h * _bf(0.52)) + 1)):
            if twintail_cont[r - 1] and side_gaps[r]:
                if head_max_w <= 0.0 or side_widths[r] <= head_max_w * 1.30:
                    twintail_cont[r] = True

        def _is_twintail_reentry(r):
            if not has_head_twintails or head_max_w <= 0.0:
                return False
            if side_widths[r] > head_max_w * 1.15:
                return False
            r_prev5 = max(0, r - 5)
            r_next = min(h, r + max(14, int(h * 0.06)))
            has_next_gap = (r + 1 < r_next) and bool(np.any(side_gaps[r + 1:r_next]))
            if has_next_gap:
                gap_w = side_widths[r:r_next][side_gaps[r:r_next]]
                future_w = float(np.max(gap_w))
            else:
                future_w = float(side_widths[r])
            if future_w > max(side_widths[r] + 8.0, head_max_w * 1.15):
                return False
            if future_w > side_widths[r] + 10.0 and side_widths[r] >= side_widths[r_prev5]:
                return False
            return True

        sh_lo = int(h * _bf(0.13))
        sh_hi = int(h * _bf(0.34)) if pose == "tpose" else int(h * _bf(0.28))
        if pose == "tpose":
            for r in range(sh_lo, min(h, sh_hi + 1)):
                if side_gaps[r] and not twintail_cont[r] and side_widths[r] > torso_ref_w * 1.45:
                    rows_out[r] = True
                elif side_widths[r] > torso_ref_w * 1.85:
                    below = side_widths[r + 1:below_cap]
                    if len(below) >= 2 and float(np.min(below)) < side_widths[r] * 0.78:
                        rows_out[r] = True
            return rows_out

        # Anchor arm rows strictly inside the shoulder zone
        gap_w_mult = 1.35 if pose == "apose" else 1.45
        spike_w_mult = 1.45 if pose == "apose" else 1.75
        drop_ratio = 0.78 if pose == "apose" else 0.74
        min_below = 4
        seen_tpose_collapse = False
        sh_peak_w = 0.0
        shoulder_start_r = None
        for r in range(sh_lo, min(h, sh_hi + 1)):
            if side_widths[r] > sh_peak_w:
                sh_peak_w = float(side_widths[r])
            if shoulder_start_r is None and side_widths[r] > torso_ref_w * 1.35:
                shoulder_start_r = r
            if sh_peak_w > torso_ref_w * 1.75 and side_widths[r] < sh_peak_w * 0.72:
                seen_tpose_collapse = True
            if side_gaps[r] and not twintail_cont[r] and side_widths[r] > torso_ref_w * gap_w_mult:
                if seen_tpose_collapse or _is_twintail_reentry(r):
                    continue
                if r >= int(h * _bf(0.21)) and shoulder_start_r is not None:
                    mid_lo = max(shoulder_start_r, int(h * _bf(0.20)))
                    mid_band = side_widths[mid_lo:r + 1]
                    if len(mid_band) >= 3 and float(np.min(mid_band)) <= torso_ref_w * 1.25:
                        continue
                rows_out[r] = True
            elif side_widths[r] > torso_ref_w * spike_w_mult and not seen_tpose_collapse:
                below = side_widths[r + 1:below_cap]
                if len(below) >= min_below and float(np.min(below)) < side_widths[r] * drop_ratio:
                    rows_out[r] = True

        touching_apose_ok = False
        if pose == "apose":
            uw_slice = side_widths[int(h * _bf(0.18)):int(h * _bf(0.28))]
            lw_slice = side_widths[int(h * _bf(0.34)):int(h * _bf(0.46))]
            hip_slice = side_widths[int(h * _bf(0.47)):min(h, int(h * _bf(0.56)))]
            uw_nz = uw_slice[uw_slice > 0]
            lw_nz = lw_slice[lw_slice > 0]
            hip_nz = hip_slice[hip_slice > 0]
            if len(uw_nz) >= 3 and len(lw_nz) >= 3 and len(hip_nz) >= 2:
                upper_med = float(np.median(uw_nz))
                lower_p85 = float(np.percentile(lw_nz, 85))
                hip_min = float(np.min(hip_nz))
                arm_zone_w = side_widths[int(h * _bf(0.18)):int(h * _bf(0.46))]
                max_w = float(np.max(arm_zone_w)) if len(arm_zone_w) else upper_med
                has_sleeve_profile = (
                    max_w > torso_ref_w * 1.55
                    and (
                        (lower_p85 < upper_med * 0.94)
                        or (lower_p85 > upper_med * 1.05)
                        or (max_w > upper_med * 1.08)
                        or bool(np.any(side_gaps[int(h * _bf(0.24)):int(h * _bf(0.46))]))
                    )
                )
                if (
                    upper_med > torso_ref_w * 1.40
                    and lower_p85 <= upper_med * 1.12
                    and hip_min < upper_med * 0.78
                    and has_sleeve_profile
                ):
                    touching_apose_ok = True
                    for r in range(int(h * _bf(0.14)), min(h, sh_hi + 1)):
                        if not side_gaps[r] and side_widths[r] > torso_ref_w * 1.40:
                            rows_out[r] = True

        for r in range(min(h - 2, sh_hi - 1), int(h * _bf(0.14)) - 1, -1):
            if not rows_out[r] and rows_out[r + 1] and not side_gaps[r]:
                if side_widths[r] > torso_ref_w * 1.35 and side_widths[r] >= side_widths[r + 1] * 0.70:
                    rows_out[r] = True

        y_hi_s = min(h - 1, int(h * _bf(0.52)) if pose == "apose" else int(h * _bf(0.50)))
        for r in range(int(h * _bf(0.14)) + 1, y_hi_s + 1):
            if rows_out[r]:
                continue
            if not rows_out[r - 1]:
                continue
            inward_l = float(r_xmin_s[r] - r_xmin_s[r - 1]) if (r_has_s[r] and r_has_s[r - 1]) else 0.0
            inward_r = float(r_xmax_s[r - 1] - r_xmax_s[r]) if (r_has_s[r] and r_has_s[r - 1]) else 0.0
            max_inward = max(inward_l, inward_r)

            if side_gaps[r] and side_widths[r] > torso_ref_w * gap_w_mult:
                if not side_gaps[r - 1]:
                    if side_widths[r] < side_widths[r - 1] * 0.90 or max_inward > max(10.0, torso_ref_w * 0.18):
                        continue
                    if _is_twintail_reentry(r):
                        continue
                else:
                    if side_widths[r] < side_widths[r - 1] * 0.72 or max_inward > max(14.0, torso_ref_w * 0.25):
                        continue
                rows_out[r] = True
            elif pose == "apose" and touching_apose_ok and r <= int(h * _bf(0.46)) and not side_gaps[r]:
                if side_widths[r] > torso_ref_w * 1.35 and max_inward <= max(14.0, torso_ref_w * 0.25):
                    rows_out[r] = True
        return rows_out

    if pose == "tpose":
        in_arm_y = (rows_idx >= int(h * _bf(0.13))) & (rows_idx <= int(h * _bf(0.34)))
    elif pose == "apose":
        in_arm_y = (rows_idx >= int(h * _bf(0.14))) & (rows_idx <= int(h * _bf(0.52)))
    else:
        in_arm_y = (rows_idx >= int(h * _bf(0.12))) & (rows_idx <= int(h * _bf(0.50)))

    arm_rows = _find_arm_rows_for_side(ref_m, ref_widths, has_arm_gaps_ref)
    if np.any(arm_rows):
        ref_ay = np.where(arm_rows)[0]
        ren_arm_rows = _find_arm_rows_for_side(ren_m, ren_widths, has_arm_gaps_ren)
        down_tol = (rows_idx >= int(ref_ay.min())) & (rows_idx <= min(h - 1, int(ref_ay.max()) + max(8, int(h * 0.03))))
        arm_rows = arm_rows | (ren_arm_rows & down_tol)

        arm_dil = arm_rows.copy()
        for shift in (-3, -2, -1, 1, 2, 3):
            arm_dil |= np.roll(arm_rows, shift)
        arm_dil &= in_arm_y
        ay = np.where(arm_dil)[0]
        if len(ay) > 0:
            cliff_y0 = min(int(h * _bf(0.13)), max(0, int(ay.min()) - 4))
            cliff_y1 = min(int(h * _bf(0.32)), max(int(h * _bf(0.29)), int(ay.max()) + 4))
        else:
            arm_dil[:] = False
            cliff_y0, cliff_y1 = int(h * _bf(0.13)), int(h * _bf(0.29))
    else:
        cliff_y0, cliff_y1 = int(h * _bf(0.13)), int(h * _bf(0.29))

    cliff_thresh_mm = 0.055 * physical_height_mm
    for r in range(cliff_y0, min(h, cliff_y1 + 1)):
        dr = abs(ref_widths[min(h - 1, r + 2)] - ref_widths[max(0, r - 2)])
        if dr * mm_per_px > cliff_thresh_mm:
            cliff_rows[max(0, r - 3):min(h, r + 4)] = True

    return arm_dil, cliff_rows, has_arm_gaps_ref, has_arm_gaps_ren
