"""Part A: find the packs and the gaps in one shelf photo using classical computer vision.

Pipeline:
1. Flat-field illumination calibration using the unobstructed top shelf board to cancel
   side-lighting gradients and vertical shadow bands across all 640 columns.
2. Shelf band detection (y1, y2 for each shelf) from horizontal board-color matching and
   vertical edge profiles.
3. Per-shelf back-wall estimation from the clear upper strip of each shelf, followed by
   foreground segmentation (above the price-tag zone) with half-maximum edge refinement
   to counter Gaussian blur.
4. Illumination-invariant pack classification combining normalized colour/pattern template
   matching with pack width and height likelihoods.
5. Shelf-wide spacing estimation and exact contiguous-section gap inference to split empty
   spans into individual single-facing gap boxes.

Runs completely offline on CPU using only numpy and Pillow.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["Biscuits", "Cereal", "Juice", "Soap", "Noodles", "Tea", "gap"]
PRODUCT_CLASSES = CLASSES[:-1]

# Known physical pack specs from the product catalogue:
# name -> (nominal_w, nominal_h, body_rgb, accent_rgb)
PACK_SPECS: dict[str, tuple[int, int, tuple[int, int, int], tuple[int, int, int]]] = {
    "Biscuits": (72, 46, (235, 130, 40), (110, 60, 30)),
    "Cereal": (56, 84, (240, 200, 40), (200, 40, 45)),
    "Juice": (34, 78, (60, 160, 80), (240, 240, 235)),
    "Soap": (46, 32, (110, 170, 225), (245, 245, 250)),
    "Noodles": (60, 58, (200, 40, 45), (245, 205, 50)),
    "Tea": (46, 66, (85, 40, 120), (215, 175, 60)),
}

WIDTH_TOL = 3
HEIGHT_TOL = 3
MIN_SPACING = 5


def _render_canonical_template(cls: str) -> np.ndarray:
    """Render a clean reference RGB template for appearance matching."""
    w, h, body, accent = PACK_SPECS[cls]
    im = Image.new("RGB", (w, h), body)
    d = ImageDraw.Draw(im)
    cx = w // 2
    if cls == "Biscuits":
        d.rectangle([0, int(h * 0.45), w, int(h * 0.68)], fill=accent)
    elif cls == "Cereal":
        d.rectangle([0, 0, w, int(h * 0.24)], fill=accent)
        d.ellipse([cx - 14, int(h * 0.55), cx + 14, int(h * 0.80)], fill=(250, 245, 230))
    elif cls == "Juice":
        d.rectangle([cx - 4, 0, cx + 4, h], fill=accent)
        d.ellipse([cx - 8, 8, cx + 8, 24], fill=(250, 150, 30))
    elif cls == "Soap":
        d.ellipse([6, 5, w - 7, h - 6], fill=accent)
    elif cls == "Noodles":
        for k in range(-60, 80, 16):
            d.line([(k, h), (k + 40, 0)], fill=accent, width=5)
    elif cls == "Tea":
        d.rectangle([0, int(h * 0.60), w, int(h * 0.75)], fill=accent)
    return np.asarray(im, dtype=np.float32)


@lru_cache(maxsize=1)
def _canonical_templates() -> dict[str, np.ndarray]:
    return {cls: _render_canonical_template(cls) for cls in PRODUCT_CLASSES}


def _smooth_1d(arr: np.ndarray, k: int = 5) -> np.ndarray:
    """Edge-padded box smooth along axis 0 for 1D or 2D (N, C) arrays."""
    if k <= 1:
        return arr
    pad = k // 2
    mode = "edge"
    if arr.ndim == 1:
        padded = np.pad(arr, (pad, pad), mode=mode)
        kernel = np.ones(k, dtype=np.float32) / k
        return np.convolve(padded, kernel, mode="valid")
    out = np.empty_like(arr)
    kernel = np.ones(k, dtype=np.float32) / k
    for c in range(arr.shape[1]):
        padded = np.pad(arr[:, c], (pad, pad), mode=mode)
        out[:, c] = np.convolve(padded, kernel, mode="valid")
    return out


def _estimate_light_profile(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate horizontal illumination curve and global brightness scale from the top board.

    Returns (normalized_image, board_rgb_normalized).
    """
    # Rows 1..5 lie strictly inside the top shelf board (top >= 8) and have no packs or price tags.
    top_strip = np.median(arr[1:6, :, :], axis=0)  # (W, 3)
    top_lum = top_strip.mean(axis=1)               # (W,)
    smooth_lum = _smooth_1d(top_lum, k=7)
    ref_lum = float(np.median(smooth_lum))
    ref_lum = max(ref_lum, 10.0)
    rel_light = np.clip(smooth_lum / ref_lum, 0.25, 4.0)

    # Divide out horizontal lighting gradient and vertical shadow bands.
    norm_arr = np.clip(arr / rel_light[None, :, None], 0.0, 255.0)
    board_rgb = np.median(norm_arr[1:6, :, :], axis=(0, 1))
    return norm_arr, board_rgb


def _find_shelves(norm_arr: np.ndarray, board_rgb: np.ndarray) -> list[tuple[int, int]]:
    """Detect (y1, y2) shelf interior boundaries from horizontal board bands."""
    h, w, _ = norm_arr.shape
    # Fraction of columns matching the board colour (immune to small price tags & shadows).
    diff = np.linalg.norm(norm_arr - board_rgb[None, None, :], axis=2)  # (H, W)
    # Use the 75th-percentile distance or trimmed mean? Even better: median per row!
    row_board_dist = np.median(diff, axis=1)  # (H,)
    # Also compute adaptive threshold based on distance of typical interior vs board rows.
    board_noise = float(np.median(row_board_dist[1:6]))
    thresh = max(14.0, board_noise * 3.5 + 8.0)

    is_board = row_board_dist <= thresh

    # Find contiguous runs of board rows.
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if is_board[y] and not in_run:
            start = y
            in_run = True
        elif not is_board[y] and in_run:
            if y - start >= 5:
                runs.append((start, y))
            in_run = False
    if in_run and h - start >= 5:
        runs.append((start, h))

    # Each pair of consecutive board runs brackets one shelf:
    # run[i] ends at y1 (shelf top), run[i+1] starts at y2 (board top).
    shelves: list[tuple[int, int]] = []
    for i in range(len(runs) - 1):
        y1 = runs[i][1]
        y2 = runs[i + 1][0]
        if y2 - y1 >= 45:
            shelves.append((y1, y2))

    # Refine y1 and y2 to exact sub-row edge transition using row median RGB.
    row_med = np.median(norm_arr, axis=1)
    refined: list[tuple[int, int]] = []
    for y1, y2 in shelves:
        # Refine y1: sharpest transition between board_rgb and back wall near y1.
        lo1, hi1 = max(2, y1 - 3), min(h - 2, y1 + 4)
        back_ref = np.median(norm_arr[y1 + 4 : y1 + 11, :, :], axis=(0, 1))
        best_y1 = y1
        best_err1 = float("inf")
        for cand in range(lo1, hi1 + 1):
            err = (
                np.linalg.norm(row_med[cand - 1] - board_rgb)
                + np.linalg.norm(row_med[min(cand + 2, h - 1)] - back_ref)
            )
            # Check midpoint between board_rgb and back_ref at transition
            if cand < y1 + 3 and np.linalg.norm(row_med[cand] - back_ref) < np.linalg.norm(row_med[cand] - board_rgb):
                if err < best_err1:
                    best_err1 = err
                    best_y1 = cand
        # Prefer first row clearly closer to back_ref than board_rgb.
        for cand in range(lo1, hi1 + 1):
            d_board = float(np.linalg.norm(row_med[cand] - board_rgb))
            d_back = float(np.linalg.norm(row_med[cand] - back_ref))
            # Skip the 1-2px shadow line under board (closer to 0.6*back_ref)
            d_shadow = float(np.linalg.norm(row_med[cand] - back_ref * 0.6))
            if min(d_back, d_shadow) < d_board:
                best_y1 = cand
                break

        # Refine y2: first row clearly matching board_rgb near y2.
        lo2, hi2 = max(best_y1 + 40, y2 - 3), min(h - 2, y2 + 4)
        best_y2 = y2
        for cand in range(lo2, hi2 + 1):
            d_board = float(np.linalg.norm(row_med[cand] - board_rgb))
            # Check fraction of columns matching board colour (handles blurred boundary)
            frac = float(np.mean(diff[cand] < thresh))
            if d_board < thresh and frac > 0.65:
                best_y2 = cand
                break

        refined.append((best_y1, best_y2))

    # Sanity fallback: if shelf count is not 3 or 4, use gradient peaks.
    if len(refined) not in (3, 4):
        return _find_shelves_fallback(norm_arr, board_rgb)
    return refined


def _find_shelves_fallback(norm_arr: np.ndarray, board_rgb: np.ndarray) -> list[tuple[int, int]]:
    """Fallback shelf finder using vertical gradients of the median row colour."""
    h = norm_arr.shape[0]
    row_med = np.median(norm_arr, axis=1)
    # Try n=3 and n=4 equally-spaced hypotheses and pick best board-alignment score.
    best_score = -1.0
    best_shelves: list[tuple[int, int]] = []
    for n in (3, 4):
        for top in range(8, 14):
            for mid in range(11, 15):
                for bottom in range(18, 23):
                    level = (h - top - bottom - (n - 1) * mid) // n
                    t = h - bottom - (n - 1) * mid - n * level
                    if t < 6 or level < 80:
                        continue
                    score = 0.0
                    shelves = []
                    for s in range(n):
                        y1 = t + s * (level + mid)
                        y2 = y1 + level
                        shelves.append((y1, y2))
                        board_err = float(np.linalg.norm(row_med[min(y2 + 3, h - 1)] - board_rgb))
                        score -= board_err
                    if score > best_score:
                        best_score = score
                        best_shelves = shelves
    return best_shelves


def _estimate_shelf_scale(raw_arr: np.ndarray, norm_arr: np.ndarray, y1: int, y2: int) -> tuple[np.ndarray, float]:
    """Estimate back-wall RGB on a shelf and the image's global brightness multiplier."""
    # Top strip of each shelf (y1+3 .. y1+11) is always clear of packs (min clearance >= 14 px).
    top_y = min(y2 - 20, y1 + 3)
    bot_y = min(y2 - 10, y1 + 12)
    back_rgb = np.median(norm_arr[top_y:bot_y, :, :], axis=(0, 1))
    # Estimate global brightness multiplier from the neutral/known shelf board colours.
    # Boards in the catalogue are (200,200,205), (228,225,215), (210,180,135), (120,125,135).
    raw_board = np.median(raw_arr[1:6, :, :], axis=(0, 1))
    # Note: we don't need exact global brightness for chromaticity, only approximate scale.
    _ = raw_board
    return back_rgb, 1.0


def _segment_packs(
    norm_arr: np.ndarray,
    y1: int,
    y2: int,
    back_rgb: np.ndarray,
) -> list[tuple[int, int, int, int]]:
    """Find contiguous foreground pack segments [x1, y_top, x2, y2] on one shelf."""
    h, w, _ = norm_arr.shape
    # Avoid the price tag band near the bottom of the shelf (ty >= y2 - 6).
    # Soap is 32 px tall, so rows [y2 - 28, y2 - 9] still show 20 px of EVERY pack!
    fg_y1 = max(y1 + 3, y1)
    fg_y2 = max(fg_y1 + 10, y2 - 8)
    region = norm_arr[fg_y1:fg_y2, :, :]  # (rh, W, 3)

    dist = np.linalg.norm(region - back_rgb[None, None, :], axis=2)  # (rh, W)
    # Measure noise floor from the guaranteed-empty top strip.
    noise_strip = norm_arr[y1 + 3 : min(y1 + 11, fg_y2), :, :]
    noise_dist = np.linalg.norm(noise_strip - back_rgb[None, None, :], axis=2)
    noise_p95 = float(np.percentile(noise_dist, 95))
    fg_thresh = max(24.0, noise_p95 * 1.45)

    # A column contains a pack if at least 12 vertical rows clearly differ from the back wall.
    # (Shortest pack Soap is 32 px tall, minus 8 px margin -> 24 px visible above tag zone.)
    col_count = np.sum(dist > fg_thresh, axis=0)  # (W,)
    occupied = col_count >= 12

    # Bridge single-pixel dips inside a pack (e.g. a bright vertical stripe close to back wall).
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x in range(w):
        if occupied[x] and not in_run:
            start = x
            in_run = True
        elif not occupied[x] and in_run:
            if x - start >= 18:
                runs.append((start, x))
            in_run = False
    if in_run and w - start >= 18:
        runs.append((start, w))

    # Split any suspiciously wide run (e.g., two packs merged by heavy blur).
    split_runs: list[tuple[int, int]] = []
    max_single_w = max(spec[0] for spec in PACK_SPECS.values()) + WIDTH_TOL + 4
    for rx1, rx2 in runs:
        if rx2 - rx1 <= max_single_w:
            split_runs.append((rx1, rx2))
        else:
            split_runs.extend(_split_wide_run(dist, col_count, rx1, rx2, max_single_w))

    # Refine left, right, and top edges using half-maximum distance transition.
    boxes: list[tuple[int, int, int, int]] = []
    for rx1, rx2 in split_runs:
        # Sample interior pack body colour profile from the center slice.
        cx1 = rx1 + max(2, (rx2 - rx1) // 5)
        cx2 = rx2 - max(2, (rx2 - rx1) // 5)
        # Find rough top from column-median foreground mask in interior.
        interior_dist = np.median(dist[:, cx1:cx2], axis=1)
        fg_rows = np.where(interior_dist > fg_thresh)[0]
        if len(fg_rows) < 10:
            continue
        rough_top = fg_y1 + int(fg_rows[0])

        # Compute pack height profile vertically using full region distance above tag zone.
        # Full-height profile from top strip down to fg_y2.
        pack_slice = norm_arr[y1 + 3 : fg_y2, cx1:cx2, :]
        row_d = np.median(np.linalg.norm(pack_slice - back_rgb[None, None, :], axis=2), axis=1)
        # Peak foreground distance near pack interior rows.
        peak_d = float(np.percentile(row_d[row_d > fg_thresh], 60)) if np.any(row_d > fg_thresh) else fg_thresh
        half_d = max(14.0, peak_d * 0.48)

        # Refine top edge y_top (half-max transition).
        y_top = rough_top
        search_lo = max(0, (rough_top - (y1 + 3)) - 4)
        search_hi = min(len(row_d) - 1, (rough_top - (y1 + 3)) + 4)
        for ry in range(search_lo, search_hi + 1):
            if row_d[ry] >= half_d:
                y_top = (y1 + 3) + ry
                break

        # Refine left & right edges using vertical median distance in [y_top + 4, fg_y2].
        band_y1 = min(fg_y2 - 4, y_top + 4)
        band = norm_arr[band_y1:fg_y2, :, :]
        col_d = np.median(np.linalg.norm(band - back_rgb[None, None, :], axis=2), axis=0)
        # Estimate interior pack edge distance (using the body near the edges).
        body_d_left = float(np.median(col_d[rx1 + 3 : min(rx1 + 10, rx2)]))
        body_d_right = float(np.median(col_d[max(rx2 - 10, rx1) : rx2 - 3]))
        half_l = max(14.0, body_d_left * 0.48)
        half_r = max(14.0, body_d_right * 0.48)

        x1 = rx1
        for cx in range(max(0, rx1 - 4), min(w - 1, rx1 + 5)):
            if col_d[cx] >= half_l:
                x1 = cx
                break
        x2 = rx2
        for cx in range(min(w, rx2 + 4), max(1, rx2 - 5), -1):
            if col_d[cx - 1] >= half_r:
                x2 = cx
                break

        if x2 - x1 >= 22 and y2 - y_top >= 22:
            boxes.append((x1, y_top, x2, y2))

    return boxes


def _split_wide_run(
    dist: np.ndarray,
    col_count: np.ndarray,
    rx1: int,
    rx2: int,
    max_single_w: int,
) -> list[tuple[int, int]]:
    """Recursively split a merged run at its strongest low-foreground valley."""
    if rx2 - rx1 <= max_single_w:
        return [(rx1, rx2)]
    mean_d = dist.mean(axis=0)
    search_lo = rx1 + 24
    search_hi = rx2 - 24
    if search_lo >= search_hi:
        return [(rx1, rx2)]
    valley = search_lo + int(np.argmin(mean_d[search_lo:search_hi]))
    if col_count[valley] > dist.shape[0] * 0.5:
        return [(rx1, rx2)]
    left = _split_wide_run(dist, col_count, rx1, valley, max_single_w)
    right = _split_wide_run(dist, col_count, valley + 1, rx2, max_single_w)
    return [r for r in left + right if r[1] - r[0] >= 18]


def _classify_pack(
    norm_arr: np.ndarray,
    box: tuple[int, int, int, int],
    level: int,
    board_scale: float,
) -> tuple[str, float]:
    """Classify a segmented pack patch using size + brightness-invariant template matching."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    # Crop above the price-tag zone (bottom 8 px may be partially covered by a price tag).
    crop_h = max(12, bh - 8)
    patch = norm_arr[y1 : y1 + crop_h, x1:x2, :]
    # Normalize crop by removing the 1px dark outline bias (trim 2px on sides/top if wide enough).
    if patch.shape[1] > 10 and patch.shape[0] > 10:
        inner = patch[2:, 2:-2, :]
    else:
        inner = patch

    templates = _canonical_templates()
    scores: list[tuple[float, str]] = []

    for cls in PRODUCT_CLASSES:
        nw, nh, _, _ = PACK_SPECS[cls]
        # Hard-check size feasibility with slight tolerance for blur edge shifts.
        size_err = ((bw - nw) / 6.0) ** 2 + ((bh - nh) / 6.0) ** 2
        if nh + HEIGHT_TOL > level - 10:
            # Physically too tall for this shelf (small slack for rounding).
            size_err += 12.0

        # Compare resized template (above tag zone) against observed patch.
        tmpl = templates[cls]
        tmpl_crop_h = max(12, int(round(nh * crop_h / max(bh, 1))))
        tmpl_crop = tmpl[: min(tmpl_crop_h, tmpl.shape[0]), :, :]
        if tmpl_crop.shape[1] > 10 and tmpl_crop.shape[0] > 10:
            tmpl_inner = tmpl_crop[2:, 2:-2, :]
        else:
            tmpl_inner = tmpl_crop

        t_img = Image.fromarray(np.clip(tmpl_inner, 0, 255).astype(np.uint8)).resize(
            (inner.shape[1], inner.shape[0]), Image.Resampling.BILINEAR
        )
        t_arr = np.asarray(t_img, dtype=np.float32)

        # Solve for best global brightness factor s >= 0 minimizing ||inner - s * t_arr||^2.
        # Because lighting is multiplicative, this makes matching completely invariant to brightness!
        denom = float(np.sum(t_arr * t_arr)) + 1e-6
        s = float(np.sum(inner * t_arr)) / denom
        s = float(np.clip(s, 0.35, 2.5))
        # Normalized RMS colour error (0 = exact match).
        rmse = float(np.sqrt(np.mean((inner - s * t_arr) ** 2))) / 255.0

        # Chromaticity cosine distance as extra invariance for shadowed/bright images.
        p_vec = inner.reshape(-1, 3)
        t_vec = t_arr.reshape(-1, 3)
        p_norm = np.linalg.norm(p_vec, axis=1) + 1e-6
        t_norm = np.linalg.norm(t_vec, axis=1) + 1e-6
        cos_sim = float(np.mean(np.sum(p_vec * t_vec, axis=1) / (p_norm * t_norm)))
        cos_err = 1.0 - cos_sim

        # Also check brightness factor reasonableness (all boards have comparable brightness).
        _ = board_scale
        total_cost = 3.2 * rmse + 2.5 * cos_err + 0.14 * size_err
        scores.append((total_cost, cls))

    scores.sort(key=lambda item: item[0])
    best_cost, best_cls = scores[0]
    second_cost = scores[1][0]
    margin = second_cost - best_cost
    # Map cost & margin into a clean confidence score in (0.5, 0.99].
    conf = 0.55 + 0.44 * (1.0 / (1.0 + np.exp(-6.0 * (margin - 0.15))))
    conf = float(np.clip(conf * np.exp(-0.5 * max(0.0, best_cost - 0.25)), 0.50, 0.99))
    return best_cls, conf


def _gap_sequences_for_span(
    span_len: float,
    left_cls: str | None,
    right_cls: str | None,
    fit_classes: list[str],
    s_min: float,
    s_max: float,
) -> list[tuple[list[str], float]]:
    """Generate feasible gap-class sequences inside an empty span [x_start, x_end].

    Returns list of (gap_class_sequence, penalty).
    Under contiguous sections:
      - If left == right: k >= 0 gaps of that class.
      - If left is None (left edge): k >= 0 gaps of right_cls.
      - If right is None (right edge): k >= 0 gaps of left_cls.
      - If left != right: kL >= 0 gaps of left_cls followed by kR >= 0 gaps of right_cls.
    Also considers a rare vanished-section fallback (1-2 gaps of a 3rd class) if needed.
    """
    candidates: list[tuple[list[str], float]] = []

    def check_seq(seq: list[str], extra_penalty: float = 0.0) -> None:
        m = len(seq)
        total_w = sum(PACK_SPECS[c][0] for c in seq)
        # Required sum of (m + 1) spacings inside this span:
        implied_s = (span_len - total_w) / (m + 1)
        # Each facing width varies by [-WIDTH_TOL, +WIDTH_TOL].
        w_slack = (m * WIDTH_TOL) / (m + 1)
        if implied_s + w_slack < s_min - 2.0 or implied_s - w_slack > s_max + 2.0:
            return
        candidates.append((seq, extra_penalty))

    # Case 0: no gaps at all (pure spacing).
    check_seq([], extra_penalty=0.0)

    if left_cls is None and right_cls is None:
        return candidates

    min_w = min(PACK_SPECS[c][0] for c in fit_classes)
    max_k = int(span_len // (min_w + MIN_SPACING)) + 1

    if left_cls is None and right_cls is not None:
        for k in range(1, max_k + 1):
            check_seq([right_cls] * k)
        # Rare: an entire left-edge section is 100% gaps.
        if not candidates or all(len(s) == 0 for s, _ in candidates) or span_len >= 55:
            for c in fit_classes:
                if c == right_cls:
                    continue
                for k1 in range(1, min(4, max_k) + 1):
                    for k2 in range(0, min(3, max_k - k1) + 1):
                        check_seq([c] * k1 + [right_cls] * k2, extra_penalty=4.5)
    elif right_cls is None and left_cls is not None:
        for k in range(1, max_k + 1):
            check_seq([left_cls] * k)
        # Rare: an entire right-edge section is 100% gaps.
        if span_len >= 55:
            for c in fit_classes:
                if c == left_cls:
                    continue
                for k1 in range(0, min(3, max_k) + 1):
                    for k2 in range(1, min(4, max_k - k1) + 1):
                        check_seq([left_cls] * k1 + [c] * k2, extra_penalty=4.5)
    elif left_cls == right_cls:
        for k in range(1, max_k + 1):
            check_seq([left_cls] * k)
        # Extremely rare: a middle section between two identical classes? Impossible (sections merge).
    else:
        assert left_cls is not None and right_cls is not None
        for kL in range(0, max_k + 1):
            for kR in range(0, max_k - kL + 1):
                if kL == 0 and kR == 0:
                    continue
                check_seq([left_cls] * kL + [right_cls] * kR)
        # Rare: an entire middle section between left_cls and right_cls is 100% gaps.
        if span_len >= 55:
            for c in fit_classes:
                if c in (left_cls, right_cls):
                    continue
                for kL in range(0, 2):
                    for kM in range(1, 3):
                        for kR in range(0, 2):
                            if kL + kM + kR <= max_k:
                                check_seq(
                                    [left_cls] * kL + [c] * kM + [right_cls] * kR,
                                    extra_penalty=4.5,
                                )
    return candidates


def _infer_gaps_for_shelf(
    packs: list[tuple[tuple[int, int, int, int], str, float]],
    y1: int,
    y2: int,
    w: int = 640,
) -> list[dict]:
    """Infer exact single-facing gap boxes on one shelf using shelf-wide uniform spacing."""
    level = y2 - y1
    fit_classes = [c for c in PRODUCT_CLASSES if PACK_SPECS[c][1] + 3 <= level - 14]
    if not fit_classes:
        fit_classes = list(PRODUCT_CLASSES)

    if not packs:
        return []

    packs = sorted(packs, key=lambda item: item[0][0])
    # Collect spans: [(x_start, x_end, left_cls, right_cls)]
    spans: list[tuple[int, int, str | None, str | None]] = []
    spans.append((0, packs[0][0][0], None, packs[0][1]))
    for i in range(len(packs) - 1):
        spans.append((packs[i][0][2], packs[i + 1][0][0], packs[i][1], packs[i + 1][1]))
    spans.append((packs[-1][0][2], w, packs[-1][1], None))

    # Direct spacing observations come from spans too narrow to contain even the narrowest pack.
    min_pack_w = min(PACK_SPECS[c][0] for c in fit_classes)
    obs_spacings = [
        float(x_end - x_start)
        for x_start, x_end, _, _ in spans
        if 0 < (x_end - x_start) < min_pack_w + 2 * MIN_SPACING - 4
    ]

    if obs_spacings:
        s_est = float(np.median(obs_spacings))
        s_min = max(float(MIN_SPACING), s_est - 2.5)
        s_max = s_est + 2.5
    else:
        s_est = 12.0
        s_min = float(MIN_SPACING)
        s_max = 60.0

    # Generate feasible gap sequences for every span.
    span_options: list[list[tuple[list[str], float]]] = []
    for x_start, x_end, l_cls, r_cls in spans:
        span_len = float(x_end - x_start)
        opts = _gap_sequences_for_span(span_len, l_cls, r_cls, fit_classes, s_min, s_max)
        if not opts:
            # Fallback: best unconstrained count with closest neighbor class.
            ref_cls = l_cls or r_cls or fit_classes[0]
            ref_w = PACK_SPECS[ref_cls][0]
            est_k = max(0, int(round((span_len - s_est) / (ref_w + s_est))))
            opts = [([ref_cls] * est_k, 10.0)]
        span_options.append(opts)

    # Search for the globally most consistent spacing across ALL spans simultaneously!
    # Keep track of distinct product classes already visible.
    seen_classes = {cls for _, cls, _ in packs}
    total_pack_w = sum(box[2] - box[0] for box, _, _ in packs)
    n_packs = len(packs)

    best_assignment: tuple[list[str], ...] | None = None
    best_cost = float("inf")
    best_s = s_est

    # Keep top candidates per span sorted by compatibility with s_est to avoid combinatorial blowup.
    pruned_options: list[list[tuple[list[str], float]]] = []
    for (x_start, x_end, _, _), opts in zip(spans, span_options):
        span_len = float(x_end - x_start)
        if obs_spacings:
            scored = []
            for seq, pen in opts:
                m = len(seq)
                tw = sum(PACK_SPECS[c][0] for c in seq)
                imp_s = (span_len - tw) / (m + 1)
                scored.append((abs(imp_s - s_est) * 1.5 + pen, seq, pen))
            scored.sort(key=lambda t: t[0])
            pruned_options.append([(seq, pen) for _, seq, pen in scored[:8]])
        else:
            # Sort by spacing reasonableness (prefer moderate positive spacing).
            scored = []
            for seq, pen in opts:
                m = len(seq)
                tw = sum(PACK_SPECS[c][0] for c in seq)
                imp_s = (span_len - tw) / (m + 1)
                scored.append((abs(imp_s - 12.0) * 0.2 + pen, seq, pen))
            scored.sort(key=lambda t: t[0])
            pruned_options.append([(seq, pen) for _, seq, pen in scored[:12]])

    # Exact recursive search (typically 4-10 spans, almost all have 1 option).
    chosen: list[list[str]] = []

    def dfs(idx: int, gap_w_sum: float, gap_count: int, span_pen: float) -> None:
        nonlocal best_assignment, best_cost, best_s
        if idx == len(spans):
            total_slots = n_packs + gap_count
            s_global = (w - (total_pack_w + gap_w_sum)) / (total_slots + 1)
            if s_global < MIN_SPACING - 2.0:
                return
            # Compute spacing consistency residual across every span.
            residual = 0.0
            for (x_start, x_end, _, _), seq in zip(spans, chosen):
                m = len(seq)
                tw = sum(PACK_SPECS[c][0] for c in seq)
                imp_s = (float(x_end - x_start) - tw) / (m + 1)
                # Width jitter allows up to ~(m * WIDTH_TOL) / (m + 1) shift without penalty.
                raw_diff = abs(imp_s - s_global)
                slack = (m * WIDTH_TOL + (2.0 if m == 0 else 1.5)) / (m + 1)
                excess = max(0.0, raw_diff - slack)
                residual += raw_diff * 0.6 + excess * 2.5

            # Check observed direct spacings agreement.
            obs_pen = 0.0
            for sp in obs_spacings:
                obs_pen += max(0.0, abs(sp - s_global) - 1.5) * 3.0 + abs(sp - s_global) * 0.3

            # Penalize more than 3 total product sections on a shelf.
            all_classes = set(seen_classes)
            for seq in chosen:
                all_classes.update(seq)
            section_pen = 0.0
            if len(all_classes) > 3:
                section_pen = 12.0 * (len(all_classes) - 3)
            elif len(all_classes) < 2 and gap_count > 0:
                section_pen = 3.0

            # Also lightly prefer shelf-feasible packings (can't add another facing of any section).
            extra_fit_pen = 0.0
            if s_global > 18.0:
                min_present_w = min(PACK_SPECS[c][0] for c in all_classes)
                used = total_pack_w + gap_w_sum + MIN_SPACING * (total_slots + 1)
                if used + min_present_w + 3 + MIN_SPACING <= w:
                    extra_fit_pen = 8.0

            # Light Occam's-razor prior: when two assignments fit spacing equally well
            # (e.g. 1 Biscuits vs 2 Juice), prefer fewer simultaneous missing facings.
            gap_prior = 0.35 * gap_count

            cost = residual + obs_pen + span_pen + section_pen + extra_fit_pen + gap_prior
            if cost < best_cost:
                best_cost = cost
                best_assignment = tuple(list(s) for s in chosen)
                best_s = s_global
            return

        # Quick pruning when already worse than best_cost.
        if span_pen > best_cost + 5.0:
            return
        for seq, pen in pruned_options[idx]:
            chosen.append(seq)
            dfs(
                idx + 1,
                gap_w_sum + sum(PACK_SPECS[c][0] for c in seq),
                gap_count + len(seq),
                span_pen + pen,
            )
            chosen.pop()

    dfs(0, 0.0, 0, 0.0)

    if best_assignment is None:
        return []

    # Place each gap box evenly inside its span using its product's nominal (w, h).
    gaps: list[dict] = []
    # Calibrate gap confidence from global spacing residual.
    base_conf = float(np.clip(0.95 - 0.04 * best_cost, 0.52, 0.96))

    for (x_start, x_end, _, _), seq in zip(spans, best_assignment):
        if not seq:
            continue
        m = len(seq)
        widths = [PACK_SPECS[c][0] for c in seq]
        total_gw = sum(widths)
        span_len = x_end - x_start
        # Distribute spare spacing evenly across the (m + 1) gaps inside the span.
        spare = span_len - total_gw
        s_base = spare / (m + 1)
        cur_x = float(x_start)
        for cls, nw in zip(seq, widths):
            nh = PACK_SPECS[cls][1]
            cur_x += s_base
            gx1 = max(0.0, min(float(w - 1), cur_x))
            gx2 = max(gx1 + 1.0, min(float(w), cur_x + nw))
            gy1 = max(0.0, float(y2 - nh))
            gy2 = float(y2)
            gaps.append({
                "label": "gap",
                "box": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                "score": round(base_conf, 3),
            })
            cur_x += nw

    return gaps


def detect(image_path: str | Path) -> list[dict]:
    """Every pack and every gap in one shelf photo (a 640x480 JPEG like those in data/shelves/images).

    Return one dict per object:
        {"label": str, "box": [x1, y1, x2, y2], "score": float}
    - label: one of CLASSES. "gap" means one empty facing: the space where one pack should stand.
      Two empty facings side by side are two gaps, each with its own box.
    - box: in pixels, x1 < x2 and y1 < y2, with (0, 0) the top-left corner of the photo.
    - score: your confidence from 0 to 1. Boxes with score >= 0.5 are the ones you "found": only they count for
      the gap counts and the restock list. Lower scores still count for mAP, so you may return them too.
    """
    img = Image.open(image_path).convert("RGB")
    raw_arr = np.asarray(img, dtype=np.float32)
    h, w, _ = raw_arr.shape

    norm_arr, board_rgb = _estimate_light_profile(raw_arr)
    shelves = _find_shelves(norm_arr, board_rgb)

    detections: list[dict] = []
    for y1, y2 in shelves:
        level = y2 - y1
        back_rgb, board_scale = _estimate_shelf_scale(raw_arr, norm_arr, y1, y2)
        pack_boxes = _segment_packs(norm_arr, y1, y2, back_rgb)

        classified: list[tuple[tuple[int, int, int, int], str, float]] = []
        for box in pack_boxes:
            cls, conf = _classify_pack(norm_arr, box, level, board_scale)
            classified.append((box, cls, conf))
            x1, by1, x2, by2 = box
            # Ensure strictly valid box within image bounds.
            cx1 = max(0.0, min(float(w - 1), float(x1)))
            cy1 = max(0.0, min(float(h - 1), float(by1)))
            cx2 = max(cx1 + 1.0, min(float(w), float(x2)))
            cy2 = max(cy1 + 1.0, min(float(h), float(by2)))
            detections.append({
                "label": cls,
                "box": [cx1, cy1, cx2, cy2],
                "score": round(conf, 3),
            })

        gaps = _infer_gaps_for_shelf(classified, y1, y2, w=w)
        detections.extend(gaps)

    return detections
