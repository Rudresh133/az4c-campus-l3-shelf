"""Option B (baseline): simple global RGB background subtraction and average-width gap estimation.

Kept strictly separate from shelf/detector.py for apples-to-apples benchmarking in RESEARCH.md.
Key simplifications vs. the main detector:
- No flat-field illumination/shadow correction across columns.
- Single global background RGB distance threshold per shelf.
- Nearest mean-RGB pack classification (ignores internal stripes/ovals and aspect ratio).
- Naive gap estimation by dividing wide empty spans by average pack width (52 px) instead
  of solving shelf-wide uniform spacing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .detector import CLASSES, PACK_SPECS, PRODUCT_CLASSES, _find_shelves

# Simple mean RGB of each product's main body (no spatial pattern, no brightness invariance).
_MEAN_COLORS: dict[str, np.ndarray] = {
    cls: np.array(PACK_SPECS[cls][2], dtype=np.float32) * 0.8 + np.array(PACK_SPECS[cls][3], dtype=np.float32) * 0.2
    for cls in PRODUCT_CLASSES
}
_AVG_PACK_WIDTH = float(np.mean([PACK_SPECS[c][0] for c in PRODUCT_CLASSES]))  # ~52.3 px
_AVG_PACK_HEIGHT = float(np.mean([PACK_SPECS[c][1] for c in PRODUCT_CLASSES]))  # ~60.7 px


def detect_baseline(image_path: str | Path) -> list[dict]:
    """Simple baseline detector returning the same dict format as detect()."""
    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape

    # Estimate global board colour roughly from top rows (no per-column shadow correction).
    board_rgb = np.median(arr[1:6, :, :], axis=(0, 1))
    shelves = _find_shelves(arr, board_rgb)

    detections: list[dict] = []
    for y1, y2 in shelves:
        back_rgb = np.median(arr[y1 + 3 : min(y1 + 10, y2 - 10), :, :], axis=(0, 1))
        fg_y2 = max(y1 + 12, y2 - 8)
        region = arr[y1 + 3 : fg_y2, :, :]
        dist = np.linalg.norm(region - back_rgb[None, None, :], axis=2)

        # Fixed global threshold (breaks down in heavy shadows or low-contrast lighting).
        occupied = np.sum(dist > 45.0, axis=0) >= 12
        runs: list[tuple[int, int]] = []
        in_run, start = False, 0
        for x in range(w):
            if occupied[x] and not in_run:
                start, in_run = x, True
            elif not occupied[x] and in_run:
                if x - start >= 18:
                    runs.append((start, x))
                in_run = False
        if in_run and w - start >= 18:
            runs.append((start, w))

        packs: list[tuple[int, int]] = []
        for rx1, rx2 in runs:
            col_dist = np.median(dist[:, rx1:rx2], axis=1)
            fg_rows = np.where(col_dist > 45.0)[0]
            if len(fg_rows) < 10:
                continue
            by1 = y1 + 3 + int(fg_rows[0])
            patch = arr[by1:fg_y2, rx1:rx2, :]
            mean_rgb = patch.mean(axis=(0, 1))
            # Classify purely by closest Euclidean RGB distance to body/accent blend.
            dists = sorted((float(np.linalg.norm(mean_rgb - _MEAN_COLORS[c])), c) for c in PRODUCT_CLASSES)
            best_d, best_cls = dists[0]
            score = float(np.clip(1.0 - best_d / 200.0, 0.5, 0.95))
            detections.append({
                "label": best_cls,
                "box": [float(rx1), float(by1), float(rx2), float(y2)],
                "score": round(score, 3),
            })
            packs.append((rx1, rx2))

        # Naive gap estimation: split any empty span wide enough for an average pack.
        spans = []
        if packs:
            spans.append((0, packs[0][0]))
            for i in range(len(packs) - 1):
                spans.append((packs[i][1], packs[i + 1][0]))
            spans.append((packs[-1][1], w))
        for sx1, sx2 in spans:
            span_len = sx2 - sx1
            if span_len >= _AVG_PACK_WIDTH + 10:
                k = max(1, int(round((span_len - 12.0) / (_AVG_PACK_WIDTH + 12.0))))
                step = span_len / k
                for j in range(k):
                    cx = sx1 + (j + 0.5) * step
                    gx1 = max(0.0, cx - _AVG_PACK_WIDTH / 2.0)
                    gx2 = min(float(w), cx + _AVG_PACK_WIDTH / 2.0)
                    gy1 = max(0.0, float(y2) - _AVG_PACK_HEIGHT)
                    detections.append({
                        "label": "gap",
                        "box": [round(gx1, 1), round(gy1, 1), round(gx2, 1), float(y2)],
                        "score": 0.7,
                    })

    assert all(d["label"] in CLASSES for d in detections)
    return detections
