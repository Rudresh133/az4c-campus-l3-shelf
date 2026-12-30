"""Generate a 3-panel visual explaining flat-field shadow removal for the demo video.

Panels:
  1. Original shelf photo (with side-lighting / vertical shadow band)
  2. After flat-field illumination calibration (shadow removed)
  3. Final detected packs and gaps

Usage:
    python scripts/pipeline_visual.py --image shelf_0253.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.demo import COLORS
from shelf import detect
from shelf.detector import _estimate_light_profile


def _draw_detections(img: Image.Image, detections: list[dict]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=10)
    for det in detections:
        if det["score"] < 0.5:
            continue
        label = det["label"]
        x1, y1, x2, y2 = det["box"]
        color = COLORS.get(label, (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3 if label == "gap" else 2)
        if label == "gap":
            tag = f"GAP {det['score']:.2f}"
            ty = max(0, y1 - 12)
            draw.rectangle([x1, ty, x1 + len(tag) * 6 + 2, ty + 11], fill=color)
            draw.text((x1 + 2, ty), tag, fill=(255, 255, 255), font=font)
    return out


def make_three_panel(image_path: Path, out_path: Path) -> Path:
    raw = Image.open(image_path).convert("RGB")
    raw_arr = np.asarray(raw, dtype=np.float32)
    norm_arr, _ = _estimate_light_profile(raw_arr)
    norm_img = Image.fromarray(np.clip(norm_arr, 0, 255).astype(np.uint8))

    dets = detect(image_path)
    det_img = _draw_detections(raw, dets)

    w, h = raw.size
    header_h = 34
    pad = 12
    canvas = Image.new("RGB", (w * 3 + pad * 4, h + header_h + pad * 2), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=16)

    panels = [
        ("1. Original Photo (uneven light + shadow)", raw),
        ("2. After Flat-Field Shadow Removal", norm_img),
        ("3. Detected Packs & Gaps (GAP boxes in pink)", det_img),
    ]
    for i, (title, panel) in enumerate(panels):
        x = pad + i * (w + pad)
        draw.text((x + 6, 10), title, fill=(240, 244, 248), font=title_font)
        canvas.paste(panel, (x, header_h + pad))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return out_path


def find_shadowed_image(data_dir: Path) -> Path:
    """Pick the validation image with the strongest horizontal lighting/shadow dip."""
    val_names = [Path(line.strip()).name for line in (data_dir / "val.txt").read_text().splitlines() if line.strip()]
    best_path = data_dir / "images" / val_names[0]
    best_ratio = 0.0
    for name in val_names:
        p = data_dir / "images" / name
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        lum = np.median(arr[1:6, :, :], axis=0).mean(axis=1)
        ratio = float(np.percentile(lum, 90) / max(np.percentile(lum, 5), 1.0))
        if ratio > best_ratio:
            best_ratio = ratio
            best_path = p
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "shelves")
    ap.add_argument("--image", type=str, default="", help="Filename in images/ (defaults to most shadowed val photo)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "demo" / "flat_field_comparison.jpg")
    args = ap.parse_args()

    image_path = args.data / "images" / args.image if args.image else find_shadowed_image(args.data)
    out = make_three_panel(image_path, args.out)
    print(f"Saved 3-panel visual for {image_path.name} -> {out}")


if __name__ == "__main__":
    main()
