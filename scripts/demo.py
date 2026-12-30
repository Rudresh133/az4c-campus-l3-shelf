"""Run detect() + restock() on sample photos and save annotated images for quick visual review or video demo.

Usage:
    python scripts/demo.py
    python scripts/demo.py --count 5 --out runs/demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shelf import detect, restock

COLORS: dict[str, tuple[int, int, int]] = {
    "Biscuits": (235, 130, 40),
    "Cereal": (220, 180, 20),
    "Juice": (40, 170, 75),
    "Soap": (70, 150, 230),
    "Noodles": (210, 45, 50),
    "Tea": (125, 60, 175),
    "gap": (255, 0, 80),
}


def annotate_image(image_path: Path, detections: list[dict], out_path: Path) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=10)

    for det in detections:
        label = det["label"]
        score = det["score"]
        if score < 0.5:
            continue
        x1, y1, x2, y2 = det["box"]
        color = COLORS.get(label, (255, 255, 255))
        width = 3 if label == "gap" else 2
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        tag = f"{label} {score:.2f}" if label != "gap" else f"GAP {score:.2f}"
        ty = max(0, y1 - 12)
        draw.rectangle([x1, ty, x1 + len(tag) * 6 + 2, ty + 11], fill=color)
        draw.text((x1 + 2, ty), tag, fill=(255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "shelves")
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--start", type=int, default=250, help="Start index (default 250 = first val photo)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "demo")
    args = ap.parse_args()

    plan = json.loads((args.data / "planogram.json").read_text())
    names = list(plan)[args.start : args.start + args.count]
    sub_plan = {n: plan[n] for n in names}

    detections_by_image: dict[str, list[dict]] = {}
    for name in names:
        img_path = args.data / "images" / name
        dets = detect(img_path)
        detections_by_image[name] = dets
        annotate_image(img_path, dets, args.out / f"annotated_{name}")
        n_packs = sum(1 for d in dets if d["label"] != "gap" and d["score"] >= 0.5)
        n_gaps = sum(1 for d in dets if d["label"] == "gap" and d["score"] >= 0.5)
        print(f"{name}: {n_packs} packs, {n_gaps} gaps -> {args.out / f'annotated_{name}'}")

    print("\nRestock list:")
    for line in restock(detections_by_image, sub_plan):
        print(" ", line)


if __name__ == "__main__":
    main()
