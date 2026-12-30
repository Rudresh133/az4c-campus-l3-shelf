"""Evaluate Option A (main detector) and Option B (baseline) on the held-out validation split.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --data data/shelves --split val
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shelf import CLASSES, detect, restock
from shelf.baseline import detect_baseline


def iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_ap_50(
    preds_by_image: dict[str, list[dict]],
    gt_by_image: dict[str, list[dict]],
    cls: str,
    iou_thresh: float = 0.5,
) -> float:
    """All-point interpolated Average Precision at IoU threshold (VOC2010+ style)."""
    gt_used: dict[str, list[bool]] = {}
    gt_boxes: dict[str, list[list[float]]] = {}
    total_gt = 0
    for name, items in gt_by_image.items():
        boxes = [d["box"] for d in items if d["label"] == cls]
        gt_boxes[name] = boxes
        gt_used[name] = [False] * len(boxes)
        total_gt += len(boxes)
    if total_gt == 0:
        return 1.0

    preds = []
    for name, items in preds_by_image.items():
        for d in items:
            if d["label"] == cls:
                preds.append((float(d.get("score", 1.0)), name, d["box"]))
    preds.sort(key=lambda t: t[0], reverse=True)

    tp = [0] * len(preds)
    fp = [0] * len(preds)
    for i, (_, name, box) in enumerate(preds):
        best_iou = 0.0
        best_j = -1
        for j, gbox in enumerate(gt_boxes.get(name, [])):
            if gt_used[name][j]:
                continue
            ov = iou(box, gbox)
            if ov > best_iou:
                best_iou = ov
                best_j = j
        if best_iou >= iou_thresh and best_j >= 0:
            tp[i] = 1
            gt_used[name][best_j] = True
        else:
            fp[i] = 1

    cum_tp, cum_fp = 0, 0
    recalls = [0.0]
    precisions = [1.0]
    for t, f in zip(tp, fp):
        cum_tp += t
        cum_fp += f
        recalls.append(cum_tp / total_gt)
        precisions.append(cum_tp / (cum_tp + cum_fp))
    recalls.append(1.0)
    precisions.append(0.0)

    # Monotonic precision envelope
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    ap = 0.0
    for i in range(1, len(recalls)):
        if recalls[i] != recalls[i - 1]:
            ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    return ap


def evaluate_method(name: str, fn, data_dir: Path, image_names: list[str], labels: dict, plan: dict) -> dict:
    sub_labels = {n: labels[n] for n in image_names}
    sub_plan = {n: plan[n] for n in image_names}

    t0 = time.perf_counter()
    preds = {n: fn(data_dir / "images" / n) for n in image_names}
    elapsed = time.perf_counter() - t0

    per_class_ap = {c: compute_ap_50(preds, sub_labels, c) for c in CLASSES}
    map50 = sum(per_class_ap.values()) / len(CLASSES)

    def gaps_per_shelf(boxes: list[dict], img_name: str) -> list[int]:
        return [
            sum(
                1
                for d in boxes
                if d["label"] == "gap"
                and d.get("score", 1.0) >= 0.5
                and s["y1"] <= (d["box"][1] + d["box"][3]) / 2.0 < s["y2"]
            )
            for s in sub_plan[img_name]["shelves"]
        ]

    shelf_pairs = [
        (p, g)
        for n in image_names
        for p, g in zip(gaps_per_shelf(preds[n], n), gaps_per_shelf(sub_labels[n], n))
    ]
    shelf_exact = sum(p == g for p, g in shelf_pairs)
    shelf_acc = 100.0 * shelf_exact / len(shelf_pairs)

    gt_lines = restock(sub_labels, sub_plan)
    pred_lines = restock(preds, sub_plan)
    exact_restock_img = sum(
        restock({n: preds[n]}, {n: sub_plan[n]}) == restock({n: sub_labels[n]}, {n: sub_plan[n]})
        for n in image_names
    )

    # Also compute precision/recall on restock lines
    gt_set, pred_set = set(gt_lines), set(pred_lines)
    tp_lines = len(gt_set & pred_set)
    line_f1 = (2 * tp_lines / (len(gt_set) + len(pred_set))) if (gt_set or pred_set) else 1.0

    print(f"\n=== {name} ({len(image_names)} images) ===")
    print(f"mAP@0.5:             {map50:.4f}")
    print("Per-class AP@0.5:    " + ", ".join(f"{c}={per_class_ap[c]:.3f}" for c in CLASSES))
    print(f"Gap count/shelf:     {shelf_exact}/{len(shelf_pairs)} ({shelf_acc:.1f}%)")
    print(f"Exact bay restock:   {exact_restock_img}/{len(image_names)} ({100.0 * exact_restock_img / len(image_names):.1f}%)")
    print(f"Restock line F1:     {line_f1:.4f} ({tp_lines}/{len(gt_set)} exact lines)")
    print(f"Time:                {elapsed:.2f}s total ({elapsed * 1000 / len(image_names):.1f} ms/photo)")

    return {
        "name": name,
        "map50": map50,
        "per_class_ap": per_class_ap,
        "shelf_acc": shelf_acc,
        "exact_bay_restock_pct": 100.0 * exact_restock_img / len(image_names),
        "line_f1": line_f1,
        "ms_per_photo": elapsed * 1000 / len(image_names),
        "preds": preds,
        "sub_labels": sub_labels,
        "sub_plan": sub_plan,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "shelves")
    ap.add_argument("--split", choices=["val", "train", "all"], default="val")
    ap.add_argument("--show-errors", type=int, default=0, help="Print first N mismatched shelves for Option A")
    args = ap.parse_args()

    labels = json.loads((args.data / "labels.json").read_text())
    plan = json.loads((args.data / "planogram.json").read_text())

    if args.split == "val":
        names = [Path(line.strip()).name for line in (args.data / "val.txt").read_text().splitlines() if line.strip()]
    elif args.split == "train":
        names = [Path(line.strip()).name for line in (args.data / "train.txt").read_text().splitlines() if line.strip()]
    else:
        names = list(labels)

    res_a = evaluate_method("Option A: Flat-Field Structural CV (chosen)", detect, args.data, names, labels, plan)
    evaluate_method("Option B: Global RGB Threshold Baseline", detect_baseline, args.data, names, labels, plan)

    if args.show_errors > 0:
        shown = 0
        print(f"\n--- First {args.show_errors} mismatches for Option A ---")
        for n in names:
            gt_l = restock({n: res_a["sub_labels"][n]}, {n: res_a["sub_plan"][n]})
            pr_l = restock({n: res_a["preds"][n]}, {n: res_a["sub_plan"][n]})
            if gt_l != pr_l:
                print(f"{n}:")
                print(f"  GT:   {gt_l}")
                print(f"  PRED: {pr_l}")
                shown += 1
                if shown >= args.show_errors:
                    break


if __name__ == "__main__":
    main()
