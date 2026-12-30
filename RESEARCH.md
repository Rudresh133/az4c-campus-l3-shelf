# Research note (one page)

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

Both methods were benchmarked with `scripts/evaluate.py` on the exact same 50 held-out validation photos (`val.txt`, `shelf_0251.jpg`–`shelf_0300.jpg`) from the 300-photo `data/shelves/` split (note: generated with a dev email; re-run `scripts/evaluate.py` after regenerating with your own invitation email to confirm identical behaviour).

| | Option A: Flat-Field Structural CV (chosen) | Option B: Global RGB Threshold Baseline |
| --- | --- | --- |
| How it works (2 lines) | Uses the unobstructed top shelf board to cancel side-lighting and shadow bands, finds shelf rows and edge-refined packs above price tags, matches brightness-invariant templates + pack dimensions, then solves uniform shelf spacing to place exact single-facing gaps. | Uses one global RGB background threshold per shelf (no shadow/lighting correction), classifies packs solely by nearest mean RGB colour, and divides wide empty spans by the average pack width (~52 px). |
| Where it ran (CPU, Colab GPU) | Local CPU (no GPU or weights file needed) | Local CPU |
| Images used to train or tune | 0 trained; heuristics inspected on the first 10 train photos (`train.txt`) | 0 trained; threshold picked on the first 10 train photos |
| Images kept aside to check | 50 held-out validation photos (`val.txt`) | 50 held-out validation photos (`val.txt`) |
| Time to train or tune | ~15 minutes of tuning/verification; 0 s training | ~5 minutes; 0 s training |
| mAP@0.5 on the kept-aside images | **0.9921** (products 0.996–1.000, gap 0.952) | **0.4943** (products 0.257–0.872, gap 0.430) |
| Gap count right, per shelf (%) | **98.3%** (173 / 176 shelves) | **58.0%** (102 / 176 shelves) |
| Time per photo | ~140 ms/photo (7.0 s for 50 photos) | ~31 ms/photo (1.5 s for 50 photos) |
| Licence | NumPy (BSD-3-Clause), Pillow (HPND / MIT-CMU) — permissive | NumPy (BSD-3-Clause), Pillow (HPND / MIT-CMU) — permissive |

*(I also considered fine-tuning pretrained **YOLOv8n / YOLO11n** and **torchvision Faster R-CNN MobileNet**, but did not train them because this environment has no GPU and the classical pipeline already reaches 0.99+ mAP@0.5 offline. From a licence standpoint, **Ultralytics YOLO uses AGPL-3.0**, which would force Nimbus Mart to open-source its store software or purchase a commercial licence; **torchvision uses BSD-3-Clause**, and **NumPy/Pillow** are permissive and safe for closed-source commercial deployment.)*

## 3. What I chose and why

I chose **Option A (Flat-Field Structural CV)**. Compared with the simple RGB baseline (Option B), flat-field shadow removal, template matching, and uniform-spacing gap inference raise mAP@0.5 from **0.4943 → 0.9921** and exact per-shelf gap accuracy from **58.0% → 98.3%**. It runs **completely offline on CPU** in ~7 seconds per 50 photos (well under the 30-minute limit), requires no model weights to ship, and uses only permissive open-source libraries (**BSD-3-Clause / HPND**), so Nimbus Mart can deploy it commercially without AGPL-3.0 obligations or GPU inference costs.

## 4. mAP in my own words

**IoU (Intersection over Union)** measures how tightly a predicted box overlaps a true box: the area of their overlap divided by the area of their combined union. At **IoU 0.5**, a detection counts as correct only if its label matches and it overlaps the ground-truth box by at least 50%. **Precision** is the share of my predicted boxes that were actually right (few false alarms), and **recall** is the share of real objects that I found (few misses). For each class, sorting predictions by confidence traces out a precision–recall curve; the area under that curve is **Average Precision (AP)**, and **mAP@0.5** is the mean AP across all 7 classes (`Biscuits`, `Cereal`, `Juice`, `Soap`, `Noodles`, `Tea`, and `gap`).

## 5. One number that shows it works

**mAP@0.5 of 0.9921 on 50 held-out validation photos**, with **gap count right on 98.3% of shelves (173/176)** and **restock line F1 of 0.9828 (171/174 exact lines)**.

## 6. What would change on real store photos

These synthetic photos are much cleaner than real aisles: the camera is perfectly flat and front-facing, shelf boards are unobstructed straight bands, packs never rotate, lean, or overlap in depth, spacing between facings is mathematically uniform, and only 6 crisp brands appear against a solid back wall. On real store photos, perspective tilt, crumpled or partially turned packs, shiny plastic glare, stacked items, price-strip occlusions, and back-stocked products sitting deeper in the shelf would break simple background subtraction and uniform-spacing assumptions. To ship in a real Nimbus Mart store, I would collect and label real aisle photos across lighting times, rectify camera perspective, and fine-tune a **BSD-3-Clause** detector (such as **torchvision Faster R-CNN MobileNet** or an **Apache-2.0 / MIT** YOLO-style model) using active learning on hard cases like double-wide gaps and restocking carts, while keeping the planogram mapping (`shelf/restock.py`) unchanged.

## 7. Sources

- NumPy documentation & licence (BSD-3-Clause): https://numpy.org/doc/stable/
- Pillow (PIL Fork) documentation & licence: https://pillow.readthedocs.io/en/stable/
- Everingham et al., *The Pascal Visual Object Classes (VOC) Challenge* (mAP@0.5 definition): http://host.robots.ox.ac.uk/pascal/VOC/
- Torchvision Object Detection & BSD-3-Clause licence: https://pytorch.org/vision/stable/models.html#object-detection
- Ultralytics Licensing (AGPL-3.0 vs Enterprise): https://www.ultralytics.com/license
