"""Additional unit and quality tests covering edge cases for detect() and restock()."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.generate import make as generate_dataset
from shelf import CLASSES, detect, restock

DATA = ROOT / "data" / "shelves"


def _gap(x1: float, y1: float, x2: float, y2: float, score: float = 0.9) -> dict:
    return {"label": "gap", "box": [x1, y1, x2, y2], "score": score}


# ---------------------------------------------------------------------------
# Part B: restock() edge cases
# ---------------------------------------------------------------------------


def test_restock_score_threshold_boundary():
    """Score exactly 0.5 counts as a found gap; 0.499 is ignored."""
    plan = {
        "img.jpg": {
            "location": "Aisle 2, bay 4",
            "shelves": [
                {"shelf": 1, "y1": 10, "y2": 100, "sections": [{"x1": 0, "x2": 640, "product": "Tea"}]}
            ],
        }
    }
    dets = {
        "img.jpg": [
            _gap(10, 40, 56, 100, score=0.5),
            _gap(100, 40, 146, 100, score=0.499),
            _gap(200, 40, 246, 100, score=0.0),
        ]
    }
    assert restock(dets, plan) == ["Aisle 2, bay 4, shelf 1: 1 gap, restock Tea"]


def test_restock_box_centre_half_open_boundaries():
    """A gap belongs to [y1, y2) and [x1, x2): lower bound inclusive, upper bound exclusive."""
    plan = {
        "img.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 100,
                    "sections": [
                        {"x1": 0, "x2": 300, "product": "Soap"},
                        {"x1": 300, "x2": 640, "product": "Juice"},
                    ],
                },
                {
                    "shelf": 2,
                    "y1": 100,
                    "y2": 200,
                    "sections": [{"x1": 0, "x2": 640, "product": "Cereal"}],
                },
            ],
        }
    }
    dets = {
        "img.jpg": [
            # cx = 300.0 -> belongs to Juice [300, 640), NOT Soap [0, 300); cy = 50.0 -> shelf 1
            _gap(280, 20, 320, 80),
            # cx = 100.0, cy = 100.0 -> belongs to shelf 2 [100, 200), NOT shelf 1 [10, 100)
            _gap(80, 60, 120, 140),
            # cx = 640.0 -> outside [0, 640), ignored
            _gap(620, 20, 660, 80),
            # cy = 10.0 -> included on shelf 1 [10, 100)
            _gap(20, 0, 60, 20),
        ]
    }
    assert restock(dets, plan) == [
        "Aisle 1, bay 1, shelf 1: 1 gap, restock Soap",
        "Aisle 1, bay 1, shelf 1: 1 gap, restock Juice",
        "Aisle 1, bay 1, shelf 2: 1 gap, restock Cereal",
    ]


def test_restock_ordering_and_missing_keys():
    """Lines follow planogram photo order, shelf number ascending, sections left to right."""
    plan = {
        "second.jpg": {
            "location": "Aisle 9, bay 2",
            "shelves": [
                {
                    "shelf": 2,
                    "y1": 150,
                    "y2": 300,
                    "sections": [
                        {"x1": 320, "x2": 640, "product": "Noodles"},
                        {"x1": 0, "x2": 320, "product": "Biscuits"},
                    ],
                },
                {
                    "shelf": 1,
                    "y1": 10,
                    "y2": 140,
                    "sections": [{"x1": 0, "x2": 640, "product": "Tea"}],
                },
            ],
        },
        "missing.jpg": {
            "location": "Aisle 3, bay 1",
            "shelves": [
                {"shelf": 1, "y1": 10, "y2": 140, "sections": [{"x1": 0, "x2": 640, "product": "Soap"}]}
            ],
        },
        "first.jpg": {
            "location": "Aisle 1, bay 5",
            "shelves": [
                {"shelf": 1, "y1": 10, "y2": 140, "sections": [{"x1": 0, "x2": 640, "product": "Juice"}]}
            ],
        },
    }
    dets = {
        "second.jpg": [
            _gap(50, 200, 120, 260),   # Biscuits (shelf 2 left)
            _gap(400, 200, 460, 260),  # Noodles (shelf 2 right)
            _gap(480, 200, 540, 260),  # Noodles (shelf 2 right)
            _gap(100, 50, 146, 120),   # Tea (shelf 1)
        ],
        "first.jpg": [
            _gap(100, 50, 134, 128),   # Juice
            {"label": "Juice", "box": [200, 50, 234, 128], "score": 0.99},  # pack ignored
        ],
        "extra_unlisted.jpg": [_gap(100, 50, 150, 120)],
    }
    assert restock(dets, plan) == [
        "Aisle 9, bay 2, shelf 1: 1 gap, restock Tea",
        "Aisle 9, bay 2, shelf 2: 1 gap, restock Biscuits",
        "Aisle 9, bay 2, shelf 2: 2 gaps, restock Noodles",
        "Aisle 1, bay 5, shelf 1: 1 gap, restock Juice",
    ]


def test_restock_accepts_ground_truth_without_score():
    """Ground-truth boxes in labels.json omit 'score' and should still be counted."""
    plan = {
        "a.jpg": {
            "location": "Aisle 1, bay 1",
            "shelves": [
                {"shelf": 1, "y1": 10, "y2": 120, "sections": [{"x1": 0, "x2": 640, "product": "Cereal"}]}
            ],
        }
    }
    gt = {
        "a.jpg": [
            {"label": "gap", "box": [100, 30, 156, 114]},
            {"label": "gap", "box": [200, 30, 256, 114]},
            {"label": "Cereal", "box": [300, 30, 356, 114]},
        ]
    }
    assert restock(gt, plan) == ["Aisle 1, bay 1, shelf 1: 2 gaps, restock Cereal"]


def test_restock_matches_entire_generated_dataset():
    if not (DATA / "restock.txt").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    labels = json.loads((DATA / "labels.json").read_text())
    plan = json.loads((DATA / "planogram.json").read_text())
    expected = (DATA / "restock.txt").read_text().strip().splitlines()
    assert restock(labels, plan) == expected


# ---------------------------------------------------------------------------
# Part A: detect() contract, edge cases, and generalization
# ---------------------------------------------------------------------------


def test_detect_output_bounds_and_determinism():
    if not (DATA / "images" / "shelf_0001.jpg").exists():
        pytest.skip("run: python data/generate.py --me <your invitation email>")
    img_path = DATA / "images" / "shelf_0001.jpg"
    res1 = detect(img_path)
    res2 = detect(img_path)
    assert res1 == res2
    assert len(res1) > 0
    for d in res1:
        assert set(d.keys()) == {"label", "box", "score"}
        assert d["label"] in CLASSES
        x1, y1, x2, y2 = d["box"]
        assert 0.0 <= x1 < x2 <= 640.0
        assert 0.0 <= y1 < y2 <= 480.0
        assert 0.0 <= d["score"] <= 1.0


def test_detect_no_false_gaps_on_full_shelf(tmp_path: Path):
    """A shelf completely full of Tea and Soap packs with a strong shadow should report zero gaps."""
    from shelf.detector import PACK_SPECS, _render_canonical_template

    w, h = 640, 480
    board = (210, 210, 212)
    back = (60, 68, 76)
    img = Image.new("RGB", (w, h), back)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 10], fill=board)
    shelves = [(11, 154), (166, 309), (321, 464)]
    for y1, y2 in shelves:
        d.rectangle([0, y1, w, y1 + 1], fill=(36, 41, 46))
        # Tile 12 Soap (46px) packs with uniform spacing (640 - 12*46) = 88 -> ~6-7 px spacing
        x = 6
        for _ in range(12):
            tmpl = _render_canonical_template("Soap").astype(np.uint8)
            img.paste(Image.fromarray(tmpl), (x, y2 - PACK_SPECS["Soap"][1]))
            x += 46 + 7
        d.rectangle([0, y2, w, y2 + 12], fill=board)

    # Apply a harsh vertical shadow band across x = 180..320 and gentle blur + noise.
    arr = np.asarray(img, dtype=np.float32)
    arr[:, 180:320, :] *= 0.62
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    out = tmp_path / "full_shelf.jpg"
    img.save(out, quality=90)

    dets = detect(out)
    gaps = [det for det in dets if det["label"] == "gap" and det["score"] >= 0.5]
    soaps = [det for det in dets if det["label"] == "Soap" and det["score"] >= 0.5]
    assert len(gaps) == 0
    assert len(soaps) == 36


def test_detect_generalizes_to_unseen_email_seed():
    """Verify high gap-count and restock accuracy on freshly generated photos from a different seed."""
    with tempfile.TemporaryDirectory() as tmp:
        out = generate_dataset("unseen.test.student@university.edu", out=Path(tmp), n=12, salt="test")
        labels = json.loads((out / "labels.json").read_text())
        plan = json.loads((out / "planogram.json").read_text())
        preds = {n: detect(out / "images" / n) for n in labels}

        pairs = []
        for n in labels:
            for s in plan[n]["shelves"]:
                y1, y2 = s["y1"], s["y2"]
                p = sum(1 for d in preds[n] if d["label"] == "gap" and d["score"] >= 0.5 and y1 <= (d["box"][1] + d["box"][3]) / 2 < y2)
                g = sum(1 for d in labels[n] if d["label"] == "gap" and y1 <= (d["box"][1] + d["box"][3]) / 2 < y2)
                pairs.append((p, g))
        assert sum(p == g for p, g in pairs) >= 0.90 * len(pairs)

        gt_lines = set(restock(labels, plan))
        pr_lines = set(restock(preds, plan))
        f1 = 2 * len(gt_lines & pr_lines) / (len(gt_lines) + len(pr_lines))
        assert f1 >= 0.90
