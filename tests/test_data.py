from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from aerial_vlm.data import (
    assert_no_leakage,
    brightness_to_lighting,
    compute_mean_brightness,
    parse_visdrone_counts,
    prepare_train_jsonl,
)

MANIFEST = Path("eval/visdrone_subset_36.json")


def _write_img(path: Path, brightness: int) -> None:
    Image.new("RGB", (32, 32), color=(brightness, brightness, brightness)).save(path)


def test_visdrone_class_mapping_and_brightness(tmp_path: Path) -> None:
    ann = tmp_path / "frame.txt"
    ann.write_text(
        (
            "0,0,10,10,1,1,0,0,\n"  # pedestrian -> people
            "0,0,10,10,1,2,0,0\n"  # people -> people
            "0,0,10,10,1,4,0,0\n"  # car -> vehicle
            "0,0,10,10,1,9,0,0\n"  # bus -> vehicle
            "0,0,10,10,1,3,0,0\n"  # bicycle -> two_wheeler
            "0,0,10,10,1,10,0,0\n"  # motor -> two_wheeler
            "0,0,10,10,0,4,0,0\n"  # score=0 ignored
            "0,0,10,10,1,0,0,0\n"  # cat=0 ignored
            "0,0,10,10,1,11,0,0"  # cat=11 others ignored
        ),
        encoding="utf-8",
    )
    assert parse_visdrone_counts(ann) == {
        "people_count": 2,
        "vehicle_count": 2,
        "two_wheeler_count": 2,
        "total_objects": 6,
    }

    dark = tmp_path / "dark.jpg"
    bright = tmp_path / "bright.jpg"
    _write_img(dark, 40)
    _write_img(bright, 180)
    assert brightness_to_lighting(compute_mean_brightness(dark)) == "darker"
    assert brightness_to_lighting(compute_mean_brightness(bright)) == "bright"


def test_leakage_check_fails_on_overlap_and_passes_on_disjoint(tmp_path: Path) -> None:
    manifest_data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    leaked_name = manifest_data["images"][0]["image_name"]

    with pytest.raises(ValueError, match="leakage"):
        assert_no_leakage(["train_0001.jpg", leaked_name], MANIFEST)

    train_dir = tmp_path / "train"
    (train_dir / "images").mkdir(parents=True)
    (train_dir / "annotations").mkdir(parents=True)
    for i in range(5):
        name = f"train_sample_{i:03d}"
        _write_img(train_dir / "images" / f"{name}.jpg", 150)
        (train_dir / "annotations" / f"{name}.txt").write_text(
            "0,0,5,5,1,4,0,0\n", encoding="utf-8"
        )

    out_jsonl = tmp_path / "train.jsonl"
    written = prepare_train_jsonl(train_dir, MANIFEST, out_jsonl, num_samples=3, seed=42)
    assert written == 3
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["target"]["vehicle_count"] == 1
