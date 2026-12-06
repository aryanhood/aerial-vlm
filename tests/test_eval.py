import json
from pathlib import Path

from aerial_vlm.eval import (
    GEMINI_SKYCREW_BASELINE,
    build_comparison_table,
    pick_sample_outputs,
    score_sample,
    summarize_rows,
)


def _item(name: str, sl: str, people: int, vehicles: int, two: int) -> dict:
    return {
        "image_name": name,
        "slice": sl,
        "brightness": 130.0 if "bright" in sl else 80.0,
        "ground_truth": {
            "people": people,
            "vehicles": vehicles,
            "two_wheelers": two,
            "total_objects": people + vehicles + two,
        },
    }


def test_score_summarize_samples_and_comparison():
    items = [
        _item("a.jpg", "bright_sparse", 1, 3, 0),    # gt=4
        _item("b.jpg", "bright_crowded", 50, 50, 0), # gt=100
        _item("c.jpg", "darker_sparse", 2, 2, 0),    # gt=4
        _item("d.jpg", "darker_crowded", 40, 40, 20), # gt=100
    ]

    valid_json = lambda p, v, t, l: json.dumps(
        {
            "people_count": p,
            "vehicle_count": v,
            "two_wheeler_count": t,
            "total_objects": p + v + t,
            "lighting": l,
        }
    )

    rows = [
        score_sample(items[0], valid_json(1, 5, 0, "bright"), 500.0),      # err=2, rel=50%
        score_sample(items[1], valid_json(40, 50, 0, "bright"), 700.0),   # err=10, rel=10%
        score_sample(items[2], "not json", 400.0),                        # invalid
        score_sample(items[3], valid_json(40, 40, 20, "darker"), 600.0),  # err=0, rel=0%
    ]

    summary = summarize_rows(rows, model_label="Fine-tuned")
    ov = summary["overall"]
    assert ov["images"] == 4
    assert ov["valid_json_count"] == 3
    assert ov["valid_json_rate_pct"] == 75.0
    assert ov["invalid_json_rate_pct"] == 25.0
    assert ov["total_mae"] == 4.0
    assert ov["mean_relative_error_pct"] == 20.0
    assert summary["by_slice"]["darker_sparse"]["invalid_json_rate_pct"] == 100.0
    assert summary["by_slice"]["darker_crowded"]["total_mae"] == 0.0

    samples = pick_sample_outputs(rows)
    assert [s["slice"] for s in samples] == ["bright_sparse", "bright_crowded", "darker_crowded"]

    base_summary = summarize_rows(rows, model_label="Base")
    comp = build_comparison_table(base_summary, summary)
    assert len(comp["rows"]) == 3
    assert comp["rows"][2]["total_mae"] == GEMINI_SKYCREW_BASELINE["total_mae"]
    assert "Gemini (SkyCrew)" in comp["markdown"]


def test_real_manifest_has_36_images():
    manifest = json.loads(Path("eval/visdrone_subset_36.json").read_text(encoding="utf-8"))
    assert len(manifest["images"]) == 36
    assert manifest["slice_counts"] == {
        "bright_sparse": 9,
        "bright_crowded": 9,
        "darker_sparse": 9,
        "darker_crowded": 9,
    }
