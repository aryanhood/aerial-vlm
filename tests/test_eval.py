from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aerial_vlm.eval import (
    GEMINI_SKYCREW_BASELINE,
    build_comparison_table,
    percentile,
    pick_sample_outputs,
    score_sample,
    summarize_rows,
)


def _item(name: str, sl: str, people: int, vehicles: int, two: int) -> dict[str, Any]:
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


def _valid_json(people: int, vehicles: int, two_wheelers: int, lighting: str) -> str:
    return json.dumps(
        {
            "people_count": people,
            "vehicle_count": vehicles,
            "two_wheeler_count": two_wheelers,
            "total_objects": people + vehicles + two_wheelers,
            "lighting": lighting,
        }
    )


def test_score_summarize_samples_and_comparison() -> None:
    items = [
        _item("a.jpg", "bright_sparse", 1, 3, 0),  # gt=4
        _item("b.jpg", "bright_crowded", 50, 50, 0),  # gt=100
        _item("c.jpg", "darker_sparse", 2, 2, 0),  # gt=4
        _item("d.jpg", "darker_crowded", 40, 40, 20),  # gt=100
    ]

    rows = [
        score_sample(items[0], _valid_json(1, 5, 0, "bright"), 500.0),  # err=2, rel=50%
        score_sample(items[1], _valid_json(40, 50, 0, "bright"), 700.0),  # err=10, rel=10%
        score_sample(items[2], "not json", 400.0),  # invalid
        score_sample(items[3], _valid_json(40, 40, 20, "darker"), 600.0),  # err=0, rel=0%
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


def test_percentile_and_summary_edge_cases() -> None:
    assert percentile([], 50.0) == 0.0
    assert percentile([42.5], 95.0) == 42.5
    assert percentile([30.0, 10.0, 20.0, 40.0], 50.0) == 25.0
    assert percentile([10.0, 20.0], 0.0) == 10.0
    assert percentile([10.0, 20.0], 100.0) == 20.0

    empty_summary = summarize_rows([], model_label="Empty")
    assert empty_summary["overall"]["images"] == 0
    assert empty_summary["overall"]["valid_json_rate_pct"] == 0.0
    assert empty_summary["overall"]["total_mae"] is None
    assert empty_summary["overall"]["p50_latency_ms"] == 0.0

    zero_gt = _item("empty.jpg", "bright_sparse", 0, 0, 0)
    scored_zero = score_sample(zero_gt, _valid_json(1, 0, 0, "bright"), 123.456)
    assert scored_zero["valid_json"] is True
    assert scored_zero["metrics"]["abs_err_total"] == 1
    assert scored_zero["metrics"]["rel_err_pct"] == 100.0

    comp = build_comparison_table(empty_summary, empty_summary)
    assert "| n/a | n/a |" in comp["markdown"]


def test_real_manifest_has_36_images() -> None:
    manifest = json.loads(Path("eval/visdrone_subset_36.json").read_text(encoding="utf-8"))
    assert len(manifest["images"]) == 36
    assert manifest["slice_counts"] == {
        "bright_sparse": 9,
        "bright_crowded": 9,
        "darker_sparse": 9,
        "darker_crowded": 9,
    }
