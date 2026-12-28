from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from aerial_vlm.data import brightness_to_lighting
from aerial_vlm.schema import ParseError, parse_output
from aerial_vlm.triage import triage_counts

SLICES: tuple[str, ...] = (
    "bright_sparse",
    "bright_crowded",
    "darker_sparse",
    "darker_crowded",
)

# Gemini results reported from the user's SkyCrew benchmark on the exact same 36 images.
GEMINI_SKYCREW_BASELINE: dict[str, Any] = {
    "model": "Gemini (SkyCrew)",
    "valid_json_rate_pct": 100.0,
    "invalid_json_rate_pct": 0.0,
    "total_mae": 45.67,
    "mean_relative_error_pct": 37.04,
    "p50_latency_ms": 2400.0,
}


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile rounded to 2 decimal places."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    clamped_pct = min(max(pct, 0.0), 100.0)
    idx = (clamped_pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(float(ordered[lo]) * (1.0 - frac) + float(ordered[hi]) * frac, 2)


_percentile = percentile


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 2) if vals else None


def _expected_lighting(item: dict[str, Any]) -> str:
    gt = item.get("ground_truth")
    if isinstance(gt, dict) and isinstance(gt.get("lighting"), str) and gt["lighting"]:
        return gt["lighting"]
    if isinstance(item.get("lighting"), str) and item["lighting"]:
        return item["lighting"]
    slice_name = str(item.get("slice", ""))
    if slice_name.startswith("bright"):
        return "bright"
    if slice_name.startswith("darker"):
        return "darker"
    return brightness_to_lighting(float(item.get("brightness", 110.0)))


def score_sample(item: dict[str, Any], raw_text: str, latency_ms: float) -> dict[str, Any]:
    gt = item["ground_truth"]
    gt_people = int(gt["people"])
    gt_vehicles = int(gt["vehicles"])
    gt_two = int(gt["two_wheelers"])
    gt_total = int(gt["total_objects"])

    row: dict[str, Any] = {
        "image_name": item["image_name"],
        "slice": item["slice"],
        "brightness": item["brightness"],
        "gt": gt,
        "latency_ms": round(latency_ms, 2),
        "raw_text": raw_text,
    }

    try:
        out = parse_output(raw_text)
    except ParseError as exc:
        row["valid_json"] = False
        row["validation_error"] = str(exc)
        return row

    abs_err_total = abs(out.total_objects - gt_total)
    signed_err_total = out.total_objects - gt_total
    denom = max(gt_total, 1)
    rel_err_pct = (abs_err_total / denom) * 100.0

    expected_lighting = _expected_lighting(item)
    lighting_match = out.lighting == expected_lighting
    sum_consistent = (
        out.people_count + out.vehicle_count + out.two_wheeler_count == out.total_objects
    )
    gt_intrusion = gt_people > 0
    triage = triage_counts(out, zone_type="restricted_perimeter")
    pred_intrusion = triage.severity == "CRITICAL"

    row["valid_json"] = True
    row["validation_error"] = None
    row["pred"] = out.model_dump()
    row["metrics"] = {
        "abs_err_total": abs_err_total,
        "abs_err_people": abs(out.people_count - gt_people),
        "abs_err_vehicles": abs(out.vehicle_count - gt_vehicles),
        "abs_err_two_wheelers": abs(out.two_wheeler_count - gt_two),
        "signed_err_total": signed_err_total,
        "rel_err_pct": round(rel_err_pct, 2),
        "expected_lighting": expected_lighting,
        "lighting_match": lighting_match,
        "sum_consistent": sum_consistent,
        "gt_intrusion": gt_intrusion,
        "pred_intrusion": pred_intrusion,
        "restricted_perimeter_severity": triage.severity,
    }
    return row


def summarize_rows(rows: list[dict[str, Any]], *, model_label: str) -> dict[str, Any]:
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(subset)
        valid = [r for r in subset if r["valid_json"]]
        invalid_cnt = total - len(valid)
        valid_rate = round((len(valid) / total) * 100.0, 2) if total else 0.0
        invalid_rate = round((invalid_cnt / total) * 100.0, 2) if total else 0.0
        latencies = sorted(float(r["latency_ms"]) for r in subset)

        lighting_accuracy_pct = (
            round(
                (sum(1 for r in valid if r["metrics"]["lighting_match"]) / len(valid)) * 100.0,
                2,
            )
            if valid
            else None
        )
        sum_consistent_rate_pct = (
            round(
                (sum(1 for r in valid if r["metrics"]["sum_consistent"]) / len(valid)) * 100.0,
                2,
            )
            if valid
            else None
        )

        tp = sum(
            1 for r in valid if r["metrics"]["gt_intrusion"] and r["metrics"]["pred_intrusion"]
        )
        fp = sum(
            1 for r in valid if not r["metrics"]["gt_intrusion"] and r["metrics"]["pred_intrusion"]
        )
        fn = sum(
            1 for r in valid if r["metrics"]["gt_intrusion"] and not r["metrics"]["pred_intrusion"]
        )
        tn = sum(
            1
            for r in valid
            if not r["metrics"]["gt_intrusion"] and not r["metrics"]["pred_intrusion"]
        )

        if not valid or (tp + fp == 0 and tp + fn == 0):
            precision: float | None = None
            recall: float | None = None
            f1: float | None = None
        else:
            precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
            recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
            f1 = round((2 * tp) / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) > 0 else 0.0

        return {
            "images": total,
            "valid_json_count": len(valid),
            "invalid_json_count": invalid_cnt,
            "valid_json_rate_pct": valid_rate,
            "invalid_json_rate_pct": invalid_rate,
            "total_mae": _mean([float(r["metrics"]["abs_err_total"]) for r in valid]),
            "people_mae": _mean([float(r["metrics"]["abs_err_people"]) for r in valid]),
            "vehicle_mae": _mean([float(r["metrics"]["abs_err_vehicles"]) for r in valid]),
            "two_wheeler_mae": _mean([float(r["metrics"]["abs_err_two_wheelers"]) for r in valid]),
            "mean_relative_error_pct": _mean([float(r["metrics"]["rel_err_pct"]) for r in valid]),
            "signed_bias": _mean([float(r["metrics"]["signed_err_total"]) for r in valid]),
            "lighting_accuracy_pct": lighting_accuracy_pct,
            "sum_consistent_rate_pct": sum_consistent_rate_pct,
            "restricted_perimeter_precision": precision,
            "restricted_perimeter_recall": recall,
            "restricted_perimeter_f1": f1,
            "restricted_perimeter_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "p50_latency_ms": percentile(latencies, 50.0),
            "p95_latency_ms": percentile(latencies, 95.0),
        }

    return {
        "model": model_label,
        "overall": _agg(rows),
        "by_slice": {sl: _agg([r for r in rows if r["slice"] == sl]) for sl in SLICES},
    }


def pick_sample_outputs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for target_slice in ("bright_sparse", "bright_crowded", "darker_crowded"):
        match = next((r for r in rows if r["slice"] == target_slice), None)
        if match:
            samples.append(
                {
                    "image_name": match["image_name"],
                    "slice": match["slice"],
                    "gt": match["gt"],
                    "valid_json": match["valid_json"],
                    "pred": match.get("pred"),
                    "raw_text": match["raw_text"],
                }
            )
    return samples


def build_comparison_table(
    base_summary: dict[str, Any],
    finetuned_summary: dict[str, Any],
    gemini_baseline: dict[str, Any] = GEMINI_SKYCREW_BASELINE,
) -> dict[str, Any]:
    def _from_summary(s: dict[str, Any]) -> dict[str, Any]:
        ov = s["overall"]
        return {
            "model": s["model"],
            "valid_json_rate_pct": ov["valid_json_rate_pct"],
            "invalid_json_rate_pct": ov["invalid_json_rate_pct"],
            "total_mae": ov["total_mae"],
            "mean_relative_error_pct": ov["mean_relative_error_pct"],
            "p50_latency_ms": ov["p50_latency_ms"],
        }

    rows = [
        _from_summary(base_summary),
        _from_summary(finetuned_summary),
        dict(gemini_baseline),
    ]

    md_lines = [
        "| Model | Valid JSON % | Total MAE | Mean Rel Error % | p50 Latency |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        mae = f"{r['total_mae']:.2f}" if r["total_mae"] is not None else "n/a"
        rel = (
            f"{r['mean_relative_error_pct']:.2f}%"
            if r["mean_relative_error_pct"] is not None
            else "n/a"
        )
        lat = f"{r['p50_latency_ms'] / 1000.0:.2f} s"
        md_lines.append(
            f"| {r['model']} | {r['valid_json_rate_pct']:.2f}% | {mae} | {rel} | {lat} |"
        )

    return {"rows": rows, "markdown": "\n".join(md_lines)}


def run_eval(
    manifest_path: Path,
    images_dir: Path,
    model_id: str,
    adapter_path: str | None,
    load_in_4bit: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from aerial_vlm.model import AerialVLM, ModelConfig

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = manifest["images"]

    cfg = ModelConfig(
        model_id=model_id,
        adapter_path=adapter_path,
        load_in_4bit=load_in_4bit,
        resize_max_dim=int(manifest.get("resize_max_dim", 1024)),
    )
    vlm = AerialVLM(cfg)
    label = (
        f"{model_id} + QLoRA ({'4-bit' if load_in_4bit else 'FP16'})"
        if adapter_path
        else f"{model_id} (Base {'4-bit' if load_in_4bit else 'FP16'})"
    )

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        img_path = images_dir / item["image_name"]
        with Image.open(img_path) as img:
            t0 = time.perf_counter()
            raw = vlm.predict_raw(img)
            lat_ms = (time.perf_counter() - t0) * 1000.0
        scored = score_sample(item, raw, lat_ms)
        rows.append(scored)
        status = (
            f"pred={scored['pred']['total_objects']} vs gt={scored['gt']['total_objects']}"
            if scored["valid_json"]
            else f"INVALID_JSON ({scored['validation_error']})"
        )
        print(
            f"[{idx:02d}/{len(items)}] {item['image_name']} ({item['slice']}) -> "
            f"{status} | {lat_ms:.0f} ms"
        )

    summary = summarize_rows(rows, model_label=label)
    return summary, rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen2-VL-2B on the 36-image VisDrone subset."
    )
    parser.add_argument("--manifest", type=Path, default=Path("eval/visdrone_subset_36.json"))
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-out", type=Path, default=None)
    parser.add_argument("--compare-base", type=Path, default=None)
    parser.add_argument("--comparison-out", type=Path, default=None)
    args = parser.parse_args()

    summary, rows = run_eval(
        manifest_path=args.manifest,
        images_dir=args.images_dir,
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        load_in_4bit=not args.fp16,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))

    if args.samples_out:
        samples = pick_sample_outputs(rows)
        args.samples_out.parent.mkdir(parents=True, exist_ok=True)
        args.samples_out.write_text(json.dumps(samples, indent=2), encoding="utf-8")

    if args.compare_base and args.comparison_out:
        base_payload = json.loads(args.compare_base.read_text(encoding="utf-8"))
        comparison = build_comparison_table(base_payload["summary"], summary)
        args.comparison_out.parent.mkdir(parents=True, exist_ok=True)
        args.comparison_out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        print("\n" + comparison["markdown"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
