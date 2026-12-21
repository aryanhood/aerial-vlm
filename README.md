# AerialVLM — Industrial Aerial Anomaly Triage & Change Detection Service

[![CI](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml)

AerialVLM is a compact vision-language service built on `Qwen/Qwen2-VL-2B-Instruct` (4-bit QLoRA fine-tuned on VisDrone) that turns drone patrol frames into **industrial incident triage decisions**, **patrol-over-patrol change summaries**, and **strict JSON scene counts**.

## Why a VLM for Triage (and Not Raw High-FPS Counting)?

Real-world drone operations need the right model for the right job:

- **Fast edge detectors (YOLO / RT-DETR)** are the right tool for real-time 30+ FPS bounding-box tracking and high-density crowd counting.
- **Compact VLMs (AerialVLM)** fit **semantic incident triage and patrol-over-patrol change summaries** on periodic inspection snapshots—combining scene-level counts, lighting assessment, site-zone security rules (`restricted_perimeter`, `tank_farm`, `gate_access`, `general_yard`), plain-English operator actions (`LOG_ONLY`, `VERIFY_FEED`, `DISPATCH_SECURITY`), and explicit optical limitations notes in a single auditable JSON contract.

This boundary is grounded directly in our VisDrone validation slices below: AerialVLM is accurate on sparse industrial patrols (MAE **1.67–2.78**) while systematically undercounting dense crowds (`signed_bias` -72.22 to -78.56) and carrying higher relative error in low-light crowds (49.44%). Every triage response surfaces those limitations explicitly and recommends thermal/EO confirmation in low-light scenes.

## Example Outputs

### 1. Industrial Incident Triage (`POST /v1/triage`)

Restricted perimeter patrol frame compared against a previous baseline (`1 person, 4 vehicles, 1 two-wheeler, bright`):

```json
{
  "severity": "CRITICAL",
  "headline": "Security dispatch recommended for restricted perimeter: 3 people detected.",
  "operator_action": "DISPATCH_SECURITY",
  "findings": [
    {
      "category": "perimeter_intrusion",
      "severity": "CRITICAL",
      "summary": "3 people detected inside restricted perimeter — verify live feed and dispatch security.",
      "metric_value": 3
    },
    {
      "category": "vehicle_activity",
      "severity": "ADVISORY",
      "summary": "5 vehicles and 1 two-wheeler detected inside restricted perimeter — verify authorization on live feed.",
      "metric_value": 6
    },
    {
      "category": "site_change",
      "severity": "ADVISORY",
      "summary": "+2 people and +1 vehicle compared to previous patrol.",
      "metric_value": 3
    }
  ],
  "counts": {
    "people_count": 3,
    "vehicle_count": 5,
    "two_wheeler_count": 1,
    "total_objects": 9,
    "lighting": "bright"
  },
  "change_summary": "+2 people and +1 vehicle compared to previous patrol.",
  "limitations_note": "Optical VLM triage performs best on sparse scenes (VisDrone sparse MAE 1.67-2.78) but systematically undercounts dense crowds and cannot verify authorization; confirm alerts against live EO or thermal feeds."
}
```

### 2. Raw Structured Scene Counts (`POST /v1/analyze`)

Image `0000291_03401_d_0000885.jpg`. True counts: 126 people, 28 vehicles, 33 two-wheelers, 187 total.

Model output:
```json
{"people_count":53,"vehicle_count":15,"two_wheeler_count":23,"total_objects":91,"lighting":"bright"}
```

## Benchmarks & Measured Limitations

Fine-tuned with 4-bit QLoRA on 300 VisDrone training images for 2 epochs on a free Google Colab Tesla T4, and evaluated on the frozen 36-image VisDrone validation set (`eval/visdrone_subset_36.json`) shared with SkyCrew.

| Model | Valid JSON | Total MAE | Mean Rel Error | Median time per image |
|---|---:|---:|---:|---:|
| Qwen2-VL-2B base (4-bit) | 8.33% | 38.67 (on 3 valid answers) | 51.34% | 4.02 s |
| Qwen2-VL-2B + QLoRA (4-bit) | 100.00% | 40.03 | 41.50% | 4.90 s |
| Gemini (SkyCrew baseline) | 100.00% | 45.67 | 37.04% | 2.40 s |

On a Tesla T4 (`results/benchmark_t4.json`), 4-bit NF4 mode uses 2126.3 MB peak allocated GPU memory instead of 4405.0 MB in FP16 (51.7% reduction), at 4.91 s median latency per image vs 2.78 s in FP16.

### Scene-Bias Summary (Fine-Tuned QLoRA 4-bit)

From `results/eval_finetuned.json` across the 4 balanced scene slices (9 images per slice):

| Slice | Images | Valid JSON | Total MAE | Signed Bias | Mean Rel Error | p50 Latency |
|---|---:|---:|---:|---:|---:|---:|
| `bright_sparse` | 9 | 100.00% | 2.78 | +2.33 | 58.00% | 4.77 s |
| `bright_crowded` | 9 | 100.00% | 77.11 | -72.22 | 33.19% | 5.10 s |
| `darker_sparse` | 9 | 100.00% | 1.67 | +0.33 | 25.36% | 4.64 s |
| `darker_crowded` | 9 | 100.00% | 78.56 | -78.56 | 49.44% | 4.89 s |
| **Overall** | **36** | **100.00%** | **40.03** | **-37.03** | **41.50%** | **4.90 s** |

Sparse scenes have low absolute error (MAE 1.67–2.78), while dense scenes show systematic undercounting (`signed_bias` -72.22 on `bright_crowded` and -78.56 on `darker_crowded`), with higher relative error in low-light crowds (49.44% vs 33.19%).

## Inference API (`FastAPI`)

AerialVLM ships a production FastAPI service (`aerial_vlm.serve:app`) with thread-safe lazy model loading, off-event-loop inference, upload size limits (`413`), empty/corrupt image validation (`400`), strict schema validation (`422`), and optional API-key authentication (`401`).

### Endpoints

- `GET /health` -> returns service and model state (always open for container health probes):
  ```json
  {
    "status": "ok",
    "model_loaded": false,
    "model_id": "Qwen/Qwen2-VL-2B-Instruct",
    "adapter_configured": false
  }
  ```

- `POST /v1/analyze` (`multipart/form-data` with field `file`) -> backward-compatible raw count endpoint returning the exact 5-field `AerialCountOutput` contract:
  ```json
  {
    "people_count": 3,
    "vehicle_count": 5,
    "two_wheeler_count": 1,
    "total_objects": 9,
    "lighting": "bright"
  }
  ```

- `POST /v1/triage` (`multipart/form-data` with field `file`, plus optional query or form fields `zone_type` and `baseline_json`) -> returns `IndustrialTriageOutput` combining VLM scene counts with deterministic industrial triage and patrol-over-patrol change detection:
  - `zone_type`: `"restricted_perimeter"` (default), `"tank_farm"`, `"gate_access"`, or `"general_yard"`
  - `baseline_json`: optional JSON string matching `AerialCountOutput` from the previous patrol
  - Returns `400` on empty/corrupt images or conflicting query/form fields, `401` on missing/invalid API key (when enabled), `413` on oversized uploads, and `422` on invalid `zone_type`, malformed `baseline_json`, or strict model JSON validation failure.

  Example `curl`:
  ```bash
  curl -X POST "http://localhost:8001/v1/triage?zone_type=restricted_perimeter" \
    -H "X-API-Key: change-me" \
    -F "file=@patrol_frame.jpg" \
    -F 'baseline_json={"people_count":0,"vehicle_count":0,"two_wheeler_count":0,"total_objects":0,"lighting":"bright"}'
  ```

- `POST /v1/triage/solar` (`application/json`, `SolarThermalTelemetry`, optional query `target_cmms`: `"SAP_PM"` default, `"MAXIMO"`, `"SERVICENOW"`, `"SECURITY_VMS"`) -> returns `SolarThermalTriageOutput` implementing **IEC TS 62446-3** solar PV thermography:
  - Enforces steady POA irradiance compliance (`>= 600 W/m²`; flags `compliance_valid: false` with an explicit warranty/classification warning when `< 600 W/m²`).
  - Distinguishes uniform desert dust soiling (`PANEL_SOILING` / `SCHEDULE_CLEANING`) from true electrical and thermal defects (`HOT_CELL` Class 2, `BYPASS_DIODE_FAULT` Class 3, `STRING_DROPOUT`, `COMBINER_BOX_OVERHEAT` fire risk, `INVERTER_OFFLINE`) with structured CMMS `WorkOrderSuggestion` payloads.

- `POST /v1/triage/refinery` (`application/json`, `RefineryInspectionInput`, optional query `target_cmms`, default `"SERVICENOW"`) -> returns `IndustrialTriageOutput` covering flare stack overheat (`flare_overheat`), secondary containment hydrocarbon sheen (`containment_leak`), and restricted refinery zone intrusion (`restricted_intrusion`) with structured CMMS `work_order` routing.

- `POST /v1/triage/batch` (`application/json`, `BatchTriageRequest`) -> returns `BatchTriageOutput`, aggregating multi-waypoint solar thermal, security, and/or refinery survey frames into a single Mission Inspection Report with work orders deduplicated by `(asset_tag, defect_code)` keeping the highest priority (`URGENT` > `HIGH` > `MEDIUM` > `LOW`).

### Python Triage & Change Detection API

You can also run deterministic security, solar thermography, refinery, and batch triage directly in Python:

```python
from aerial_vlm import (
    AerialCountOutput,
    RefineryInspectionInput,
    SolarThermalTelemetry,
    aggregate_solar_batch,
    compare_inspections,
    triage_counts,
    triage_refinery,
    triage_solar_thermal,
)

baseline = AerialCountOutput(
    people_count=0, vehicle_count=1, two_wheeler_count=0, total_objects=1, lighting="bright"
)
current = AerialCountOutput(
    people_count=2, vehicle_count=2, two_wheeler_count=0, total_objects=4, lighting="bright"
)

delta = compare_inspections(baseline, current)
triage = triage_counts(current, zone_type="restricted_perimeter", baseline=baseline)

solar = triage_solar_thermal(
    SolarThermalTelemetry(
        asset_id="BLOCK-B04-STR-12",
        max_cell_temp_c=74.0,
        baseline_module_temp_c=50.0,
        irradiance_wm2=780.0,
    )
)
refinery = triage_refinery(
    RefineryInspectionInput(asset_id="FLARE-NORTH-01", flare_temp_c=510.0)
)
mission_report = aggregate_solar_batch(
    [
        SolarThermalTelemetry(
            asset_id="BLOCK-B04-STR-12", max_cell_temp_c=74.0, baseline_module_temp_c=50.0
        )
    ]
)
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AERIAL_VLM_MODEL_ID` | `Qwen/Qwen2-VL-2B-Instruct` | Hugging Face model ID or local model path |
| `AERIAL_VLM_ADAPTER_PATH` | *(unset)* | Optional path to QLoRA PEFT adapter directory |
| `AERIAL_VLM_LOAD_IN_4BIT` | `true` | Enable 4-bit NF4 quantization (`1`, `true`, `yes`) |
| `AERIAL_VLM_MAX_IMAGE_SIDE` | `1024` | Max image width/height before inference resize |
| `AERIAL_VLM_MAX_NEW_TOKENS` | `128` | Max generated tokens per request |
| `AERIAL_VLM_API_KEY` | *(unset)* | Optional API key (`X-API-Key` or `Authorization: Bearer <key>`); open when unset |
| `AERIAL_VLM_MAX_UPLOAD_MB` | `15` | Maximum accepted image upload size in MB |

### Run Locally or with Docker

```bash
# Local server (add ",ml" for GPU model weights)
pip install -e ".[serve,ml]"
uvicorn aerial_vlm.serve:app --host 0.0.0.0 --port 8001

# Docker (pass --build-arg INSTALL_ML=true for full ML dependencies)
docker build -t aerial-vlm .
docker run --rm -p 8001:8001 \
  -e AERIAL_VLM_MODEL_ID=Qwen/Qwen2-VL-2B-Instruct \
  -e AERIAL_VLM_API_KEY=change-me \
  aerial-vlm
```

## Reproduce Training & Benchmarks on Colab

1. Open [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb) in Google Colab.
2. Choose **Runtime -> Change runtime type -> T4 GPU**.
3. Run cells 1 to 6 in order:
   - Cell 1 installs `.[ml]` and verifies the T4 GPU.
   - Cell 2 downloads VisDrone train/val splits and writes the leakage-checked 300-image training JSONL.
   - Cell 3 evaluates the base model and writes `results/eval_base.json`.
   - Cell 4 runs 4-bit QLoRA fine-tuning (2 epochs, seed 42).
   - Cell 5 evaluates the fine-tuned adapter and writes `results/eval_finetuned.json`, `results/samples.json`, and `results/comparison.json`.
   - Cell 6 runs the FP16 vs 4-bit VRAM/latency benchmark (`results/benchmark_t4.json`) and packs all `results/*.json` files into `results/aerial_vlm_results.zip`.

## Local Development & Tests

```bash
pip install -e ".[dev]"
ruff check aerial_vlm tests
ruff format --check aerial_vlm tests
pytest -v
```

Current verified CPU test suite: **41 passed, 1 skipped** (`tests/test_train_masking.py` automatically skips when `torch` is not installed, so the full non-GPU test suite passes on CPU-only machines).

## Licenses

Code: [MIT](LICENSE). VisDrone2019-DET dataset: CC BY-NC-SA 3.0, non-commercial use only. Qwen2-VL-2B-Instruct: Apache 2.0.

## Built with

Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Pydantic, FastAPI, Google Colab.
