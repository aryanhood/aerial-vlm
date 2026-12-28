# AerialVLM

[![CI](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Compact aerial vision & industrial triage service (`Qwen2-VL-2B-Instruct`, 4-bit QLoRA) that turns drone patrol frames into strict JSON counts, patrol-over-patrol change summaries, and CMMS work orders.

---

## Results

| Metric | Before (Base 4-bit) | After (QLoRA 4-bit) | Notes |
|---|---:|---:|---|
| Valid JSON (`36` VisDrone frames) | 8.33% | **100.0%** | Strict Pydantic schema, zero repair retries |
| Sparse patrol MAE (`bright` / `darker`) | — | **2.78 / 1.67** | Dense crowds under-counted (see Scope) |
| Peak GPU VRAM (Tesla T4) | 4,405 MB (FP16) | **2,126 MB** | **-51.7%** memory (4.91 s vs 2.78 s p50) |
| CPU test suite (`pytest -v`) | — | **52 passed** | 1 torch-only skipped · 0 Ruff errors |

---

## Impact

- **Actionable triage, not raw boxes:** Combines VLM scene counts with site-zone security rules (`restricted_perimeter`, `tank_farm`, `gate_access`, `berth_quay`, `container_yard`) to emit `LOG_ONLY` / `VERIFY_FEED` / `DISPATCH_SECURITY` and structured CMMS work orders.
- **Single-GPU deployable:** Runs in ~2.1 GB VRAM on a Tesla T4 (4-bit NF4) or 2.78 s p50 in FP16 (~4.4 GB VRAM).
- **Honest failure boundaries:** Every response surfaces optical limits explicitly rather than hiding low-light or crowd under-counting.

---

## Bottlenecks Solved

1. **Schema failures & GPU memory wall:** Base `Qwen2-VL-2B` failed JSON formatting on **91.7%** of frames and used **4.4 GB** in FP16. Fine-tuning a 4-bit QLoRA adapter on 300 VisDrone frames (2 epochs, T4) lifted valid JSON to **100%** while cutting VRAM by **51.7%**.
2. **Concurrent CUDA crashes & disk I/O:** Parallel FastAPI threadpool requests could invoke `model.generate()` simultaneously and triple-decoded images through temp files. Added a bounded GPU semaphore (`AERIAL_VLM_MAX_CONCURRENCY`, fast `503` backpressure) and an in-memory `PIL.Image` pipeline.
3. **Dropped secondary hazards:** Multi-fault inspections previously kept only one work order. Added a deduplicated `work_orders` list with GPS/frame provenance so co-occurring solar or refinery faults are never silently lost.

---

## API

| Endpoint | Engine | Purpose |
|---|---|---|
| `POST /v1/triage` | Qwen2-VL-2B + rules | Image -> counts, patrol delta, severity, work order |
| `POST /v1/analyze` | Qwen2-VL-2B | Image -> strict 5-field JSON counts |
| `POST /v1/triage/solar` | Deterministic IEC rules | Thermal telemetry -> IEC TS 62446-3 fault class & CMMS |
| `POST /v1/triage/refinery` | Deterministic rules | Flare/leak/intrusion telemetry -> severity & CMMS |
| `POST /v1/triage/batch` | Deterministic aggregator | Multi-waypoint report with deduplicated work orders |

---

## Quick Start

```bash
pip install -e ".[dev]"        # add ",ml" for GPU model weights
pytest -v                      # 52 CPU tests pass without a GPU
uvicorn aerial_vlm.serve:app --host 0.0.0.0 --port 8001
```

## Scope & License

- **VLM vs. rules:** `Qwen2-VL-2B` runs on `/v1/analyze` and `/v1/triage`; `/v1/triage/solar` and `/v1/triage/refinery` are deterministic telemetry rule engines.
- **Optical limits:** Evaluated on 36 VisDrone frames; accurate on sparse patrols (`1.67–2.78` MAE), systematically under-counts dense crowds (`-72` to `-79` bias)—use a dedicated detector (e.g. YOLO) for dense counting.
- **License:** [MIT](LICENSE) (Qwen2-VL-2B: Apache-2.0; optional VisDrone dataset: CC BY-NC-SA 3.0).
