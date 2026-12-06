# AerialVLM

Fine-tuned **Qwen2-VL-2B-Instruct** with 4-bit QLoRA on VisDrone aerial frames so it outputs strict JSON object counts (`people_count`, `vehicle_count`, `two_wheeler_count`, `total_objects`, `lighting`), evaluated on the same 36-image subset and slice setup as SkyCrew.

## Why This Project Exists

A small, reproducible fundamentals project showing:
- **QLoRA fine-tuning** of a 2B vision-language model on a single free 16 GB T4 GPU.
- **4-bit NF4 vs FP16 benchmarking** (peak GPU VRAM in MB and p50/p95 latency per image).
- **Strict structured JSON output** validated with Pydantic (no silent JSON repair retries).
- **Slice-based bias evaluation** across lighting and crowd density (`bright_sparse`, `bright_crowded`, `darker_sparse`, `darker_crowded`).
- **Fair model vs API comparison** against a base untuned model and Gemini on the exact same 36 test images.

## How to Run on Google Colab (Free T4)

No local GPU is needed. Everything runs in one 6-cell notebook: [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb).

1. Open [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb) in Google Colab.
2. In Colab, set **Runtime -> Change runtime type -> T4 GPU**.
3. Set `REPO_URL` in Cell 1 to your GitHub repo URL, then run Cells 1 through 6 in order.
4. Cell 6 saves and downloads `results/*.json`.

**Estimated total runtime on a free Colab T4:** ~20–30 minutes (dataset download ~3 min, base 36-image eval ~3 min, 2-epoch QLoRA on 300 images ~10–14 min, fine-tuned eval ~3 min, FP16 vs 4-bit benchmark ~4 min).

## Local CPU Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## Results

### Model Comparison (36 VisDrone Val Images)

| Model | Valid JSON % | Total MAE | Mean Rel Error % | p50 Latency |
|---|---:|---:|---:|---:|
| Qwen2-VL-2B-Instruct (Base, 4-bit) | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |
| Qwen2-VL-2B-Instruct + QLoRA (4-bit) | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |
| Gemini (SkyCrew baseline) | 100.00% | 45.67 | 37.04% | 2.40 s |

### Per-Slice Error Breakdown (Fine-Tuned Qwen2-VL-2B, 4-bit)

| Slice | Images | Valid JSON % | Total MAE | Mean Rel Error % | Signed Bias |
|---|---:|---:|---:|---:|---:|
| `bright_sparse` | 9 | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |
| `bright_crowded` | 9 | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |
| `darker_sparse` | 9 | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |
| `darker_crowded` | 9 | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |

### 4-bit NF4 vs FP16 Efficiency (Single T4)

| Precision | Peak VRAM Allocated (MB) | Peak VRAM Reserved (MB) | p50 Latency (ms) | p95 Latency (ms) | Valid JSON % |
|---|---:|---:|---:|---:|---:|
| FP16 | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |
| 4-bit NF4 | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED | TO BE FILLED |

## 3 Sample Outputs

TO BE FILLED after running [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb) (`results/samples.json`).

## Honest Limits

- **Small training set:** Fine-tuned on 300 random images from `VisDrone2019-DET-train`, not the full 6,471-image split.
- **Small test set:** Evaluated on 36 fixed images (`eval/visdrone_subset_36.json`) to match SkyCrew's benchmark.
- **Not a live drone camera:** Static benchmark JPEGs resized to `1024px` max side; no motion blur, telemetry stream, or onboard edge runtime.
- **Coarse slice labels:** `bright` vs `darker` is based on mean grayscale pixel brightness, not true time-of-day metadata.

## Licenses

- **VisDrone2019-DET dataset:** CC BY-NC-SA 3.0 (non-commercial research and educational use only).
- **Qwen2-VL-2B-Instruct:** Apache 2.0.
