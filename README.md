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
3. Run Cells 1 through 6 in order (~25–30 minutes total on a free T4).
4. Cell 6 saves and downloads `results/*.json`.

## Local CPU Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## Results

All numbers below are from a real run of [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb) on a Google Colab **Tesla T4** (`seed=42`, 300 training images, 2 epochs, `train_loss=0.3285`), evaluated without silent JSON repair on `eval/visdrone_subset_36.json`.

### Model Comparison (36 VisDrone Val Images)

| Model | Valid JSON % | Total MAE | Mean Rel Error % | p50 Latency |
|---|---:|---:|---:|---:|
| Qwen2-VL-2B-Instruct (Base, 4-bit) | 8.33% (3/36) | 38.67 *(on 3 valid)* | 51.34% *(on 3 valid)* | 4.02 s |
| Qwen2-VL-2B-Instruct + QLoRA (4-bit) | 100.00% (36/36) | 40.03 | 41.50% | 4.90 s |
| Gemini (SkyCrew baseline) | 100.00% (36/36) | 45.67 | 37.04% | 2.40 s |

**Takeaway:** Fine-tuning fixed schema adherence completely (`8.33%` -> `100.00%` strict valid JSON, eliminating markdown fences and duplicate keys) and cut mean relative error from `51.34%` to `41.50%`. Compared with the Gemini API baseline, the fine-tuned local 2B model had slightly lower total MAE (`40.03` vs `45.67`) with zero API cost, but worse mean relative error (`41.50%` vs `37.04%`) and ~2x slower inference in 4-bit mode (`4.90 s` vs `2.40 s`).

### Per-Slice Error Breakdown (Fine-Tuned Qwen2-VL-2B, 4-bit)

| Slice | Images | Valid JSON % | Total MAE | Mean Rel Error % | Signed Bias |
|---|---:|---:|---:|---:|---:|
| `bright_sparse` | 9 | 100.00% | 2.78 | 58.00% | +2.33 |
| `bright_crowded` | 9 | 100.00% | 77.11 | 33.19% | -72.22 |
| `darker_sparse` | 9 | 100.00% | 1.67 | 25.36% | +0.33 |
| `darker_crowded` | 9 | 100.00% | 78.56 | 49.44% | -78.56 |

Sparse scenes have low absolute error (`1.67`–`2.78` MAE), while crowded scenes (`136`–`317` objects) drive nearly all the error and show strong undercounting (`-72.22` and `-78.56` signed bias), with `darker_crowded` showing higher relative error (`49.44%`) than `bright_crowded` (`33.19%`).

### 4-bit NF4 vs FP16 Efficiency (Single Tesla T4, 20 Images)

| Precision | Peak VRAM Allocated (MB) | Peak VRAM Reserved (MB) | p50 Latency (ms) | p95 Latency (ms) | Valid JSON % |
|---|---:|---:|---:|---:|---:|
| FP16 | 4405.0 | 4506.0 | 2775.10 | 3288.65 | 100.00% |
| 4-bit NF4 | 2126.3 | 2238.0 | 4912.71 | 5554.90 | 100.00% |

4-bit NF4 cut peak allocated GPU memory by **51.7%** (`4405.0 MB` -> `2126.3 MB`) with the same `100%` valid JSON rate, at the cost of slower single-image latency (`4.91 s` vs `2.78 s`, `0.56x`) due to `bitsandbytes` dequantization overhead at batch size 1 on a 2B model on T4.

## 3 Sample Outputs

From [results/samples.json](results/samples.json) (fine-tuned Qwen2-VL-2B, 4-bit):

1. **`0000242_00843_d_0000004.jpg`** (`bright_sparse`)
   - True counts: `{"people": 0, "vehicles": 2, "two_wheelers": 0, "total_objects": 2}`
   - Model JSON: `{"people_count":0,"vehicle_count":4,"two_wheeler_count":0,"total_objects":4,"lighting":"darker"}`

2. **`0000291_03401_d_0000885.jpg`** (`bright_crowded`)
   - True counts: `{"people": 126, "vehicles": 28, "two_wheelers": 33, "total_objects": 187}`
   - Model JSON: `{"people_count":53,"vehicle_count":15,"two_wheeler_count":23,"total_objects":91,"lighting":"bright"}`

3. **`0000327_04001_d_0000731.jpg`** (`darker_crowded`)
   - True counts: `{"people": 53, "vehicles": 58, "two_wheelers": 25, "total_objects": 136}`
   - Model JSON: `{"people_count":33,"vehicle_count":40,"two_wheeler_count":1,"total_objects":44,"lighting":"darker"}` *(note: `33 + 40 + 1 = 74 != 44`, showing the 2B model does not enforce arithmetic consistency on its own)*

## Honest Limits

- **Small training set:** Fine-tuned on 300 random images from `VisDrone2019-DET-train`, not the full 6,471-image split.
- **Small test set:** Evaluated on 36 fixed images (`eval/visdrone_subset_36.json`) to match SkyCrew's benchmark.
- **Not a live drone camera:** Static benchmark JPEGs resized to `1024px` max side; no motion blur, telemetry stream, or onboard edge runtime.
- **Coarse slice labels:** `bright` vs `darker` is based on mean grayscale pixel brightness, not true time-of-day metadata.
- **4-bit speed vs memory trade-off:** On a T4 with batch size 1 and a 2B model, FP16 (`4.4 GB` VRAM, `2.78 s`) easily fits and is faster than 4-bit NF4 (`2.1 GB` VRAM, `4.91 s`).

## Licenses

- **VisDrone2019-DET dataset:** CC BY-NC-SA 3.0 (non-commercial research and educational use only).
- **Qwen2-VL-2B-Instruct:** Apache 2.0.
