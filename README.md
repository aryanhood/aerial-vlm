# AerialVLM

AerialVLM is a small vision model that looks at a drone photo and returns counts of people, vehicles and two-wheelers as strict JSON.

It is Qwen2-VL-2B-Instruct, fine-tuned with 4-bit QLoRA on 300 VisDrone training images for 2 epochs on a free Google Colab Tesla T4.

## Example

Image `0000291_03401_d_0000885.jpg`. True counts: 126 people, 28 vehicles, 33 two-wheelers, 187 total.

Model output:
```json
{"people_count":53,"vehicle_count":15,"two_wheeler_count":23,"total_objects":91,"lighting":"bright"}
```

## Results

Tested on the same 36 VisDrone validation images that SkyCrew uses.

| Model | Valid JSON | Total MAE | Median time per image |
|---|---:|---:|---:|
| Qwen2-VL-2B base (4-bit) | 8.33% | 38.67 (on 3 valid answers) | 4.02 s |
| Qwen2-VL-2B + QLoRA (4-bit) | 100.00% | 40.03 | 4.90 s |
| Gemini (SkyCrew baseline) | 100.00% | 45.67 | 2.40 s |

On a Tesla T4, 4-bit mode uses 2126.3 MB of GPU memory instead of 4405.0 MB in FP16 (51.7% less). It is slower: 4.91 s per image instead of 2.78 s.

## Run it in 3 steps

1. Open [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb) in Google Colab.
2. Choose Runtime, then Change runtime type, then T4 GPU.
3. Run cells 1 to 6 in order. Cell 6 saves the `results/*.json` files.

To run the tests on a normal computer: `pip install -e ".[dev]"` and then `pytest -v`.

## Licenses

Code: [MIT](LICENSE). VisDrone2019-DET dataset: CC BY-NC-SA 3.0, non-commercial use only. Qwen2-VL-2B-Instruct: Apache 2.0.

## Built with

Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Pydantic, Google Colab.
