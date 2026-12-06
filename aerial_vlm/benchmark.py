from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from aerial_vlm.model import AerialVLM, ModelConfig
from aerial_vlm.schema import ParseError


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 2)


def _load_manifest_images(manifest_path: Path, images_dir: Path, num_images: int) -> list[Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths = [images_dir / item["image_name"] for item in manifest["images"][:num_images]]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing benchmark images: {missing[:3]}")
    return paths


def benchmark_single_mode(
    mode: str,
    image_paths: list[Path],
    model_id: str,
    adapter_path: str | None,
    warmup: int,
    resize_max_dim: int = 1024,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for 4-bit vs FP16 benchmark.")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = ModelConfig(
        model_id=model_id,
        adapter_path=adapter_path,
        load_in_4bit=(mode == "4bit"),
        resize_max_dim=resize_max_dim,
    )
    vlm = AerialVLM(cfg)

    for p in image_paths[:warmup]:
        with Image.open(p) as img:
            try:
                vlm.analyze(img)
            except ParseError:
                pass
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    valid = 0
    for p in image_paths:
        with Image.open(p) as img:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                vlm.analyze(img)
                valid += 1
            except ParseError:
                pass
            torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)
    return {
        "mode": mode,
        "gpu": torch.cuda.get_device_name(0),
        "num_images": len(image_paths),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 1),
        "peak_vram_reserved_mb": round(peak_reserved_mb, 1),
        "mean_latency_ms": round(statistics.mean(latencies_ms), 1),
        "p50_latency_ms": _percentile(latencies_ms, 50.0),
        "p95_latency_ms": _percentile(latencies_ms, 95.0),
        "valid_json_rate_pct": round((valid / len(image_paths)) * 100.0, 2),
    }


def _run_subprocess_mode(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            sys.executable,
            "-m",
            "aerial_vlm.benchmark",
            "--mode",
            mode,
            "--manifest",
            str(args.manifest),
            "--images-dir",
            str(args.images_dir),
            "--num-images",
            str(args.num_images),
            "--warmup",
            str(args.warmup),
            "--model-id",
            args.model_id,
            "--output",
            str(tmp_path),
        ]
        if args.adapter_path:
            cmd.extend(["--adapter-path", args.adapter_path])
        subprocess.run(cmd, check=True)
        payload = json.loads(tmp_path.read_text(encoding="utf-8"))
        return payload["runs"][mode]
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark FP16 vs 4-bit NF4 VRAM and latency.")
    parser.add_argument("--mode", choices=["fp16", "4bit", "both"], default="both")
    parser.add_argument("--manifest", type=Path, default=Path("eval/visdrone_subset_36.json"))
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--model-id", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "both":
        # Run each precision in a fresh process so CUDA memory allocators do not overlap.
        runs = {
            "fp16": _run_subprocess_mode(args, "fp16"),
            "4bit": _run_subprocess_mode(args, "4bit"),
        }
        fp16, q4 = runs["fp16"], runs["4bit"]
        vram_reduction = (1.0 - q4["peak_vram_allocated_mb"] / fp16["peak_vram_allocated_mb"]) * 100.0
        p50_speedup = fp16["p50_latency_ms"] / q4["p50_latency_ms"]
        summary: dict[str, Any] = {
            "runs": runs,
            "comparison": {
                "vram_reduction_pct": round(vram_reduction, 1),
                "p50_speedup_x": round(p50_speedup, 2),
            },
        }
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        paths = _load_manifest_images(args.manifest, args.images_dir, args.num_images)
        result = benchmark_single_mode(
            mode=args.mode,
            image_paths=paths,
            model_id=args.model_id,
            adapter_path=args.adapter_path,
            warmup=args.warmup,
            resize_max_dim=int(manifest.get("resize_max_dim", 1024)),
        )
        summary = {"runs": {args.mode: result}}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
