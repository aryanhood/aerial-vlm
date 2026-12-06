from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable
from pathlib import Path

from PIL import Image, ImageStat

from aerial_vlm.schema import AerialCountOutput, Lighting

# VisDrone2019-DET category mapping (matches SkyCrew):
# 0=ignored, 1=pedestrian, 2=people, 3=bicycle, 4=car, 5=van, 6=truck,
# 7=tricycle, 8=awning-tricycle, 9=bus, 10=motor, 11=others.
PEOPLE_CATS = frozenset({1, 2})
VEHICLE_CATS = frozenset({4, 5, 6, 9})
TWO_WHEELER_CATS = frozenset({3, 7, 8, 10})


def parse_visdrone_counts(ann_path: Path) -> dict[str, int]:
    people = 0
    vehicles = 0
    two_wheelers = 0

    for raw_line in ann_path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in raw_line.split(",") if p.strip()]
        if len(parts) < 6:
            continue
        score = int(parts[4])
        cat = int(parts[5])
        if score == 0 or cat in (0, 11):
            continue
        if cat in PEOPLE_CATS:
            people += 1
        elif cat in VEHICLE_CATS:
            vehicles += 1
        elif cat in TWO_WHEELER_CATS:
            two_wheelers += 1

    return {
        "people_count": people,
        "vehicle_count": vehicles,
        "two_wheeler_count": two_wheelers,
        "total_objects": people + vehicles + two_wheelers,
    }


def compute_mean_brightness(image_path: Path) -> float:
    with Image.open(image_path) as img:
        gray = img.convert("L")
        return round(float(ImageStat.Stat(gray).mean[0]), 2)


def brightness_to_lighting(brightness: float, threshold: float = 110.0) -> Lighting:
    return "darker" if brightness < threshold else "bright"


def load_test_image_names(manifest_path: Path) -> set[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {item["image_name"] for item in manifest["images"]}


def assert_no_leakage(train_image_names: Iterable[str], manifest_path: Path) -> None:
    """Fail immediately if any training image overlaps the 36-image test manifest."""
    test_names = load_test_image_names(manifest_path)
    test_stems = {Path(n).stem for n in test_names}
    overlap = sorted(
        {
            name
            for name in train_image_names
            if name in test_names or Path(name).stem in test_stems
        }
    )
    if overlap:
        raise ValueError(
            f"Train/test leakage detected: {len(overlap)} image(s) overlap {manifest_path}: {overlap[:5]}"
        )


def prepare_train_jsonl(
    train_dir: Path,
    manifest_path: Path,
    output_path: Path,
    num_samples: int = 300,
    seed: int = 42,
) -> int:
    images_dir = train_dir / "images"
    ann_dir = train_dir / "annotations"
    if not images_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ and annotations/ inside {train_dir}")

    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if ann_path.is_file():
            pairs.append((img_path, ann_path))

    if not pairs:
        raise RuntimeError(f"No paired images/annotations found in {train_dir}")

    # Verify the source directory itself has zero overlap with the test split.
    assert_no_leakage((p[0].name for p in pairs), manifest_path)

    rng = random.Random(seed)
    k = min(num_samples, len(pairs))
    chosen = rng.sample(pairs, k)
    assert_no_leakage((p[0].name for p in chosen), manifest_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for img_path, ann_path in chosen:
            counts = parse_visdrone_counts(ann_path)
            brightness = compute_mean_brightness(img_path)
            target = AerialCountOutput(
                **counts,
                lighting=brightness_to_lighting(brightness),
            )
            record = {
                "image_name": img_path.name,
                "image_path": str(img_path.resolve()),
                "brightness": brightness,
                "target": target.model_dump(),
            }
            out.write(json.dumps(record) + "\n")
    return len(chosen)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a VisDrone training JSONL subset with leakage check.")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("eval/visdrone_subset_36.json"))
    parser.add_argument("--output", type=Path, default=Path("data/train_300.jsonl"))
    parser.add_argument("--num-samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    n = prepare_train_jsonl(
        train_dir=args.train_dir,
        manifest_path=args.manifest,
        output_path=args.output,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    print(f"Wrote {n} training samples to {args.output} (0 test overlap verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
