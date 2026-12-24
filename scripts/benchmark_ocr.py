"""Time PaddleX detection and serial Vintern recognition without writing OCR data."""

import argparse
import json
import os
import random
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from PIL import Image
from tqdm import tqdm

from benchmark_efficiency import DEFAULT_TEST, ROOT, load_checkpoint


# Match the batch recognition cell, not the single-image experiment.
PROMPT = """You are an OCR-only text recognition system. Your task is to:
- Recognize all words, sentences, and characters in the image as accurately as possible.
- Recognize all links that appear in the image.
- Preserve the exact content, spelling, punctuation, capitalization, and spacing.
- Do not add, omit, infer, or guess any information that is not present in the image.
- Do not add or remove any sentences from the image.
- If the image contains no text at all, return "" and leave it empty after the colon, with no additional description.
- Provide the result in the format of one line per OCR-recognized line of content."""
DETECTION = {"model_name": "PP-OCRv5_server_det", "unclip_ratio": 2.5}
RECOGNITION = {"temperature": 0.8, "top_p": 0.8, "max_tokens": 128, "max_side": 0}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-json", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_TEST.parent / "st_images")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample-size", type=int, default=100)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["gpu", "cuda", "cpu"], default="gpu",
                        help="PaddleX device only. Vintern runs on the separate vLLM server.")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="5CD-AI/Vintern-1B-v3_5")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/benchmark/ocr.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    if args.device == "cuda":
        args.device = "gpu"
    return args


def select_images(args):
    data = json.loads(args.test_json.read_text(encoding="utf-8"))
    ids = sorted({str(a["image_id"]) for a in data["annotations"]})
    if not ids:
        raise ValueError("No images in test annotations")
    filenames = {str(i["id"]): i.get("filename") for i in data["images"]}
    size = len(ids) if args.all else min(args.sample_size, len(ids))
    sample = random.Random(args.seed).sample(ids, size)
    return {key: filenames.get(key) or f"{key}.jpg" for key in sample}


def init_runtime(args):
    from openai import OpenAI
    from paddlex import create_predictor

    client = OpenAI(base_url=args.base_url, api_key=os.getenv("VINTERN_API_KEY", "vintern-local"),
                    max_retries=0, timeout=120)
    available = [item.id for item in client.models.list().data]
    if args.model not in available:
        raise ValueError(f"Expected {args.model}, but server offers {available}. Check --model.")
    return create_predictor(device=args.device, **DETECTION), client


def measure_image(image_id, path, detector, client, model):
    import cv2
    from build_text_nodes import build_bbox_rows
    from recognize_bboxes_vintern import call_ocr_on_crop, clamp_bbox, crop_bbox

    started = perf_counter()
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    loaded = perf_counter()
    # PaddleX returns an iterator: consume it and materialize the boxes before stopping.
    prediction, = detector.predict([image], batch_size=1)
    boxes = build_bbox_rows(path, prediction, prediction.get("input_img", image))
    detected = perf_counter()
    regions = []
    if boxes:
        with Image.open(path) as original:
            rgb = original.convert("RGB")
        for box in boxes:
            before_crop = perf_counter()
            bbox = clamp_bbox(box["bbox"], *rgb.size)
            with crop_bbox(rgb, bbox) as crop:
                before_request = perf_counter()
                call_ocr_on_crop(client, model, crop, PROMPT, **RECOGNITION)
                finished = perf_counter()
            regions.append({
                "bbox_id": box["bbox_id"], "bbox": bbox,
                "crop_ms": (before_request - before_crop) * 1000,
                "recognition_ms": (finished - before_request) * 1000,
            })
    total = (perf_counter() - started) * 1000
    recognition = sum(r["recognition_ms"] for r in regions)
    return {
        "image_id": image_id,
        "image_width": image.shape[1],
        "image_height": image.shape[0],
        "num_detected_regions": len(regions),
        "image_load_ms": (loaded - started) * 1000,
        "detection_ms": (detected - loaded) * 1000,
        "crop_ms": sum(r["crop_ms"] for r in regions),
        "recognition_ms": recognition,
        "recognition_ms_per_region": recognition / len(regions) if regions else None,
        "total_ocr_ms": total,
        "regions": regions,
    }


def summarize(rows):
    count = sum(r["num_detected_regions"] for r in rows)
    return {
        "image_count": len(rows),
        "region_count": count,
        "images_without_regions": sum(not r["regions"] for r in rows),
        "mean_regions_per_image": count / len(rows),
        "mean_recognition_ms_per_region": sum(r["recognition_ms"] for r in rows) / count if count else None,
        "median_total_ocr_ms": median(r["total_ocr_ms"] for r in rows),
        **{f"mean_{k}": mean(r[k] for r in rows) for k in rows[0] if k.endswith("_ms")},
    }


def main():
    args = parse_args()
    sample = select_images(args)
    metadata = {
        "test_json": str(args.test_json.resolve()), "image_root": str(args.image_root.resolve()),
        "seed": args.seed, "sample": sample, "detector": DETECTION, "detector_device": args.device,
        "recognizer": args.model, "recognition": RECOGNITION, "prompt": PROMPT,
        "scope": "Image load through final response. Recognition includes PNG encoding and vLLM round trip. "
                 "Excludes model loading, output writes and graph indexing.",
    }
    output = args.output
    checkpoint = output.with_suffix(".checkpoint.jsonl")
    if output.resolve() in (args.test_json.resolve(), checkpoint.resolve()):
        raise ValueError("Choose a separate output JSON file")
    resume = args.resume and checkpoint.exists()
    completed = load_checkpoint(checkpoint, metadata) if resume else {}
    pending = [key for key in sample if key not in completed]
    for key in pending:
        path = args.image_root / sample[key]
        if not path.is_file():
            raise FileNotFoundError(path)
    print(f"checkpoint={checkpoint} resumed={len(completed)} remaining={len(pending)}")
    if pending:
        detector, client = init_runtime(args)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not resume:
            checkpoint.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
        for key in tqdm(pending, total=len(sample), initial=len(completed), desc="OCR", unit="image"):
            row = measure_image(key, args.image_root / sample[key], detector, client, args.model)
            with checkpoint.open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")
            completed[key] = row

    rows = [completed[key] for key in sample]
    summary = summarize(rows)
    result = {**metadata, "summary": summary, "rows": rows}
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"output={output}")


if __name__ == "__main__":
    main()
