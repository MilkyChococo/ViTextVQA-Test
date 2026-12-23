"""Benchmark indexing from existing OCR and summarize ViTextVQA latency logs."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST = ROOT / "vitextvqa/ViTextVQA_images/ViTextVQA_test.json"
DEFAULT_LOG = ROOT / "outputs/predictions/vitextvqa_test_qwen.latency.jsonl"


def load_checkpoint(path, metadata):
    rows = {}
    with path.open("r+b") as log:
        header = log.readline()
        if not header.endswith(b"\n") or json.loads(header) != metadata:
            raise ValueError(f"Incompatible checkpoint: {path}. Use a new --output.")
        while True:
            offset = log.tell()
            line = log.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # Only a partial final write is safe to discard.
                log.truncate(offset)
                break
            row = json.loads(line)
            rows[row["image_id"]] = row
    return rows


def measure_builds(args, images, output):
    from PIL import Image
    from tqdm import tqdm

    from encode.embeddings import init_embedding_models, resolve_device
    from spatial_graph.pipeline import run_pipeline
    from utils.config import GraphConfig
    from utils.efficiency import StageTimer, peak_memory, start_memory_measurement

    if not images:
        raise ValueError("No images in test annotations")
    if args.sample_size < 1:
        raise ValueError("sample-size must be positive")
    size = len(images) if args.all else min(args.sample_size, len(images))
    sample = random.Random(args.seed).sample(sorted(images), size)
    template = GraphConfig(repo_root=ROOT)
    device = resolve_device(args.device)
    gpu_names = []
    if device == "cuda":
        import torch

        gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    metadata = {
        "seed": args.seed,
        "device": device,
        "gpu_names": gpu_names,
        "test_json": str(args.test_json.resolve()),
        "image_root": str(args.image_root.resolve()),
        "ocr_root": str(args.ocr_root.resolve()),
        "text_embedding_model": template.text_embedding_model,
        "image_embedding_model": template.image_embedding_model,
        "embedding_batch_size": template.embed_batch_size,
        "scope": "Precomputed OCR JSONL to enriched graph and artifacts; excludes OCR inference and model loading",
        "sample": {key: images[key] for key in sample},
    }
    checkpoint = output.with_suffix(".checkpoint.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    resume = args.resume and checkpoint.exists()
    completed = load_checkpoint(checkpoint, metadata) if resume else {}
    pending = [key for key in sample if key not in completed]
    for image_id in pending:
        for path in (args.image_root / images[image_id], args.ocr_root / image_id / "ocr_results.jsonl"):
            if not path.is_file():
                raise FileNotFoundError(path)

    if pending:
        models = init_embedding_models(
            text_model_name=template.text_embedding_model,
            image_model_name=template.image_embedding_model,
            device=device,
        )
    if not resume:
        checkpoint.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
    print(f"checkpoint={checkpoint} resumed={len(completed)} remaining={len(pending)}")
    # Use a separate temporary directory per image to bound disk usage.
    for image_id in tqdm(pending, initial=len(completed), total=size, desc="Benchmark graph builds"):
        with TemporaryDirectory() as tmp:
            config = GraphConfig(
                repo_root=ROOT, image_id=image_id, image_filename=images[image_id],
                image_root=args.image_root, ocr_root=args.ocr_root, output_root=Path(tmp),
                preferred_device=args.device, save_visuals=False, save_node_crops=False,
            )
            devices = start_memory_measurement() if device == "cuda" else ()
            timer = StageTimer(devices)
            stats = run_pipeline(config, preloaded_models=models, timer=timer)
            with Image.open(config.image_path) as image:
                width, height = image.size
            row = {
                "image_id": image_id,
                "image_width": width,
                "image_height": height,
                "num_ocr_regions": stats["raw_rows"],
                "num_nodes": stats["merged_nodes"],
                "num_edges": stats["spatial_edges"],
                **timer.timings,
                "graph_build_ms": timer.total_ms,
                **peak_memory(devices),
            }
            with checkpoint.open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")
            completed[image_id] = row

    rows = [completed[key] for key in sample]
    peaks = [r["peak_gpu_memory_mib"] for r in rows if r["peak_gpu_memory_mib"] is not None]
    summary = {
        "image_count": len(rows),
        "peak_gpu_memory_mib": max(peaks, default=None),
        **{f"mean_{k}": mean(r[k] for r in rows) for k in rows[0] if k.endswith("_ms") or k.startswith("num_")},
    }
    del metadata["sample"]
    return {**metadata, "summary": summary, "rows": rows}


def summarize(annotations, latency_path, builds=None):
    expected = {int(a["id"]): str(a["image_id"]) for a in annotations}
    records = {}
    with latency_path.open(encoding="utf-8") as log:
        for line in log:
            if not line.strip():
                continue
            row = json.loads(line)
            key = int(row["annotation_id"])
            if expected.get(key) != str(row["image_id"]):
                raise ValueError(f"Annotation {key} does not match this test split")
            records[key] = row  # Last measurement wins on retries.
    if not records:
        raise ValueError("No successful questions in this log")

    rows = list(records.values())
    modes = {r.get("mode", "cse") for r in rows}
    if len(modes) != 1:
        raise ValueError("Use separate latency logs for each method")
    mode = modes.pop()
    no_retrieval = mode in {"model_only", "model_ocr"}
    if no_retrieval and builds is not None:
        raise ValueError(f"Omit --preprocessing for {mode}")
    images = {str(r["image_id"]) for r in rows}
    tokens = [r["retrieved_context_tokens"] for r in rows if r.get("retrieved_context_tokens") is not None]
    peaks = [r["peak_gpu_memory_mib"] for r in rows if r.get("peak_gpu_memory_mib") is not None]
    online = mean(r["end_to_end_latency_ms"] for r in rows)
    report = {
        "test_questions": len(expected),
        f"measured_{mode}_questions": len(rows),
        "measured_images": len(images),
        "questions_with_context_tokens": len(tokens),
        "mean_retrieved_context_tokens": mean(tokens) if tokens else None,
        "questions_with_gpu_memory": len(peaks),
        "online_peak_gpu_memory_mib": max(peaks, default=None),
        "mean_retrieval_latency_ms": None if no_retrieval else mean(r["retrieval_latency_ms"] for r in rows),
        "mean_end_to_end_latency_ms": online,
    }
    if mode == "topk_ocr":
        budgets = {(r["top_k"], r["max_crops"]) for r in rows}
        if len(budgets) != 1:
            raise ValueError("Use a separate output file for each Top-K evidence budget")
        top_k, max_crops = budgets.pop()
        report.update(
            top_k=top_k,
            max_crops=max_crops,
            mean_evidence_nodes=mean(r["evidence_nodes"] for r in rows),
            mean_evidence_crops=mean(r["evidence_crops"] for r in rows),
        )
    if no_retrieval:
        report["amortized_latency_ms_per_question"] = online
    if builds is not None:
        # Restrict the random sample to images represented in this online log.
        sample = {str(b["image_id"]): b for b in builds["rows"] if str(b["image_id"]) in images}
        if not sample:
            raise ValueError("No measured images overlap the preprocessing sample")
        build_ms = mean(b["graph_build_ms"] for b in sample.values())
        shared = build_ms * len(images) / len(rows)
        report.update(
            preprocessing_sample_images=len(sample),
            preprocessing_is_estimate=len(sample) < len(images),
            mean_preprocessing_ms_per_image=build_ms,
            preprocessing_peak_gpu_memory_mib=max(
                (b["peak_gpu_memory_mib"] for b in sample.values() if b.get("peak_gpu_memory_mib") is not None),
                default=None,
            ),
            amortized_preprocessing_ms_per_question=shared,
            amortized_latency_ms_per_question=online + shared,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preprocess", "report"])
    parser.add_argument("--test-json", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_TEST.parent / "st_images")
    parser.add_argument("--ocr-root", type=Path, default=ROOT / "outputs/OCR_img")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample-size", type=int, default=100)
    selection.add_argument("--all", action="store_true", help="Benchmark every distinct test image.")
    parser.add_argument("--resume", action="store_true", help="Continue from the per-image preprocessing checkpoint.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--latency", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--preprocessing", type=Path, help="Optional preprocessing JSON for report")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.test_json.read_text(encoding="utf-8"))
    if args.action == "preprocess":
        ids = {str(a["image_id"]) for a in data["annotations"]}
        images = {i: f"{i}.jpg" for i in ids}
        for image in data["images"]:
            key = str(image["id"])
            if key in ids and image.get("filename"):
                images[key] = image["filename"]
        output = args.output or ROOT / "outputs/benchmark/preprocessing.json"
        result = measure_builds(args, images, output)
        print(json.dumps(result["summary"], indent=2))
    else:
        builds = json.loads(args.preprocessing.read_text(encoding="utf-8")) if args.preprocessing else None
        result = summarize(data["annotations"], args.latency, builds)
        output = args.output or args.latency.with_suffix(".metrics.json")
        print(json.dumps(result, indent=2))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"output={output}")


if __name__ == "__main__":
    main()
