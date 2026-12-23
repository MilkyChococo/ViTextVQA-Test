#!/usr/bin/env python
"""Run ViTextVQA ablation modes with Qwen2.5-VL.

Modes:
- model_only
- model_ocr
- topk_ocr
- spatial_graph_conf
- cse_no_hub
- cse_with_hub
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from tqdm import tqdm

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.append(str(SCRIPT_ROOT))

from algo.cse_query import (  # noqa: E402
    build_query_relevance_scores,
    run_text_first_cse,
    select_top_k_seed_nodes,
)
from encode.embeddings import init_clip_model, init_text_model, resolve_device  # noqa: E402
from model import (  # noqa: E402
    collect_context_nodes,
    collect_crop_paths,
    load_env_file,
    resolve_repo_relative_path,
    safe_text,
)
from model_qwen import DEFAULT_QWEN_MODEL_NAME, generate_with_qwen, init_qwen_model  # noqa: E402
from process.text_preprocess import preprocess_query_text  # noqa: E402
from spatial_graph.io_utils import load_rows  # noqa: E402
from utils.config import GraphConfig  # noqa: E402
from utils.efficiency import peak_memory, start_memory_measurement  # noqa: E402
from utils.prompts import (  # noqa: E402
    build_image_only_prompt,
    build_ocr_prompt,
    build_vlm_prompt,
    format_context_nodes,
    format_ocr_context,
)

from cse_no_hub import MODE as CSE_NO_HUB_MODE  # noqa: E402
from cse_with_hub import MODE as CSE_WITH_HUB_MODE  # noqa: E402
from model_ocr import MODE as MODEL_OCR_MODE  # noqa: E402
from model_only import MODE as MODEL_ONLY_MODE  # noqa: E402
from spatial_graph_conf import MODE as SPATIAL_GRAPH_CONF_MODE  # noqa: E402
from topk_ocr import MODE as TOPK_OCR_MODE  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODES = {
    item["name"]: item
    for item in (
        MODEL_ONLY_MODE,
        MODEL_OCR_MODE,
        TOPK_OCR_MODE,
        SPATIAL_GRAPH_CONF_MODE,
        CSE_NO_HUB_MODE,
        CSE_WITH_HUB_MODE,
    )
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a ViTextVQA ablation mode with Qwen2.5-VL.")
    parser.add_argument("--mode", choices=sorted(MODES), required=True, help="Ablation mode to run.")
    parser.add_argument("--test-json", default="vitextvqa/ViTextVQA_images/ViTextVQA_test.json")
    parser.add_argument("--graph-root", default="outputs/graph_test")
    parser.add_argument("--model", default=DEFAULT_QWEN_MODEL_NAME)
    parser.add_argument("--top-k", type=int, help="OCR nodes for topk_ocr (8), otherwise seed nodes (5).")
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--top-m", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--lambda-hub", type=float, default=0.05)
    parser.add_argument("--max-nodes", type=int, default=100)
    parser.add_argument("--max-edges", type=int, default=200)
    parser.add_argument("--max-subgraphs", type=int, default=2)
    parser.add_argument("--max-nodes-per-subgraph", type=int, default=4)
    parser.add_argument("--max-crops", type=int, default=4)
    parser.add_argument(
        "--max-ocr-lines", type=int,
        help="Limit model_ocr to the first N OCR rows (default: all rows).",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-graph-cache-size", type=int, default=1)
    parser.add_argument("--text-retrieval-device", default="cuda")
    parser.add_argument("--clip-retrieval-device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_ocr_lines is not None and args.max_ocr_lines < 0:
        parser.error("--max-ocr-lines must be non-negative")
    if args.top_k is None:
        args.top_k = MODES[args.mode].get("default_top_k", 5)
    if args.mode == "topk_ocr" and (args.top_k < 1 or args.max_crops < 1):
        parser.error("topk_ocr requires positive --top-k and --max-crops")
    return args


def load_test_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "images" not in payload or "annotations" not in payload:
        raise ValueError(f"Unexpected ViTextVQA test format: {path}")
    return payload


def build_image_filename_lookup(images: list[dict[str, Any]]) -> dict[str, str]:
    return {
        str(item.get("id")): str(item.get("filename") or f"{item.get('id')}.jpg")
        for item in images
    }


def build_prediction_payload(
    base_payload: dict[str, Any],
    answer_by_ann_id: dict[int, str],
) -> dict[str, Any]:
    annotations: list[dict[str, Any]] = []
    for ann in base_payload.get("annotations", []):
        ann_id = int(ann["id"])
        new_ann = dict(ann)
        new_ann["answers"] = [answer_by_ann_id.get(ann_id, "")]
        annotations.append(new_ann)
    return {"images": base_payload.get("images", []), "annotations": annotations}


def save_prediction_payload(path: Path, base_payload: dict[str, Any], answer_by_ann_id: dict[int, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_prediction_payload(base_payload, answer_by_ann_id)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_runtime_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def cleanup_runtime_crops(crop_paths: list[tuple[str, Path]], runtime_crops_dir: Path) -> None:
    runtime_root = runtime_crops_dir.resolve()
    for _, crop_path in crop_paths:
        try:
            resolved = crop_path.resolve()
        except Exception:
            continue
        if resolved.parent == runtime_root and resolved.exists():
            try:
                resolved.unlink()
            except OSError:
                pass


def load_graph_bundle(config: GraphConfig) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    graph_enriched = json.loads(config.graph_enriched_path.read_text(encoding="utf-8"))
    text_embeddings = np.load(config.text_embeddings_path)
    crop_embeddings = np.load(config.crop_embeddings_path)
    return graph_enriched, text_embeddings, crop_embeddings


def graph_node_to_context(node: dict[str, Any], rank: int | None, score: float) -> dict[str, Any]:
    context = {
        "node_id": str(node.get("node_id", "")),
        "text": safe_text(node.get("text", "")),
        "bbox": node.get("bbox"),
        "crop_bbox": node.get("crop_bbox"),
        "final_score": score,
        "rel": score,
        "crop_path": node.get("crop_path"),
    }
    if rank is not None:
        context.update(subgraph_rank=rank, subgraph_score=score)
    return context


def rank_ocr_nodes(
    *,
    graph_enriched: dict[str, Any],
    text_embeddings: np.ndarray,
    crop_embeddings: np.ndarray,
    query_for_embedding: str,
    config: GraphConfig,
    args: argparse.Namespace,
    text_embedder: Any,
    clip_bundle: tuple[Any, Any],
    text_device: str,
    image_device: str,
) -> list[dict[str, Any]]:
    rel_scores = build_query_relevance_scores(
        query_for_embedding=query_for_embedding,
        text_embeddings=text_embeddings,
        crop_embeddings=crop_embeddings,
        graph=graph_enriched,
        text_model_name=config.text_embedding_model,
        image_model_name=config.image_embedding_model,
        device=text_device,
        text_device=text_device,
        image_device=image_device,
        rel_text_weight=config.rel_text_weight,
        rel_image_weight=config.rel_image_weight,
        preloaded_text_embedder=text_embedder,
        preloaded_clip=clip_bundle,
    )
    seeds = select_top_k_seed_nodes(
        graph=graph_enriched,
        rel_scores=rel_scores,
        top_k=args.top_k,
        allowed_node_types=("text",),
    )
    node_index = {str(node.get("node_id", "")): node for node in graph_enriched.get("nodes", [])}

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for seed_rank, seed in enumerate(seeds, start=1):
        seed_node = node_index.get(seed.node_id)
        if not seed_node or seed.node_id in seen:
            continue
        rank = None if args.mode == "topk_ocr" else seed_rank
        selected.append(graph_node_to_context(seed_node, rank, seed.rel))
        seen.add(seed.node_id)
    return selected


def retrieve_context_nodes(
    *,
    mode: dict[str, Any],
    config: GraphConfig,
    question: str,
    args: argparse.Namespace,
    graph_bundle: tuple[dict[str, Any], np.ndarray, np.ndarray],
    text_embedder: Any | None,
    clip_bundle: tuple[Any, Any] | None,
    text_device: str,
    image_device: str,
) -> list[dict[str, Any]]:
    strategy = str(mode["strategy"])
    graph_enriched, text_embeddings, crop_embeddings = graph_bundle
    query_for_embedding = preprocess_query_text(config, question)

    if strategy in {"graph_conf", "topk_ocr"}:
        if text_embedder is None or clip_bundle is None:
            raise ValueError(f"{strategy} requires retrieval models.")
        return rank_ocr_nodes(
            graph_enriched=graph_enriched,
            text_embeddings=text_embeddings,
            crop_embeddings=crop_embeddings,
            query_for_embedding=query_for_embedding,
            config=config,
            args=args,
            text_embedder=text_embedder,
            clip_bundle=clip_bundle,
            text_device=text_device,
            image_device=image_device,
        )
    elif strategy == "cse":
        if text_embedder is None or clip_bundle is None:
            raise ValueError("cse requires retrieval models.")
        lambda_hub = mode.get("lambda_hub_override")
        if lambda_hub is None:
            lambda_hub = args.lambda_hub
        cse_payload = run_text_first_cse(
            graph_enriched=graph_enriched,
            text_embeddings=text_embeddings,
            crop_embeddings=crop_embeddings,
            query=question,
            query_for_embedding=query_for_embedding,
            text_model_name=config.text_embedding_model,
            image_model_name=config.image_embedding_model,
            device=text_device,
            text_device=text_device,
            image_device=image_device,
            top_k=args.top_k,
            hops=args.hops,
            top_m=args.top_m,
            threshold=args.threshold,
            alpha=args.alpha,
            lambda_hub=float(lambda_hub),
            max_nodes=args.max_nodes,
            max_edges=args.max_edges,
            rel_text_weight=config.rel_text_weight,
            rel_image_weight=config.rel_image_weight,
            preloaded_text_embedder=text_embedder,
            preloaded_clip=clip_bundle,
        )
        return collect_context_nodes(
            cse_payload=cse_payload,
            max_subgraphs=args.max_subgraphs,
            max_nodes_per_subgraph=args.max_nodes_per_subgraph,
        )
    else:
        raise ValueError(f"Unknown ablation strategy: {strategy}")


def default_output_path(repo_root: Path, mode_name: str) -> Path:
    return repo_root / "outputs" / "predictions" / f"vitextvqa_test_qwen_ablation_{mode_name}.json"


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    args = parse_args()
    mode = MODES[args.mode]
    repo_root = SCRIPT_ROOT.parent
    load_env_file(repo_root / ".env")

    test_json_path = resolve_repo_relative_path(repo_root, args.test_json)
    graph_root = resolve_repo_relative_path(repo_root, args.graph_root)
    output_path = resolve_repo_relative_path(repo_root, args.output) if args.output else default_output_path(repo_root, args.mode)
    if test_json_path is None or graph_root is None or output_path is None:
        raise ValueError("Failed to resolve required paths.")

    payload = load_test_payload(test_json_path)
    annotations = list(payload.get("annotations", []))
    image_filename_lookup = build_image_filename_lookup(payload.get("images", []))

    answer_by_ann_id: dict[int, str] = {}
    if args.resume and output_path.exists():
        existing = load_test_payload(output_path)
        for ann in existing.get("annotations", []):
            ann_id = int(ann["id"])
            answers = ann.get("answers", [])
            if isinstance(answers, list) and answers and str(answers[0]).strip():
                answer_by_ann_id[ann_id] = str(answers[0]).strip()

    annotations = annotations[args.start_index :]
    if args.limit is not None:
        annotations = annotations[: args.limit]

    text_device = resolve_device(args.text_retrieval_device)
    image_device = resolve_device(args.clip_retrieval_device)
    text_embedder = None
    clip_bundle = None
    if mode.get("requires_retrieval_models"):
        text_embedder = init_text_model("BAAI/bge-m3", text_device)
        clip_bundle = init_clip_model("openai/clip-vit-base-patch32", image_device)

    qwen_model, qwen_processor = init_qwen_model(args.model)
    graph_cache: OrderedDict[str, tuple[dict[str, Any], np.ndarray, np.ndarray]] = OrderedDict()

    latency_path = None
    if args.mode in {"model_only", "model_ocr", "topk_ocr"}:
        latency_path = output_path.with_suffix(".latency.jsonl")
        latency_path.parent.mkdir(parents=True, exist_ok=True)
        if not args.resume or not output_path.exists():
            latency_path.write_text("", encoding="utf-8")

    processed = 0
    skipped = 0
    failed = 0
    progress_bar = tqdm(annotations, desc=f"Ablation:{args.mode}", unit="question")
    for ann in progress_bar:
        ann_id = int(ann["id"])
        image_id = str(ann["image_id"])
        question = str(ann["question"])

        if args.resume and ann_id in answer_by_ann_id:
            skipped += 1
            progress_bar.set_postfix(processed=processed, skipped=skipped, failed=failed)
            continue

        if latency_path is not None:
            devices = start_memory_measurement()
            query_start = perf_counter()
        image_filename = image_filename_lookup.get(image_id, f"{image_id}.jpg")
        config = GraphConfig(
            repo_root=repo_root,
            image_id=image_id,
            image_filename=image_filename,
            output_root=graph_root,
        )
        context_nodes = []
        ocr_context = ""
        retrieval_ms = None
        crop_paths: list[tuple[str, Path]] = []
        runtime_crops_dir = config.output_dir / f"ablation_{mode['name']}_runtime_crops"

        try:
            if mode.get("requires_graph"):
                if image_id not in graph_cache:
                    graph_cache[image_id] = load_graph_bundle(config)
                    if args.max_graph_cache_size > 0:
                        while len(graph_cache) > args.max_graph_cache_size:
                            graph_cache.popitem(last=False)
                else:
                    graph_cache.move_to_end(image_id)
                context_nodes = retrieve_context_nodes(
                    mode=mode,
                    config=config,
                    question=question,
                    args=args,
                    graph_bundle=graph_cache[image_id],
                    text_embedder=text_embedder,
                    clip_bundle=clip_bundle,
                    text_device=text_device,
                    image_device=image_device,
                )
                if latency_path is not None:
                    retrieval_ms = (perf_counter() - query_start) * 1000
                crop_paths = collect_crop_paths(
                    context_nodes,
                    image_path=config.image_path,
                    runtime_crops_dir=runtime_crops_dir,
                    max_crops=args.max_crops,
                )
                prompt = build_vlm_prompt(question, context_nodes, crop_paths, flat_ocr=args.mode == "topk_ocr")
            elif mode["strategy"] == "ocr_text":
                rows = load_rows(config.ocr_jsonl_path) if config.ocr_jsonl_path.exists() else []
                ocr_context = format_ocr_context(rows, args.max_ocr_lines)
                prompt = build_ocr_prompt(question, ocr_context)
            else:
                prompt = build_image_only_prompt(question)
            answer = generate_with_qwen(
                model=qwen_model,
                processor=qwen_processor,
                prompt=prompt,
                image_path=config.image_path,
                crop_paths=crop_paths,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            if latency_path is not None:
                end_to_end_ms = (perf_counter() - query_start) * 1000
                context = format_context_nodes(context_nodes) if context_nodes else ocr_context
                context_tokens = len(qwen_processor.tokenizer.encode(
                    context, add_special_tokens=False
                )) if context else 0
                metrics = {
                    "mode": args.mode,
                    "annotation_id": ann_id,
                    "image_id": image_id,
                    "retrieval_latency_ms": retrieval_ms,
                    "retrieved_context_tokens": context_tokens,
                    **peak_memory(devices),
                    "end_to_end_latency_ms": end_to_end_ms,
                }
                if args.mode == "topk_ocr":
                    metrics.update(
                        top_k=args.top_k,
                        max_crops=args.max_crops,
                        evidence_nodes=len(context_nodes),
                        evidence_crops=len(crop_paths),
                    )
            answer_by_ann_id[ann_id] = answer
            processed += 1
        except Exception as exc:
            answer_by_ann_id[ann_id] = ""
            failed += 1
            print(f"[FAIL] ann_id={ann_id} image_id={image_id} mode={args.mode} {type(exc).__name__}: {exc}")
        else:
            if latency_path is not None:
                with latency_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(metrics) + "\n")
        finally:
            cleanup_runtime_crops(crop_paths, runtime_crops_dir)
            clear_runtime_memory()

        save_prediction_payload(output_path, payload, answer_by_ann_id)
        progress_bar.set_postfix(
            processed=processed,
            skipped=skipped,
            failed=failed,
            cache=len(graph_cache),
        )

    save_prediction_payload(output_path, payload, answer_by_ann_id)
    print(f"mode={args.mode}")
    print(f"description={mode['description']}")
    print(f"processed={processed}")
    print(f"skipped={skipped}")
    print(f"failed={failed}")
    print(f"output={output_path}")
    if latency_path is not None:
        print(f"latency={latency_path}")


if __name__ == "__main__":
    main()
