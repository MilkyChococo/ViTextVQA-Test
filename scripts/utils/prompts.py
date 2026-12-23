from __future__ import annotations

from pathlib import Path
from typing import Any

from spatial_graph.io_utils import fix_mojibake


def format_context_nodes(context_nodes: list[dict[str, Any]]) -> str:
    lines = []
    for index, node in enumerate(context_nodes, start=1):
        fields = [f"{index}. node_id={node['node_id']}"]
        if "subgraph_rank" in node:
            fields.extend([f"subgraph={node['subgraph_rank']}", f"score={node['final_score']:.4f}"])
        fields.extend([f"rel={node['rel']:.4f}", f"bbox={node['bbox']}", f"text={node['text']}"])
        lines.append(" | ".join(fields))
    return "\n".join(lines)


def count_context_tokens(tokenizer: Any, context_nodes: list[dict[str, Any]]) -> int:
    return len(tokenizer.encode(format_context_nodes(context_nodes), add_special_tokens=False))


def build_vlm_prompt(
    query: str, context_nodes: list[dict[str, Any]], crop_paths: list[tuple[str, Path]], *, flat_ocr: bool = False
) -> str:
    lines: list[str] = []
    context_label = "OCR context" if flat_ocr else "OCR subgraph context"

    # 🔒 Strong system instruction
    lines.append("You are a strict Visual Question Answering (VQA) assistant.")
    lines.append(f"Your task is to answer the question using ONLY the provided image and {context_label}.")
    lines.append("")
    lines.append("CRITICAL RULES:")
    lines.append("- Do NOT use any external knowledge, prior knowledge, or assumptions.")
    lines.append("- Do NOT guess or infer beyond the visible evidence.")
    lines.append("- If the answer is not clearly supported, say: 'Không đủ thông tin'.")
    lines.append("- Prefer evidence from the original image; use OCR only as supporting information.")
    lines.append("- If OCR and image conflict, trust the image more.")
    lines.append("- Combine multiple OCR nodes ONLY if they clearly refer to the same entity.")
    lines.append("- Be precise, concise, and factual.")
    lines.append("- Answer in Vietnamese only.")
    lines.append("- EXCEPTION: If the answer is explicitly shown in the image/OCR as English text, copy it exactly without translation.")
    lines.append("- Do NOT translate, paraphrase, or modify extracted text.")
    lines.append("")
    lines.append("ANSWERING STRATEGY:")
    lines.append("1. Locate relevant regions in the image.")
    lines.append("2. Match them with OCR nodes if applicable.")
    lines.append("3. Verify consistency between image and OCR.")
    lines.append("4. Produce a short final answer (no explanation).")
    lines.append("")
    lines.append("EXAMPLES:")
    lines.append("Example 1:")
    lines.append("Question: Biển ghi gì?")
    lines.append("OCR: 'Cá cắn câu'")
    lines.append("Answer: Cá cắn câu")
    lines.append("")

    # Example 2: avoid over-generation
    lines.append("Example 2:")
    lines.append("Question: Nội dung chính là gì?")
    lines.append("OCR: 'dù lâu vẫn đợi Cá cắn câu'")
    lines.append("Answer: Cá cắn câu")
    lines.append("")

# Example 3: English text
    lines.append("Example 3:")
    lines.append("Question: Tên thương hiệu là gì?")
    lines.append("OCR: 'Highlands Coffee'")
    lines.append("Answer: Highlands Coffee")
    lines.append("")

# Example 4: insufficient info
    lines.append("Example 4:")
    lines.append("Question: Người trong ảnh tên gì?")
    lines.append("OCR: 'Hello world'")
    lines.append("Answer: Không đủ thông tin")
    lines.append("")
    lines.append("")
    lines.append(f"Question: {fix_mojibake(query)}")
    lines.append("")
    lines.append("ATTACHED INFORMATION:")
    if crop_paths:
        lines.append("- The following images are OCR crops corresponding to nodes:")
        for crop_index, (node_id, _) in enumerate(crop_paths, start=1):
            lines.append(f"  crop_ref={crop_index} <-> node_id={node_id}")
    else:
        lines.append("- No OCR crops provided. Only the original image is available.")
    lines.append("")
    lines.append(f"{context_label.upper()}:")
    if not context_nodes:
        lines.append("- No OCR nodes retrieved.")
    else:
        lines.append(format_context_nodes(context_nodes))

    lines.append("")
    lines.append("FINAL ANSWER (concise, no explanation):")

    return "\n".join(lines)


def build_image_only_prompt(query: str) -> str:
    lines: list[str] = []
    lines.append("You are a Visual Question Answering assistant for Vietnamese questions.")
    lines.append("Answer briefly and directly, using only the provided image.")
    lines.append("Return only the final answer in Vietnamese. Do not explain.")
    lines.append("")
    lines.append(f"Question: {fix_mojibake(query)}")
    return "\n".join(lines)


def format_ocr_context(ocr_rows: list[dict[str, Any]], max_ocr_lines: int | None = None) -> str:
    lines = []
    for index, row in enumerate(ocr_rows[:max_ocr_lines], start=1):
        text = fix_mojibake(" ".join(str(row.get("text", "")).split()))
        if len(text) > 160:
            text = text[:157] + "..."
        if text:
            lines.append(f"{index}. {text}")
    return "\n".join(lines)


def build_ocr_prompt(query: str, ocr_context: str) -> str:
    lines: list[str] = []
    lines.append("You are a Visual Question Answering assistant for Vietnamese questions.")
    lines.append("Answer briefly and directly, using only the provided image and OCR text.")
    lines.append("Return only the final answer in Vietnamese. Do not explain.")
    lines.append("")
    lines.append(f"Question: {fix_mojibake(query)}")
    lines.append("")
    lines.append("OCR TEXT:")
    lines.append(ocr_context or "- No OCR text available.")
    lines.append("")
    lines.append("FINAL ANSWER:")
    return "\n".join(lines)
