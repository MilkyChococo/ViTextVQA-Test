"""Flat retrieval over precomputed OCR nodes, without graph traversal."""

MODE = {
    "name": "topk_ocr",
    "description": "Rank OCR nodes by query relevance only (BGE-M3 + CLIP).",
    "requires_graph": True,
    "requires_retrieval_models": True,
    "strategy": "topk_ocr",
    "default_top_k": 8,
}
