"""Run with python scripts/ablation/test_topk_ocr.py; no model downloads."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import run_ablation as runner
from benchmark_efficiency import summarize
from utils.prompts import format_context_nodes


class TopKOCRTest(unittest.TestCase):
    def test_existing_modes(self):
        for mode in ("cse_with_hub", "cse_no_hub", "spatial_graph_conf"):
            with patch.object(sys, "argv", ["test", "--mode", mode]):
                self.assertEqual(runner.parse_args().top_k, 5)
        node = runner.graph_node_to_context({"node_id": "n", "text": "abc"}, 2, 0.5)
        self.assertEqual(
            format_context_nodes([node]),
            "1. node_id=n | subgraph=2 | score=0.5000 | rel=0.5000 | bbox=None | text=abc",
        )

    def test_flat_retrieval_and_resume(self):
        nodes = [
            {"node_id": str(i), "node_type": "text", "text": f"word{i}"}
            for i in range(10)
        ]
        nodes.append({"node_id": "10", "node_type": "image"})
        scores = {str(i): i / 10 for i in range(11)}
        annotations = [{"id": 1, "image_id": 9, "question": "test"}]
        processor = Mock()
        processor.tokenizer.encode.return_value = [1, 2, 3]
        generate = Mock(return_value="word9")
        expand = Mock(side_effect=AssertionError("Unexpected graph expansion"))

        def crops(selected, *, max_crops, **kwargs):
            return [(node["node_id"], Path("mock.jpg")) for node in selected[:max_crops]]

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.json"
            output = Path(tmp) / "result.json"
            source.write_text(json.dumps({"images": [], "annotations": annotations}), encoding="utf-8")
            argv = ["test", "--mode", "topk_ocr", "--test-json", str(source), "--output", str(output)]
            with patch.object(sys, "argv", argv), patch.multiple(
                runner,
                init_text_model=Mock(),
                init_clip_model=Mock(),
                init_qwen_model=Mock(return_value=(None, processor)),
                load_graph_bundle=Mock(return_value=({"nodes": nodes}, None, None)),
                preprocess_query_text=Mock(return_value="test"),
                build_query_relevance_scores=Mock(return_value=scores),
                run_text_first_cse=expand,
                collect_crop_paths=crops,
                generate_with_qwen=generate,
                start_memory_measurement=Mock(return_value=()),
                peak_memory=Mock(return_value={"peak_gpu_memory_mib": 123}),
            ):
                runner.main()
                argv.append("--resume")
                runner.main()
            generate.assert_called_once()
            expand.assert_not_called()
            prompt = generate.call_args.kwargs["prompt"]
            self.assertNotIn("subgraph", prompt.lower())
            context = processor.tokenizer.encode.call_args.args[0]
            self.assertIn(context, prompt)
            self.assertEqual(
                [line.split("text=")[-1] for line in context.splitlines()],
                [f"word{i}" for i in range(9, 1, -1)],
            )
            log = output.with_suffix(".latency.jsonl")
            row = json.loads(log.read_text(encoding="utf-8"))
            self.assertLessEqual(row["retrieval_latency_ms"], row["end_to_end_latency_ms"])
            report = summarize(annotations, log)
            self.assertEqual(report["measured_topk_ocr_questions"], 1)
            self.assertEqual(report["mean_retrieved_context_tokens"], 3)
            self.assertEqual(report["mean_evidence_nodes"], 8)
            self.assertEqual(report["mean_evidence_crops"], 4)


if __name__ == "__main__":
    unittest.main()
