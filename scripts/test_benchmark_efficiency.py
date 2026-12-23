"""Offline benchmark smoke test without model weights or CUDA."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import benchmark_efficiency as benchmark
from encode import embeddings


class PreprocessingTest(unittest.TestCase):
    def test_resume_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "test.json"
            output = root / "build.json"
            checkpoint = root / "build.checkpoint.jsonl"
            annotations = [{"id": i, "image_id": j} for i, j in enumerate([1, 1, 2])]
            source.write_text(json.dumps({"images": [], "annotations": annotations}), encoding="utf-8")
            for key in ("1", "2"):
                name = f"{key}.jpg"
                Image.new("RGB", (160, 64)).save(root / name)
                (root / key).mkdir()
                rows = [
                    dict(image_id=key, image_name=name, order=i, bbox_id=str(i),
                         bbox=[x, 5, x + 16, 25], text="test")
                    for i, x in enumerate([5, 110])
                ]
                (root / key / "ocr_results.jsonl").write_text(
                    "\n".join(map(json.dumps, rows)), encoding="utf-8"
                )

            argv = [
                "benchmark", "preprocess", "--all", "--device", "cpu", "--resume",
                "--test-json", str(source), "--image-root", tmp, "--ocr-root", tmp,
                "--output", str(output),
            ]
            vectors = [[1.0, 0.0], [0.0, 1.0]]
            with (
                patch.object(sys, "argv", argv),
                patch.object(embeddings, "init_embedding_models", return_value=(None,) * 3) as init,
                patch.object(embeddings, "encode_text_embeddings", return_value=vectors),
                patch.object(embeddings, "encode_image_embeddings",
                             side_effect=[vectors, InterruptedError, vectors]) as encode,
                patch("utils.efficiency.peak_memory", return_value={
                    "peak_gpu_memory_mib": None, "peak_gpu_memory_mib_by_device": {},
                }),
            ):
                with self.assertRaises(InterruptedError):
                    benchmark.main()
                with checkpoint.open("ab") as log:
                    log.write(b'{"image_id":')
                benchmark.main()
                benchmark.main()
                self.assertEqual(init.call_count, 2)
                self.assertEqual(encode.call_count, 3)
                with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
                    sys.argv.extend(["--seed", "99"])
                    benchmark.main()

            builds = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(builds["summary"]["image_count"], 2)
            self.assertEqual({r["image_id"] for r in builds["rows"]}, {"1", "2"})
            for row in builds["rows"]:
                self.assertEqual((row["image_width"], row["image_height"]), (160, 64))
                self.assertEqual((row["num_ocr_regions"], row["num_nodes"], row["num_edges"]), (2, 2, 1))
                stages = [v for k, v in row.items() if k.endswith("_ms") and k != "graph_build_ms"]
                self.assertEqual(len(stages), 9)
                self.assertTrue(math.isclose(sum(stages), row["graph_build_ms"]))

            latency = root / "run.latency.jsonl"
            latency.write_text("\n".join(
                json.dumps(dict(annotation_id=a["id"], image_id=a["image_id"],
                                retrieval_latency_ms=1, end_to_end_latency_ms=10))
                for a in annotations
            ), encoding="utf-8")
            report = benchmark.summarize(annotations, latency, builds)
            self.assertAlmostEqual(
                report["amortized_latency_ms_per_question"],
                10 + sum(r["graph_build_ms"] for r in builds["rows"]) / 3,
            )


if __name__ == "__main__":
    unittest.main()
