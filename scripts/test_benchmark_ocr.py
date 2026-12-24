"""Exercise OCR timing, PNG requests and resume without model downloads."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import benchmark_ocr as benchmark


class OCRTest(unittest.TestCase):
    def test_measure_resume_and_model_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "test.json"
            split.write_text(json.dumps({
                "images": [],
                "annotations": [{"image_id": i} for i in (1, 1, 2)],
            }), encoding="utf-8")
            for i in (1, 2):
                Image.new("RGB", (120, 50)).save(root / f"{i}.jpg")
            output = root / "results.json"
            argv = [
                "benchmark_ocr", "--test-json", str(split), "--image-root", tmp,
                "--output", str(output), "--all", "--resume",
            ]
            model = "5CD-AI/Vintern-1B-v3_5"
            client = Mock()
            models = client.models.list.return_value
            models.data = [SimpleNamespace(id="wrong-model")]
            request = client.chat.completions.create
            request.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="test"))]
            detector = Mock()
            polygon = [[5, 5], [35, 5], [35, 20], [5, 20]]
            detector.predict.side_effect = [
                iter([{"dt_polys": [polygon]}]), InterruptedError, iter([{"dt_polys": []}])
            ]
            modules = {
                "cv2": SimpleNamespace(imread=lambda path: np.zeros((50, 120, 3), dtype=np.uint8)),
                "paddlex": SimpleNamespace(create_predictor=Mock(return_value=detector)),
                "openai": SimpleNamespace(OpenAI=Mock(return_value=client)),
            }
            with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "wrong-model"):
                    benchmark.main()
                models.data = [SimpleNamespace(id=model)]
                with self.assertRaises(InterruptedError):
                    benchmark.main()
                benchmark.main()
                benchmark.main()
                self.assertEqual(detector.predict.call_count, 3)
                request.assert_called_once()
                params = request.call_args.kwargs
                self.assertEqual(params["model"], model)
                self.assertEqual(params["temperature"], 0.8)
                self.assertEqual(params["max_tokens"], 128)
                url = params["messages"][0]["content"][1]["image_url"]["url"]
                self.assertTrue(url.startswith("data:image/png;base64,"))

            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["image_count"], 2)
            self.assertEqual(report["summary"]["region_count"], 1)
            self.assertEqual(report["summary"]["images_without_regions"], 1)
            first, second = report["rows"]
            self.assertEqual(first["regions"][0]["bbox"], [5, 5, 35, 20])
            self.assertEqual(report["summary"]["mean_recognition_ms_per_region"], first["recognition_ms"])
            self.assertIsNone(second["recognition_ms_per_region"])
            self.assertGreaterEqual(first["total_ocr_ms"], first["detection_ms"] + first["recognition_ms"])


if __name__ == "__main__":
    unittest.main()
