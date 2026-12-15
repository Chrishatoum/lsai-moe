"""Exercise FP8 comparisons with copies of the archived BF16 controls."""
import csv
import tempfile
import unittest
from pathlib import Path

from bench.serve.tp.fp8 import FP8, MODEL, summarize


class Comparison(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.logs = self.root / "logs"
        self.logs.mkdir()

    def fixtures(self, tp):
        for rep in (1, 2):
            for ext in ("out", "server", "warm"):
                original = Path(f"results/logs/tp-4106640-a0-qwen-{tp}-r{rep}.{ext}").read_text()
                stem = self.logs / f"fp8-tp{tp}-123-a0"
                Path(f"{stem}-bf16-r{rep}.{ext}").write_text(original)
                simulated = original.replace("lever=cudagraph ", f"lever=cudagraph,fp8w checkpoint={FP8} ")
                simulated = simulated.replace(f"model='{MODEL}'", f"model='{FP8}'")
                simulated = simulated.replace("quantization=None,", "quantization=fp8,")
                Path(f"{stem}-fp8-r{rep}.{ext}").write_text(simulated)

    def test_tp1(self):
        self.fixtures(1)
        self.assertTrue(summarize(123, 0, 1, self.root))
        with (self.root / "fp8-tp1-123-a0.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([r["fp8_over_bf16"] for r in rows], ["", "1.0", "1.0", ""])
        self.assertEqual(float(rows[0]["tok_s_gpu"]), 5493.01)

    def test_tp2(self):
        self.fixtures(2)
        self.assertTrue(summarize(123, 0, 2, self.root))
        with (self.root / "fp8-tp2-123-a0.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(float(rows[0]["tok_s_copy"]), 10448.14)
        self.assertEqual(float(rows[0]["tok_s_gpu"]), 5224.07)
        server = self.logs / "fp8-tp2-123-a0-fp8-r2.server"
        server.write_text(server.read_text().replace("tensor_parallel_size=2,", "tensor_parallel_size=1,"))
        self.assertFalse(summarize(123, 0, 2, self.root))

    def test_wrong_precision_or_missing_warmup(self):
        self.fixtures(1)
        server = self.logs / "fp8-tp1-123-a0-fp8-r1.server"
        config = server.read_text()
        server.write_text(config.replace("quantization=fp8,", "quantization=None,"))
        self.assertFalse(summarize(123, 0, 1, self.root))
        server.write_text(config)
        server.with_suffix(".warm").unlink()
        self.assertFalse(summarize(123, 0, 1, self.root))
