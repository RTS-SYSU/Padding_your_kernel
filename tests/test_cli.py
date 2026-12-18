"""CLI output must remain usable when redirected on Windows."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


class CommandTests(unittest.TestCase):
    def test_redirected_json_is_utf8(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "padding_your_kernel", "analyze", "MVT"],
            env=dict(os.environ, PYTHONIOENCODING="cp1252"),
            capture_output=True, timeout=30, check=True,
        )
        report = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(report["pad"], 64)
        self.assertIn("目标", report["layers"][0])

    def test_conditional_static_analysis(self):
        example = Path(__file__).resolve().parents[1]/"docs"/"mvt-conditions.json"
        result = subprocess.run(
            [sys.executable, "-B", "-m", "padding_your_kernel", "analyze", "MVT",
             "--rows", "512", "--width", "512", "--conditions", str(example)],
            capture_output=True, timeout=30, check=True,
        )
        report = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(report["pad"],64)
        detail = report["four_layers"]
        self.assertEqual(len(detail["cache"]["placements"]),1)
        self.assertEqual(detail["service"]["translations"][0]["candidate"]["misses"],[288,288])
        self.assertFalse(detail["scheduler"]["orders"])
