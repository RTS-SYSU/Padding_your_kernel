"""CLI output must remain usable when redirected on Windows."""
import json
import os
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
