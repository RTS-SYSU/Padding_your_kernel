"""CLI output must remain usable when redirected on Windows."""
import json
import os
import tempfile
import subprocess
import sys
import unittest


class CommandTests(unittest.TestCase):
    def test_stage_coordinates_in_export(self):
        for name, args, coord, value in [
                ("GRAMSCHM", ["--k", "31"], "col", 31),
                ("3DCONV", ["--slice", "254", "--block", "16", "12"], "dr", 65024)]:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "padding_your_kernel", "analyze", name,
                 "--export-accesses", *args], capture_output=True, timeout=30, check=True)
            self.assertEqual(json.loads(result.stdout)["accesses"][0][coord], value)

    def test_redirected_json_is_utf8(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "padding_your_kernel", "analyze", "MVT"],
            env=dict(os.environ, PYTHONIOENCODING="cp1252"),
            capture_output=True, timeout=30, check=True,
        )
        report = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(report["pad"], 16)
        self.assertIn("pad0 → pad16", report["layers"][0])

    def test_conditional_static_analysis(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            json.dump(dict(mapping=dict(indexing="modulo",groups=8,ways=4,line_bytes=128),
                           translation=dict(window_bytes=4096)),f)
        self.addCleanup(os.unlink,f.name)
        result = subprocess.run(
            [sys.executable, "-B", "-m", "padding_your_kernel", "analyze", "MVT",
             "--rows", "2", "--width", "7", "--block","1","--conditions", f.name],
            capture_output=True, timeout=30, check=True,
        )
        report = json.loads(result.stdout.decode("utf-8"))
        self.assertEqual(report["pad"],1)
        detail = report["four_layers"]
        self.assertEqual(len(detail["cache"]["placements"]),1)
        self.assertIsNone(detail["service"]["translations"][0]["candidate"]["misses"])
        self.assertFalse(detail["scheduler"]["orders"])
