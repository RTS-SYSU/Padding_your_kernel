"""Exercise both HTML entry points without CUDA or an HTTP server."""

from base64 import b64encode
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys
from unittest.mock import patch

from unittest import TestCase

from padding_your_kernel import cli, report


class ReportTests(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)

    def test_cli_static_observations_and_no_overwrite(self):
        tmp_path = self.folder
        cfg = (
            Path(__file__).resolve().parents[1]
            / "configs/expressions/two-rows-wide.json"
        )
        dest = tmp_path / "layout.html"
        args = ["pyk", "analyze", "--config", str(cfg), "--html", str(dest)]
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "stdout", StringIO()) as out,
        ):
            cli.main()
        raw = json.loads(out.getvalue())
        assert raw["pad"] == 8
        check = dest.read_text(encoding="utf-8")
        assert "connect-src 'none'" in check
        packed = re.search(r'type="application/json">(.*?)</script>', check).group(1)
        assert json.loads(packed)[0]["selection"] == raw
        for tag in ("style", 'script type="module"'):
            source = check.split("<" + tag + ">")[1].split("</" + tag.split()[0] + ">")[
                0
            ]
            key = b64encode(sha256(source.encode()).digest()).decode()
            assert "'sha256-" + key + "'" in check
        with self.assertRaises(FileExistsError):
            report.write(dest, raw)
        with self.assertRaises(ValueError):
            report.write(cfg, raw)
        assert dest.read_text(encoding="utf-8") == check

    def test_render_as_inert_text_and_distinguish_unknown(self):
        tmp_path = self.folder
        bad = '</script><script>alert("broken")</script>'
        value = report.document([dict(name=bad, scope="local", pad=None)])
        assert bad not in value and "\\u003c/script>" in value
        assert value.count("</script>") == 2
        dest = tmp_path / "empty.html"
        with (
            patch.object(sys, "argv", ["pyk", "analyze", "NN", "--html", str(dest)]),
            patch.object(sys, "stdout", StringIO()) as out,
        ):
            cli.main()
        assert json.loads(out.getvalue())["pad"] is None
        assert '"selection": null' in dest.read_text(encoding="utf-8")

    def test_diagnose_html_uses_capture_identity(self):
        tmp_path = self.folder
        dest = tmp_path / "view.html"
        data = dict(identity=dict(name="example", pad=17), timing=None, orders={})
        with (
            patch.object(
                sys, "argv", ["pyk", "diagnose", "test.log", "--html", str(dest)]
            ),
            patch("padding_your_kernel.diagnostics.diagnose", return_value=data),
            patch.object(sys, "stdout", StringIO()) as out,
        ):
            cli.main()
        assert json.loads(out.getvalue()) == data
        check = dest.read_text(encoding="utf8")
        assert '"diagnosis": {"identity":' in check and '"pad": 17' in check
