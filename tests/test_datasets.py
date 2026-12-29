"""Verify the tool without distributing or requiring benchmark files."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from padding_your_kernel import datasets
from padding_your_kernel.datasets import _verified, dataset_dir, extract, worker_env
from padding_your_kernel.launches import configure, load_cases, with_sources
from padding_your_kernel.model import analyze


class DatasetTests(unittest.TestCase):
    def test_metadata_only(self):
        for case in load_cases().values():
            self.assertTrue({"code", "reference", "start", "params", "points"}.isdisjoint(case))
            self.assertRegex(case["sha256"], "^[0-9a-f]{64}$")
            self.assertIsInstance(case["has_reference"], bool)

    def test_static_mode_without_downloads(self):
        with TemporaryDirectory() as tmp, patch.object(datasets, "dataset_dir", return_value=Path(tmp) / "dataset"):
            self.assertEqual(analyze({"preset": "MVT"})["access_proof"]["status"], "proved")
            self.assertEqual(analyze(dict(preset="MVT",rows=2,width=7,block=1))["pad"],1)
            with self.assertRaisesRegex(RuntimeError, "当前目录下没有 dataset"):
                with_sources(load_cases()["MVT"])
            with self.assertRaises(SystemExit) as error:
                datasets.check_data(None)
            self.assertEqual(str(error.exception), datasets.MISSING_DATASET)

    def test_checkout_owns_dataset_even_after_relocation(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            root = parent / "renamed checkout"
            (root / "web").mkdir(parents=True)
            (root / "web" / "serve.py").touch()
            (parent / "dataset").mkdir()
            module = root / "src" / "padding_your_kernel" / "datasets" / "__init__.py"
            with patch.object(datasets, "__file__", str(module)), patch.object(Path, "cwd", return_value=parent), \
                    patch.dict(os.environ, {"PYK_DATASET_DIR": str(parent / "dataset")}):
                self.assertEqual(dataset_dir(), root / "dataset")
                with self.assertRaisesRegex(RuntimeError, "当前目录下没有 dataset"):
                    extract(load_cases()["MVT"])
                (root / "dataset").mkdir()
                self.assertEqual(dataset_dir(), root / "dataset")
                self.assertEqual(Path(worker_env()["_PYK_WORKER_ROOT"]), root)
                with self.assertRaisesRegex(RuntimeError, "缺少数据集文件"):
                    extract(load_cases()["MVT"])

    def test_installed_worker_preserves_invoking_directory(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            parent = Path(tmp).resolve()
            module = parent / "site-packages" / "padding_your_kernel" / "datasets" / "__init__.py"
            with patch.object(datasets, "__file__", str(module)), patch.object(Path, "cwd", return_value=parent):
                env = worker_env()
                with patch.dict(os.environ, env), patch.object(Path, "cwd", return_value=module.parents[2]):
                    self.assertEqual(dataset_dir(), parent / "dataset")

    def test_line_endings_and_wrong_version(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "sample"
            expected = sha256(b"alpha\nbeta\n").hexdigest()
            file.write_bytes(b"alpha\r\nbeta\r\r\n")
            self.assertEqual(_verified(file, expected), "alpha\nbeta\n")
            file.write_bytes(b"changed\n")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                _verified(file, expected)

    def test_only_requested_source_is_needed(self):
        # Synthetic input, independent of either benchmark distribution.
        text = b"__global__ void sample(int *z){z[0] = 1;}"
        case = dict(name="JACOBI1D", tree="P", source="demo/test.cu", grid=[1, 1], block=[8, 1],
                    kernel="sample", sha256=sha256(text).hexdigest(), has_reference=False)
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / case["source"]
            file.parent.mkdir()
            file.write_bytes(text)
            self.assertIn("void sample", extract(case, tmp)["code"])

    def test_resize_applies_after_source_verification(self):
        # Avoid embedding actual dataset kernels in test fixtures.
        text = ('#define N 8\n#define NY 8\nextern "C" '
                'void sample(){for(int j=0; j<N; ++j) z[i*N+j]=0;}')
        templates = dict(code=text.replace("i*N", "i*pitch"), reference=text)
        stage = configure(load_cases()["MVT"], rows=1057, width=67, block=[544, 1])
        with patch("padding_your_kernel.datasets.extract", return_value=templates) as loader:
            result = with_sources(stage)
        self.assertEqual(loader.call_args.args[0]["shape"], [4096, 4096])
        self.assertIn("i*pitch+j", result["code"])
        self.assertIn("i*NY+j", result["reference"])
        for key in ("code", "reference"):
            self.assertIn("#define N 1057", result[key])
            self.assertIn("#define NY 67", result[key])
            self.assertIn("j<NY", result[key])
