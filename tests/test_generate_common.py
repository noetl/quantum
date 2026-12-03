"""Shared generator helpers: default data dir (no NameError) and builder-kickmix provenance."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import kickmix
except ImportError:  # pragma: no cover
    kickmix = None

from vqcc.generate_common import REPO_ROOT, _data_dir, _sha256_file, builder_kickmix_reason

ROOT = Path(__file__).resolve().parents[1]


def _load(task: str):
    spec = importlib.util.spec_from_file_location(f"{task}_gen", ROOT / "tasks" / task / "generate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DataDirTests(unittest.TestCase):
    def test_repo_root(self):
        self.assertEqual(REPO_ROOT, ROOT)

    def test_default_without_env_or_arg(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("VQCC_DATA_DIR", None)
            self.assertEqual(_data_dir(None), ROOT / "data")
            self.assertEqual(_data_dir(None, Path("/x")), Path("/x/data"))
            self.assertEqual(_data_dir("/a"), Path("/a"))
            os.environ["VQCC_DATA_DIR"] = "/e"
            self.assertEqual(_data_dir(None), Path("/e"))
            self.assertEqual(_data_dir("/a"), Path("/a"))

    def _blocked(self, task: str):
        mod = _load(task)
        out = io.StringIO()
        with mock.patch.dict(os.environ), tempfile.TemporaryDirectory() as tmp:
            os.environ.pop("VQCC_DATA_DIR", None)
            with mock.patch.object(mod, "ROOT", Path(tmp)), contextlib.redirect_stdout(out):
                code = mod.main(["--out", str(Path(tmp) / "x.kmb")])
        self.assertEqual(code, 2)
        self.assertIn("blocked", out.getvalue())
        self.assertIn(str(Path(tmp) / "data"), out.getvalue())  # default = <root>/data, no NameError

    def test_dqi_default_data_dir(self):
        self._blocked("dqi")

    def test_invsqrt_default_data_dir(self):
        self._blocked("invsqrt")


@unittest.skipIf(kickmix is None or not getattr(kickmix, "__file__", None), "kickmix not installed")
class BuilderKickmixTests(unittest.TestCase):
    def test_match(self):
        so = Path(kickmix.__file__)
        self.assertIsNone(builder_kickmix_reason(so, _sha256_file(so)))

    def test_wrong_path(self):
        so = Path(kickmix.__file__)
        reason = builder_kickmix_reason(so.with_name("other.so"), _sha256_file(so))
        self.assertIn("is not the pinned", reason)

    def test_wrong_sha(self):
        so = Path(kickmix.__file__)
        self.assertIn("sha256", builder_kickmix_reason(so, "0" * 64))


if __name__ == "__main__":
    unittest.main()
