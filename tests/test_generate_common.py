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

import hashlib
import json

from vqcc.generate_common import (REPO_ROOT, _data_dir, _sha256_file, builder_kickmix_reason,
                                  publish_dir_pair, publish_pair, published_dir_pair_problem,
                                  published_pair_problem)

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


class PublishPairTests(unittest.TestCase):
    """publish_pair: never a partial file; old pair intact or new pair complete; a mixed
    state (new circuit, old report) is detected through the recorded sha256."""

    @staticmethod
    def _report(data: bytes, tag: str) -> dict:
        return {"sha256": hashlib.sha256(data).hexdigest(), "tag": tag}

    def _seed(self, d: Path):
        out, rep = d / "c.kmb", d / "c.report.json"
        publish_pair(out, b"old circuit", rep, self._report(b"old circuit", "old"))
        self.assertIsNone(published_pair_problem(out, rep))
        return out, rep

    @staticmethod
    def _failing(step: str):
        def hook(s):
            if s == step:
                raise RuntimeError("injected crash before " + s)
        return hook

    def test_success_replaces_both_and_leaves_no_part_files(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            out, rep = self._seed(d)
            publish_pair(out, b"new circuit", rep, self._report(b"new circuit", "new"))
            self.assertEqual(out.read_bytes(), b"new circuit")
            self.assertEqual(json.loads(rep.read_text())["tag"], "new")
            self.assertIsNone(published_pair_problem(out, rep))
            self.assertEqual(sorted(p.name for p in d.iterdir()), ["c.kmb", "c.report.json"])

    def test_failure_before_any_rename_keeps_the_old_pair_and_cleans_up(self):
        for step in ("write_report", "write_circuit", "replace_circuit"):
            with self.subTest(step=step), tempfile.TemporaryDirectory() as t:
                d = Path(t)
                out, rep = self._seed(d)
                with self.assertRaises(RuntimeError):
                    publish_pair(out, b"new circuit", rep, self._report(b"new circuit", "new"),
                                 _hook=self._failing(step))
                self.assertEqual(out.read_bytes(), b"old circuit")
                self.assertEqual(json.loads(rep.read_text())["tag"], "old")
                self.assertIsNone(published_pair_problem(out, rep))
                self.assertEqual(sorted(p.name for p in d.iterdir()), ["c.kmb", "c.report.json"])

    def test_crash_between_the_renames_is_detected_by_the_sha256(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            out, rep = self._seed(d)
            with self.assertRaises(RuntimeError):
                publish_pair(out, b"new circuit", rep, self._report(b"new circuit", "new"),
                             _hook=self._failing("replace_report"))
            # new circuit beside the old report: complete files, but flagged as a mismatch
            self.assertEqual(out.read_bytes(), b"new circuit")
            self.assertEqual(json.loads(rep.read_text())["tag"], "old")
            self.assertIn("!=", published_pair_problem(out, rep))
            self.assertEqual(sorted(p.name for p in d.iterdir()), ["c.kmb", "c.report.json"])

    def test_first_publish_failure_leaves_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "sub"
            for step in ("write_report", "write_circuit", "replace_circuit"):
                with self.assertRaises(RuntimeError):
                    publish_pair(d / "c.kmb", b"x", d / "c.report.json", self._report(b"x", "n"),
                                 _hook=self._failing(step))
                self.assertEqual(list(d.iterdir()), [])

    def test_report_for_other_bytes_is_refused_and_missing_files_reported(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            with self.assertRaises(ValueError):
                publish_pair(d / "c.kmb", b"a", d / "r.json", self._report(b"b", "x"))
            self.assertEqual(list(d.iterdir()), [])
            self.assertIn("missing", published_pair_problem(d / "c.kmb", d / "r.json"))

    def test_directory_variant_restores_the_old_directory_on_failure(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            out, rep = d / "sub", d / "sub.report.json"
            staged = d / "staged"
            staged.mkdir()
            (staged / "a.txt").write_text("new")
            out.mkdir()
            (out / "a.txt").write_text("old")
            rep.write_text('{"tag": "old"}')
            with self.assertRaises(RuntimeError):
                publish_dir_pair(out, staged, rep, {"tag": "new"}, _hook=self._failing("replace_report"))
            # the directory rename already happened; the old report remains, nothing partial
            self.assertEqual((out / "a.txt").read_text(), "new")
            self.assertEqual(json.loads(rep.read_text())["tag"], "old")
            self.assertFalse((d / "sub.part").exists())
            out2 = d / "sub2"
            out2.mkdir()
            (out2 / "a.txt").write_text("old")
            with self.assertRaises(RuntimeError):
                publish_dir_pair(out2, staged, d / "r2.json", {"tag": "n"},
                                 _hook=self._failing("replace_circuit"))
            self.assertEqual((out2 / "a.txt").read_text(), "old")
            publish_dir_pair(out2, staged, d / "r2.json", {"tag": "n"})
            self.assertEqual((out2 / "a.txt").read_text(), "new")
            self.assertEqual(sorted(p.name for p in d.iterdir()),
                             ["r2.json", "staged", "sub", "sub.report.json", "sub2"])

    def _submission(self, d: Path, name: str, payload: bytes) -> Path:
        import numpy as np
        from vqcc.dfthcsos_submission import NPZ_KEYS
        sub = d / name
        sub.mkdir()
        (sub / "angle_k_0.kmb").write_bytes(payload)
        np.savez(sub / "submission.npz", **{k: np.arange(3) for k in NPZ_KEYS})
        return sub

    def test_directory_pair_problem_detects_new_directory_old_report(self):
        from vqcc.dfthcsos_submission import submission_sha256
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            old = self._submission(d, "old", b"old")
            new = self._submission(d, "new", b"new")
            out, rep = d / "sub", d / "sub.report.json"
            self.assertIn("missing", published_dir_pair_problem(out, rep))
            publish_dir_pair(out, old, rep, {"submission_sha256": submission_sha256(old)})
            self.assertIsNone(published_dir_pair_problem(out, rep))
            with self.assertRaises(RuntimeError):
                publish_dir_pair(out, new, rep, {"submission_sha256": submission_sha256(new)},
                                 _hook=self._failing("replace_report"))
            self.assertIn("!=", published_dir_pair_problem(out, rep))
            publish_dir_pair(out, new, rep, {"submission_sha256": submission_sha256(new)})
            self.assertIsNone(published_dir_pair_problem(out, rep))

    def test_directory_variant_restores_old_when_out_missing(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            staged = d / "staged"
            staged.mkdir()
            (staged / "a.txt").write_text("new")
            out = d / "sub"
            (d / "sub.old").mkdir()
            (d / "sub.old" / "a.txt").write_text("last-good")
            with self.assertRaises(RuntimeError):
                publish_dir_pair(out, staged, d / "r.json", {"x": 1},
                                 _hook=self._failing("write_circuit"))
            self.assertEqual((out / "a.txt").read_text(), "last-good")
            self.assertFalse((d / "sub.old").exists())

    def test_directory_pair_problem_corrupt_npz(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            sub = self._submission(d, "sub", b"x")
            (sub / "submission.npz").write_bytes(b"not a zip")
            rep = d / "r.json"
            rep.write_text(json.dumps({"submission_sha256": "ab"}))
            self.assertIn("not a readable submission", published_dir_pair_problem(sub, rep))

    def test_fsync_dir_propagates_errors(self):
        from vqcc.generate_common import _fsync_dir
        with tempfile.TemporaryDirectory() as t:
            _fsync_dir(Path(t))
            with self.assertRaises(OSError):
                _fsync_dir(Path(t) / "missing")
            with mock.patch("os.fsync", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    _fsync_dir(Path(t))

    def test_publish_dir_pair_fsyncs_nested_dirs(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            staged = d / "staged"
            (staged / "a" / "b").mkdir(parents=True)
            (staged / "a" / "b" / "f.txt").write_text("x")
            seen = []
            import vqcc.generate_common as gc
            real = gc._fsync_dir
            with mock.patch.object(gc, "_fsync_dir", side_effect=lambda p: (seen.append(Path(p).name), real(p))[1]):
                publish_dir_pair(d / "sub", staged, d / "r.json", {"x": 1})
            self.assertLess(seen.index("b"), seen.index("a"))
            self.assertLess(seen.index("a"), seen.index("sub.part"))


if __name__ == "__main__":
    unittest.main()
