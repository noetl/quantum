"""Data-free CPU tests of scripts/dfthcsos_r10_gpu_sweep (synthetic tensors, mocked subprocesses).

Pure-python tests run without torch; tensor tests skip when torch is missing."""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

try:  # pytest-style module; plain unittest (CI installs requirements-baseline.txt: no pytest)
    import pytest
except ImportError:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest("pytest-style tests: run them with pytest (MS-A2, kickmix build)")

import numpy as np

SWEEP = Path(__file__).resolve().parents[1] / "scripts" / "dfthcsos_r10_gpu_sweep"


@pytest.fixture
def sub12(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA", raising=False)
    monkeypatch.setenv("SUB12_OUT", str(tmp_path / "out"))
    monkeypatch.syspath_prepend(str(SWEEP))
    return importlib.import_module("sub12")


def test_import_without_data(sub12):
    sd = importlib.import_module("sweep_driver")
    assert sd.sub12 is sub12
    with pytest.raises(RuntimeError, match="DATA"):
        sub12.data_dir()


def test_config_defaults(sub12, monkeypatch):
    assert sub12.src_dir() == Path(__file__).resolve().parents[1]
    monkeypatch.setenv("SUB12_SRC", "/tmp")
    assert sub12.src_dir() == Path("/tmp").resolve()
    monkeypatch.delenv("SUB12_OUT")
    assert sub12.out_dir() == Path.home() / "scratch/dfth-r10-sweep"


def test_sha_and_record(sub12, tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc" * 1000)
    assert sub12.sha(p) == hashlib.sha256(b"abc" * 1000).hexdigest()
    sub12.record(label="x", shape=(10, 129, 48), err2=1.5)
    sub12.record(label="y", stage="skipped")
    rows = [json.loads(line) for line in (sub12.out_dir() / "results.jsonl").read_text().splitlines()]
    assert rows == [{"label": "x", "shape": [10, 129, 48], "err2": 1.5}, {"label": "y", "stage": "skipped"}]


class _Proc:
    def __init__(self, rc=0, hang=False):
        self.rc, self.hang, self.killed = rc, hang, False

    def wait(self, timeout=None):
        if self.hang and not self.killed:
            raise subprocess.TimeoutExpired("cmd", timeout)
        return -9 if self.killed else self.rc

    def kill(self):
        self.killed = True


def test_child_return_codes_and_timeout(sub12, monkeypatch):
    procs = iter([_Proc(0), _Proc(3), _Proc(hang=True)])
    made = []
    monkeypatch.setattr(sub12.subprocess, "Popen", lambda *a, **k: made.append(next(procs)) or made[-1])
    assert sub12.child(["x"], "a.log", 1).ok
    bad = sub12.child(["x"], "b.log", 1)
    assert not bad.ok and bad.error == 3
    t = sub12.child(["x"], "c.log", 1, timeout=0.01)
    assert t.timed_out and not t.ok and t.error == "timeout" and made[-1].killed


def test_child_propagates_pythonpath(sub12, monkeypatch):
    seen = {}

    def fake_popen(args, **kw):
        seen.update(kw)
        return _Proc(0)

    monkeypatch.setattr(sub12.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("PYTHONPATH", "/existing")
    assert sub12.child(["x"], "p.log", 2).ok
    parts = seen["env"]["PYTHONPATH"].split(sub12.os.pathsep)
    assert seen["env"]["PYTHONPATH"].startswith(str(sub12.src_dir()))
    assert parts == [str(sub12.src_dir()), "/existing"]
    monkeypatch.delenv("PYTHONPATH")
    sub12.child(["x"], "p.log", 2)
    assert seen["env"]["PYTHONPATH"] == str(sub12.src_dir())


def test_smoke_isolated_and_flagged(sub12, tmp_path, monkeypatch):
    sd = importlib.import_module("sweep_driver")
    real_out = sub12.out_dir()
    monkeypatch.setenv("SUB12_INPUTS", "x")
    monkeypatch.delenv("SUB12_INPUTS")   # teardown restores the env after apply_smoke_isolation mutates it
    monkeypatch.setattr(sub12, "SMOKE", False)
    sd.apply_smoke_isolation(sd.parse_args([]))           # non-smoke: untouched
    assert sub12.out_dir() == real_out and not sub12.SMOKE
    sub12.record(label="real")
    sd.apply_smoke_isolation(sd.parse_args(["--smoke"]))
    assert sub12.out_dir() == real_out / "smoke" and sub12.SMOKE
    assert sub12.inputs_dir() == real_out / "inputs"
    sub12.record(label="s")
    assert json.loads((real_out / "results.jsonl").read_text()) == {"label": "real"}
    assert json.loads((real_out / "smoke/results.jsonl").read_text()) == {"label": "s", "smoke": True}


def test_smoke_explicit_out_still_flagged(sub12, tmp_path, monkeypatch):
    sd = importlib.import_module("sweep_driver")
    monkeypatch.setattr(sub12, "SMOKE", False)
    monkeypatch.setenv("SUB12_OUT", str(tmp_path / "chosen"))
    sd.apply_smoke_isolation(sd.parse_args(["--smoke", "--out", str(tmp_path / "chosen")]))
    assert sub12.out_dir() == tmp_path / "chosen"
    sub12.record(label="s")
    assert json.loads((tmp_path / "chosen/results.jsonl").read_text())["smoke"] is True


def _cand(tmp_path):
    return {"label": "L", "name": "L_w1x1", "path": tmp_path / "snap.npz", "snapped": 19.0, "shape": (10, 129, 48)}


def _rows(sub12):
    return [json.loads(x) for x in (sub12.out_dir() / "results.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("res", ["timeout", "rc"])
def test_polish_failure_recorded_not_passed(sub12, tmp_path, monkeypatch, res):
    r = sub12.ChildResult(None, True) if res == "timeout" else sub12.ChildResult(7)
    monkeypatch.setattr(sub12, "child", lambda *a, **k: r)
    sub12.polish_refit(_cand(tmp_path))
    rows = _rows(sub12)
    assert len(rows) == 1 and rows[0]["stage"] == "polish" and rows[0]["error"] == r.error
    assert "err2" not in rows[0]


def test_polish_ok_but_refit_timeout(sub12, tmp_path, monkeypatch):
    monkeypatch.setenv("DATA", str(tmp_path))
    calls = []

    def fake_child(args, logname, threads, timeout=None):
        calls.append(logname)
        if logname.endswith("_pol.log"):
            sub12.ensure_dirs()
            (sub12.runs_dir() / "L_w1x1_pol.json").write_text(
                json.dumps({"metrics": {"error_2": 0.0199, "error_1": 0.001, "E_gap": 3.93, "lambda_eff": 47.0}}))
            return sub12.ChildResult(0)
        return sub12.ChildResult(None, True)

    monkeypatch.setattr(sub12, "child", fake_child)
    sub12.polish_refit(_cand(tmp_path))
    rows = _rows(sub12)
    assert [r["stage"] for r in rows] == ["polish", "refit"]
    assert rows[0]["err2"] == pytest.approx(19.9)
    assert rows[1]["error"] == "timeout" and "err2" not in rows[1] and "sha256" not in rows[1]


def test_polish_queue_records_worker_exception(sub12):
    def boom(c):
        raise ValueError("x")

    q = sub12.PolishQueue(work=boom).start()
    q.put({"label": "Z"})
    q.finish()
    assert _rows(sub12)[-1] == {"label": "Z", "stage": "polish_refit", "error": "exception"}


def test_driver_decisions(sub12):
    sd = importlib.import_module("sweep_driver")
    assert sd.should_snap(14.8) and not sd.should_snap(14.81)
    assert sd.pick_best([(15.0, "a", 1), (13.2, "b", 2)])[1] == "b"
    now = [0.0]
    b = sd.Budget(clock=lambda: now[0])
    assert sd.want_c50(float("inf"), b, 42) and not sd.want_c50(19.7, b, 42)
    now[0] = 43 * 60
    assert not sd.want_c50(25.0, b, 42) and b.minutes() == pytest.approx(43)
    args = sd.parse_args(["--smoke", "--c52", "x.npz"])
    assert args.smoke and args.c52 == "x.npz" and args.c44 == "R10C44_cont.npz"


# ---- tensor helpers (torch required) -----------------------------------------------------------
def _tensors(r=3, b=5, c=6, n=7, seed=0):
    torch = pytest.importorskip("torch")
    g = np.random.default_rng(seed)
    u = torch.as_tensor(g.standard_normal((r, b, n)))
    u = u / u.norm(dim=-1, keepdim=True)
    w = torch.as_tensor(g.standard_normal((r, b, c)))
    return torch, u, w, np.random.default_rng(1)


def test_resize_cols_drop_keeps_strongest(sub12):
    torch, u, w, rng = _tensors()
    w[:, :, 2] *= 10
    w[:, :, 4] *= 5
    out = sub12.resize_cols(w, 2, rng)
    assert out.shape == (3, 5, 2)
    assert torch.equal(out, w[:, :, [2, 4]])
    assert sub12.resize_cols(w, 6, rng) is w


def test_resize_cols_pad(sub12):
    torch, u, w, rng = _tensors()
    out = sub12.resize_cols(w, 9, rng)
    assert out.shape == (3, 5, 9) and torch.equal(out[:, :, :6], w)
    assert float(out[:, :, 6:].abs().max()) < float(w.abs().max())  # pad is small


def test_grow_rows(sub12):
    torch, u, w, rng = _tensors()
    u2, w2 = sub12.grow_rows(u, w, 8, rng)
    assert u2.shape == (3, 8, 7) and w2.shape == (3, 8, 6)
    assert torch.allclose(u2.norm(dim=-1), torch.ones(3, 8, dtype=u.dtype))
    assert torch.equal(u2[:, :5], u) and torch.equal(w2[:, :5], w)
    # weight consistency: new rows carry tiny weights, so the old rows' contribution is preserved
    assert float(w2[:, 5:].abs().max()) < 0.2 * float(w.abs().max())
    assert sub12.grow_rows(u, w, 5, rng) == (u, w)


def test_drop_group(sub12):
    torch, u, w, rng = _tensors()
    u2, w2 = sub12.drop_group(u, w, 1)
    assert u2.shape[0] == 2 and torch.equal(u2[1], u[2]) and torch.equal(w2[0], w[0])
