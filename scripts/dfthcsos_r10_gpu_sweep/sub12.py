"""Sub-12-row dfthcsos THC tables: derive and quantization-aware fit for arbitrary (R, B, C).

Research script, not part of the default pipeline.  Starting from a continuous (u, w) solution
(unit rows u of shape (R0, B0, 76), weights w of shape (R0, B0, C0)) it produces a table of any
smaller shape (R, B, C) and pushes it onto the b8 word grid:

  derive   rank-group drop screen (R < R0), column drop / pad (C), row pad (B), then a continuous
           Levenberg-Marquardt refit -> "continuous floor"
  snap     progressive word-mode b8 quantisation (r12fit.quantize) -> stored table -> snapped err2
  polish   repo hard-grid polish (scripts/dfthcsos_grid_polish.py), CPU, background
  refit    repo lambda refit (scripts/dfthcsos_lambda_refit.py) at err2 target 19.94, E_gap floor
           3.92, CPU, background

Configuration is read lazily from the environment, so this module imports without competition
data, CUDA or even torch (only the helpers that touch tensors need torch):

  DATA      competition data directory (only needed by the fitting stages)
  SUB12_SRC repo checkout used for the polish / refit CLIs and for ``vqcc`` (default: this repo)
  SUB12_OUT work directory (default ~/scratch/dfth-r10-sweep); inputs/g94_copy.npz lives there

r12fit.py is reused from ../dfthcsos_r12_gpu_probe (or any r12fit on PYTHONPATH).  Logs go to
OUT/run.log, machine-readable rows to OUT/results.jsonl.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

FROZEN_G94_SHA = "e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475"
MU = 6e-6
ERR2_TARGET = 19.94          # lambda-refit err2 target (mHa)
EGAP_FLOOR = "3.9200"
CHILD_TIMEOUT_S = 2400
T0 = time.time()
LOCK = threading.RLock()
_HERE = Path(__file__).resolve().parent
SMOKE = False   # set by sweep_driver --smoke; every recorded row is then flagged smoke=True


# ---- lazy configuration ------------------------------------------------------------------------
def src_dir() -> Path:
    """Repo checkout providing vqcc and the polish / refit CLIs (default: the repo containing this file)."""
    return Path(os.environ.get("SUB12_SRC") or _HERE.parents[1]).expanduser().resolve()


def out_dir() -> Path:
    return Path(os.environ.get("SUB12_OUT") or Path.home() / "scratch/dfth-r10-sweep").expanduser()


def inputs_dir() -> Path:
    """Frozen inputs (G94 copy, continuous starts); SUB12_INPUTS overrides OUT/inputs (used by --smoke)."""
    return Path(os.environ.get("SUB12_INPUTS") or out_dir() / "inputs").expanduser()


def runs_dir() -> Path:
    return out_dir() / "runs"


def data_dir() -> str:
    d = os.environ.get("DATA")
    if not d:
        raise RuntimeError("DATA must point at the competition data directory for the fitting stages")
    return str(Path(d).expanduser().resolve())


def ensure_dirs() -> None:
    runs_dir().mkdir(parents=True, exist_ok=True)


# ---- logging / results -------------------------------------------------------------------------
def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m] {msg}"
    with LOCK:
        ensure_dirs()
        with open(out_dir() / "run.log", "a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)


def record(**kw) -> None:
    """Append one JSON row to OUT/results.jsonl (rows from a --smoke run carry smoke=True)."""
    if SMOKE:
        kw["smoke"] = True
    with LOCK:
        ensure_dirs()
        with open(out_dir() / "results.jsonl", "a") as fh:
            fh.write(json.dumps(kw, default=str) + "\n")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- heavy dependencies, imported on first use ---------------------------------------------------
_DEPS: dict = {}


def _rf():
    """Import r12fit: from PYTHONPATH if present, else from the repo's R12 probe directory."""
    if "rf" not in _DEPS:
        try:
            _DEPS["rf"] = importlib.import_module("r12fit")
        except ModuleNotFoundError as exc:
            if exc.name != "r12fit":
                raise
            for cand in (_HERE.parent / "dfthcsos_r12_gpu_probe", src_dir() / "scripts/dfthcsos_r12_gpu_probe"):
                if (cand / "r12fit.py").exists():
                    sys.path.insert(0, str(cand))
                    _DEPS["rf"] = importlib.import_module("r12fit")
                    break
            else:
                raise
    return _DEPS["rf"]


def _vq():
    """Return (compact, words, FitModel, load_target) from the vqcc package of SUB12_SRC."""
    if "vq" not in _DEPS:
        try:
            importlib.import_module("vqcc")
        except ModuleNotFoundError:
            sys.path.insert(0, str(src_dir()))
        from vqcc import dfthcsos_compact as cm
        from vqcc import dfthcsos_words as wm
        from vqcc.dfthcsos_fit import FitModel, load_target
        _DEPS["vq"] = (cm, wm, FitModel, load_target)
    return _DEPS["vq"]


class Context:
    """Target, tree and the frozen G94 reference (one-body offsets); built once, on demand."""

    def __init__(self):
        cm, wm, FitModel, load_target = _vq()
        import numpy as np
        data = data_dir()
        _, _, self.M = load_target(data)
        self.tree = wm._build_inputs(data)[4]
        g94 = inputs_dir() / "g94_copy.npz"
        if sha(g94) != FROZEN_G94_SHA:
            raise RuntimeError(f"{g94}: sha256 differs from the frozen G94 table")
        self.g94 = dict(np.load(g94, allow_pickle=False))
        assert np.array_equal(self.g94["tree_edges"], self.tree), "G94 tree_edges differ from the task tree"
        self.W94 = self.g94["W"].astype(np.float64)
        self.U94 = wm.words_to_vectors(self.g94["words"][76:], self.g94["tree_edges"], 8).reshape(13, 129, 76)
        self.off94 = self.g94["H2_I"].astype(np.float64) - self.W94.sum(1)
        self._fm: dict = {}
        self._pb: dict = {}

    def fm_for(self, r, b, c):
        if (r, b, c) not in self._fm:
            self._fm[(r, b, c)] = _vq()[2](self.M, r, b, c)
        return self._fm[(r, b, c)]

    def pb_for(self, r, b, c):
        if (r, b, c) not in self._pb:
            fm = self.fm_for(r, b, c)
            self._pb[(r, b, c)] = _rf().Problem(_vq()[0].packed_target(fm), fm.M2, self.tree, 8)
        return self._pb[(r, b, c)]


_CTX: Context | None = None


def ctx() -> Context:
    global _CTX
    if _CTX is None:
        _CTX = Context()
    return _CTX


def fm_for(r, b, c):
    return ctx().fm_for(r, b, c)


def pb_for(r, b, c):
    return ctx().pb_for(r, b, c)


# ---- shape surgery (pure torch) ----------------------------------------------------------------
def _unit(u):
    return u / u.norm(dim=-1, keepdim=True)


def resize_cols(w, c, rng):
    """Keep the c strongest columns (by norm over rows) of every rank group, or pad with small random ones."""
    import torch
    r, b, c0 = w.shape
    if c == c0:
        return w
    if c < c0:
        nrm = w.norm(dim=1)                                    # (r, c0)
        keep = nrm.topk(c, dim=1).indices.sort(dim=1).values   # (r, c), original column order
        return torch.gather(w, 2, keep[:, None, :].expand(r, b, c)).clone()
    scale = float(w.std())
    pad = torch.as_tensor(0.05 * scale * rng.standard_normal((r, b, c - c0)), dtype=w.dtype, device=w.device)
    return torch.cat([w, pad], dim=2)


def grow_rows(u, w, b, rng):
    """Add b - B rows per rank group: perturbed copies of existing rows (renormalised) with tiny weights."""
    import torch
    r, b0, n = u.shape
    if b <= b0:
        return u, w
    idx = rng.integers(0, b0, size=(r, b - b0))
    src = torch.as_tensor(idx, device=u.device)
    ub = torch.gather(u, 1, src[..., None].expand(r, b - b0, n))
    noise = torch.as_tensor(rng.standard_normal(tuple(ub.shape)), dtype=u.dtype, device=u.device)
    ub = _unit(ub + 0.15 / math.sqrt(n) * noise)
    wnew = 0.02 * float(w.std()) * rng.standard_normal((r, b - b0, w.shape[2]))
    wb = torch.as_tensor(wnew, dtype=w.dtype, device=w.device)
    return torch.cat([u, ub], 1), torch.cat([w, wb], 1)


def drop_group(u, w, g):
    keep = [i for i in range(u.shape[0]) if i != g]
    return u[keep].contiguous(), w[keep].contiguous()


def cont(pb, u, w, steps, cap, tag):
    """Continuous LM refit; returns (u, w, objective, err2 mHa, lam_h2)."""
    rf = _rf()
    t = time.time()
    u, w, f = rf.lm(pb, "u", u, w, steps, mu=MU, max_seconds=cap)
    e, lh2 = rf.mha(f), rf.lam_h2(w)
    log(f"    cont {tag}: err2 {e:.4f} mHa lam_h2 {lh2:.1f} ({time.time() - t:.0f}s)")
    return u, w, f + MU * lh2, e, lh2


def derive(start, target, screen_steps=120, screen_cap=40, keep_top=2, cont_steps=500, cont_cap=200, seed=12):
    """start = dict(u, w) of shape (R0, B0, C0); target = (R, B, C).

    Greedy rank-group drops (every candidate screened, the best `keep_top` continued), then column
    and row surgery and a continuous refit (two LM passes when the surgery changed the shape).
    Returns dict(u, w, e, lh2, obj)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    u, w = start["u"], start["w"]
    R, B, C = target
    last = None
    pb0 = pb_for(*target)  # Problem does not depend on the shape; any works
    while u.shape[0] > R:
        rows = []
        for g in range(u.shape[0]):
            ug, wg = drop_group(u, w, g)
            ug, wg, obj, e, lh2 = cont(pb0, ug, wg, screen_steps, screen_cap, f"screen R{u.shape[0] - 1} drop {g}")
            rows.append((obj, g, ug, wg))
        rows.sort(key=lambda x: x[0])
        log(f"  screen R{u.shape[0]}->{u.shape[0] - 1} ranking {[x[1] for x in rows[:5]]}")
        best = None
        for obj, g, ug, wg in rows[:keep_top]:
            ug, wg, obj, e, lh2 = cont(pb0, ug, wg, cont_steps, cont_cap, f"R{ug.shape[0]} drop {g} continued")
            if best is None or obj < best[0]:
                best = (obj, g, ug, wg, e, lh2)
        u, w, last = best[2], best[3], best
        log(f"  chose drop {best[1]} -> R{u.shape[0]}")
    changed = False
    if w.shape[2] != C:
        w = resize_cols(w, C, rng)
        changed = True
    if u.shape[1] != B:
        u, w = grow_rows(u, w, B, rng)
        changed = True
    if last is not None and not changed:
        return {"u": u, "w": w, "e": last[4], "lh2": last[5], "obj": last[0]}
    u, w, obj, e, lh2 = cont(pb0, u, w, cont_steps, cont_cap, f"R{R} B{B} C{C} final")
    if changed and cont_steps:
        u, w, obj, e, lh2 = cont(pb0, u, w, cont_steps, cont_cap, f"R{R} B{B} C{C} final+")
    return {"u": u, "w": w, "e": e, "lh2": lh2, "obj": obj}


# ---- quantisation / table I/O ------------------------------------------------------------------
def save_snapped(name, xi, w, shape):
    """Write the word table for integer word coordinates xi and weights w; returns (path, err2 mHa)."""
    import numpy as np
    cm, wm, _, _ = _vq()
    c = ctx()
    r, b, cc = shape
    words2 = np.mod(xi.cpu().numpy().astype(np.int64), 256).reshape(-1, 75)
    u = wm.words_to_vectors(words2, c.tree, 8).reshape(r, b, 76)
    w64 = w.cpu().numpy()
    woff = cm.offsets_from(c.U94, c.W94, c.off94, u, w64)
    w32 = w64.astype(np.float32)
    path = runs_dir() / f"{name}_snap.npz"
    np.savez(path, words=np.concatenate([c.g94["words"][:76].astype(np.int64), words2]),
             tree_edges=np.asarray(c.tree), W=w32,
             H2_I=(woff + w32.astype(np.float64).sum(1)).astype(np.float32), brot=np.asarray(8))
    z = np.load(path)
    us = wm.words_to_vectors(z["words"][76:], z["tree_edges"], 8).reshape(r, b, 76)
    e = fm_for(r, b, cc).err_mha(us, z["W"].astype(np.float64))
    log(f"  table {path.name} sha256 {sha(path)} snapped err2 {e:.4f} mHa")
    return path, e


def snap(label, st, shape, stages, steps, nu_frac=0.3, abort_above=26.0, deadline_s=1200):
    """Progressive word-mode quantisation of state st; returns a candidate dict or None if abandoned."""
    rf = _rf()
    pb = pb_for(*shape)
    t = time.time()
    u, w = st["u"], st["w"]
    nu = rf.nu_for_fraction(pb, u, w, nu_frac)
    u, w, f = rf.lm(pb, "u", u, w, 60, mu=MU, nu=nu, max_seconds=120)
    pre = rf.mha(f)
    log(f"  [{label}] pre-round {pre:.4f} mHa lam_h2 {rf.lam_h2(w):.1f}")
    xi, wq, f = rf.quantize(pb, u, w, unit_kind="word", stages=stages, steps=steps, mu=MU, nu=nu,
                            order="amp", log=log, abort_above=abort_above, deadline=time.time() + deadline_s)
    if xi is None:
        record(label=label, shape=list(shape), stage="snap", pre_round=pre, snapped=None, note="abandoned",
               cfg=f"word{stages}x{steps}")
        return None
    name = f"{label}_w{stages}x{steps}"
    path, e = save_snapped(name, xi, wq, shape)
    secs = round(time.time() - t)
    log(f"  [{label}] snapped {e:.4f} mHa (pre-round {pre:.4f}; quantisation noise "
        f"{math.sqrt(max(e * e - pre * pre, 0)):.2f} mHa quadrature) {secs}s")
    record(label=label, shape=list(shape), stage="snap", pre_round=pre, snapped=e, path=str(path), secs=secs,
           cfg=f"word{stages}x{steps}")
    return {"label": label, "name": name, "path": path, "snapped": e, "pre": pre, "shape": tuple(shape)}


# ---- CPU stages: repo polish + lambda refit ----------------------------------------------------
class ChildResult:
    """Outcome of a CPU child process: returncode (None when it never finished) and timeout flag."""

    def __init__(self, rc, timed_out=False):
        self.rc, self.timed_out = rc, timed_out

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out

    @property
    def error(self):
        return "timeout" if self.timed_out else self.rc


def child(args, logname, threads, timeout=None) -> ChildResult:
    """Run a CLI with a thread cap, stdout+stderr to runs/logname; kills it on timeout."""
    timeout = CHILD_TIMEOUT_S if timeout is None else timeout
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(src_dir())] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[k] = str(threads)
    ensure_dirs()
    with open(runs_dir() / logname, "w") as fh:
        p = subprocess.Popen([str(a) for a in args], stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            return ChildResult(p.wait(timeout=timeout))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return ChildResult(None, timed_out=True)


def _read_report(path: Path, key: str):
    """Metrics dict from a CLI's JSON report, or None (with a log line) if missing / malformed."""
    try:
        return json.loads(path.read_text())[key]
    except (OSError, ValueError, KeyError) as exc:
        log(f"  cannot read {key!r} from {path}: {exc!r}")
        return None


def polish_refit(c) -> None:
    """Repo hard-grid polish of candidate c, then the repo lambda refit of the polished table."""
    name, runs, src = c["name"], runs_dir(), src_dir()
    t = time.time()
    out = runs / f"{name}_pol.npz"
    log(f"polish {name} (snapped {c['snapped']:.3f})")
    res = child([sys.executable, src / "scripts/dfthcsos_grid_polish.py", c["path"], "--out", out, "--rounds", "10",
                 "--refit-steps", "10", "--grid-out", runs / f"{name}_polgrid.npz"], f"{name}_pol.log", 8)
    m = _read_report(out.with_suffix(".json"), "metrics") if res.ok else None
    if m is None:
        log(f"  polish {name} FAILED ({res.error if not res.ok else 'no report'})")
        record(label=c["label"], shape=list(c["shape"]), stage="polish", error=res.error if not res.ok else "no report")
        return
    e = 1e3 * m["error_2"]
    log(f"  polished {name}: err2 {e:.4f} mHa err1 {1e3 * m['error_1']:.3f} E_gap {m['E_gap']:.5f} "
        f"lambda_eff {m['lambda_eff']:.4f} ({time.time() - t:.0f}s)")
    record(label=c["label"], shape=list(c["shape"]), stage="polish", err2=e, egap=m["E_gap"],
           lambda_eff=m["lambda_eff"], secs=round(time.time() - t), path=str(out))
    diag = e > 20.0   # above the official bound: the refit runs as a diagnostic only
    target = ERR2_TARGET if e < 19.939 else e + (0.21 if diag else 1e-4)
    lam = runs / f"{name}_lamG.npz"
    argv = ["--factorization", out, "--data-dir", data_dir(), "--out", lam, "--threads", "4",
            "--err2-target", f"{min(target, 20.0) if not diag else target:.4f}", "--egap-floor", EGAP_FLOOR]
    if diag:
        code = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[1] + '/scripts']\n"
                "import dfthcsos_lambda_refit as L; L.OFFICIAL_ERROR_MHA = 100.0\n"
                "raise SystemExit(L.main(sys.argv[2:]))")
        cmd = [sys.executable, "-c", code, src] + argv
    else:
        cmd = [sys.executable, src / "scripts/dfthcsos_lambda_refit.py"] + argv
    t = time.time()
    res = child(cmd, f"{name}_lamG.log", 4)
    m = _read_report(lam.with_suffix(".json"), "output_metrics") if res.ok else None
    if m is None or not lam.exists():
        err = res.error if not res.ok else "no table"
        log(f"  refit {name}: no table ({err})")
        record(label=c["label"], shape=list(c["shape"]), stage="refit", error=err, diagnostic=diag)
        return
    digest = sha(lam)
    log(f"  refit {name}: err2 {1e3 * m['error_2']:.4f} mHa err1 {1e3 * m['error_1']:.3f} E_gap {m['E_gap']:.5f} "
        f"lambda_eff {m['lambda_eff']:.4f}{' [diagnostic, over 20 mHa]' if diag else ''} "
        f"({time.time() - t:.0f}s) {lam.name} sha256 {digest}")
    record(label=c["label"], shape=list(c["shape"]), stage="refit", err2=1e3 * m["error_2"], err1=1e3 * m["error_1"],
           egap=m["E_gap"], lambda_eff=m["lambda_eff"], diagnostic=diag, path=str(lam), sha256=digest,
           secs=round(time.time() - t))


class PolishQueue:
    """Background worker running polish_refit on candidates while the GPU keeps fitting."""

    def __init__(self, work=None):
        self.work = work or polish_refit
        self.items: list = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def put(self, cand) -> None:
        with LOCK:
            self.items.append(cand)

    def _run(self):
        while not (self.stop.is_set() and not self.items):
            with LOCK:
                c = self.items.pop(0) if self.items else None
            if c is None:
                time.sleep(1)
                continue
            try:
                self.work(c)
            except Exception:
                log("polisher error:\n" + traceback.format_exc())
                record(label=c.get("label"), stage="polish_refit", error="exception")

    def finish(self) -> None:
        """Let the queue drain, then join the worker."""
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()
