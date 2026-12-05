#!/usr/bin/env python3
"""Benchmark/parity check of the GPU dfthcsos fit (vqcc/dfthcsos_gpu.py) on the real target.

(a) ``fg`` parity: GPU float64 ``GPUModel.fg`` vs ``vqcc.dfthcsos_fit.FitModel.fg`` at the
    ``--init`` point (relative difference of ``f`` and of the gradient, plus timings), and the
    on-device packed target vs ``FitModel._packed_target``.
(b) ``--steps`` LM steps from ``--init`` for every ``--cg-dtypes`` entry: err2 after each step,
    wall time per step, and the relative difference to a CPU reference value (``--ref``).

Writes one JSON (``--out``).  Reads the target from ``--data-dir`` at run time; the JSON holds
only err2 values, timings and relative differences (no factorization, nothing derived from
the data beyond those scalars).

    python scripts/dfthcsos_gpu_bench.py --init init.npz --steps 10 --out bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc import dfthcsos_gpu as gpu  # noqa: E402
from vqcc.dfthcsos_fit import FitModel, load_target  # noqa: E402


def _sync(torch, device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _timed(fn, reps, torch, device):
    out, ts = None, []
    for _ in range(reps):
        _sync(torch, device)
        t = time.perf_counter()
        out = fn()
        _sync(torch, device)
        ts.append(time.perf_counter() - t)
    return out, ts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    ap.add_argument("--init", required=True, help="npz with U, w (outside the repository)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lm-cg", type=int, default=60)
    ap.add_argument("--lm-lam", type=float, default=1e-2)
    ap.add_argument("--cg-dtypes", default="fp64,fp32",
                    help="comma list of CG variants dtype[:cg_iters], e.g. fp64,fp32,fp32:66 "
                         "(cg_iters defaults to --lm-cg)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reps", type=int, default=5, help="timed repetitions of the GPU fg")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--ref", default="10:33.1818",
                    help="CPU reference 'step:err2[,step:err2...]' to compare the LM runs to")
    ap.add_argument("--out", required=True, help="JSON output path")
    args = ap.parse_args(argv)

    torch = gpu._torch()
    dev = args.device
    report: dict = {"args": vars(args), "torch": torch.__version__,
                    "host": platform.node(), "python": platform.python_version()}
    if dev.startswith("cuda"):
        report["gpu"] = torch.cuda.get_device_name(0)

    def say(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t = time.time()
    _, _, m = load_target(args.data_dir)
    with np.load(args.init, allow_pickle=False) as z:
        u, w = np.array(z["U"], dtype=np.float64), np.array(z["w"], dtype=np.float64)
    r, b, c = w.shape
    report["shape"] = [r, b, c]
    fm = FitModel(m, r, b, c)
    mp = fm._packed_target()
    say(f"target N={fm.N} P={mp.shape[0]} shape {(r, b, c)} loaded in {time.time() - t:.1f}s")

    model = gpu.GPUModel(mp, fm.M2, r, b, c, device=dev, cg_dtype="float64")
    if not args.skip_parity:
        mpt, m2t = gpu.packed_target_torch(m, dev)
        par = {"mp_rel": float(torch.linalg.norm(mpt - model.mp) / torch.linalg.norm(model.mp)),
               "m2_rel": abs(m2t - fm.M2) / fm.M2}
        del mpt
        x = fm.pack(u, w)
        t = time.perf_counter()
        f0, g0 = fm.fg(x)
        par["cpu_fg_s"] = time.perf_counter() - t
        model.fg(x)  # warm-up (cuBLAS handles, kernels)
        (f1, g1), ts = _timed(lambda: model.fg(x), args.reps, torch, dev)
        par.update({"f_cpu": f0, "f_gpu": f1, "f_rel": abs(f1 - f0) / abs(f0),
                    "g_rel": float(np.linalg.norm(g1 - g0) / np.linalg.norm(g0)),
                    "g_max_rel": float(np.max(np.abs(g1 - g0)) / np.max(np.abs(g0))),
                    "err2_cpu": gpu._err(f0), "err2_gpu": gpu._err(f1),
                    "gpu_fg_s": ts, "gpu_fg_s_median": float(np.median(ts))})
        # fp32 matvec throughput vs fp64 at the init point
        uh = model.t(gpu.unit_rows(u))
        wt = model.t(w)
        _, xp, _ = model.loss_grad(uh, wt)
        rng = np.random.default_rng(0)
        du = model.t(rng.standard_normal(uh.shape))
        dw = model.t(rng.standard_normal(wt.shape))
        for name, d in (("fp64", torch.float64), ("fp32", torch.float32)):
            ctx = model.gn_context(uh, wt, xp, dtype=d)
            model.gn_matvec(ctx, du.to(d), dw.to(d))
            _, ts = _timed(lambda: model.gn_matvec(ctx, du.to(d), dw.to(d)), args.reps, torch, dev)
            par[f"gn_matvec_{name}_s_median"] = float(np.median(ts))
        report["parity"] = par
        say(f"fg parity: f rel {par['f_rel']:.2e} grad rel {par['g_rel']:.2e} "
            f"(cpu {par['cpu_fg_s']:.3f}s, gpu {par['gpu_fg_s_median'] * 1e3:.1f} ms); "
            f"err2 {par['err2_gpu']:.4f}; matvec fp64 {par['gn_matvec_fp64_s_median'] * 1e3:.1f} "
            f"ms fp32 {par['gn_matvec_fp32_s_median'] * 1e3:.1f} ms")

    refs = {}
    for item in filter(None, args.ref.split(",")):
        k, v = item.split(":")
        refs[int(k)] = float(v)
    runs = {}
    for name in filter(None, args.cg_dtypes.split(",")):
        lines: list = []

        def log(msg, _lines=lines):
            _lines.append((time.perf_counter(), msg))
            say(f"[{name}] {msg.strip()}")

        _sync(torch, dev)
        t0 = time.perf_counter()
        cgd, _, ncg = name.partition(":")
        _, _, e, hist = gpu.lm_fit_gpu(mp, fm.M2, u, w, args.steps,
                                       cg_iters=int(ncg or args.lm_cg),
                                       lam=args.lm_lam, cg_dtype=cgd,
                                       every=1, log=log, device=dev, model=model)
        wall = time.perf_counter() - t0
        steps = [int(h[0]) for h in hist]
        errs = [float(h[1]) for h in hist]
        tcum = [float(h[2]) for h in hist]
        dt = list(np.diff([0.0] + tcum))
        lams = [float(msg.split(" lam ")[1].split()[0]) for _, msg in lines]
        run = {"steps": steps, "err2": errs, "t_cum_s": tcum, "step_s": dt, "lam": lams,
               "wall_s": wall, "err2_final": e,
               "mean_step_s": float(np.mean(dt)), "median_step_s": float(np.median(dt))}
        run["vs_ref"] = {str(k): {"cpu": v, "gpu": errs[steps.index(k)],
                                  "rel": (errs[steps.index(k)] - v) / v}
                         for k, v in refs.items() if k in steps}
        runs[name] = run
        say(f"[{name}] {args.steps} steps in {wall:.1f}s (median {run['median_step_s']:.2f}"
            f" s/step), err2 {e:.4f}, vs ref {run['vs_ref']}")
    report["lm"] = runs
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    say(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
