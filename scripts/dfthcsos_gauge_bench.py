#!/usr/bin/env python3
"""Measure ``global_gauge_polish`` on a saved dfthcsos submission (Lambda_h2 and runtime).

    nice python scripts/dfthcsos_gauge_bench.py SUBMISSION.npz --starts 3,8,20 [--groups N]

Reads ``W``/``H2_I`` only and prints numbers; writes nothing.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.dfthcsos_gauge import global_gauge_polish, lambda_h2  # noqa: E402
from vqcc.dfthcsos_words import orthogonal_gauge_polish  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--starts", default="3,8,20")
    ap.add_argument("--groups", type=int, default=None, help="only the first N groups")
    ap.add_argument("--jacobi-sweeps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with np.load(args.npz, allow_pickle=False) as z:
        w = np.asarray(z["W"], dtype=np.float64)
        off = np.asarray(z["H2_I"], dtype=np.float64) - w.sum(axis=1)
    if args.groups:
        w, off = w[:args.groups], off[:args.groups]
    print(f"shape (R,B,C)={w.shape}  Lambda_h2 input {lambda_h2(w, off):.4f}", flush=True)
    t = time.perf_counter()
    jac = orthogonal_gauge_polish(w, off, max_sweeps=4)
    print(f"jacobi x4: {jac.lambda_h2:.4f}  {time.perf_counter() - t:.1f}s", flush=True)
    for s in (int(x) for x in args.starts.split(",")):
        t = time.perf_counter()
        fit = global_gauge_polish(w, off, starts=s, seed=args.seed,
                                  jacobi_sweeps=args.jacobi_sweeps)
        dt = time.perf_counter() - t
        wins = np.bincount(np.asarray(fit.group_start) + 1, minlength=s + 1)
        print(f"starts {s:2d}: Lambda_h2 {fit.lambda_h2_input:.4f} -> {fit.lambda_h2:.4f} "
              f"improved={fit.improved}  {dt:.1f}s  wins(input,s0..)={wins.tolist()}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
