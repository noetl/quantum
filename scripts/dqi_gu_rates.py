#!/usr/bin/env python3
"""Measure the failure classes of the Gu-style decoder prototype (``vqcc/dqi_gu_proto.py``) on
verifier-distributed shots (classical, numpy).  Needs ``$VQCC_DATA_DIR`` (official verifier, for
the DQI weight distribution), like ``scripts/dqi_slotfree_rates.py``.

    nice -n 10 python scripts/dqi_gu_rates.py --shots 200000 --procs 8 --depth 1 2

Prints one JSON line per Euclid option with counts per class and the window maxima.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dqi_slotfree_rates import weight_probs  # noqa: E402

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_gu_proto import EuclidOptions, run  # noqa: E402
from vqcc.dqi_slotfree_batch import sample  # noqa: E402

_PROBS = None
CLASSES = ("bm_dirty", "bm_wrong", "upper_nonzero", "eu_dirty", "eu_wrong", "freeze_mismatch",
           "recon_bad", "psi_deg_bad", "win_exceed", "stack_overflow", "vg_not_prop", "o0_zero")


def work(task):
    seed, count, opts = task
    f = Field(Params())
    rng = np.random.default_rng(seed)
    S, pos, w, val = sample(f, rng, _PROBS, count, with_values=True)
    out = []
    for o in opts:
        st = {}
        r = run(f, S, pos, w, val, o, stats=st)
        fail = r["bm_dirty"] | r["bm_wrong"] | r["eu_dirty"] | r["eu_wrong"]
        d = {k: int(r[k].sum()) for k in CLASSES}
        d["any_fail"] = int(fail.sum())
        d["stats"] = st
        out.append(d)
    return out


def merge(a, b):
    out = {}
    for k in a:
        if k == "stats":
            s = {}
            for kk, v in a[k].items():
                v2 = b[k][kk]
                if isinstance(v, list) and kk.endswith("_hi"):
                    s[kk] = [max(x, y) for x, y in zip(v, v2)]
                elif isinstance(v, list):
                    s[kk] = [x + y for x, y in zip(v, v2)]
                else:
                    s[kk] = max(v, v2)
            out[k] = s
        else:
            out[k] = a[k] + b[k]
    return out


def main():
    global _PROBS
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100000)
    ap.add_argument("--chunk", type=int, default=10000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--depth", type=int, nargs="+", default=[1])
    ap.add_argument("--theta", type=int, nargs="+", default=[-1])
    ap.add_argument("--slack", type=int, nargs="+", default=[1])
    args = ap.parse_args()
    _PROBS = weight_probs(Params())
    opts = [EuclidOptions(depth=d, theta=th, slack=s)
            for d in args.depth for th in args.theta for s in args.slack]
    n = args.shots // args.chunk
    tasks = [(args.seed + i, args.chunk, opts) for i in range(n)]
    t0 = time.time()
    with mp.Pool(args.procs) as pool:
        results = pool.map(work, tasks)
    for j, o in enumerate(opts):
        acc = results[0][j]
        for r in results[1:]:
            acc = merge(acc, r[j])
        print(json.dumps({"options": o.__dict__, "shots": n * args.chunk,
                          "seconds": round(time.time() - t0, 1), **acc}), flush=True)


if __name__ == "__main__":
    main()
