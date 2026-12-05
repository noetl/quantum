#!/usr/bin/env python3
"""Measure the slot-free BM approximation rates on verifier-distributed shots (classical).

    nice -n 10 python scripts/dqi_slotfree_rates.py --shots 1000000 --procs 8 \
        --options "1,1,0" "2,1,0" "1,0,0" "1,None,None"

Each option is ``depth,dslack,sslack`` (``None`` = exact window).  Shots: weight k with
probability w_k^2 (the verifier's ``optimal_dqi_weights``, imported from the official verifier
under ``$VQCC_DATA_DIR``), k uniform distinct positions, uniform nonzero values.  For each option
it prints dirty (value-error) and wrong-decode counts, their union, and push statistics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_slotfree_batch import decode_ok, forward, sample  # noqa: E402
from vqcc.dqi_slotfree_model import SlotFreeOptions  # noqa: E402


def weight_probs(p: Params) -> np.ndarray:
    path = Path(os.environ["VQCC_DATA_DIR"]) / "verifiers" / "dqi" / "verify_submission_dqi.py"
    spec = importlib.util.spec_from_file_location("_dqi_verifier", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_dqi_verifier"] = mod
    spec.loader.exec_module(mod)
    r = mod.default_num_accepted_values(p.degree)
    return mod.optimal_dqi_weights(p.m, p.t, p.degree, r) ** 2


def parse(opt: str) -> SlotFreeOptions:
    """``depth,dslack,sslack[,dbits]`` (None = exact)."""

    parts = [x.strip() for x in opt.split(",")]
    conv = (lambda v: None if v == "None" else int(v))
    dbits = conv(parts[3]) if len(parts) > 3 else 7
    return SlotFreeOptions(depth=int(parts[0]), dslack=conv(parts[1]), sslack=conv(parts[2]),
                           dbits=dbits)


_PROBS = None


def work(task):
    seed, count, opts = task
    p = Params()
    f = Field(p)
    rng = np.random.default_rng(seed)
    S, pos, w = sample(f, rng, _PROBS, count)
    out = []
    for o in opts:
        res = forward(f, S, o)
        ok = decode_ok(f, res["lam"], pos, w)
        dirty = res["dirty"]
        out.append(dict(dirty=int(dirty.sum()), wrong=int((~ok & ~dirty).sum()),
                        fail=int((dirty | ~ok).sum()),
                        push_hist=np.bincount(res["pushes"], minlength=6)[:6].tolist(),
                        nzpush_hist=np.bincount(res["nz_pushes"], minlength=6)[:6].tolist(),
                        min_d=int(res["min_d"].min()), max_d_replace=int(res["max_d_replace"].max())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100000)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--options", nargs="+", default=["1,1,0"])
    ap.add_argument("--json", help="write the summary here")
    args = ap.parse_args()
    global _PROBS
    _PROBS = weight_probs(Params())
    opts = [parse(o) for o in args.options]
    tasks = [(args.seed * 1000 + k, min(args.chunk, args.shots - k * args.chunk), opts)
             for k in range((args.shots + args.chunk - 1) // args.chunk)]
    t0 = time.time()
    with mp.get_context("fork").Pool(args.procs) as pool:
        parts = pool.map(work, tasks)
    summary = {"shots": args.shots, "seed": args.seed, "seconds": round(time.time() - t0, 1),
               "results": []}
    for k, (o, txt) in enumerate(zip(opts, args.options)):
        agg = {"option": txt, "depth": o.depth, "dslack": o.dslack, "sslack": o.sslack}
        for key in ("dirty", "wrong", "fail"):
            agg[key] = sum(pp[k][key] for pp in parts)
        for key in ("push_hist", "nzpush_hist"):
            agg[key] = np.sum([pp[k][key] for pp in parts], axis=0).tolist()
        agg["min_d"] = min(pp[k]["min_d"] for pp in parts)
        agg["max_d_replace"] = max(pp[k]["max_d_replace"] for pp in parts)
        agg["fail_rate"] = agg["fail"] / args.shots
        summary["results"].append(agg)
    text = json.dumps(summary, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text)


if __name__ == "__main__":
    main()
