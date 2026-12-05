#!/usr/bin/env python3
"""Measure the PMJ (packed J-fraction) model on verifier-distributed shots (classical).

    nice -n 10 python scripts/dqi_pmj_rates.py --shots 1000000 --procs 8 \
        --json ~/scratch/vqcc-runs/dqi4/pmj-rates.json

Shots: weight k with probability w_k^2 (the official ``optimal_dqi_weights``), k uniform
distinct positions, uniform nonzero values (``vqcc.dqi_slotfree_batch.sample``).  For each
lookahead cap (0, 1, 2) it runs the vectorised word-level J stage forward and reverse and
counts: exact round trip, forward/reverse decision agreement, sigma == true locator (decode
failures), gap statistics, plus Codex's qd schedule zero-divisor events and, on a subsample,
the in-place continuant stage (sigma, Omega == sigma S mod z^t, exact undo).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params, omega  # noqa: E402
from vqcc.dqi_pmj_model import (GF, Dirty, continuants_inplace, decisions_equal,  # noqa: E402
                                j_forward, j_reverse, parse, qd_zero_events,
                                sigma_batch_regular, sigma_omega_from_tape)
from vqcc.dqi_slotfree_batch import decode_ok, sample  # noqa: E402

CAPS = (0, 1, 2)
_PROBS = None


def work(task):
    seed, count, sub = task
    p = Params()
    f = Field(p)
    gf = GF(f)
    rng = np.random.default_rng(seed)
    S, pos, w = sample(f, rng, _PROBS, count)
    out = dict(shots=count, weight_hist=np.bincount(w, minlength=36).tolist())
    qd = qd_zero_events(gf, S, w)
    out["qd_s_zero"] = int(qd["s_zero"].sum())
    out["qd_e_zero"] = int(qd["e_zero"].sum())
    out["qd_any"] = int(qd["any"].sum())
    out["qd_any_nu35"] = int((qd["any"] & (w == 35)).sum())
    out["nu35"] = int((w == 35).sum())
    for cap in CAPS:
        W, decs = j_forward(gf, S, cap)
        rt = np.all(j_reverse(gf, W, cap) == S, axis=1)
        dec = decisions_equal(decs, parse(W, cap))
        # regular layout: gap-0 blocks 0,2,4,.. then only null levels
        reg = np.ones(count, dtype=bool)
        seen_null = np.zeros(count, dtype=bool)
        gaps = np.zeros((count, cap + 1), dtype=np.int64)
        mid_null = np.zeros(count, dtype=bool)
        for d in decs:
            real = ~d.inside & ~d.null
            reg &= ~(real & ((d.off > 0) | seen_null))
            mid_null |= real & seen_null
            seen_null |= d.null
            for g in range(cap + 1):
                gaps[:, g] += real & (d.off == g)
        sig = sigma_batch_regular(gf, W)
        for i in np.flatnonzero(~reg).tolist():
            sig[i] = sigma_omega_from_tape(gf, W[i], cap)[0]
        ok = decode_ok(f, sig, pos, w) & (sig[:, 0] == 1)
        r = dict(roundtrip_fail=int((~rt).sum()), decision_mismatch=int((~dec).sum()),
                 decode_fail=int((~ok).sum()), irregular=int((~reg).sum()),
                 mid_null=int(mid_null.sum()),
                 gap_shots=[int((gaps[:, g] > 0).sum()) for g in range(cap + 1)])
        if cap == 1:
            bad_inplace = 0
            dirty = 0
            for i in range(min(sub, count)):
                try:
                    ops, layout = continuants_inplace(gf, W[i], cap)
                except Dirty:
                    dirty += 1
                    continue
                o = [ops.W[j] for j in layout]
                sg = [1] + o[:35]
                good = (ok[i] and sg == sig[i].tolist()
                        and o[35:] == omega(f, sg, S[i].tolist())
                        and ops.undo_all() == W[i].tolist())
                bad_inplace += (not good) and bool(ok[i])
            r["inplace_checked"] = min(sub, count)
            r["inplace_bad"] = bad_inplace
            r["inplace_dirty"] = dirty
            r["fail_weights"] = np.bincount(w[~ok], minlength=36).tolist()
        out[f"cap{cap}"] = r
    return out


def merge(a, b):
    if a is None:
        return b
    for k, v in b.items():
        if isinstance(v, dict):
            merge(a[k], v)
        elif isinstance(v, list):
            a[k] = [x + y for x, y in zip(a[k], v)]
        else:
            a[k] += v
    return a


def main():
    global _PROBS
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100000)
    ap.add_argument("--chunk", type=int, default=10000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--sub", type=int, default=100, help="in-place continuant checks per chunk")
    ap.add_argument("--json")
    args = ap.parse_args()
    from dqi_slotfree_rates import weight_probs
    _PROBS = weight_probs(Params())
    tasks = []
    left, s = args.shots, 0
    while left > 0:
        c = min(args.chunk, left)
        tasks.append((args.seed * 1000 + s, c, args.sub))
        left -= c
        s += 1
    t0 = time.time()
    tot = None
    with mp.Pool(args.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks)):
            tot = merge(tot, r)
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(tasks)} chunks, {time.time() - t0:.0f}s", flush=True)
    tot["seconds"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in tot.items() if k != "weight_hist"}, indent=1))
    if args.json:
        Path(os.path.expanduser(args.json)).parent.mkdir(parents=True, exist_ok=True)
        Path(os.path.expanduser(args.json)).write_text(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
