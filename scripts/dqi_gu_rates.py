#!/usr/bin/env python3
"""Measure the failure classes of the Gu-style decoder prototypes on verifier-distributed shots
(classical, numpy).  ``--proto 1``: gu1 reversed-domain Euclid (``vqcc/dqi_gu_proto.py``);
``--proto 2``: gu2 padded normal-orientation Euclid (``vqcc/dqi_gu_proto2.py``).  Needs
``$VQCC_DATA_DIR`` (official verifier, for the DQI weight distribution), like
``scripts/dqi_slotfree_rates.py``.

    nice -n 10 python scripts/dqi_gu_rates.py --proto 2 --shots 400000 --procs 8 --depth 1 2

Prints one JSON line per Euclid option: the count per failure class, ``any_fail`` (shots with at
least one failure class: EVERY dirty / wrong / reconstruction diagnostic is ORed), the expected
failures per 102,400 verifier shots, and the window / ring maxima.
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
from vqcc import dqi_gu_proto as proto1  # noqa: E402
from vqcc import dqi_gu_proto2 as proto2  # noqa: E402
from vqcc.dqi_slotfree_batch import sample  # noqa: E402

_PROBS = None
# gu1: every class is a circuit failure (o0_zero: odd nu with O_0 = 0 needs gu1's special
# z-shift in the finalize; counted as a failure here, conservatively).
CLASSES1 = ("bm_dirty", "bm_wrong", "upper_nonzero", "eu_dirty", "eu_wrong", "freeze_mismatch",
            "recon_bad", "psi_deg_bad", "win_exceed", "stack_overflow", "vg_not_prop", "o0_zero")
CLASSES2 = proto2.FAIL_CLASSES


def work(task):
    seed, count, opts, which = task
    f = Field(Params())
    rng = np.random.default_rng(seed)
    S, pos, w, val = sample(f, rng, _PROBS, count, with_values=True)
    out = []
    for o in opts:
        st = {}
        if which == 1:
            r = proto1.run(f, S, pos, w, val, o, stats=st)
            classes = CLASSES1
        else:
            r = proto2.run(f, S, pos, w, val, o, rec=st)
            classes = CLASSES2
        fail = np.zeros(S.shape[0], bool)
        for k in classes:                      # OR of EVERY failure diagnostic
            fail |= r[k]
        d = {k: int(r[k].sum()) for k in classes}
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
                if isinstance(v, list) and (kk.endswith("_hist") or kk == "t_minus_2m"):
                    s[kk] = [x + y for x, y in zip(v, v2)]
                elif isinstance(v, list):
                    s[kk] = [max(x, y) for x, y in zip(v, v2)]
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
    ap.add_argument("--slack", type=int, nargs="+", default=None,
                    help="window slack (default: 1 for proto 1, 0 for proto 2)")
    ap.add_argument("--proto", type=int, choices=(1, 2), default=2)
    ap.add_argument("--swap", choices=("ring", "window"), default="ring", help="proto 2 only")
    ap.add_argument("--ring", type=int, default=19, help="proto 2 only: words per ring")
    ap.add_argument("--topmask", type=int, nargs="+", default=[1],
                    help="proto 2 only: mask the even-round top reads (gu3; 0 = gu2 as built)")
    args = ap.parse_args()
    _PROBS = weight_probs(Params())
    if args.slack is None:
        args.slack = [1] if args.proto == 1 else [0]
    if args.proto == 1:
        opts = [proto1.EuclidOptions(depth=d, theta=th, slack=s)
                for d in args.depth for th in args.theta for s in args.slack]
    else:
        opts = [proto2.Euclid2Options(depth=d, slack=s, swap=args.swap, ring=args.ring, topmask=bool(tm))
                for d in args.depth for s in args.slack for tm in args.topmask]
    n = args.shots // args.chunk
    tasks = [(args.seed + i, args.chunk, opts, args.proto) for i in range(n)]
    t0 = time.time()
    with mp.Pool(args.procs) as pool:
        results = pool.map(work, tasks)
    for j, o in enumerate(opts):
        acc = results[0][j]
        for r in results[1:]:
            acc = merge(acc, r[j])
        shots = n * args.chunk
        print(json.dumps({"proto": args.proto, "options": o.__dict__, "shots": shots,
                          "seconds": round(time.time() - t0, 1),
                          "expected_per_102400": round(acc["any_fail"] * 102_400 / shots, 3),
                          **acc}), flush=True)


if __name__ == "__main__":
    main()
