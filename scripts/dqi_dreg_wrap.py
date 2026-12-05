#!/usr/bin/env python3
"""Low-weight check of the 7-bit D register (wraps for <= 3 errors): batch-model failure rates.

Each 7-bit failure is classified with the scalar model: a wrapped D looks like ``D <= -2``, so the
wrapped rounds are false push rounds (alpha = 0).  One fails either by evicting a NONZERO stack
entry (a genuine earlier push; "A erasure", clean again with a deep stack) or by meeting
``Bt_0 != 0`` ("replace-flag erasure")."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_slotfree_batch import decode_ok, forward, sample  # noqa: E402
from collections import Counter  # noqa: E402

from vqcc.dqi_slotfree_model import Dirty, SlotFreeOptions, bm_forward  # noqa: E402


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    f = Field(Params())
    rng = np.random.default_rng(2026)
    for w in range(6):
        probs = np.zeros(36)
        probs[w] = 1.0
        S, pos, wt = sample(f, rng, probs, count)
        out = []
        for o in (SlotFreeOptions(), SlotFreeOptions(dbits=None)):
            res = forward(f, S, o)
            ok = decode_ok(f, res["lam"], pos, wt) & ~res["dirty"]
            out.append(f"dbits={o.dbits}: fail {int((~ok).sum())} dirty {int(res['dirty'].sum())}")
        bad = np.flatnonzero(~(decode_ok(f, forward(f, S, SlotFreeOptions())["lam"], pos, wt)
                               & ~forward(f, S, SlotFreeOptions())["dirty"]))
        why = Counter()
        for k in bad.tolist():
            try:
                bm_forward(f, list(S[k]), SlotFreeOptions())
                kind = "wrong decode"
            except Dirty as x:
                kind = str(x).split(": ", 1)[1]
            try:
                bm_forward(f, list(S[k]), SlotFreeOptions(depth=f.p.t - 1))
                kind += " (clean at depth t-1)"
            except Dirty:
                kind += " (dirty at depth t-1)"
            why[kind] += 1
        print(f"w={w} n={count}: " + "; ".join(out) + (f"; 7-bit failures: {dict(why)}" if why else ""),
              flush=True)


if __name__ == "__main__":
    main()
