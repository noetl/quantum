#!/usr/bin/env python3
"""Low-weight check of the 7-bit D register (wraps for <= 3 errors): batch-model failure rates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_slotfree_batch import decode_ok, forward, sample  # noqa: E402
from vqcc.dqi_slotfree_model import SlotFreeOptions  # noqa: E402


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
        print(f"w={w} n={count}: " + "; ".join(out), flush=True)


if __name__ == "__main__":
    main()
