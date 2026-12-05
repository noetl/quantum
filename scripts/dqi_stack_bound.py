#!/usr/bin/env python3
"""Exact push-stack bound of the slot-free BM (Codex review of round 4): t - 1, and it is tight.

Prints (1) the Codex counterexample's required depth, (2) the maximal-jump construction on the
full instance (first t - 1 syndromes zero: one length jump 0 -> t at round t - 1, then t - 1 push
rounds), (3) exhaustive / random maxima of the required depth on small fields.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.dqi_decoder_model import Field, Params, random_error, syndromes  # noqa: E402
from vqcc.dqi_slotfree_model import (SlotFreeOptions, exact_depth, exact_options,  # noqa: E402
                                     max_jump_error, push_trace, required_depth)
from vqcc.dqi_slotfree_batch import decode_ok, forward  # noqa: E402


def batch_required(f, errs):
    p = f.p
    S = np.array([syndromes(f, e) for e in errs], dtype=np.int64)
    pos = np.full((len(errs), p.t), -1, dtype=np.int64)
    for k, e in enumerate(errs):
        pos[k, :len(e)] = list(e)
    w = np.array([len(e) for e in errs])
    out = {}
    for d in (exact_depth(p.t) - 1, exact_depth(p.t)):
        if d < 1:
            continue
        o = SlotFreeOptions(depth=d, dslack=None, sslack=None, dbits=None)
        res = forward(f, S, o)
        ok = decode_ok(f, res["lam"], pos, w) & ~res["dirty"]
        out[d] = int((~ok).sum())
    return out


def main():
    f = Field(Params())
    e = {0: 1, 585: 1198, 1170: 1, 1755: 937}
    S = syndromes(f, e)
    print("codex counterexample: pushes (round, alpha!=0):", push_trace(f, S),
          "required depth", required_depth(f, S), flush=True)
    rng = np.random.default_rng(1)
    for k in range(5):
        pos = sorted(rng.choice(f.p.m, size=f.p.t, replace=False).tolist())
        e = max_jump_error(f, pos)
        S = syndromes(f, e)
        tr = push_trace(f, S)
        print(f"max jump #{k}: S[:t-1] zero {not any(S[:f.p.t - 1])}, pushes {len(tr)}, "
              f"first push alpha!=0 {tr[0][1] if tr else None}, required depth "
              f"{required_depth(f, S)} (t-1 = {f.p.t - 1})", flush=True)
    for (m, n, d) in ((7, 4, 3), (15, 6, 4)):
        g = Field(Params(m=m, n=n, degree=d))
        errs = []
        for w in range(g.p.t + 1):
            for ps in itertools.combinations(range(m), w):
                for vs in itertools.product(range(1, 1 << d), repeat=w):
                    errs.append(dict(zip(ps, vs)))
        print(f"exhaustive m={m} n={n}: {len(errs)} inputs, failures by depth "
              f"{batch_required(g, errs)} (t-1 = {g.p.t - 1})", flush=True)
    for (m, n, d, cnt) in ((31, 8, 5, 200000), (63, 10, 6, 100000)):
        g = Field(Params(m=m, n=n, degree=d))
        errs = [random_error(g, rng, g.p.t) for _ in range(cnt)]
        errs += [max_jump_error(g, sorted(rng.choice(m, size=g.p.t, replace=False).tolist()))
                 for _ in range(200)]
        print(f"random+max-jump m={m} n={n}: failures by depth {batch_required(g, errs)} "
              f"(t-1 = {g.p.t - 1})", flush=True)


if __name__ == "__main__":
    main()
