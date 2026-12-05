#!/usr/bin/env python3
"""In-place cv transform (``cv_program``) vs the exact polynomial algebra (``cv_compute``).

    python scripts/dqi_pmjb_cv_check.py --m 5 --shots 100000

For every chunk base b: the active series at b (per-level J of levels < b/2 on verifier
shots, plus uniform random tapes), X = window J; then C (monic), V = Gamma * p^ from the
op program must equal cv_compute on every non-failing row, and cv followed by its mirror
must restore X with every temporary freed clean.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_pmj_model import GF, j_level, level_decision  # noqa: E402
from vqcc.dqi_pmjb_model import (Exec, Prog, chunk_bases, cv_bits, cv_bits_del, cv_compute,  # noqa: E402
                                 cv_program, j_window, j_window_del, reverse_ops)


def active_at(gf, S, b):
    W = S.copy()
    nxt = np.zeros(W.shape[0], dtype=np.int64)
    for k in range(b // 2):
        d, nxt = level_decision(W, k, nxt, 1)
        j_level(gf, W, k, d, 1)
    return W[:, b:], nxt == b


def build(m, K):
    P = Prog()
    X = [f"X{i}" for i in range(K)]
    for r in X:
        P.alloc(r)
    for i in range(K):
        P.cx(X[i], f"T{i}")
    bits = j_window(P, X, m)
    z0m, z1m = "z0m", "z1m"
    P.alloc(z0m, 1)
    P.alloc(z1m, 1)
    P.zt(z0m, X[2 * m])
    P.zt(z1m, X[2 * m + 1])
    oa, ob = "oa", "ob"
    P.alloc(oa, 1)
    P.alloc(ob, 1)
    P.xb(oa, [bits[m - 1][2]])
    P.xb(ob, [bits[m - 2][2], "!" + z0m])
    pre = len(P.ops)
    cb, dl = cv_bits(P, X, m, oa, ob)
    s0 = len(P.ops)
    Cn, An, iG = cv_program(P, X, m, cb)
    s1 = len(P.ops)
    return P, X, pre, s0, s1, Cn, An, iG, cb, dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--shots", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    from dqi_slotfree_rates import weight_probs
    from vqcc.dqi_slotfree_batch import sample
    p = Params()
    f = Field(p)
    gf = GF(f)
    m, K = args.m, 2 * args.m + 2
    P, X, pre, s0, s1, Cn, An, iG, cb, dl = build(m, K)
    cv_ops = P.ops[s0:s1]
    rng = np.random.default_rng(args.seed)
    bases, _ = chunk_bases(p.n, m)
    tot = dict(rows=0, checked=0, bad_C=0, bad_V=0, mirror_bad=0, dirty=0, flagged=0,
               term=0, oa=0, ob=0, gap_inside=0)
    for kind in ("verifier", "random"):
        if kind == "verifier":
            S, _, _ = sample(f, rng, weight_probs(p), args.shots)
        else:
            S = rng.integers(0, 4096, size=(args.shots, p.n), dtype=np.int64)
        for b in bases:
            Tb, aligned = active_at(gf, S, b)
            ex = Exec(gf, S.shape[0])
            for i in range(K):
                ex.word(f"T{i}", Tb[:, i])
            ex.run(P, P.ops[:s0])
            Xj = np.stack([ex.R[r] for r in X], axis=1)
            C, V, fl = cv_compute(gf, Xj, m)
            ex.run(P, cv_ops)
            gam = gf.inv(ex.R[iG])
            Cg = np.stack([ex.R[r] for r in Cn], axis=1)
            Ag = np.stack([ex.R[r] for r in An], axis=1)
            Vg = np.concatenate([gam[:, None], gf.mul(gam[:, None], Ag)], axis=1)
            grown = fl["oa"] | fl["ob"]
            term = fl["term"]
            normal = ~grown & ~term
            ok_row = aligned & ~fl["bad"]
            cm = np.where(normal[:, None], np.arange(m)[None, :] < m - 1, True)
            badC = np.any((Cg != C[:, 1:]) & cm, axis=1) & ok_row
            vm = np.where(grown[:, None], True, np.arange(m + 2)[None, :] < m + 1) & ~term[:, None]
            badV = np.any((Vg != V) & vm, axis=1) & ok_row
            ex.run(P, reverse_ops(cv_ops))
            Xb = np.stack([ex.R[r] for r in X], axis=1)
            tot["rows"] += S.shape[0]
            tot["checked"] += int(ok_row.sum())
            tot["flagged"] += int((~ok_row).sum())
            tot["bad_C"] += int(badC.sum())
            tot["bad_V"] += int(badV.sum())
            tot["mirror_bad"] += int(np.any(Xb != Xj, axis=1).sum())
            tot["dirty"] += int((ex.dirty & ok_row).sum())
            tot["term"] += int((term & ok_row).sum())
            tot["oa"] += int((fl["oa"] & ok_row).sum())
            tot["ob"] += int((fl["ob"] & ok_row).sum())
            if badC.any() or badV.any():
                i = int(np.flatnonzero(badC | badV)[0])
                print(kind, "b", b, "row", i, "term", term[i], "oa", fl["oa"][i], "ob", fl["ob"][i],
                      "\n X", Xj[i].tolist(), "\n C", C[i].tolist(), "got", Cg[i].tolist(),
                      "\n V", V[i].tolist(), "got", Vg[i].tolist())
    print(tot)


if __name__ == "__main__":
    main()
