#!/usr/bin/env python3
"""Check the in-place continuant program (build_continuants) against the exact reference.

    nice -n 10 python scripts/dqi_pmjb_cont_check.py --shots 20000

For verifier-distributed shots: J tape (j_forward cap 1) -> program -> lam, om; checks
lam == sigma (normalised, sigma_0 = 1), om == sigma S mod z^t, decode, exact mirror, dirty.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params, omega  # noqa: E402
from vqcc.dqi_pmj_model import GF, j_forward, sigma_omega_from_tape  # noqa: E402
from vqcc.dqi_pmjb_model import build_continuants, build_continuants2, cost, reverse_ops, run_tape, tape  # noqa: E402
from vqcc.dqi_slotfree_batch import decode_ok, sample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--costs", action="store_true")
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    from dqi_slotfree_rates import weight_probs
    p = Params()
    f = Field(p)
    gf = GF(f)
    P, lam, om, bits = (build_continuants2 if a.v2 else build_continuants)(p.n)
    if a.costs:
        st, peak, at = cost(P)
        for k, c in st.items():
            if c.toffoli:
                print(f"| {k} | prod {c.products:,} | ctrl {c.ctrl_products:,} | inv {c.inverses} | "
                      f"zt {c.zero_tests} | csw {c.cswaps:,} | T {c.toffoli:,} |")
        print("continuants per direction", sum(c.toffoli for c in st.values()), "T; peak Q", peak, "at", at)
    rng = np.random.default_rng(a.seed)
    S, pos, w = sample(f, rng, weight_probs(p), a.shots)
    W, _ = j_forward(gf, S, 1)
    W2, ex = run_tape(gf, P, W)
    L = np.stack([ex.R[r] for r in lam], axis=1)
    O = np.stack([ex.R[r] for r in om], axis=1)
    dirty = ex.dirty.copy()
    ok_dec = decode_ok(f, L, pos, w) & (L[:, 0] == 1)
    bad_s = bad_o = 0
    shown = 0
    t = p.n // 2
    ref_ok = np.zeros(a.shots, dtype=bool)
    for i in range(a.shots):
        sg, _ = sigma_omega_from_tape(gf, W[i].tolist(), 1)
        if sg[0]:
            i0 = f.inv(sg[0])
            sg = [f.mul(i0, x) for x in sg]
        ref_ok[i] = bool(decode_ok(f, np.array([sg]), pos[i:i + 1], w[i:i + 1])[0])
        es = L[i].tolist() != sg
        eo = O[i].tolist() != omega(f, L[i].tolist(), S[i].tolist())[:t]
        bad_s += es
        bad_o += eo
        if (es or eo) and shown < a.show and ref_ok[i]:
            shown += 1
            print("w", w[i], "zero pivots", [j for j in range(t) if W[i, 2 * j] == 0][:8])
            print("  ref", sg[:8], "\n  got", L[i].tolist()[:8])
    ex.run(P, reverse_ops(P.ops))
    back = np.stack([ex.R[tape(i)] for i in range(p.n)], axis=1)
    rt = np.all(back == W, axis=1) & ~ex.dirty
    left = sorted(k for k in ex.R if not k.startswith("T"))
    print(dict(shots=a.shots, sigma_bad=int(bad_s), omega_bad=int(bad_o),
               decode_fail=int((~ok_dec).sum()), ref_decode_fail=int((~ref_ok).sum()),
               dirty_fwd=int(dirty.sum()), roundtrip_fail=int((~rt).sum()), leftover=left[:5]))


if __name__ == "__main__":
    main()
