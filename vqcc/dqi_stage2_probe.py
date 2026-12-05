"""Stage-2 feasibility probes (pure Python; no circuit).  Design memo: tasks/dqi/README.md, round 4.

Two facts a syndrome-absorbing (low-Q) decoder would rest on, checked on random inputs:

1. High-order evaluator.  With S(x) the full syndrome series and S_lo = S mod x^(2t),
   Lam S = Omega (deg < L), so for m = 2t + k (k >= 0), in characteristic 2,
       Omega'_k := sum_{i >= k+1} Lam_i S_{2t+k-i} = sum_{i <= k} Lam_i S_{2t+k-i}  (the tail),
   and Omega' = Lam * (S_{2t+k})_k is the evaluator of the modified values e_j X_j^(2t).  Hence
       e_j = x^(2t) * x Omega'(x) / (x Lam'(x))   at x = X_j^-1,
   which only reads the LAST L syndromes S_{2t-L..2t-1}: S_0..S_{2t-L-1} are not needed after
   the BM by Omega (only by the uncompute).  In a Chien loop the x^(2t) factor is a constant
   multiplier per coefficient (alpha^-(k+1+2t) instead of alpha^-(k+1)): 0 Toffoli.
2. Backward recurrence.  After BM step r (length L, Lam = Lam^(r), deg Lam = g <= L), the
   discrepancies k in [L, r) are 0: sum_i Lam_i S_{k-i} = 0.  With Lam_g != 0 this predicts the
   OLDEST syndrome:  S_{k-g} = Lam_g^-1 sum_{i<g} Lam_i S_{k-i}, i.e. every S_j with
   j < r - g is a function of newer syndromes and Lam: it can be erased (and is recreated on the
   reverse pass at the same step).  Obstacles measured here: g (the coefficient index to invert)
   is data-dependent, and on a length change the window start r - L moves BACK, so syndromes that
   were dead become needed again.
"""

from __future__ import annotations

import numpy as np

from vqcc.dqi_decoder_model import Field, Params, bm_forward, chien_fast, random_error, syndromes


def omega_high(f: Field, lam: list[int], S: list[int]) -> list[int]:
    """Omega'_k = sum_{i=k+1..t} Lam_i S_{2t+k-i}, k = 0..t-1 (reads S_{t..2t-1} at most)."""

    t, n = f.p.t, f.p.n
    out = []
    for k in range(t):
        acc = 0
        for i in range(k + 1, t + 1):
            if 0 <= n + k - i < n:
                acc ^= f.mul(lam[i], S[n + k - i])
        out.append(acc)
    return out


def decode_high(f: Field, S: list[int]) -> dict[int, int]:
    """Decode with Omega' and the x^(2t)-modified Forney factor (numpy Chien)."""

    p = f.p
    lam = bm_forward(f, S)[0]
    om = omega_high(f, lam, S)
    exp = np.array(f.exp[: p.order], dtype=np.int64)
    log = np.array(f.log, dtype=np.int64)
    j = np.arange(p.m, dtype=np.int64)

    def ev(coeffs, shift, odd_only=False):
        acc = np.zeros(p.m, dtype=np.int64)
        for i, c in enumerate(coeffs):
            if c == 0 or (odd_only and i % 2 == 0):
                continue
            acc ^= exp[(log[c] - (i + shift) * j) % p.order]
        return acc

    v = ev(lam, 0)
    u = ev(lam, 0, odd_only=True)
    w = ev(om, 1 + p.n)
    out = {}
    for jj in np.flatnonzero(v == 0).tolist():
        e = f.mul(int(w[jj]), f.inv(int(u[jj])))
        if e:
            out[jj] = e
    return out


def recurrence_trace(f: Field, S: list[int]):
    """Per BM step: (r, L, g, start = r + 1 - L, every S_j with j < r + 1 - g predicted)."""

    rows = []

    def trace(r, lam, bt, b, L, fl):
        g = max(i for i, c in enumerate(lam) if c) if any(lam) else 0
        ok = True
        inv = f.inv(lam[g])
        for k in range(g, r + 1):
            if k < L:
                continue
            acc = 0
            for i in range(g):
                acc ^= f.mul(lam[i], S[k - i])
            ok &= f.mul(inv, acc) == S[k - g]
        rows.append((r, L, g, r + 1 - L, ok))

    bm_forward(f, S, trace=trace)
    return rows


def run(count: int = 300, seed: int = 1) -> dict:
    f = Field(Params())
    rng = np.random.default_rng(seed)
    weights = rng.integers(20, 36, size=count)
    stats = dict(shots=count, decode_ok=0, recurrence_ok=0, regressions=0, max_regression=0,
                 deficient=0, start_minus_static=[], align={}, align_early={})
    for w in weights.tolist():
        e = random_error(f, rng, w)
        S = syndromes(f, e)
        stats["decode_ok"] += decode_high(f, S) == chien_fast(f, *_lam_om(f, S))
        rows = recurrence_trace(f, S)
        stats["recurrence_ok"] += all(r[4] for r in rows)
        prev = 0
        for r, L, g, start, _ in rows:
            if start < prev:
                stats["regressions"] += 1
                stats["max_regression"] = max(stats["max_regression"], prev - start)
            prev = max(prev, start)
            stats["deficient"] += g < L
            off = L - (r + 2) // 2  # alignment of a progressive erasure vs its static guess
            stats["align"][off] = stats["align"].get(off, 0) + 1
            if r + 1 < 2 * w:  # before convergence
                stats["align_early"][off] = stats["align_early"].get(off, 0) + 1
            stats["start_minus_static"].append(start - max(0, (r + 1) // 2 - 1))
    s = stats.pop("start_minus_static")
    stats["start_minus_static_min"] = int(min(s))
    stats["start_minus_static_max"] = int(max(s))
    for key in ("align", "align_early"):
        stats[key] = dict(sorted(stats[key].items()))
    return stats


def _lam_om(f, S):
    from vqcc.dqi_decoder_model import omega

    lam = bm_forward(f, S)[0]
    return lam, omega(f, lam, S)


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv) > 1 else 300)))
