#!/usr/bin/env python3
"""Failure rates of the complete pmjb decoder model (J-stage + continuant op programs, exactly
the programs the circuit emits) on verifier-distributed shots (dqi round 5).

    nice -n 10 python scripts/dqi_pmjb_decoder_rates.py --shots 1000000 --procs 8 \
        --seeds 20261204,20261205 --json ~/scratch/vqcc-runs/dqi4/pmjb-decoder-rates.json

Every shot is classified the way the verifier would see the circuit (the circuit equals the
model shot by shot: tests/test_dqi_pmjb.py, scripts/dqi_pmjb_full_check.py):

* ``dirty``: an erasure / release check of the executor fails -> the circuit leaves a register
  nonzero: a VALUE error (the verifier then never counts a phase error for the shot);
* ``ok``: model-clean, Lambda == the true locator (Lambda_0 = 1, roots at the error positions,
  degree == weight), Omega == Lambda * S mod z^t, and the Forney value decoded at every error
  position == the true value.  All three are checked on EVERY model-clean row (vectorised);
  then the decoded error is the true one and the circuit's phase is right for every mask;
* ``wrong``: model-clean but not ok: the circuit applies the phase of the error Chien/Forney
  decode from (Lambda, Omega) (``chien_fast``).  It is a verifier PHASE error only when
  parity(dec & M) != parity(e & M) for the shot's mask M (uniform 12-bit words, as the
  verifier draws them): probability exactly 1/2 for dec != e.  The script draws M per wrong row
  (own stream, seeded by (seed, chunk, row)) and counts the classified phase errors, and also
  reports the expectation 1/2 x wrong.

Reported per seed and pooled: decoder failures (dirty + wrong: a conservative, mask-free
failure rate), value errors (dirty), classified phase errors (sampled) and the expected
verifier errors per 102,400-shot run (value + phase/2), with exact (Clopper-Pearson) 95%
intervals.  Causes: the cap-1 J reference itself fails (inherent), the J stage grew twice
(cap 1 per shot), another J-stage mismatch, continuant failure.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params, chien_fast  # noqa: E402
from vqcc.dqi_pmj_model import GF, j_forward, sigma_batch_regular, sigma_omega_from_tape  # noqa: E402
from vqcc.dqi_pmjb_model import Exec, build_continuants2, build_j_stage, tape  # noqa: E402

RUN_SHOTS = 102_400
_G: dict = {}


def init(m, probs):
    p = Params()
    f = Field(p)
    gf = GF(f)
    PJ, info = build_j_stage(gf, p.n, m)
    PC, lam, om, _ = build_continuants2(p.n)
    _G.update(p=p, f=f, gf=gf, PJ=PJ, info=info, PC=PC, lam=lam, om=om, probs=probs)


def ref_ok(f, gf, W, pos, w):
    from vqcc.dqi_slotfree_batch import decode_ok
    sig = sigma_batch_regular(gf, W)
    for i in range(W.shape[0]):
        k = int(w[i])
        if k and not all(W[i, 2 * j] for j in range(k)):
            sig[i] = sigma_omega_from_tape(gf, W[i], 1)[0]
    return decode_ok(f, sig, pos, w) & (sig[:, 0] == 1)


def omega_ok(tb, L, O, S, t):
    """Omega == Lambda * S mod z^t (``vqcc.dqi_decoder_model.omega``), every row."""
    ref = np.zeros_like(O)
    for k in range(t):
        acc = np.zeros(L.shape[0], dtype=np.int64)
        for i in range(k + 1):
            acc ^= tb.mul(L[:, i], S[:, k - i])
        ref[:, k] = acc
    return np.all(ref == O, axis=1)


def values_ok(tb, L, O, pos, val):
    """The Forney value ``chien_fast`` decodes at each true position == the true value."""
    order = tb.order
    N, T = pos.shape
    ok = np.ones(N, dtype=bool)
    for k in range(T):
        j = pos[:, k]
        live = j >= 0
        jj = np.where(live, j, 0)
        u = np.zeros(N, dtype=np.int64)
        for i in range(1, L.shape[1], 2):
            c = L[:, i]
            u ^= np.where(c != 0, tb.exp[(tb.log[c] - i * jj) % order], 0)
        w = np.zeros(N, dtype=np.int64)
        for i in range(O.shape[1]):
            c = O[:, i]
            w ^= np.where(c != 0, tb.exp[(tb.log[c] - (i + 1) * jj) % order], 0)
        ok &= ~live | ((u != 0) & (tb.mul(w, tb.inv(u)) == val[:, k]))
    return ok


def phase(pos_vals: dict, M) -> bool:
    return bool(sum(bin(v & int(M[j])).count("1") for j, v in pos_vals.items()) & 1)


def work(task):
    from vqcc.dqi_slotfree_batch import Tables, decode_ok, sample
    seed, chunk, count = task
    g = _G
    f, gf, p = g["f"], g["gf"], g["p"]
    tb = Tables(f)
    cseed = seed * 1000 + chunk
    S, pos, w, val = sample(f, np.random.default_rng(cseed), g["probs"], count, with_values=True)
    ex = Exec(gf, count)
    for i in range(p.n):
        ex.word(tape(i), S[:, i])
    ex.run(g["PJ"])
    grow = np.stack([ex.R[x] for x in g["info"]["G"]], axis=1).sum(axis=1)
    Wj = np.stack([ex.R[tape(i)] for i in range(p.n)], axis=1)
    ex.run(g["PC"])
    L = np.stack([ex.R[r] for r in g["lam"]], axis=1)
    O = np.stack([ex.R[r] for r in g["om"]], axis=1)
    dirty = ex.dirty.copy()
    lam_ok = decode_ok(f, L, pos, w) & (L[:, 0] == 1)
    om_ok = omega_ok(tb, L, O, S, p.t)
    v_ok = values_ok(tb, L, O, pos, val)
    ok = ~dirty & lam_ok & om_ok & v_ok
    wrong = ~dirty & ~ok
    ref, _ = j_forward(gf, S, 1)
    rok = ref_ok(f, gf, ref, pos, w)
    jmatch = np.all(Wj == ref, axis=1)
    cases, phase_err = [], 0
    for i in np.flatnonzero(~ok).tolist():
        k = int(w[i])
        zp = [j for j in range(p.t) if ref[i, 2 * j] == 0 and j < k]
        cause = ("inherent" if not rok[i] else "grow2" if grow[i] >= 2 else
                 "j_mismatch" if not jmatch[i] else "continuants")
        c = dict(cause=cause, w=k, dirty=bool(dirty[i]), zero_pivots=zp, seed=cseed, row=i,
                 lam_ok=bool(lam_ok[i]), omega_ok=bool(om_ok[i]), values_ok=bool(v_ok[i]))
        if wrong[i]:
            e = {int(pos[i, q]): int(val[i, q]) for q in range(k)}
            dec = chien_fast(f, L[i].tolist(), O[i].tolist())
            M = np.random.default_rng([seed, chunk, i]).integers(0, 1 << p.degree, size=p.m)
            c["dec_equals_error"] = dec == e
            c["phase_error"] = phase(dec, M) != phase(e, M)
            phase_err += c["phase_error"]
        cases.append(c)
    return dict(shots=count, dirty=int(dirty.sum()), wrong=int(wrong.sum()),
                phase_err=int(phase_err), lam_bad=int((~dirty & ~lam_ok).sum()),
                omega_bad=int((~dirty & lam_ok & ~om_ok).sum()),
                values_bad=int((~dirty & lam_ok & om_ok & ~v_ok).sum()),
                clean_checked=int((~dirty).sum()), grow1=int((grow == 1).sum()),
                grow2=int((grow >= 2).sum()), cases=cases)


def merge(a, b):
    if a is None:
        return b
    for k, v in b.items():
        a[k] = a[k] + v
    return a


def _binom_cdf(k, n, q):
    if q <= 0:
        return 1.0
    if q >= 1:
        return 0.0 if k < n else 1.0
    lq, l1q = math.log(q), math.log1p(-q)
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        + i * lq + (n - i) * l1q) for i in range(k + 1))


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided (1 - alpha) interval for a binomial rate k / n (bisection)."""

    def solve(fn, target):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if fn(mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lo = 0.0 if k == 0 else solve(lambda q: _binom_cdf(k - 1, n, q), 1 - alpha / 2)
    hi = 1.0 if k == n else solve(lambda q: _binom_cdf(k, n, q), alpha / 2)
    return lo, hi


def summary(r):
    n = r["shots"]
    out = dict(shots=n)
    for name, k in (("decoder_fail", r["dirty"] + r["wrong"]), ("value", r["dirty"]),
                    ("wrong", r["wrong"]), ("phase_classified", r["phase_err"])):
        lo, hi = clopper_pearson(k, n)
        out[name] = dict(count=k, rate=k / n, ci95=[lo, hi])
    # expected verifier errors per official run: value + phase, phase = wrong / 2 exactly
    lo_v, hi_v = out["value"]["ci95"]
    lo_w, hi_w = out["wrong"]["ci95"]
    out["expected_per_run"] = dict(
        value=r["dirty"] / n * RUN_SHOTS, phase=r["wrong"] / 2 / n * RUN_SHOTS,
        total=(r["dirty"] + r["wrong"] / 2) / n * RUN_SHOTS,
        total_ci95_conservative=[(lo_v + lo_w / 2) * RUN_SHOTS, (hi_v + hi_w / 2) * RUN_SHOTS])
    out["decoder_fail_per_run"] = (r["dirty"] + r["wrong"]) / n * RUN_SHOTS
    out["checks"] = {k: r[k] for k in ("clean_checked", "lam_bad", "omega_bad", "values_bad",
                                       "grow1", "grow2")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100000, help="shots per seed")
    ap.add_argument("--chunk", type=int, default=2500)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--seeds", default="20261204", help="comma-separated seeds")
    ap.add_argument("--json")
    a = ap.parse_args()
    from dqi_slotfree_rates import weight_probs
    probs = weight_probs(Params())
    seeds = [int(s) for s in a.seeds.split(",")]
    tasks = []
    for seed in seeds:
        left, s = a.shots, 0
        while left > 0:
            c = min(a.chunk, left)
            tasks.append((seed, s, c))
            left -= c
            s += 1
    t0 = time.time()
    per = {s: None for s in seeds}
    with mp.Pool(a.procs, initializer=init, initargs=(a.m, probs)) as pool:
        for i, (task, r) in enumerate(zip(tasks, pool.imap(work, tasks))):
            per[task[0]] = merge(per[task[0]], r)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(tasks)} chunks, {time.time() - t0:.0f}s", flush=True)
    pooled = None
    for s in seeds:
        pooled = merge(pooled, dict(per[s], cases=list(per[s]["cases"])))
    res = dict(m=a.m, seeds=seeds, seconds=round(time.time() - t0, 1),
               per_seed={str(s): summary(per[s]) for s in seeds}, pooled=summary(pooled),
               cases=pooled["cases"])
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=1))
    for c in res["cases"]:
        print(c)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
