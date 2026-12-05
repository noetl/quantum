#!/usr/bin/env python3
"""Failure rate of the complete pmjb decoder model (J-stage + continuant op programs, the
programs the circuit emits) on verifier-distributed shots (dqi round 5).

    nice -n 10 python scripts/dqi_pmjb_decoder_rates.py --shots 1000000 --procs 8 \
        --json ~/scratch/vqcc-runs/dqi4/pmjb-decoder-rates.json

Per shot: dirty (a free / MBU check of the executor fails: a value error in the circuit), or
clean with Lambda != the true locator (wrong decode), split by cause: the cap-1 J reference
itself fails (inherent), the J stage grew twice (cap 1 per shot), continuant failure.  Omega is
checked against sigma*S mod z^t on a subsample.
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

from vqcc.dqi_decoder_model import Field, Params, omega  # noqa: E402
from vqcc.dqi_pmj_model import GF, j_forward, sigma_batch_regular, sigma_omega_from_tape  # noqa: E402
from vqcc.dqi_pmjb_model import Exec, build_continuants2, build_j_stage, tape  # noqa: E402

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


def work(task):
    from vqcc.dqi_slotfree_batch import decode_ok, sample
    seed, count, sub = task
    g = _G
    f, gf, p = g["f"], g["gf"], g["p"]
    rng = np.random.default_rng(seed)
    S, pos, w = sample(f, rng, g["probs"], count)
    ex = Exec(gf, count)
    for i in range(p.n):
        ex.word(tape(i), S[:, i])
    ex.run(g["PJ"])
    grow = np.stack([ex.R[x] for x in g["info"]["G"]], axis=1).sum(axis=1)
    Wj = np.stack([ex.R[tape(i)] for i in range(p.n)], axis=1)
    dirty_j = ex.dirty.copy()
    ex.run(g["PC"])
    L = np.stack([ex.R[r] for r in g["lam"]], axis=1)
    O = np.stack([ex.R[r] for r in g["om"]], axis=1)
    dirty = ex.dirty.copy()
    ok = decode_ok(f, L, pos, w) & (L[:, 0] == 1) & ~dirty
    ref, _ = j_forward(gf, S, 1)
    rok = ref_ok(f, gf, ref, pos, w)
    jmatch = np.all(Wj == ref, axis=1)
    om_bad = 0
    for i in range(min(sub, count)):
        if ok[i] and O[i].tolist() != omega(f, L[i].tolist(), S[i].tolist())[:p.t]:
            om_bad += 1
    fail = ~ok
    cases = []
    for i in np.flatnonzero(fail).tolist():
        k = int(w[i])
        zp = [j for j in range(p.n // 2) if ref[i, 2 * j] == 0 and j < k]
        cause = ("inherent" if not rok[i] else "grow2" if grow[i] >= 2 else
                 "j_mismatch" if not jmatch[i] else "continuants")
        cases.append(dict(cause=cause, w=k, dirty=bool(dirty[i]), zero_pivots=zp, seed=seed, row=i))
    out = dict(cases=cases, shots=count, fail=int(fail.sum()), dirty=int(dirty.sum()), dirty_j=int(dirty_j.sum()),
               wrong=int((fail & ~dirty).sum()), inherent=int((fail & ~rok).sum()),
               grow2=int((fail & (grow >= 2)).sum()), grow1=int((grow == 1).sum()),
               j_mismatch_fail=int((fail & ~jmatch & rok).sum()),
               cont_fail=int((fail & jmatch & rok).sum()), omega_checked=min(sub, count),
               omega_bad=om_bad, fail_weights=np.bincount(w[fail], minlength=36).tolist())
    return out


def merge(a, b):
    if a is None:
        return b
    for k, v in b.items():
        if k == "cases":
            a[k] += v
            continue
        a[k] = [x + y for x, y in zip(a[k], v)] if isinstance(v, list) else a[k] + v
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100000)
    ap.add_argument("--chunk", type=int, default=2500)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--sub", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    from dqi_slotfree_rates import weight_probs
    probs = weight_probs(Params())
    tasks, left, s = [], a.shots, 0
    while left > 0:
        c = min(a.chunk, left)
        tasks.append((a.seed * 1000 + s, c, a.sub))
        left -= c
        s += 1
    t0 = time.time()
    tot = None
    with mp.Pool(a.procs, initializer=init, initargs=(a.m, probs)) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks)):
            tot = merge(tot, r)
            if (i + 1) % 40 == 0:
                print(f"{i + 1}/{len(tasks)} chunks, fail {tot['fail']}, {time.time() - t0:.0f}s", flush=True)
    tot["seconds"] = round(time.time() - t0, 1)
    tot["rate"] = tot["fail"] / tot["shots"]
    print(json.dumps({k: v for k, v in tot.items() if k not in ("fail_weights", "cases")}, indent=1))
    for c in tot["cases"]:
        print(c)
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
