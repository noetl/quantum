#!/usr/bin/env python3
"""Block-Moebius PMJ J stage (``vqcc/dqi_pmjb_model.py``): exactness, failure rate, costs.

    nice -n 10 python scripts/dqi_pmjb_rates.py --m 4 --shots 1000000 --procs 6 \
        --json ~/scratch/vqcc-runs/dqi4/pmjb-m4.json
    python scripts/dqi_pmjb_rates.py --m 4 --costs        # static op counts only

Per shot (verifier distribution: weight k with probability w_k^2, uniform positions and
values): forward program == per-level J tape (``j_forward``, cap 1), no dirty register, the
J tape decodes to the true locator, and the mirrored program restores the syndromes with
every scratch register back at zero.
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

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_pmj_model import GF, j_forward, sigma_batch_regular, sigma_omega_from_tape  # noqa: E402
from vqcc.dqi_pmjb_model import build_j_stage, cost, reverse_ops, run_tape, tape  # noqa: E402

_G = {}


def init(m, probs):
    p = Params()
    f = Field(p)
    gf = GF(f)
    P, info = build_j_stage(gf, p.n, m)
    _G.update(f=f, gf=gf, P=P, rev=reverse_ops(P.ops), info=info, probs=probs, n=p.n)


def decode_ok_tape(f, gf, W, pos, w):
    from vqcc.dqi_slotfree_batch import decode_ok
    sig = sigma_batch_regular(gf, W)
    reg = np.ones(W.shape[0], dtype=bool)
    # rows with any zero pivot in the first 2*w words need the general reference
    for i in range(W.shape[0]):
        k = int(w[i])
        if k and not all(W[i, 2 * j] for j in range(k)):
            reg[i] = False
    for i in np.flatnonzero(~reg).tolist():
        sig[i] = sigma_omega_from_tape(gf, W[i], 1)[0]
    return decode_ok(f, sig, pos, w) & (sig[:, 0] == 1)


def work(task):
    from vqcc.dqi_slotfree_batch import sample
    seed, count, rnd = task
    f, gf, P = _G["f"], _G["gf"], _G["P"]
    rng = np.random.default_rng(seed)
    if rnd:     # arbitrary tapes: uniform random words (round trip / J-tape agreement only)
        S = rng.integers(0, 1 << f.p.degree, size=(count, _G["n"]), dtype=np.int64)
        w = np.zeros(count, dtype=np.int64)
        pos = np.full((count, f.p.t), -1, dtype=np.int64)
    else:
        S, pos, w = sample(f, rng, _G["probs"], count)
    ref, _ = j_forward(gf, S, 1)
    W, ex = run_tape(gf, P, S)
    match = np.all(W == ref, axis=1)
    dirty_f = ex.dirty.copy()
    G = np.stack([ex.R[g] for g in _G["info"]["G"]], axis=1)
    ngrow = G.sum(axis=1)
    ex.run(P, _G["rev"])
    back = np.stack([ex.R[tape(i)] for i in range(_G["n"])], axis=1)
    rt = np.all(back == S, axis=1) & ~ex.dirty
    left = sorted(k for k in ex.R if not k.startswith("T"))
    dec = decode_ok_tape(f, gf, ref, pos, w) if not rnd else np.ones(count, dtype=bool)
    ok = match & ~dirty_f & dec
    flags = {}
    for k, lst in ex.stash.items():
        for fl in lst[:1]:
            for name in ("term", "oa", "ob", "bad"):
                flags[name] = flags.get(name, 0) + int(fl[name].sum())
    out = dict(shots=count, fail=int((~ok).sum()), mismatch=int((~match).sum()),
               dirty_fwd=int(dirty_f.sum()), ref_decode_fail=int((~dec).sum()),
               chunk_only_fail=int((dec & ~(match & ~dirty_f)).sum()),
               roundtrip_fail=int((~rt).sum()), leftover_regs=len(left),
               grow1=int((ngrow == 1).sum()), grow2=int((ngrow >= 2).sum()),
               fail_weights=np.bincount(w[~ok], minlength=36).tolist(), **flags)
    return out


def merge(a, b):
    if a is None:
        return b
    for k, v in b.items():
        if isinstance(v, list):
            a[k] = [x + y for x, y in zip(a[k], v)]
        else:
            a[k] = a.get(k, 0) + v
    return a


def costs(m, cont_t, scan_t):
    p = Params()
    gf = GF(Field(p))
    P, info = build_j_stage(gf, p.n, m)
    st, peak, at = cost(P)
    tot = sum(s.toffoli for s in st.values())
    rows = []
    for k, s in st.items():
        if s.toffoli:
            rows.append(f"| {k} | {s.products:,} | {s.ctrl_products:,} | {s.inverses} | "
                        f"{s.zero_tests} | {s.cswaps:,} | {s.oracle:,} | {s.toffoli:,} |")
    T = 2 * (tot + cont_t) + scan_t
    q = max(peak, 840 + 45 + 2)  # scan peak + live growth bits
    return dict(m=m, bases=info["bases"], tail=info["tail"], ops=len(P.ops), j_dir=tot,
                peak=peak, peak_stage=at, rows=rows, T=T, Q=q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--costs", action="store_true")
    ap.add_argument("--random", action="store_true", help="uniform random tapes")
    ap.add_argument("--json")
    args = ap.parse_args()
    cont_t, scan_t = 85_320 + 80_766, 80 * 4095
    c = costs(args.m, cont_t, scan_t)
    print(f"m={c['m']} bases={c['bases']} tail={c['tail']} ops={c['ops']:,}")
    print("| stage | products | ctrl products | inverses | zero tests | cswaps | cv (est) | Toffoli |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    print("\n".join(c["rows"]))
    print(f"J stage per direction {c['j_dir']:,} T; peak Q {c['peak']} at {c['peak_stage']}")
    for r in (0, 1, 2, 5):
        R = {0: 1.19126, 1: 1.1967, 2: 1.2014, 5: 1.2131}[r]
        s = R * c["Q"] ** 2 * c["T"]
        print(f"projection ({r} fails/102400): Q {c['Q']} T {c['T']:,} score {s:.4e} "
              f"ratio {24_439_466_758_900 / s:.3f}x")
    if args.costs:
        return
    from dqi_slotfree_rates import weight_probs
    probs = None if args.random else weight_probs(Params())
    tasks, left, s = [], args.shots, 0
    while left > 0:
        k = min(args.chunk, left)
        tasks.append((args.seed * 1000 + s, k, args.random))
        left -= k
        s += 1
    t0 = time.time()
    tot = None
    with mp.Pool(args.procs, initializer=init, initargs=(args.m, probs)) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks)):
            tot = merge(tot, r)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(tasks)} {time.time() - t0:.0f}s fail={tot['fail']}", flush=True)
    tot["seconds"] = round(time.time() - t0, 1)
    tot.update({k: c[k] for k in ("m", "j_dir", "peak", "T", "Q")})
    print(json.dumps({k: v for k, v in tot.items() if k != "fail_weights"}, indent=1))
    if args.json:
        pth = Path(os.path.expanduser(args.json))
        pth.parent.mkdir(parents=True, exist_ok=True)
        pth.write_text(json.dumps(tot, indent=1))


if __name__ == "__main__":
    main()
