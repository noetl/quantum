#!/usr/bin/env python3
"""gu6: the chained Gu-style decoder (``DqiParams(decoder="gu")``, vqcc/dqi_gu_circuit.py) measured
and checked end to end.  Needs kickmix (MS-A2); weights from the official verifier when
VQCC_DATA_DIR is set (loaded at run time, never stored), else uniform over 0..35.

    python scripts/dqi_gu6_check.py build [--audit] [--out X.kmb]       # Q, T, boundaries, sha256
    python scripts/dqi_gu6_check.py cuts --shots 2048 --workers 4        # per block (cut builds)
    python scripts/dqi_gu6_check.py e2e --shots 102400 --batch 1024 --workers 6 --seed 6

* ``cuts``: the build is cut at every block boundary (``stop_after``); per cut the cumulative
  Toffoli count and qubit peak (so per-block T = difference, phase peak = the cut's peak), and a
  simulation of the cut on verifier-distributed shots (masks E = 0, so no phase is expected
  anywhere): every live register (Lam / sigma^ / Lam_0 in word 0, Bt, Dreg, BM stack, S, the
  rings, Y, the Euclid stack, delta) must equal the classical prototype's value at that point
  (``vqcc.dqi_gu_proto2`` / ``vqcc.dqi_slotfree_batch``) on every prototype-good shot, every
  other qubit |0>, no phase.  This is where "sqrt form undone", "Dreg untouched from the pad to
  the pad reverse" and "transients freed" are checked on data.
* ``e2e``: the FULL circuit on ALL shots (no prototype filter) with the verifier's contract:
  S restored, every other qubit |0> (value error), else phase == (-1)^sum popcount(e_j & M_j)
  under uniform random masks (phase error).  Every failing shot is classified with the
  prototype's failure classes (``vqcc.dqi_gu_proto2.FAIL_CLASSES``).  Negative controls:
  ``--negative-control`` scores the phase against independent masks (phase side live);
  ``--s-corrupt`` flips one syndrome bit per shot before the run (value side live).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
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

import kickmix as km  # noqa: E402

from vqcc.dqi_circuit import DqiParams, _Builder  # noqa: E402
from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_gu_gates import RING, _bits, _ints, ring_inputs  # noqa: E402

CUTS = ("alloc", "bm_forward", "normalize", "pad", "evaluator", "seed", "euclid", "finalize", "scan",
        "finalize_rev", "euclid_rev", "seed_rev", "euclid_free", "evaluator_rev", "pad_rev",
        "normalize_rev", "bm_reverse", "final")
MODEL_T = {"bm_forward": 146_372, "normalize": 1_536, "pad": 2_100, "evaluator": 15_246, "seed": 0,
           "euclid": None, "finalize": 7_038, "scan": 92_575, "finalize_rev": 7_752,
           "euclid_rev": None, "seed_rev": 0, "euclid_free": 0, "evaluator_rev": 15_246,
           "pad_rev": 2_100, "normalize_rev": 1_536, "bm_reverse": None, "alloc": 0, "final": 0}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def probs_or_uniform():
    if os.environ.get("VQCC_DATA_DIR"):
        from dqi_slotfree_rates import weight_probs
        return weight_probs(Params()), "verifier"
    p = np.ones(Params().t + 1)
    return p / p.sum(), "uniform"


def model_T() -> dict:
    from vqcc.dqi_gu_model import (GuOptions, Gu2Options, bm_forward, bm_reverse, euclid2_rounds)
    o = Gu2Options()
    g1 = GuOptions(bm=o.bm, bm_rev_trick=o.bm_rev_trick, bm_rev_carry=o.bm_rev_carry)
    out = dict(MODEL_T)
    out["euclid"] = euclid2_rounds(o)
    out["euclid_rev"] = euclid2_rounds(o, True)
    out["bm_reverse"] = bm_reverse(g1)
    assert out["bm_forward"] == bm_forward(g1)
    return out


def gu_builder(stop_after=None, audit=False) -> _Builder:
    bl = _Builder(DqiParams(decoder="gu"), None, stop_after)
    bl.gu_audit = audit
    return bl


# ------------------------------------------------------------------------------- prototype

def proto(n: int, seed: int, probs, full: bool = True) -> dict:
    """Every intermediate value of the classical prototype for ``n`` sampled shots (all shots,
    unfiltered), the per-shot failure classes and the ``good`` mask (no class).  ``full=False``:
    only the samples and the classes (e2e)."""

    from vqcc.dqi_gu_proto import GF, highest, polymul_trunc, series_div
    from vqcc.dqi_gu_proto2 import FAIL_CLASSES, Euclid2Options, euclid2, pad, pad_polys, run
    from vqcc.dqi_slotfree_batch import forward, sample
    from vqcc.dqi_slotfree_model import SlotFreeOptions

    f = Field(Params())
    g = GF(f)
    rng = np.random.default_rng(seed)
    S, pos, w, val = sample(f, rng, probs, n, with_values=True)
    fails = run(f, S, pos, w, val, root_check=0)
    good = ~np.any([fails[k] for k in FAIL_CLASSES], axis=0)
    res = forward(f, S, SlotFreeOptions())
    if not full:
        return dict(S=S, pos=pos, w=w, val=val, fails=fails, good=good, lam0=res["lam"][:, 0])
    lam = res["lam"]
    lam0 = lam[:, 0]
    sig = g.mul(lam, g.inv(np.where(lam0 != 0, lam0, 1))[:, None])
    sh, _ = pad(g, sig, highest(sig), pad_polys(g))
    Wd = polymul_trunc(g, sh, S, 70)
    E, O = g.sqrt(sh[:, 0::2]), g.sqrt(sh[:, 1::2])
    snap: list = []
    eu = euclid2(g, E, O, Euclid2Options(), snap=snap)
    B = g.mul(eu["lam"][:, None], eu["vf"][:, :19])
    A = series_div(g, polymul_trunc(g, B, O, 19), E, 19)
    return dict(S=S, pos=pos, w=w, val=val, fails=fails, good=good, lam=lam, bt=res["bt"],
                dreg=res["dreg"], stack=res["stack"], sig=sig, sh=sh, Wd=Wd, snap0=snap[0],
                snapN=snap[-1], B=B, A=A, c=eu["c"], lam0=lam0)


def expected(cut: str, P: dict, ch) -> dict:
    """Logical name -> per-shot value of every live register at the end of ``cut``."""

    N = len(P["S"])
    Z = np.zeros(N, np.int64)
    W = 36
    lam_init = [np.full(N, 1)] + [Z] * (W - 1)
    bt_init = [Z, np.full(N, 1)] + [Z] * (W - 2)
    st = dict(lam=lam_init, bt=bt_init, dreg=np.full(N, 64), stack=Z, S=list(P["S"].T))
    bm_end = dict(lam=list(P["lam"].T), bt=list(P["bt"].T), dreg=P["dreg"], stack=P["stack"][:, 0],
                  S=list(P["S"].T))
    normed = dict(bm_end, lam=[P["lam0"]] + list(P["sig"][:, 1:].T))
    padded = dict(bm_end, lam=[P["lam0"]] + list(P["sh"][:, 1:].T))
    evald = dict(padded, S=list(P["Wd"][:, :35].T) + [Z] * 35)

    def rings(snap, r):
        v, _ = ring_inputs(snap, r, RING)
        return v

    def eu_state(snap, r):
        v = rings(snap, r)
        e = dict(evald, S=list(P["Wd"][:, :35].T) + [None] * 35)
        e["rings"] = [v[f"r1_{s}"] for s in range(RING)] + [v[f"r2_{s}"] for s in range(RING)]
        e["eustack"], e["delta"] = v["stack"], v["delta"]
        return e

    seeded = eu_state(P["snap0"], 0)
    eu_end = eu_state(P["snapN"], 35)
    fin = dict(eu_end)
    r1 = [Z] * RING
    for e_ in range(19):
        r1[(35 - 1 - e_) % RING] = P["B"][:, e_]
    r2 = [P["c"]] + [P["A"][:, i] for i in range(RING - 1)]
    fin["rings"], fin["Y"] = r1 + r2, P["A"][:, RING - 1]
    after_seed_rev = dict(evald)
    after_seed_rev.update(rings=[Z] * (2 * RING), eustack=Z, delta=Z)
    table = {"alloc": st, "bm_forward": bm_end, "normalize": normed, "pad": padded,
             "evaluator": evald, "seed": seeded, "euclid": eu_end, "finalize": fin, "scan": fin,
             "finalize_rev": eu_end, "euclid_rev": seeded, "seed_rev": after_seed_rev,
             "euclid_free": evald, "evaluator_rev": padded, "pad_rev": normed,
             "normalize_rev": bm_end, "bm_reverse": st, "final": dict(st, lam=[Z] * W, bt=[Z] * W, dreg=Z)}
    return table[cut]


def registers(ch, bl) -> dict:
    """Logical name -> km register of the live map."""

    r = ch.regs
    out = {f"S{i}": bl.S[i] for i in range(70)}
    out.update({f"lam{i}": w for i, w in enumerate(r["lam"])})
    out.update({f"bt{i}": w for i, w in enumerate(r["bt"])})
    out["dreg"] = r["dreg"]
    out["stack"] = r["bmstack"][0]
    if "X" in r:
        for s in range(RING):
            out[f"r1_{s}"] = ch.ring1[s]
            out[f"r2_{s}"] = ch.ring2[s]
        if "Y" in r:
            out["Y"] = r["Y"][0]
        out["eustack"] = r["eustack"][0]
        out["delta"] = r["delta"]
    return out


def flatten(exp: dict) -> dict:
    out = {}
    for k, v in exp.items():
        if k in ("lam", "bt", "S"):
            for i, x in enumerate(v):
                if x is not None:
                    out[f"{k}{i}"] = x
        elif k == "rings":
            for s in range(RING):
                out[f"r1_{s}"] = v[s]
                out[f"r2_{s}"] = v[RING + s]
        else:
            out[k] = v
    return out


def run_cut(cut: str, P: dict | None, seed: int, audit: bool) -> dict:
    t0 = time.time()
    bl = gu_builder(cut, audit)
    c = bl.build()
    ch = bl.gu
    res = dict(cut=cut, T=int(c.operation_statistics().num_toffoli_like), Q=int(c.num_qubits),
               allocated=ch.boundaries[-1][1], build_s=round(time.time() - t0, 1))
    if P is None:
        return res
    regs = registers(ch, bl)
    exp = flatten(expected(cut, P, ch))
    N = len(P["S"])
    sim = km.Simulator(batch_size=N, seed=seed, debug_print=False)
    sim.use_same_registers_as(c)
    for i in range(70):
        sim.write_across_shots(bl.S[i], _bits(P["S"][:, i]))
    sim.do(c)
    good = P["good"]
    wrong = np.zeros(N, bool)
    bad_regs: dict = {}
    for name, v in exp.items():
        if name not in regs:
            if cut not in ("final",):
                raise KeyError(f"{cut}: {name} not live")
            continue
        got = _ints(np.asarray(sim.read_across_shots(regs[name])))
        m = got != (np.asarray(v) & ((1 << len(regs[name])) - 1))
        if (m & good).any():
            bad_regs[name] = int((m & good).sum())
        wrong |= m
    live = {q for reg in regs.values() for q in reg}
    anc = km.array([km.q(k) for k in range(c.num_qubits) if km.q(k) not in live])
    dirty = np.asarray(sim.read_across_shots(anc)).any(axis=0) if len(anc) else np.zeros(N, bool)
    phase = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    res.update(shots=N, good=int(good.sum()), wrong_good=int((wrong & good).sum()),
               dirty_good=int((dirty & good).sum()), phase_good=int((phase & good).sum()),
               wrong_all=int(wrong.sum()), dirty_all=int(dirty.sum()), phase_all=int(phase.sum()),
               bad_regs=bad_regs, total_s=round(time.time() - t0, 1))
    return res


# ------------------------------------------------------------------------------- e2e

_E2E: dict = {}


def e2e_batch(task):
    start, stop, seed, negative, s_corrupt = task
    c, S_regs, E_regs = _E2E["c"], _E2E["S"], _E2E["E"]
    P = _E2E["P"]
    N = stop - start
    rng = np.random.default_rng([seed, start])
    M = rng.integers(0, 4096, size=(N, 4095))
    pos, val = P["pos"][start:stop], P["val"][start:stop]
    Mref = M if not negative else np.random.default_rng([seed, start, 1]).integers(0, 4096, size=M.shape)
    ref = np.zeros(N, bool)
    for s in range(N):
        live = pos[s] >= 0
        ref[s] = sum(bin(int(v) & int(Mref[s, int(p_)])).count("1") for p_, v in zip(pos[s][live], val[s][live])) & 1
    sim = km.Simulator(batch_size=N, seed=seed * 1_000_003 + start, debug_print=False,
                       counting_operations=True)
    sim.use_same_registers_as(c)
    Sb = P["S"][start:stop]
    if s_corrupt:
        # value-side negative control (review P3-4): one random syndrome word gets one flipped
        # bit, so the input breaks the promise; the restore check is against the WRITTEN S, so
        # a failure here is the decoder leaving junk / a dirty S, not the corruption itself
        Sb = Sb.copy()
        crng = np.random.default_rng([seed, start, 2])
        Sb[np.arange(N), crng.integers(0, Sb.shape[1], size=N)] ^= 1 << crng.integers(0, 12, size=N)
    for i, reg in enumerate(S_regs):
        sim.write_across_shots(reg, _bits(Sb[:, i]))
    for j, reg in enumerate(E_regs):
        sim.write_across_shots(reg, _bits(M[:, j]))
    sim.do(c)
    sdiff = np.zeros(N, bool)
    for i, reg in enumerate(S_regs):
        sdiff |= _ints(np.asarray(sim.read_across_shots(reg))) != Sb[:, i]
    junk = np.asarray(sim.read_across_shots(_E2E["anc"])).any(axis=0)
    val_err = sdiff | junk
    phase = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    ph_err = (phase ^ ref) & ~val_err
    tof = int(sim.operation_statistics().num_toffoli_like)
    return start, val_err, ph_err, sdiff, tof


def e2e(args) -> dict:
    from vqcc.dqi_gu_proto2 import FAIL_CLASSES
    probs, wsrc = probs_or_uniform()
    t0 = time.time()
    log(f"e2e: prototype on {args.shots} shots ({wsrc} weights) ...")
    P = proto(args.shots, args.seed, probs, full=False)
    log(f"e2e: build ... ({time.time() - t0:.0f}s)")
    bl = gu_builder()
    c = bl.build()
    S_set = {q for r in bl.S for q in r}
    _E2E.update(c=c, S=list(bl.S), E=list(bl.E), P=P,
                anc=km.array([km.q(k) for k in range(c.num_qubits) if km.q(k) not in S_set]))
    tb = time.time() - t0
    log(f"e2e: built Q {c.num_qubits} T {c.operation_statistics().num_toffoli_like} ({tb:.0f}s); simulating ...")
    tasks = [(s, min(s + args.batch, args.shots), args.seed, args.negative_control, args.s_corrupt)
             for s in range(0, args.shots, args.batch)]
    N = args.shots
    val_err = np.zeros(N, bool)
    ph_err = np.zeros(N, bool)
    sdiff = np.zeros(N, bool)
    tof = 0
    ctx = mp.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for k, (start, v, p_, sd, t) in enumerate(pool.map(e2e_batch, tasks)):
            stop = start + len(v)
            val_err[start:stop], ph_err[start:stop], sdiff[start:stop] = v, p_, sd
            tof += t
            if k % 10 == 0:
                log(f"  batch {k + 1}/{len(tasks)}: value {int(val_err.sum())} phase {int(ph_err.sum())} "
                    f"({time.time() - t0:.0f}s)")
    fails = P["fails"]
    pred = np.any([fails[k] for k in FAIL_CLASSES], axis=0)
    fail = val_err | ph_err
    classes = {k: dict(shots=int(fails[k].sum()), failed=int((fails[k] & fail).sum()),
                       value=int((fails[k] & val_err).sum()), phase=int((fails[k] & ph_err).sum()))
               for k in FAIL_CLASSES if fails[k].any()}
    unexplained = np.flatnonzero(fail & ~pred)
    return dict(shots=N, weights=wsrc, seed=args.seed, negative_control=args.negative_control,
                s_corrupt=args.s_corrupt,
                shots_with_errors=int((P["w"] > 0).sum()), Q=int(c.num_qubits),
                T_static=int(c.operation_statistics().num_toffoli_like),
                T_mean_per_shot=tof / N, value_errors=int(val_err.sum()), phase_errors=int(ph_err.sum()),
                failures=int(fail.sum()), s_not_restored=int(sdiff.sum()),
                predicted_fail_shots=int(pred.sum()), predicted_and_failed=int((pred & fail).sum()),
                predicted_but_passed=int((pred & ~fail).sum()),
                unexplained_failures=int(len(unexplained)), unexplained_idx=unexplained[:20].tolist(),
                lam0_zero_shots=int((P["lam0"] == 0).sum()), classes=classes,
                weight_of_failures=np.bincount(P["w"][fail], minlength=36).tolist(),
                build_s=round(tb, 1), total_s=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("build", "cuts", "e2e"))
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--shots", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--cuts", default=",".join(CUTS))
    ap.add_argument("--negative-control", action="store_true",
                    help="e2e: score the phase against independent masks (about half of the "
                         "error-bearing shots must then fail)")
    ap.add_argument("--s-corrupt", action="store_true",
                    help="e2e value-side negative control: flip one bit of one syndrome word per "
                         "shot before the run (a non-promised input): the value check must then "
                         "fire on a sizeable share of shots (4,096 shots, seed 6: 551 value, "
                         "1,812 phase failures)")
    args = ap.parse_args()
    if args.mode == "build":
        t0 = time.time()
        bl = gu_builder(None, args.audit)
        c = bl.build()
        out = dict(Q=int(c.num_qubits), T=int(c.operation_statistics().num_toffoli_like),
                   boundaries=bl.gu.boundaries, audit=args.audit, build_s=round(time.time() - t0, 1),
                   params=DqiParams(decoder="gu").variant())
        if args.out:
            assert not str(Path(args.out).resolve()).startswith(str(ROOT)), "write outside the repo"
            c.to_file(args.out, format="kmb")
            h = hashlib.sha256()
            with open(args.out, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            out["sha256"] = h.hexdigest()
        print(json.dumps(out, indent=1))
        return
    if args.mode == "e2e":
        print(json.dumps(e2e(args), indent=1))
        return
    probs, wsrc = probs_or_uniform()
    P = proto(args.shots, args.seed, probs) if args.shots else None
    cuts = args.cuts.split(",")
    ctx = mp.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        futs = {cut: pool.submit(run_cut, cut, P, args.seed, args.audit) for cut in cuts}
        rows = []
        for cut in cuts:
            r = futs[cut].result()
            log(json.dumps(r))
            rows.append(r)
    mt = model_T()
    prev = 0
    for r in rows:
        r["block_T"] = r["T"] - prev
        r["model_T"] = mt.get(r["cut"])
        prev = r["T"]
    print(json.dumps(dict(weights=wsrc, rows=rows), indent=1))


if __name__ == "__main__":
    main()
