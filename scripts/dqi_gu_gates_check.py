#!/usr/bin/env python3
"""gu3: build the gu2 decoder pieces at gate level (kickmix), drive them from the classical
prototypes, and measure exact Toffoli / transient qubits.  Needs kickmix (MS-A2).

    VQCC_DATA_DIR=... python scripts/dqi_gu_gates_check.py --bm-shots 4096 --eu-shots 20000 > gates.json

Sections (all shots are checked: registers == prototype, ancillas |0>, no phase flip):

* ``bm``: reverse slot-free BM with the discrepancy trick, every round built alone (exact
  per-round Toffoli, trick on and off) and the whole 70-round reverse run from the final forward
  state back to the initial state; negative control: a corrupted input must be caught.
* ``euclid``: every gu2 Euclid round r = 0..34 built alone, forward (snap[r] -> snap[r+1]) and
  reverse (snap[r+1] -> snap[r]); the 35-round forward chain (snap[0] -> snap[35]) and the
  forward + reverse chain (back to snap[0]); negative control.
* ``pad``: each controlled unit-Toeplitz map sigma <- sigma * H_i (i = 0..4) on 36 words.
* ``toeplitz``: the finalize's streamed lower-Toeplitz product P(n) and in-place unit solve R(n)
  (n = 2, 5, 9, 19) against ``polymul_trunc`` / ``series_div``.

Weights: the verifier's DQI weight distribution when VQCC_DATA_DIR is set (loaded at run time,
never stored), else uniform over 0..35.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc import dqi_gu_gates as G  # noqa: E402
from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_gu_model import PRIM, Gu2Options, euclid2_round  # noqa: E402
from vqcc.dqi_slotfree_batch import sample  # noqa: E402


def probs_or_uniform():
    if os.environ.get("VQCC_DATA_DIR"):
        from dqi_slotfree_rates import weight_probs
        return weight_probs(Params()), "verifier"
    p = np.ones(Params().t + 1)
    return p / p.sum(), "uniform"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def bm_section(shots: int, seed: int, probs) -> dict:
    from vqcc.dqi_gu_model import bm_reverse, GuOptions
    f = Field(Params())
    rng = np.random.default_rng(seed)
    S, _, _ = sample(f, rng, probs, shots)
    st = G.bm_states(S)
    keep = [i for i, h in enumerate(st) if h is not None]
    S, st = S[keep], [st[i] for i in keep]
    out = dict(shots_sampled=shots, shots_clean=len(keep))
    per, per_off, trans = [], [], []
    for r in range(Params().n):
        a = G.bm_reverse_circuit(r, r, True)
        b = G.bm_reverse_circuit(r, r, False)
        per.append(a.toffoli)
        per_off.append(b.toffoli)
        trans.append(a.transient)
    out.update(per_round_trick=per, per_round_plain=per_off, total_trick=sum(per),
               total_plain=sum(per_off), transient_max=max(trans), named=a.named,
               model_trick=bm_reverse(GuOptions(bm_rev_trick=True)),
               model_plain=bm_reverse(GuOptions(bm_rev_trick=False)))
    log("bm per-round built", out["total_trick"], out["total_plain"])
    t = time.time()
    full = G.check_bm_reverse(S, st, Params().n - 1, 0, True, seed)
    full["secs"] = round(time.time() - t, 1)
    out["full_reverse"] = full
    log("bm full reverse", full)
    # windows of a few rounds from intermediate states
    out["windows"] = [G.check_bm_reverse(S, st, hi, lo, True, seed) for hi, lo in ((2, 0), (20, 15), (69, 60))]
    # negative control: corrupt lam1 of the first 16 shots (bit 0) in the final state
    bt = G.bm_reverse_circuit(Params().n - 1, 0, True)
    inp = G.bm_state_inputs(S, st, Params().n)
    exp = G.bm_state_inputs(S, st, 0)
    k = min(16, len(S))
    inp["lam1"] = inp["lam1"].copy()
    inp["lam1"][:k] ^= 1
    o, dirty, phase = G.simulate(bt, inp, len(S), seed)
    bad = dirty | phase
    for kk, v in exp.items():
        bad |= o[kk] != v
    out["negative_control"] = dict(corrupted=k, caught=int(bad[:k].sum()), other_bad=int(bad[k:].sum()))
    return out


def euclid_section(shots: int, seed: int, probs, select_mode: str = "xinv") -> dict:
    t = time.time()
    snap, good, eu = G.euclid_shots(shots, seed, probs)
    out = dict(shots_bm_ok=int(good.size), shots_good=int(good.sum()), proto_secs=round(time.time() - t, 1))
    rounds = []
    o2 = Gu2Options()
    for r in range(35):
        x = G.check_euclid_round(snap, good, r, seed=seed, select_mode=select_mode)
        x["model_fwd"] = euclid2_round(r, o2)
        x["model_rev"] = euclid2_round(r, o2, True)
        rounds.append(x)
    out["rounds"] = rounds
    out["fwd_total"] = sum(x["fwd"]["toffoli"] for x in rounds)
    out["rev_total"] = sum(x["rev"]["toffoli"] for x in rounds)
    out["model_fwd_total"] = sum(x["model_fwd"] for x in rounds)
    out["model_rev_total"] = sum(x["model_rev"] for x in rounds)
    out["transient_max"] = max(max(x["fwd"]["transient"], x["rev"]["transient"]) for x in rounds)
    out["fail_rounds"] = [x["r"] for x in rounds if any(x[d][k] for d in ("fwd", "rev") for k in ("wrong", "dirty", "phase"))]
    log("euclid rounds", out["fwd_total"], out["rev_total"], "fails", out["fail_rounds"])
    # chains
    sel = np.flatnonzero(good)
    s0 = {k: v[sel] for k, v in snap[0].items()}
    s35 = {k: v[sel] for k, v in snap[35].items()}
    a, bad_a = G.ring_inputs(s0, 0)
    b, bad_b = G.ring_inputs(s35, 35)
    keep = ~(bad_a | bad_b)
    a = {k: v[keep] for k, v in a.items()}
    b = {k: v[keep] for k, v in b.items()}
    N = int(keep.sum())
    fw = G.euclid_circuit(range(35), True, select_mode=select_mode)
    o, dirty, phase = G.simulate(fw, a, N, seed)
    wrong = np.zeros(N, bool)
    for k, v in b.items():
        wrong |= o[k] != v
    out["chain_fwd"] = dict(shots=N, toffoli=fw.toffoli, transient=fw.transient, wrong=int(wrong.sum()),
                            dirty=int(dirty.sum()), phase=int(phase.sum()))
    # forward then reverse in one circuit: identity, clean, no phase
    from vqcc.dqi_circuit import ROUND4, DqiParams, _Builder
    import kickmix as km
    bl = _Builder(DqiParams(**ROUND4))
    bb = bl.b
    ring1 = [bb.create_quantum_register(12, name=f"r1_{s}") for s in range(G.RING)]
    ring2 = [bb.create_quantum_register(12, name=f"r2_{s}") for s in range(G.RING)]
    stack = [bb.create_quantum_register(12, name="stack")]
    delta = bb.create_quantum_register(G.DBITS_EU, name="delta")
    eg = G.EuclidGates(bl, ring1, ring2, stack, delta, select_mode=select_mode)
    for r in range(35):
        eg.forward(r)
    for r in reversed(range(35)):
        eg.reverse(r)
    c = bb.finish_circuit()
    regs = {f"r1_{s}": ring1[s] for s in range(G.RING)}
    regs.update({f"r2_{s}": ring2[s] for s in range(G.RING)})
    regs["stack"], regs["delta"] = stack[0], delta
    built = G.Built(c, regs, dict(regs), 0, int(c.operation_statistics().num_toffoli_like), 0)
    o, dirty, phase = G.simulate(built, a, N, seed)
    wrong = np.zeros(N, bool)
    for k, v in a.items():
        wrong |= o[k] != v
    out["chain_fwd_rev"] = dict(shots=N, toffoli=built.toffoli, wrong=int(wrong.sum()),
                                dirty=int(dirty.sum()), phase=int(phase.sum()))
    # negative control: corrupt ring1 slot 0 (= O_0 at round 0) bit 0 of 16 shots, forward chain
    k = min(16, N)
    a2 = dict(a)
    a2["r1_0"] = a["r1_0"].copy()
    a2["r1_0"][:k] ^= 1
    o, dirty, phase = G.simulate(fw, a2, N, seed)
    bad = dirty | phase
    for kk, v in b.items():
        bad |= o[kk] != v
    out["negative_control"] = dict(corrupted=k, caught=int(bad[:k].sum()), other_bad=int(bad[k:].sum()))
    # without the top mask (gu2 as specified): the same shots through each even round
    nm = []
    for r in range(2, 33, 2):
        sub = [{k: v[sel] for k, v in s_.items()} for s_ in (snap[r], snap[r + 1])]
        x0, b0 = G.ring_inputs(sub[0], r)
        x1, b1 = G.ring_inputs(sub[1], r + 1)
        kk = ~(b0 | b1)
        x0 = {k: v[kk] for k, v in x0.items()}
        x1 = {k: v[kk] for k, v in x1.items()}
        bt = G.euclid_circuit([r], True, topmask=False)
        o, dirty, phase = G.simulate(bt, x0, int(kk.sum()), seed)
        wr = dirty | phase
        for k, v in x1.items():
            wr |= o[k] != v
        nm.append(int(wr.sum()))
    out["nomask_even_round_failures"] = nm
    out["nomask_failed_shot_rounds"] = sum(nm)
    log("euclid chains", out["chain_fwd"], out["chain_fwd_rev"], out["negative_control"], "nomask", nm)
    return out


def pad_section(shots: int, seed: int) -> dict:
    from vqcc.dqi_gu_proto import GF, polymul_trunc
    from vqcc.dqi_gu_proto2 import pad_polys
    gf = GF(Field(Params()))
    H = pad_polys(gf)
    rng = np.random.default_rng(seed)
    out = []
    for i, Hi in enumerate(H):
        bt = G.pad_map_circuit([int(x) for x in Hi], 36)
        sig = rng.integers(0, 4096, size=(shots, 36))
        sig[:, 0] = 1
        ctrl = rng.integers(0, 2, size=shots)
        exp = np.where(ctrl[:, None] == 1, polymul_trunc(gf, sig, Hi[None, :].repeat(shots, 0), 36), sig)
        inp = {f"sig{t}": sig[:, t] for t in range(36)}
        inp["ctrl"] = ctrl
        o, dirty, phase = G.simulate(bt, inp, shots, seed)
        wrong = np.zeros(shots, bool)
        for t in range(36):
            wrong |= o[f"sig{t}"] != exp[:, t]
        out.append(dict(i=i, deg=len(Hi) - 1, toffoli=bt.toffoli, transient=bt.transient,
                        wrong=int(wrong.sum()), dirty=int(dirty.sum()), phase=int(phase.sum())))
    log("pad", out)
    return dict(maps=out, total=sum(x["toffoli"] for x in out), model=5 * 35 * 12)


def toeplitz_section(shots: int, seed: int) -> dict:
    from vqcc.dqi_gu_model import P_lower, triangular_muls
    out = []
    for n in (2, 5, 9, 19):
        r = G.toeplitz_check(n, shots, seed)
        r["model_P"], r["model_R"] = P_lower(n), triangular_muls(n)
        out.append(r)
    log("toeplitz", out[-1])
    return dict(sizes=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bm-shots", type=int, default=1024)
    ap.add_argument("--eu-shots", type=int, default=4000)
    ap.add_argument("--pad-shots", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--only", default="bm,euclid,pad,toeplitz")
    ap.add_argument("--select", default="xinv", choices=("xinv", "readable"))
    args = ap.parse_args()
    probs, kind = probs_or_uniform()
    rep = dict(weights=kind, seed=args.seed, prim=PRIM)
    only = args.only.split(",")
    if "bm" in only:
        rep["bm"] = bm_section(args.bm_shots, args.seed, probs)
    if "euclid" in only:
        rep["euclid"] = euclid_section(args.eu_shots, args.seed + 1, probs, args.select)
    if "pad" in only:
        rep["pad"] = pad_section(args.pad_shots, args.seed + 2)
    if "toeplitz" in only:
        rep["toeplitz"] = toeplitz_section(args.pad_shots, args.seed + 3)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
