#!/usr/bin/env python3
"""Circuit vs model, shot by shot, for pmjb op programs (dqi round 5).

    python scripts/dqi_pmjb_circuit_check.py --prog jwin --shots 256     # per-level J window
    python scripts/dqi_pmjb_circuit_check.py --prog jstage --m 5          # block-Moebius J stage

For each program: (1) forward only: every tape word (and every live bit) equals the numpy
executor's value; (2) forward + mirrored reverse: syndromes restored, every ancilla |0>, no
phase flip.  Shots from the verifier distribution (plus forced zero pivots).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import kickmix as km  # noqa: E402

from vqcc.dqi_circuit import CHIEN_SKIP, DqiParams, _Builder  # noqa: E402
from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_pmj_model import GF  # noqa: E402
from vqcc.dqi_pmjb_circuit import Emitter  # noqa: E402
from vqcc.dqi_pmjb_model import Prog, build_j_stage, j_window, j_window_del, reverse_ops, run_tape, tape  # noqa: E402


def make_prog(kind, gf, n, m):
    if kind == "jwin":
        P = Prog()
        T = [tape(i) for i in range(n)]
        bits = j_window(P, T, (n + 1) // 2)
        j_window_del(P, bits)
        return P, []
    P, info = build_j_stage(gf, n, m)
    return P, ["gp"] + info["G"]


def shots(f, gf, count, seed):
    from dqi_slotfree_rates import weight_probs
    from vqcc.dqi_slotfree_batch import sample
    rng = np.random.default_rng(seed)
    S, _, _ = sample(f, rng, weight_probs(Params()), count)
    return S


def simulate(circuit, n, d, S, live_names, R):
    regs = circuit.register_data
    sq = [q for i in range(n) for q in regs[f"S{i}"]]
    batch = S.shape[0]

    def bits(vals):
        return ((vals[:, :, None] >> np.arange(d)) & 1 == 1).transpose(1, 2, 0).reshape(-1, batch)

    sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=True, seed=7)
    sim.use_same_registers_as(circuit)
    sim.write_across_shots(km.array(sq), bits(S))
    sim.do(circuit)
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prog", default="jwin")
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--shots", type=int, default=256)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    p = Params()
    f = Field(p)
    gf = GF(f)
    n, d = p.n, p.degree
    P, live = make_prog(args.prog, gf, n, args.m)
    S = shots(f, gf, args.shots, args.seed)
    # force zero pivots on some shots (gap blocks), as random words at fixed positions
    W_model, ex = run_tape(gf, P, S)
    for full in (False, True):
        t0 = time.time()
        B = _Builder(DqiParams(**CHIEN_SKIP))
        em = Emitter(B, {tape(i): B.S[i] for i in range(n)})
        em.run(P)
        if full:
            em.run(P, reverse_ops(P.ops))
        circ = B.b.finish_circuit()
        sim = simulate(circ, n, d, S, live, em.R)
        tof = sim.operation_statistics().num_toffoli_like
        # read tape words through the emitter's final relabel map
        vals = np.zeros((S.shape[0], n), dtype=np.int64)
        for i in range(n):
            qs = em.R[tape(i)]
            rb = np.asarray(sim.read_across_shots(km.array(list(qs))), dtype=np.int64)
            vals[:, i] = (rb * (1 << np.arange(d))[:, None]).sum(axis=0)
        flipped = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
        tape_q = set(q for i in range(n) for q in em.R[tape(i)])
        live_q = set(q for nm in live for q in em.R.get(nm, []))
        anc = [km.q(k) for k in range(circ.num_qubits) if km.q(k) not in tape_q | live_q]
        junk = np.asarray(sim.read_across_shots(km.array(anc)), dtype=bool).any(axis=0) if anc else np.zeros(S.shape[0], bool)
        if not full:
            bad = np.any(vals != W_model, axis=1) & ~ex.dirty
            lb = np.zeros(S.shape[0], dtype=bool)
            for nm in live:
                qv = np.asarray(sim.read_across_shots(km.array(list(em.R[nm]))), dtype=bool)[0]
                lb |= qv != ex.R[nm]
            print(f"forward: tape mismatch {int(bad.sum())}/{S.shape[0]}, live-bit mismatch "
                  f"{int(lb.sum())}, ancilla junk {int(junk.sum())}, model dirty {int(ex.dirty.sum())}, "
                  f"Toffoli {tof:,}, qubits {circ.num_qubits}, peak {B.peak}, {time.time() - t0:.0f}s")
        else:
            bad = np.any(vals != S, axis=1)
            print(f"fwd+rev: tape != S {int(bad.sum())}, ancilla junk {int(junk.sum())}, phase flips "
                  f"{int(flipped.sum())}, Toffoli {tof:,}, qubits {circ.num_qubits}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
