#!/usr/bin/env python3
"""Full-instance pmjb decoder circuit vs its classical model, shot by shot (dqi rounds 5-6).

    nice -n 10 python scripts/dqi_pmjb_full_check.py --shots 256 --random 256

Builds ``DqiParams(decoder="pmjb")`` (m 4095, n 70, degree 12; ``--round5``: ``ROUND5``) and simulates it with kickmix
on (a) verifier-distributed errors (weights w_k^2) and (b) uniformly random syndrome tapes
(outside the promise: every J/continuant branch, growth, gap, nulls, dirty paths).  Model per
shot: the J-stage and continuant op programs on the numpy executor -> (Lambda, Omega, dirty).
Checks per shot:
  value  : circuit value error (syndrome changed or ancilla != 0) == model dirty;
  phase  : on model-clean shots, circuit phase flip == phase of the error that
           Chien/Forney decode from the model's (Lambda, Omega) (raw check, every clean shot;
           with chien_skip: <S, a> + that error under the folded masks M');
  classes: ok (decoded == true error: raw phase vs the true error 0), wrong (clean, other error),
           dirty; the verifier's classification phase_raw & ~val.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import kickmix as km  # noqa: E402

from vqcc.dqi_chien_skip import Rows  # noqa: E402
from vqcc.dqi_circuit import ROUND5, DqiParams, build_dqi_circuit  # noqa: E402
from vqcc.dqi_decoder_model import Field, Params, chien_fast, random_error, syndromes  # noqa: E402
from vqcc.dqi_pmj_model import GF  # noqa: E402
from vqcc.dqi_pmjb_circuit import pmjb_programs  # noqa: E402
from vqcc.dqi_pmjb_model import Exec, tape  # noqa: E402


def error_phase(e: dict, row) -> bool:
    return bool(sum(bin(v & int(row[j])).count("1") for j, v in e.items()) & 1)


def model(gf, PJ, PC, lam_n, om_n, S):
    ex = Exec(gf, S.shape[0])
    for i in range(S.shape[1]):
        ex.word(tape(i), S[:, i])
    ex.run(PJ)
    ex.run(PC)
    L = np.stack([ex.R[r] for r in lam_n], axis=1)
    O = np.stack([ex.R[r] for r in om_n], axis=1)
    return L, O, ex.dirty.copy()


def simulate(circuit, p, S, mbuc, seed):
    batch = S.shape[0]
    regs = circuit.register_data
    sq = km.array([q for i in range(p.n) for q in regs[f"S{i}"]])
    eq = km.array([q for j in range(p.m) for q in regs[f"E{j}"]])
    sset = set(sq)
    anc = km.array([km.q(k) for k in range(circuit.num_qubits) if km.q(k) not in sset])

    def bits(vals):
        return ((vals[:, :, None] >> np.arange(p.degree)) & 1 == 1).transpose(1, 2, 0).reshape(-1, batch)

    sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=True, seed=seed)
    sim.use_same_registers_as(circuit)
    sim.write_across_shots(sq, bits(S))
    sim.write_across_shots(eq, bits(mbuc))
    sim.do(circuit)
    flipped = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    diff = np.asarray(sim.read_across_shots(sq)) ^ bits(S)
    junk = np.asarray(sim.read_across_shots(anc)) if len(anc) else np.zeros((0, batch), dtype=bool)
    val = diff.any(axis=0) | junk.any(axis=0)
    return val, flipped, sim.operation_statistics().num_toffoli_like


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=128)
    ap.add_argument("--random", type=int, default=128)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--m", type=int, default=5)
    ap.add_argument("--round5", action="store_true", help="DqiParams(**ROUND5)")
    ap.add_argument("--json")
    a = ap.parse_args()
    from dqi_slotfree_rates import weight_probs
    p = Params()
    f = Field(p)
    gf = GF(f)
    t0 = time.time()
    dp = DqiParams(decoder="pmjb", pmjb_m=a.m, **(ROUND5 if a.round5 else {}))
    circuit = build_dqi_circuit(dp)
    print(f"built: {circuit.num_qubits} qubits, {time.time() - t0:.0f}s", flush=True)
    PJ, PC, lam_n, om_n = pmjb_programs(dp, gf)
    rng = np.random.default_rng(a.seed)
    probs = weight_probs(p)
    errors = [random_error(f, rng, int(rng.choice(len(probs), p=probs))) for _ in range(a.shots)]
    errors += [random_error(f, rng, w) for w in (0, 1, 2, p.t - 1, p.t)]
    S1 = np.array([syndromes(f, e) for e in errors], dtype=np.int64)
    S2 = rng.integers(0, 1 << p.degree, size=(a.random, p.n), dtype=np.int64)
    S = np.concatenate([S1, S2]) if a.random else S1
    kind = np.array([0] * len(S1) + [1] * a.random)
    mbuc = rng.integers(0, 1 << p.degree, size=(S.shape[0], p.m)).astype(np.int64)
    L, O, dirty = model(gf, PJ, PC, lam_n, om_n, S)
    folded, Mp = Rows(f, dp.chien_skip_impl).fold(S, mbuc)
    t1 = time.time()
    val, flipped, tof = simulate(circuit, p, S, mbuc, a.seed + 1)
    print(f"simulated {S.shape[0]} shots, {time.time() - t1:.0f}s, Toffoli/shot {tof // S.shape[0]:,}",
          flush=True)
    res = dict(shots=int(S.shape[0]), verifier=len(S1), random=a.random, model_dirty=int(dirty.sum()),
               val_mismatch=0, phase_mismatch=0, ok=0, wrong=0, dirty=0, ok_bad=0,
               classified_phase_errors=0, raw_phase_errors=0, qubits=circuit.num_qubits)
    for s in range(S.shape[0]):
        if bool(val[s]) != bool(dirty[s]):
            res["val_mismatch"] += 1
            print("value mismatch shot", s, "kind", kind[s], "model dirty", bool(dirty[s]))
            continue
        if dirty[s]:
            res["dirty"] += 1
            continue
        dec = chien_fast(f, L[s].tolist(), O[s].tolist())
        if bool(flipped[s]) != bool(folded[s] ^ error_phase(dec, Mp[s])):
            res["phase_mismatch"] += 1
            print("phase mismatch shot", s, "kind", kind[s])
        if kind[s] == 0:
            raw = bool(flipped[s]) != error_phase(errors[s], mbuc[s])
            res["raw_phase_errors"] += raw
            res["classified_phase_errors"] += raw and not val[s]
            if dec == errors[s]:
                res["ok"] += 1
                res["ok_bad"] += raw
            else:
                res["wrong"] += 1
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).expanduser().write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
