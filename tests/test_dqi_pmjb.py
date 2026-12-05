"""Round 5 pmjb decoder (``DqiParams(decoder="pmjb")``): op-program model and circuit.

Model: the J-stage and continuant op programs (vqcc/dqi_pmjb_model.py) on the numpy executor
against the exact references (``j_forward`` cap 1, ``sigma_omega_from_tape``, ``omega``).
Circuit: the full-instance kickmix circuit against the op-program model, shot by shot (value
errors, raw phase vs the decoded error, the verifier's classified phase), on verifier shots,
random non-promise tapes (wrong decodes, gap/growth/null branches) and a model-dirty tape;
plus an op-stream physical-validity scan of the forward half (J stage + continuants).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from vqcc.dqi_decoder_model import Field, Params, chien_fast, omega, random_error, syndromes  # noqa: E402
from vqcc.dqi_pmj_model import GF, j_forward, sigma_omega_from_tape  # noqa: E402
from vqcc.dqi_pmjb_model import (Exec, build_continuants2, build_j_stage, cost, reverse_ops,  # noqa: E402
                                 run_tape, tape)

_CACHE: dict = {}


def setup_model():
    if not _CACHE:
        p = Params()
        f = Field(p)
        gf = GF(f)
        PJ, info = build_j_stage(gf, p.n, 5)
        PC, lam, om, _ = build_continuants2(p.n)
        _CACHE.update(p=p, f=f, gf=gf, PJ=PJ, info=info, PC=PC, lam=lam, om=om)
    return _CACHE


def verifier_errors(f, p, rng, count):
    from dqi_slotfree_rates import weight_probs
    probs = weight_probs(p)
    errors = [random_error(f, rng, int(rng.choice(len(probs), p=probs))) for _ in range(count)]
    return errors, np.array([syndromes(f, e) for e in errors], dtype=np.int64)


def last_levels_gap_shot(c):
    """A weight-35 verifier shot whose J tape has a gap block on the last two levels (33, 34):
    a counted failure before the merged continuants supported it (seed 3, row 3462)."""
    from dqi_slotfree_rates import weight_probs
    from vqcc.dqi_slotfree_batch import decode_ok, sample
    f, p, gf = c["f"], c["p"], c["gf"]
    S, pos, w = sample(f, np.random.default_rng(3), weight_probs(p), 100000)
    i = 3462
    W, _ = j_forward(gf, S[i:i + 1], 1)
    assert w[i] == 35 and W[0, 66] == 0 and W[0, 67] != 0 and W[0, 64] != 0
    return S[i:i + 1], pos[i:i + 1], w[i:i + 1], decode_ok


def model_run(c, S):
    ex = Exec(c["gf"], S.shape[0])
    for i in range(S.shape[1]):
        ex.word(tape(i), S[:, i])
    ex.run(c["PJ"])
    ex.run(c["PC"])
    L = np.stack([ex.R[r] for r in c["lam"]], axis=1)
    O = np.stack([ex.R[r] for r in c["om"]], axis=1)
    return L, O, ex.dirty.copy()


class PmjbModel(unittest.TestCase):
    def test_j_stage_matches_reference_and_mirrors(self):
        c = setup_model()
        f, p, gf = c["f"], c["p"], c["gf"]
        rng = np.random.default_rng(3)
        _, S1 = verifier_errors(f, p, rng, 1500)
        S2 = rng.integers(0, 1 << p.degree, size=(300, p.n), dtype=np.int64)
        for S in (S1, S2):
            ref, _ = j_forward(gf, S, 1)
            W, ex = run_tape(gf, c["PJ"], S)
            grown = np.stack([ex.R[g] for g in c["info"]["G"]], axis=1).sum(axis=1)
            ok = (grown <= 1) & ~ex.dirty
            self.assertGreaterEqual(int(ok.sum()), len(S) - 2)
            self.assertTrue(np.all(W[ok] == ref[ok]))
            ex.run(c["PJ"], reverse_ops(c["PJ"].ops))
            back = np.stack([ex.R[tape(i)] for i in range(p.n)], axis=1)
            self.assertTrue(np.all(back[ok] == S[ok]))
            self.assertFalse(ex.dirty[ok].any())

    def test_continuants_exact_with_gap_rows(self):
        c = setup_model()
        f, p, gf = c["f"], c["p"], c["gf"]
        rng = np.random.default_rng(5)
        errors, S = verifier_errors(f, p, rng, 3000)
        W, _ = j_forward(gf, S, 1)
        w = [len(e) for e in errors]
        gap_rows = sum(any(W[i, 2 * j] == 0 for j in range(w[i])) for i in range(len(W)))
        self.assertGreater(gap_rows, 5)          # zero pivots (gap blocks) are exercised
        _, ex = run_tape(gf, c["PC"], W)
        self.assertFalse(ex.dirty.any())
        L = np.stack([ex.R[r] for r in c["lam"]], axis=1)
        O = np.stack([ex.R[r] for r in c["om"]], axis=1)
        for i in range(len(W)):
            sg, _ = sigma_omega_from_tape(gf, W[i].tolist(), 1)
            i0 = f.inv(sg[0])
            self.assertEqual(L[i].tolist(), [f.mul(i0, x) for x in sg])
            self.assertEqual(O[i].tolist(), omega(f, L[i].tolist(), S[i].tolist())[:p.t])
            self.assertEqual(chien_fast(f, L[i].tolist(), O[i].tolist()), errors[i])
        ex.run(c["PC"], reverse_ops(c["PC"].ops))
        back = np.stack([ex.R[tape(i)] for i in range(p.n)], axis=1)
        self.assertTrue(np.all(back == W))
        self.assertFalse(ex.dirty.any())

    def test_gap_block_on_the_last_two_levels(self):
        c = setup_model()
        S, pos, w, decode_ok = last_levels_gap_shot(c)
        L, O, dirty = model_run(c, S)
        self.assertFalse(dirty[0])
        self.assertTrue(decode_ok(c["f"], L, pos, w)[0])
        self.assertEqual(O[0].tolist(), omega(c["f"], L[0].tolist(), S[0].tolist())[:c["p"].t])

    def test_stage_costs(self):
        c = setup_model()
        st, peak, _ = cost(c["PJ"])
        self.assertEqual(sum(s.toffoli for s in st.values()), 502_442)
        self.assertEqual(peak, 1085)
        st, peak, _ = cost(c["PC"])
        self.assertEqual(sum(s.toffoli for s in st.values()), 164_265)
        self.assertLessEqual(peak, 1085)


@unittest.skipIf(km is None, "kickmix not installed")
class PmjbCircuit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
        cls.c = setup_model()
        cls.circuit = build_dqi_circuit(DqiParams(decoder="pmjb"))

    def test_counts(self):
        self.assertEqual(self.circuit.num_qubits, 1084)
        # J 502,442 + continuants 164,265 + Chien 4095 x 80 + continuants reverse 134,872 + J 502,442
        self.assertEqual(self.circuit.operation_statistics().num_toffoli_like, 1_631_621)
        self.assertNotIn("Z_POW", str(self.circuit.operation_statistics()))

    def test_shot_by_shot(self):
        from dqi_pmjb_full_check import error_phase, simulate
        c = self.c
        f, p = c["f"], c["p"]
        rng = np.random.default_rng(17)
        errors, _ = verifier_errors(f, p, rng, 40)
        errors += [random_error(f, rng, k) for k in (0, 1, p.t)]
        S1 = np.array([syndromes(f, e) for e in errors], dtype=np.int64)
        S2 = rng.integers(0, 1 << p.degree, size=(40, p.n), dtype=np.int64)
        # two of the measured promise-shot failures (scripts/dqi_pmjb_decoder_rates.py, 10^6
        # shots): a J-stage mismatch that leaves the workspace dirty (a value error) and a
        # second chunk growth, which decodes cleanly to a wrong error (a phase error)
        from dqi_slotfree_rates import weight_probs
        from vqcc.dqi_slotfree_batch import sample
        fails = []
        for seed, row in ((20261204041, 1343), (20261204027, 1382)):
            Sx, _, _ = sample(f, np.random.default_rng(seed), weight_probs(p), 2500)
            fails.append(Sx[row:row + 1])
        dirty_tape, grow2_tape = fails
        S3, _, _, _ = last_levels_gap_shot(c)
        S1 = np.concatenate([S1, S3])
        S = np.concatenate([S1, S2, grow2_tape, dirty_tape])
        mbuc = rng.integers(0, 1 << p.degree, size=(S.shape[0], p.m)).astype(np.int64)
        L, O, dirty = model_run(c, S)
        val, flipped, _ = simulate(self.circuit, p, S, mbuc, 99)
        self.assertTrue(dirty[-1] and not dirty[-2])
        self.assertTrue(np.array_equal(val, dirty))
        wrong = 0
        for s in range(S.shape[0]):
            if dirty[s]:
                continue
            dec = chien_fast(f, L[s].tolist(), O[s].tolist())
            self.assertEqual(bool(flipped[s]), error_phase(dec, mbuc[s]), f"shot {s}")
            if s < len(errors):
                self.assertEqual(dec, errors[s])               # every verifier shot decodes
                raw = bool(flipped[s]) != error_phase(errors[s], mbuc[s])
            elif s == len(errors):                             # the last-two-levels gap shot
                self.assertEqual(len(dec), 35)
                continue
                self.assertFalse(raw)                          # raw phase check
                self.assertFalse(raw and not val[s])           # verifier-classified phase
            else:
                wrong += 1                                     # clean wrong decodes
        self.assertGreater(wrong, 30)   # the 40 random tapes and the double-growth shot

    def test_op_stream_forward_half(self):
        """J stage + continuants (the reverse half is the mirrored op list; Chien is the
        existing scanned code): allowed ops only; HMR never on a syndrome qubit; every condition
        reads an E bit or an HMR outcome; every reset follows HMR/R or is a first use."""

        from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
        from vqcc.kickmix_file import _parse_kmb, iter_kmb_ops, open_kmb
        from tests.test_dqi_circuit import OpStreamProvenance

        circuit = build_dqi_circuit(DqiParams(decoder="pmjb"), stop_after="continuants")
        regs = circuit.register_data
        syn = {q.id for i in range(70) for q in regs[f"S{i}"]}
        written = {b.id for j in range(4095) for b in regs[f"E{j}"]}
        last, hmr, resets, nops = {}, 0, 0, 0
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.kmb")
            circuit.to_file(path, format="kmb")
            mapped, handle = open_kmb(path, 1 << 30)
            try:
                view = _parse_kmb(mapped)
                for op in iter_kmb_ops(view):
                    nops += 1
                    self.assertIn(op.name, OpStreamProvenance.ALLOWED)
                    if op.condition is not None:
                        self.assertIn(op.condition, written)
                    if op.name == "HMR":
                        hmr += 1
                        self.assertNotIn(op.qubits[0], syn)
                        written.add(op.bits[0])
                    elif op.name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                        written.add(op.bits[0])
                    elif op.name == "R":
                        resets += 1
                        q = op.qubits[0]
                        self.assertNotIn(q, syn)
                        self.assertIn(last.get(q), (None, "HMR", "R"))
                    for q in op.qubits:
                        last[q] = op.name
                del view
            finally:
                mapped.close()
                handle.close()
        self.assertTrue(nops > 100_000 and hmr and resets)


if __name__ == "__main__":
    unittest.main()
