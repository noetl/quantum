"""Round 4 slot-free BM circuit (``DqiParams(bm="slotfree")``) against its classical model."""

from __future__ import annotations

import unittest
from typing import NamedTuple

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from vqcc.dqi_decoder_model import Field, Params, chien_fast, omega, random_error, syndromes
from vqcc.dqi_slotfree_model import Dirty, bm_forward, locator, proportional

if km is not None:
    from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
    from tests.test_dqi_circuit import OpStreamProvenance
else:  # pragma: no cover - lets the module import (and skip) without kickmix
    OpStreamProvenance = unittest.TestCase


class Shots(NamedTuple):
    """Per-shot simulator outcome.

    ``val``: value error (a syndrome qubit changed or an ancilla is not |0>).  ``phase_raw``:
    the global phase flip XOR the TRUE error's phase ``(-1)^(sum_j popcount(e_j & M_j))``, on
    every shot.  ``phase``: the verifier's classification ``phase_raw & ~val`` (a phase error is
    counted only on value-clean shots), so it hides whatever phase a value-dirty shot carries."""

    val: np.ndarray
    phase_raw: np.ndarray
    phase: np.ndarray
    tof: int


def error_phase(e: dict, mbuc_row) -> bool:
    return bool(sum(bin(v & int(mbuc_row[j])).count("1") for j, v in e.items()) & 1)


def simulate_shots(circuit, p: Params, f: Field, errors, mbuc, seed=1234) -> Shots:
    batch = len(errors)
    regs = circuit.register_data
    sq = km.array([q for i in range(p.n) for q in regs[f"S{i}"]])
    eq = km.array([q for j in range(p.m) for q in regs[f"E{j}"]])
    synd = np.array([syndromes(f, e) for e in errors], dtype=np.int64)
    sset = set(sq)
    anc = km.array([km.q(k) for k in range(circuit.num_qubits) if km.q(k) not in sset])

    def bits(vals):
        return ((vals[:, :, None] >> np.arange(p.degree)) & 1 == 1).transpose(1, 2, 0).reshape(-1, len(vals))

    sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=True, seed=seed)
    sim.use_same_registers_as(circuit)
    sim.write_across_shots(sq, bits(synd))
    sim.write_across_shots(eq, bits(mbuc))
    sim.do(circuit)
    flipped = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    diff = sim.read_across_shots(sq) ^ bits(synd)
    junk = sim.read_across_shots(anc) if len(anc) else np.zeros((0, batch), dtype=bool)
    val = diff.any(axis=0) | junk.any(axis=0)
    expect = np.array([error_phase(e, mbuc[s]) for s, e in enumerate(errors)], dtype=bool)
    raw = flipped ^ expect
    return Shots(val, raw, raw & ~val, sim.operation_statistics().num_toffoli_like)


def model_decode(f, e, o):
    """``(outcome, decoded error)``: 'ok' (exact locator, clean), 'dirty' (an erasure identity
    fails: value error, decoded error None), 'wrong' (clean, wrong locator; decoded error = what
    Omega + Chien/Forney of the circuit produce from that locator)."""

    S = syndromes(f, e)
    try:
        st = bm_forward(f, S, o)
    except Dirty:
        return "dirty", None
    if proportional(f, st.lam, locator(f, e)):
        return "ok", e
    return "wrong", chien_fast(f, st.lam, omega(f, st.lam, S))


def model_outcome(f, e, o):
    return model_decode(f, e, o)[0]


@unittest.skipIf(km is None, "kickmix not installed")
class SlotFreeCircuit(unittest.TestCase):
    def run_shots(self, m, n, degree, errors, seed=0, **kw):
        p = Params(m=m, n=n, degree=degree)
        f = Field(p)
        dp = DqiParams(m=m, n=n, degree=degree, bm="slotfree", **kw)
        circuit = build_dqi_circuit(dp)
        rng = np.random.default_rng(seed)
        mbuc = rng.integers(0, 1 << degree, size=(len(errors), m)).astype(np.int64)
        return f, dp, circuit, mbuc, simulate_shots(circuit, p, f, errors, mbuc)

    def check(self, m, n, degree, shots, seed=0, expect_all_ok=False, errors=None, **kw):
        p = Params(m=m, n=n, degree=degree)
        f = Field(p)
        rng = np.random.default_rng(seed)
        if errors is None:
            errors = [random_error(f, rng, int(rng.integers(0, p.t + 1))) for _ in range(shots)]
            errors += [random_error(f, rng, w) for w in range(p.t + 1)]
        f, dp, circuit, mbuc, sh = self.run_shots(m, n, degree, errors, seed=seed + 1000, **kw)
        dec = [model_decode(f, e, dp.slotfree_options) for e in errors]
        outs = [d[0] for d in dec]
        for k, (out, de) in enumerate(dec):
            self.assertEqual(bool(sh.phase[k]), bool(sh.phase_raw[k]) and not sh.val[k])
            if out == "ok":
                self.assertEqual((bool(sh.val[k]), bool(sh.phase_raw[k])), (False, False),
                                 f"shot {k} {errors[k]}")
            elif out == "dirty":
                self.assertTrue(sh.val[k], f"shot {k}: model dirty, circuit clean")
                self.assertFalse(sh.phase[k])  # classified: masked by the value error
            else:
                # clean wrong decode: the circuit applies the decoded error's phase exactly
                self.assertFalse(sh.val[k], f"shot {k}: model clean (wrong decode), circuit dirty")
                self.assertEqual(bool(sh.phase_raw[k]),
                                 error_phase(de, mbuc[k]) != error_phase(errors[k], mbuc[k]),
                                 f"shot {k}: wrong-decode phase")
        if expect_all_ok:
            self.assertEqual(outs.count("ok"), len(outs))
        self.circuit_outs = outs
        return circuit, outs

    def test_gf16_exact_windows(self):
        """The exact decoder (depth t - 1 = 2, full windows) plus an explicit deeper stack."""
        self.check(15, 6, 4, 200, bm_depth=None, bm_dslack=None, bm_sslack=None,
                   expect_all_ok=True)
        self.check(15, 6, 4, 60, seed=10, bm_depth=4, bm_dslack=None, bm_sslack=None,
                   expect_all_ok=True)

    def test_gf16_default_options_match_model(self):
        _, outs = self.check(15, 6, 4, 300, seed=1)
        self.assertGreater(outs.count("ok"), 200)

    def test_gf32_mul42_engine(self):
        self.check(31, 8, 5, 120, seed=2, multiplier="mul42", bm_depth=None, bm_dslack=None,
                   bm_sslack=None, expect_all_ok=True)

    def test_gf32_default_depth2(self):
        self.check(31, 8, 5, 150, seed=3, bm_depth=2)

    def test_degree12_codex(self):
        """Degree 12 (codex streamed inverse, readable and masked; mul42), n = 4 and n = 6."""
        self.check(4095, 4, 12, 40, seed=4, inverse="codex", expect_all_ok=True)
        self.check(4095, 6, 12, 30, seed=5, inverse="codex", expect_all_ok=True)

    def test_degree12_exact(self):
        """n = 6 (t = 3): the exact depth is t - 1 = 2."""
        self.check(4095, 6, 12, 20, seed=6, inverse="codex", bm_depth=None, bm_dslack=None,
                   bm_sslack=None, expect_all_ok=True)

    def test_exact_dreg_width(self):
        """bm_dbits=None: the exact width (6 bits for n = 8) on the same circuit path."""
        self.check(31, 8, 5, 80, seed=7, bm_depth=None, bm_dslack=None, bm_sslack=None,
                   bm_dbits=None, expect_all_ok=True)

    def test_clean_wrong_decode_phase(self):
        """bm_dslack=0 (too narrow a discrepancy window) gives clean WRONG locators on GF(16):
        no value error, and the circuit's phase is exactly the phase of the error that Omega +
        Chien/Forney decode from that locator (checked per shot in ``check``)."""
        _, outs = self.check(15, 6, 4, 600, seed=11, bm_depth=None, bm_dslack=0, bm_sslack=None,
                             bm_dbits=None)
        self.assertGreater(outs.count("wrong"), 3)
        self.assertEqual(outs.count("dirty"), 0)

    def test_stack_overflow_is_value_error(self):
        """GF(16), depth 1, full windows, exact D: {3: 8, 9: 1, 11: 10} has two push rounds with
        nonzero alpha (required depth 2 = t - 1).  Push 2 evicts alpha_1 into A; the A erasure
        (MBU, assumes A = Bt_0 * G = 0 on a push round) leaves the HMR phase of a nonzero A
        uncorrected, and the reverse pass cannot undo the evicted update, so Lam/Bt stay dirty:
        every shot is a VALUE error; its phase is classified away (``phase`` all 0) and
        ``phase_raw`` carries a corrupted phase.  The exact depth decodes it cleanly."""
        e = {3: 8, 9: 1, 11: 10}
        f = Field(Params(m=15, n=6, degree=4))
        from vqcc.dqi_slotfree_model import SlotFreeOptions, required_depth
        self.assertEqual(required_depth(f, syndromes(f, e)), 2)
        with self.assertRaisesRegex(Dirty, r"^round 4: A erasure"):
            bm_forward(f, syndromes(f, e), SlotFreeOptions(1, None, None, None))
        errors = [e] * 64
        *_, sh = self.run_shots(15, 6, 4, errors, seed=12, bm_depth=1, bm_dslack=None,
                                bm_sslack=None, bm_dbits=None)
        self.assertTrue(sh.val.all())
        self.assertFalse(sh.phase.any())
        # measurement-dependent: 42 of these 64 shots (seeded) carry a raw phase fault
        self.assertTrue(0 < int(sh.phase_raw.sum()) < 64, int(sh.phase_raw.sum()))
        self.check(15, 6, 4, 0, seed=12, errors=errors, bm_depth=None, bm_dslack=None,
                   bm_sslack=None, bm_dbits=None, expect_all_ok=True)

    def test_variant(self):
        v = DqiParams(bm="slotfree").variant()
        self.assertEqual((v["bm"], v["bm_depth"], v["bm_dslack"], v["bm_sslack"]),
                         ("slotfree", 1, 1, 0))
        with self.assertRaises(ValueError):
            DqiParams(bm="bogus").bm_impl
        with self.assertRaises(ValueError):
            DqiParams(bm="slotfree", bm_depth=0).slotfree_options


@unittest.skipIf(km is None, "kickmix not installed")
class SlotFreeOpStream(OpStreamProvenance):
    """The same op-stream physical-validity scan on slot-free circuits."""

    def test_scan(self):
        self._scan(6, 15, 4, "kickmix", bm="slotfree")

    def test_scan_own_multiplier(self):
        self._scan(6, 15, 4, "mul42", bm="slotfree", bm_depth=2)

    def test_scan_degree12_round3b_b2(self):
        self.skipTest("bennett-only variant")

    def test_scan_degree12_round3a(self):
        self.skipTest("bennett-only variant")

    def test_scan_degree12_round3(self):
        self._scan(4, 4095, 12, "auto", inverse="codex", bm="slotfree")



@unittest.skipIf(km is None, "kickmix not installed")
class SlotFreeFullInstance(unittest.TestCase):
    """Full instance (m 4095, n 70, degree 12) static counts of the round-4 default."""

    def test_default_is_slotfree_depth1(self):
        """Round 4 (``ROUND4``): the BM family's default is the slot-free BM, depth 1.  Since
        round 5 the full-instance default decoder was pmjb (tests/test_dqi_pmjb.py), since gu7 it is
        gu (tests/test_dqi_gu6.py)."""
        from vqcc.dqi_circuit import ROUND4

        p = DqiParams(**ROUND4)
        self.assertEqual((p.decoder_impl, p.bm_impl, p.bm_depth, p.bm_dslack, p.bm_sslack,
                          p.bm_dbits), ("bm", "slotfree", 1, 1, 0, 7))
        self.assertEqual(DqiParams().decoder_impl, "gu")
        self.assertEqual(DqiParams(m=15, n=6, degree=4).decoder_impl, "bm")

    def test_forward_cost_and_peak(self):
        from vqcc.dqi_slotfree_model import SlotFreeOptions, dwin, swin, uwin

        from vqcc.dqi_circuit import ROUND4

        c = build_dqi_circuit(DqiParams(**ROUND4), stop_after="bm_forward")
        o, t = SlotFreeOptions(), 35
        products = sum(dwin(r, t, o) + 1 + 1 + uwin(r, t) + 1 for r in range(70))
        swaps = sum(swin(r, t, o) + 1 for r in range(70))
        self.assertEqual((products, swaps), (2727, 1364))
        # products x 42 + per round: inverse 66 + masked inverse 69, CSWAPs (swap window + push
        # 12), M = cswap(A, 1/A) twice 24, zero tests 2 x 11 + 1 AND, two 7-bit comparators 6 +
        # controlled comparator 7, controlled 7-bit increment 8
        per_round = 66 + 69 + 12 + 24 + 23 + 6 + 6 + 7 + 8
        self.assertEqual(c.operation_statistics().num_toffoli_like,
                         products * 42 + swaps * 12 + 70 * per_round)
        self.assertEqual(c.operation_statistics().num_toffoli_like, 146372)
        # alloc: S 840 + Lam 432 + Bt 432 + Dreg 7 + stack 12 = 1,723; round working peak 47
        # (no M register: M lives in A's qubits)
        self.assertEqual(c.num_qubits, 1723 + 47)
        exact = build_dqi_circuit(DqiParams(**ROUND4, bm_dbits=None), stop_after="bm_forward")
        self.assertEqual((exact.operation_statistics().num_toffoli_like, exact.num_qubits),
                         (146372 + 70 * 4, 1771))

    def test_total(self):
        from vqcc.dqi_circuit import ROUND4

        c = build_dqi_circuit(DqiParams(**ROUND4))
        # forward 146,372; Omega 2 x 28,062; Chien 4095 x 80; the reverse pass mirrors the forward
        # (its A product replaces the forward's MBU erase) except that f is erased by del_and
        # instead of computed by init_and: -1 per round
        self.assertEqual(c.operation_statistics().num_toffoli_like,
                         2 * 146372 + 2 * 28062 + 4095 * 80 - 70)
        self.assertEqual(c.operation_statistics().num_toffoli_like, 676398)
        self.assertEqual(c.num_qubits, 1770)

    def test_exact_preset_counts(self):
        """DqiParams(**SLOTFREE_EXACT): depth 34 = t - 1 (+33 x 12 stack qubits, +33 x 12 CSWAPs
        per push in each direction), full windows, 8-bit D."""
        from vqcc.dqi_circuit import SLOTFREE_EXACT

        p = DqiParams(**SLOTFREE_EXACT)
        self.assertEqual(p.slotfree_options.depth, 34)
        self.assertEqual(p.variant()["bm_depth"], 34)
        c = build_dqi_circuit(p)
        self.assertEqual((c.num_qubits, c.operation_statistics().num_toffoli_like), (2167, 790214))
        d1 = build_dqi_circuit(DqiParams(**{**SLOTFREE_EXACT, "bm_depth": 1}))
        self.assertEqual((d1.num_qubits, d1.operation_statistics().num_toffoli_like),
                         (2167 - 33 * 12, 790214 - 70 * 2 * 33 * 12))

    def test_dreg_wrap_counterexample(self):
        """The default 7-bit D wraps only for <= 3 errors.  {1574: 3071, 179: 3193} (2 errors) has a
        genuine push at round 2 (nonzero alpha, held by the depth-1 stack); at round 68 the true
        D = 64 wraps to -64, so round 68 is a false push round (alpha = 0) that evicts round 2's
        alpha into A: the A erasure fails (its HMR phase is left uncorrected) and the reverse
        pass cannot undo round 2's update, so the workspace stays dirty.  Every shot is a VALUE
        error (classified phase 0; the raw phase is corrupted too).  A deep stack or the exact
        width decodes it."""
        from vqcc.dqi_slotfree_model import SlotFreeOptions, push_trace

        f = Field(Params())
        e = {1574: 3071, 179: 3193}
        S = syndromes(f, e)
        self.assertEqual(push_trace(f, S), [(2, True)])
        with self.assertRaisesRegex(Dirty, r"^round 68: A erasure"):
            bm_forward(f, S, SlotFreeOptions())
        bm_forward(f, S, SlotFreeOptions(depth=34))
        bm_forward(f, S, SlotFreeOptions(dbits=None))
        from vqcc.dqi_circuit import ROUND4

        p = DqiParams(**ROUND4)
        c = build_dqi_circuit(p)
        rng = np.random.default_rng(13)
        errors = [e] * 16 + [random_error(f, rng, 35) for _ in range(8)]
        mbuc = rng.integers(0, 1 << 12, size=(len(errors), 4095)).astype(np.int64)
        sh = simulate_shots(c, Params(), f, errors, mbuc)
        self.assertTrue(sh.val[:16].all())
        self.assertFalse(sh.phase.any())
        # measurement-dependent raw phase fault: 7 of these 16 shots (seeded)
        self.assertTrue(0 < int(sh.phase_raw[:16].sum()) < 16, int(sh.phase_raw[:16].sum()))
        self.assertFalse(sh.val[16:].any())   # control: weight-35 shots decode cleanly
        self.assertFalse(sh.phase_raw[16:].any())


if __name__ == "__main__":
    unittest.main()
