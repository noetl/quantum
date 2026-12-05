"""Round 4 slot-free BM circuit (``DqiParams(bm="slotfree")``) against its classical model."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from vqcc.dqi_decoder_model import Field, Params, random_error, syndromes
from vqcc.dqi_slotfree_model import Dirty, bm_forward, locator, proportional

if km is not None:
    from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
    from tests.test_dqi_circuit import OpStreamProvenance


def simulate_shots(circuit, p: Params, f: Field, errors, mbuc, seed=1234):
    """Per-shot (value_error, phase_error) arrays and the Toffoli count."""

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
    phase = sim.read_phase_flipped_across_shots()
    diff = sim.read_across_shots(sq) ^ bits(synd)
    junk = sim.read_across_shots(anc) if len(anc) else np.zeros((0, batch), dtype=bool)
    val = diff.any(axis=0) | junk.any(axis=0)
    expect = np.array([sum(bin(v & int(mbuc[s, j])).count("1") for j, v in e.items()) & 1
                       for s, e in enumerate(errors)], dtype=bool)
    return val, (phase ^ expect) & ~val, sim.operation_statistics().num_toffoli_like


def model_outcome(f, e, o):
    """'ok' (exact decode, clean), 'dirty' (value error), 'wrong' (clean, wrong locator)."""

    try:
        st = bm_forward(f, syndromes(f, e), o)
    except Dirty:
        return "dirty"
    return "ok" if proportional(f, st.lam, locator(f, e)) else "wrong"


@unittest.skipIf(km is None, "kickmix not installed")
class SlotFreeCircuit(unittest.TestCase):
    def check(self, m, n, degree, shots, seed=0, expect_all_ok=False, **kw):
        p = Params(m=m, n=n, degree=degree)
        f = Field(p)
        dp = DqiParams(m=m, n=n, degree=degree, bm="slotfree", **kw)
        circuit = build_dqi_circuit(dp)
        rng = np.random.default_rng(seed)
        errors = [random_error(f, rng, int(rng.integers(0, p.t + 1))) for _ in range(shots)]
        errors += [random_error(f, rng, w) for w in range(p.t + 1)]
        mbuc = rng.integers(0, 1 << degree, size=(len(errors), m)).astype(np.int64)
        val, ph, tof = simulate_shots(circuit, p, f, errors, mbuc)
        outs = [model_outcome(f, e, dp.slotfree_options) for e in errors]
        for k, out in enumerate(outs):
            if out == "ok":
                self.assertEqual((bool(val[k]), bool(ph[k])), (False, False), f"shot {k} {errors[k]}")
            elif out == "dirty":
                self.assertTrue(val[k], f"shot {k}: model dirty, circuit clean")
            else:
                self.assertFalse(val[k], f"shot {k}: model clean (wrong decode), circuit dirty")
        if expect_all_ok:
            self.assertEqual(outs.count("ok"), len(outs))
        return circuit, outs

    def test_gf16_exact_windows(self):
        _, outs = self.check(15, 6, 4, 200, bm_depth=4, bm_dslack=None, bm_sslack=None,
                             expect_all_ok=True)

    def test_gf16_default_options_match_model(self):
        _, outs = self.check(15, 6, 4, 300, seed=1)
        self.assertGreater(outs.count("ok"), 200)

    def test_gf32_mul42_engine(self):
        self.check(31, 8, 5, 120, seed=2, multiplier="mul42", bm_depth=3, bm_dslack=None,
                   bm_sslack=None, expect_all_ok=True)

    def test_gf32_default_depth2(self):
        self.check(31, 8, 5, 150, seed=3, bm_depth=2)

    def test_degree12_codex(self):
        """Degree 12 (codex streamed inverse, readable and masked; mul42), n = 4 and n = 6."""
        self.check(4095, 4, 12, 40, seed=4, inverse="codex", expect_all_ok=True)
        self.check(4095, 6, 12, 30, seed=5, inverse="codex", expect_all_ok=True)

    def test_degree12_depth2_exact(self):
        self.check(4095, 6, 12, 20, seed=6, inverse="codex", bm_depth=2, bm_dslack=None,
                   bm_sslack=None, expect_all_ok=True)

    def test_exact_dreg_width(self):
        """bm_dbits=None: the exact width (6 bits for n = 8) on the same circuit path."""
        self.check(31, 8, 5, 80, seed=7, bm_depth=3, bm_dslack=None, bm_sslack=None,
                   bm_dbits=None, expect_all_ok=True)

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


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(km is None, "kickmix not installed")
class SlotFreeFullInstance(unittest.TestCase):
    """Full instance (m 4095, n 70, degree 12) static counts of the round-4 default."""

    def test_default_is_slotfree_depth1(self):
        p = DqiParams()
        self.assertEqual((p.bm_impl, p.bm_depth, p.bm_dslack, p.bm_sslack, p.bm_dbits),
                         ("slotfree", 1, 1, 0, 7))

    def test_forward_cost_and_peak(self):
        from vqcc.dqi_slotfree_model import SlotFreeOptions, dwin, swin, uwin

        c = build_dqi_circuit(DqiParams(), stop_after="bm_forward")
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
        exact = build_dqi_circuit(DqiParams(bm_dbits=None), stop_after="bm_forward")
        self.assertEqual((exact.operation_statistics().num_toffoli_like, exact.num_qubits),
                         (146372 + 70 * 4, 1771))

    def test_total(self):
        c = build_dqi_circuit(DqiParams())
        # forward 146,372; Omega 2 x 28,062; Chien 4095 x 80; the reverse pass mirrors the forward
        # (its A product replaces the forward's MBU erase) except that f is erased by del_and
        # instead of computed by init_and: -1 per round
        self.assertEqual(c.operation_statistics().num_toffoli_like,
                         2 * 146372 + 2 * 28062 + 4095 * 80 - 70)
        self.assertEqual(c.operation_statistics().num_toffoli_like, 676398)
        self.assertEqual(c.num_qubits, 1770)
