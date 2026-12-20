"""Linear shared-pool loader on synthetic random tables (no competition data).

The exact basis-state + phase simulator of ``test_dfthcsos_qrom_basis`` runs the real gate
sequence (XOR result, clean workspace, no phase, unchanged selection, Toffoli tally == count);
with kickmix installed the built circuit is also run through ``kickmix.Simulator``.
"""

from __future__ import annotations

import unittest

import numpy as np

from tests.test_dfthcsos_qrom_basis import BasisSim
from vqcc import dfthcsos_linloader as ll
from vqcc import dfthcsos_mcsearch as ms

try:  # pragma: no cover - optional
    import kickmix as km
except Exception:  # noqa: BLE001
    km = None


def run_basis(circ, F, reps=3, seed=0):
    F = np.asarray(F, dtype=bool)
    rows, m = F.shape
    rng = np.random.default_rng(seed)
    addr = np.tile(np.arange(rows, dtype=np.int64), reps)
    shots = len(addr)
    sel = [("s", i) for i in range(circ.n)]
    targets = [("t", i) for i in range(m)]
    em = BasisSim(shots, rng, protected=sel)
    for i, s in enumerate(sel):
        em.v[s] = ((addr >> i) & 1).astype(bool)
    z = rng.integers(0, 2, size=(shots, m)).astype(bool)
    for i, t in enumerate(targets):
        em.v[t] = z[:, i].copy()
    before = {s: em.v[s].copy() for s in sel}
    ll.emit(em, circ, sel, targets)
    assert not em.cond and em.alive == 0, "workspace left allocated"
    assert not em.phase.any(), "phase kickback"
    for s in sel:
        assert np.array_equal(em.v[s], before[s]), "selection changed"
    for i, t in enumerate(targets):
        assert np.array_equal(em.v[t], z[:, i] ^ F[addr, i]), f"bit {i} wrong"
    assert np.all(em.toff == em.toff[0]), "Toffoli count depends on the shot"
    return int(em.toff[0]), em.peak


class DeltaTests(unittest.TestCase):
    def test_file_tables_are_xor_deltas(self):
        rng = np.random.default_rng(5)
        words = rng.integers(0, 256, size=(30, 11), dtype=np.int64)
        t = ll.file_tables(words, 4)
        self.assertEqual(t.shape, (3, 30, 4))
        pad = np.zeros((30, 12), dtype=np.int64)
        pad[:, :11] = words
        acc = np.zeros((30, 4), dtype=np.int64)
        for k in range(3):
            acc ^= t[k]  # the registers after file k hold batch k
            self.assertTrue(np.array_equal(acc, pad[:, 4 * k:4 * k + 4]))
        bits = ll.file_bits(words, 4, 8)
        self.assertEqual(bits[0].shape, (30, 32))


class EmitTests(unittest.TestCase):
    def test_random_tables_basis_exact(self):
        rng = np.random.default_rng(11)
        for trial in range(12):
            n = int(rng.integers(3, 7))
            rows = int(rng.integers((1 << (n - 1)) + 1, (1 << n) + 1))
            m = int(rng.integers(1, 9))
            K = int(rng.integers(1 << (n - 1), 1 << n))  # enough pool to express any table
            F = rng.integers(0, 2, size=(rows, m)).astype(np.uint8)
            if trial % 3 == 0:
                F[:, 0] = 0  # dead column
            c = ll.construct(F, n, K, tries=2, seed=trial)
            cnt = ll.count(c, m)
            toff, peak = run_basis(c, F, seed=trial)
            self.assertEqual(toff, cnt["toffoli"])
            self.assertEqual(cnt["toffoli"], cnt["ands"] - cnt["degenerate"])
            self.assertLessEqual(peak, K)
            self.assertEqual(peak, cnt["ancilla"])

    def test_degenerate_and_subset_forms(self):
        # n = 3 address bits (signals 1..3), 4 pool gates (signals 4..7), products after
        n = 3
        gates = [((1, 2), (1, 2)),        # u == v: linear x1 + x2
                 ((1,), (2, 3)),          # disjoint
                 ((1, 5), (1, 3, 5)),     # u subset of v
                 ((2, 4, 6), (4,)),       # v subset of u
                 ((0,), (1, 3)),          # constant u = 1: linear
                 ((0, 2), (2,)),          # (1 + x2) x2 = 0
                 ((0, 1, 5), (0, 1, 5)),  # (1 + y)(1 + y) = 1 + y
                 ((0, 6, 7), (1, 4)),     # affine u, pool reads
                 ((0, 3), (0, 2, 7))]     # both affine
        kinds = ["p"] * 4 + ["q"] * 5
        first_prod = 1 + n + 4
        outs = [(0, 1, first_prod), (first_prod + 1, first_prod + 2, 5), (first_prod + 3, 7),
                (first_prod + 4, first_prod, 2), ()]
        c = ms.Circuit(n, gates, outs, kinds)
        rows = 8
        vals = ms.signal_values(c, rows)
        F = np.zeros((rows, len(outs)), dtype=np.uint8)
        for j, o in enumerate(outs):
            if o:
                F[:, j] = np.logical_xor.reduce(vals[:, list(o)], axis=1)
        cnt = ll.count(c, len(outs))
        self.assertEqual(cnt["degenerate"], 4)
        toff, peak = run_basis(c, F, reps=4)
        self.assertEqual(toff, cnt["toffoli"])
        self.assertEqual(toff, 5)
        self.assertEqual(peak, 4)

    def test_gate_kind(self):
        self.assertEqual(ll.gate_kind((1, 2), (2, 1)), ("lin", 0, frozenset({1, 2})))
        self.assertEqual(ll.gate_kind((0, 1), (1,)), ("lin", 0, frozenset()))
        self.assertEqual(ll.gate_kind((0, 1), (0, 1)), ("lin", 1, frozenset({1})))
        self.assertEqual(ll.gate_kind((0,), (0,)), ("lin", 1, frozenset()))
        self.assertEqual(ll.gate_kind((3,), (1, 1)), ("lin", 0, frozenset()))
        self.assertEqual(ll.gate_kind((1,), (2,))[0], "and")

    def test_score_formula(self):
        s = ll.score(10_446, 13, 8)  # not the real layout; formula only
        self.assertEqual(s["T"], 7_784 + 2 * 10_446)
        s5 = ll.score(10_875, 5, 8)
        self.assertEqual(s5["Q"], 431)
        self.assertAlmostEqual(s5["x"], 5.5765, places=3)
        self.assertEqual(ll.score(0, 4, 8)["Q"], 423)


class FamilyTests(unittest.TestCase):
    def _words(self):
        rng = np.random.default_rng(21)
        return rng.integers(0, 1 << 4, size=(40, 7), dtype=np.int64)

    def test_plan_family_exact_and_job_independent(self):
        words = self._words()
        p1 = ll.plan_family(words, 3, 4, tries=2, seed=5, jobs=1, cap=40)
        p2 = ll.plan_family(words, 3, 4, tries=2, seed=5, jobs=3, cap=40)
        self.assertEqual(len(p1.circuits), 3)
        self.assertEqual(p1.pool, 40 - 6 - 12)
        self.assertEqual([c.to_json() for c in p1.circuits], [c.to_json() for c in p2.circuits])
        self.assertEqual(p1.files, p2.files)
        self.assertEqual([f["seed"] for f in p1.files], [5, 1005, 2005])
        for c, F in zip(p1.circuits, ll.file_bits(words, 3, 4)):
            self.assertTrue(ms.verify(c, F)["ok"])
            toff, _ = run_basis(c, F, reps=1)
        self.assertEqual(p1.toffoli_one_pass, sum(f["toffoli"] for f in p1.files))
        self.assertLessEqual(p1.qubits, 40)
        other = ll.plan_family(words, 3, 4, tries=2, seed=6, cap=40)
        self.assertEqual([f["seed"] for f in other.files], [6, 1006, 2006])

    def test_plan_family_refusals(self):
        words = self._words()
        with self.assertRaises(ValueError):
            ll.plan_family(words, 3, 4, cap=18)  # 6 + 12 leaves no pool
        with self.assertRaises(ValueError):
            ll.plan_family(words, 3, 3)  # words >= 2**brot
        with self.assertRaises(ValueError):
            ll.plan_family(words, 3, 4, tries=0)

    def test_bilinear_d_construct_and_plan(self):
        words = self._words()
        p0 = ll.plan_family(words, 3, 4, tries=2, seed=5, cap=40)
        pd0 = ll.plan_family(words, 3, 4, tries=2, seed=5, cap=40, bilinear_d=0)
        self.assertEqual([c.to_json() for c in p0.circuits], [c.to_json() for c in pd0.circuits])
        self.assertEqual(p0.report(), pd0.report())
        p1 = ll.plan_family(words, 3, 4, tries=2, seed=5, jobs=2, cap=40, bilinear_d=4)
        p1b = ll.plan_family(words, 3, 4, tries=2, seed=5, jobs=1, cap=40, bilinear_d=4)
        self.assertEqual([c.to_json() for c in p1.circuits], [c.to_json() for c in p1b.circuits])
        for c, F in zip(p1.circuits, ll.file_bits(words, 3, 4)):
            self.assertTrue(ms.verify(c, F)["ok"])
        F = ll.file_bits(words, 3, 4)[0]
        n = int(np.ceil(np.log2(F.shape[0])))
        c = ll.construct(F, n, 20, tries=2, seed=1, bilinear_d=4)
        v = ms.verify(c, F)
        self.assertTrue(v["ok"])
        self.assertLessEqual(v["peak_live"], 20)

    def test_negative_bilinear_d_refused(self):
        words = self._words()
        with self.assertRaises(ValueError):
            ll.plan_family(words, 3, 4, cap=40, bilinear_d=-1)
        with self.assertRaises(ValueError):
            ll.construct(ll.file_bits(words, 3, 4)[0], 6, 20, bilinear_d=-1)

    def test_price_formula(self):
        class P:
            batch_size, brot, toffoli_one_pass, ancilla, qubits, files = 4, 8, 11_123.0, 85, 128, [0] * 19
        heur = {"T": 7_784, "persistent": 87, "temporary": 304}
        pr = ll.price(P, heur)
        self.assertEqual((pr["T"], pr["Q"]), (7_784 + 2 * 11_123, 423))
        self.assertEqual(pr["product"], pr["T"] * pr["Q"])
        s = ll.score(11_123, 4, 8)
        self.assertEqual((s["T"], s["Q"]), (pr["T"], pr["Q"]))


@unittest.skipIf(km is None, "kickmix is not installed")
class KickmixTests(unittest.TestCase):
    def test_kickmix_matches(self):
        rng = np.random.default_rng(3)
        rows, j, brot, n, K = 45, 2, 3, 6, 10
        table = rng.integers(0, 1 << brot, size=(rows, j), dtype=np.int64)
        F = ms.table_bits(table, brot)
        c = ll.construct(F, n, K, tries=2)
        circ = ll.build_circuit(c, j, brot)
        reps = 16
        sim = km.Simulator(batch_size=rows * reps, debug_print=False, seed=1, counting_operations=True)
        sim.use_same_registers_as(circ)
        regs = circ.register_data
        addr = np.tile(np.arange(rows), reps)
        sim.write_across_shots(regs["selection"], ((addr[None, :] >> np.arange(n)[:, None]) & 1).astype(bool))
        sim.do(circ)
        self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
        for jj in range(j):
            got = (1 << np.arange(brot)) @ sim.read_across_shots(regs[f"word_{jj}"]).astype(np.int64)
            self.assertTrue(np.array_equal(got, table[addr, jj]))
        cnt = ll.count(c, j * brot)
        toff = sim.operation_statistics().num_toffoli_like / (rows * reps)
        self.assertAlmostEqual(toff, cnt["toffoli"], delta=1e-9)
        self.assertEqual(circ.num_qubits, cnt["qubits"])


if __name__ == "__main__":
    unittest.main()
