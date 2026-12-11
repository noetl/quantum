"""Cached-product loader on synthetic random tables (no competition data).

The exact basis-state + phase simulator of ``test_dfthcsos_qrom_basis`` checks the real gate
sequence (XOR result, clean workspace, no phase, unchanged selection, Toffoli tally == count);
with kickmix installed the built circuit is also run through ``kickmix.Simulator``.
"""

from __future__ import annotations

import unittest

import numpy as np

from tests.test_dfthcsos_qrom_basis import BasisSim
from vqcc import dfthcsos_cploader as cp
from vqcc import dfthcsos_qrom as q

try:  # pragma: no cover - optional
    import kickmix as km
except Exception:  # noqa: BLE001
    km = None


def run_basis(table, brot, p, reps=3, seed=0):
    table = np.asarray(table, dtype=np.int64)
    rng = np.random.default_rng(seed)
    num_addresses, j_count = table.shape
    vals = q.pack_rows(table, brot)
    addr = np.tile(np.arange(num_addresses, dtype=np.int64), reps)
    shots = len(addr)
    sel = [("s", i) for i in range(p.n)]
    targets = [("t", i) for i in range(j_count * brot)]
    em = BasisSim(shots, rng, protected=sel)
    for i, s in enumerate(sel):
        em.v[s] = ((addr >> i) & 1).astype(bool)
    z = rng.integers(0, 2, size=(shots, len(targets))).astype(bool)
    for i, t in enumerate(targets):
        em.v[t] = z[:, i].copy()
    before = {s: em.v[s].copy() for s in sel}
    cp.emit(em, p, sel, targets)
    assert not em.cond and em.alive == 0
    assert not em.phase.any(), "phase kickback"
    for s in sel:
        assert np.array_equal(em.v[s], before[s]), "selection changed"
    bits = cp.table_bits(table, brot)
    for i, t in enumerate(targets):
        assert np.array_equal(em.v[t], z[:, i] ^ bits[addr, i].astype(bool)), f"bit {i} wrong"
    return em.toff, em.peak


class GF2Tests(unittest.TestCase):
    def test_cr_and_anf(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            m = rng.integers(0, 2, size=(int(rng.integers(1, 9)), int(rng.integers(1, 9)))).astype(np.uint8)
            g, c = cp.cr_decompose(m)
            self.assertTrue(np.array_equal((g.astype(int) @ c.astype(int)) % 2, m))
            self.assertEqual(g.shape[1], cp.rank(m))
        v = rng.integers(0, 2, 16).astype(np.uint8)
        masks = cp.anf(v)
        for x in range(16):
            self.assertEqual(sum(1 for s in masks if s & x == s) % 2, v[x])


class PlanTests(unittest.TestCase):
    def test_random_tables_basis_exact(self):
        rng = np.random.default_rng(11)
        for case in range(24):
            n = int(rng.integers(2, 8))
            rows = int(rng.integers(2 ** (n - 1) + 1, 2 ** n + 1))
            brot = int(rng.integers(1, 5))
            j = int(rng.integers(1, 4))
            table = rng.integers(0, 1 << brot, size=(rows, j), dtype=np.int64)
            if case % 4 == 1:
                table[rng.random(rows) < 0.5] = 0
            b = int(rng.integers(0, n + 1))
            share = bool(case % 2)
            p = cp.plan(table, brot, b, share=share, seed=case)
            c = cp.count(p)
            toff, peak = run_basis(table, brot, p, seed=case)
            with self.subTest(case=case, n=n, rows=rows, b=b, share=share):
                self.assertAlmostEqual(toff.mean(), c["toffoli"], delta=1e-9)
                self.assertEqual(peak, c["ancilla"])

    def test_sharing_never_hurts_and_beats_rows_when_wide(self):
        rng = np.random.default_rng(5)
        table = rng.integers(0, 16, size=(250, 3), dtype=np.int64)  # m = 12, 8 bits of address
        plain = cp.count(cp.plan(table, 4, 5, share=False))
        shared = cp.count(cp.plan(table, 4, 5, share=True))
        self.assertLessEqual(shared["toffoli"], plain["toffoli"])
        # 32-row slices of 12 bits: rank <= 12 per slice, far below one Toffoli per row
        self.assertLess(plain["toffoli"], 250 * 0.6)

    def test_bounds_sanity(self):
        bd = cp.bounds(1753, 5, 8)
        self.assertEqual(bd["unary"], 1751)
        self.assertLess(bd["chained_lb"], bd["tensor_lb"])
        self.assertTrue(bd["slice_ub"][6]["fits"])
        self.assertFalse(bd["slice_ub"][7]["fits"])


@unittest.skipIf(km is None, "kickmix is not installed")
class KickmixTests(unittest.TestCase):
    def test_kickmix_matches(self):
        rng = np.random.default_rng(3)
        rows, j, brot, b = 45, 2, 3, 3
        table = rng.integers(0, 1 << brot, size=(rows, j), dtype=np.int64)
        p = cp.plan(table, brot, b)
        circ = cp.build_circuit(table, brot, b, p=p)
        n = p.n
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
        toff = sim.operation_statistics().num_toffoli_like / (rows * reps)
        self.assertAlmostEqual(toff, cp.count(p)["toffoli"], delta=1e-9)
        self.assertEqual(circ.num_qubits, cp.count(p)["qubits"])


if __name__ == "__main__":
    unittest.main()
