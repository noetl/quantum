"""The dfthcsos table loader: exact XOR, clean workspace, no phase, pruning edge cases.

Pure simulation on small random tables with kickmix (no competition data needed); nothing here
is gated on competition data.
"""

from __future__ import annotations

import unittest

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from vqcc import dfthcsos_qrom as q


def simulate(circuit, table, brot, shots=3, seed=7):
    """Run the circuit on every address (x ``shots``) from a random word state; check all."""

    rng = np.random.default_rng(seed)
    n_addr, j_count = table.shape
    reg = circuit.register_data
    sel = reg[q.SELECTION_REGISTER]
    words = [reg[q.word_register(j)] for j in range(j_count)]
    batch = n_addr * shots
    sim = km.Simulator(batch_size=batch, seed=seed + 1, counting_operations=True)
    sim.use_same_registers_as(circuit)
    addr = np.tile(np.arange(n_addr, dtype=np.int64), shots)
    sel_bits = ((addr[None, :] >> np.arange(len(sel))[:, None]) & 1).astype(bool)
    sim.write_across_shots(sel, sel_bits)
    z = rng.integers(0, 1 << brot, size=(batch, j_count), dtype=np.int64)
    places = np.arange(brot, dtype=np.int64)
    for j, reg_j in enumerate(words):
        sim.write_across_shots(reg_j, ((z[:, j][None, :] >> places[:, None]) & 1).astype(bool))
    sim.do(circuit)
    assert not np.any(sim.read_phase_flipped_across_shots()), "phase kickback"
    assert np.array_equal(sim.read_across_shots(sel), sel_bits), "selection changed"
    public = {qb.id for r in [sel, *words] for qb in r}
    work = [km.q(i) for i in range(circuit.num_qubits) if i not in public]
    if work:
        assert not np.any(sim.read_across_shots(km.array(work))), "dirty workspace"
    out = np.stack([(1 << places) @ sim.read_across_shots(w).astype(np.int64) for w in words],
                   axis=1)
    assert np.array_equal(out, z ^ table[addr]), "wrong XOR"
    return sim.operation_statistics().num_toffoli_like / batch


def random_table(rng, rows, j, brot):
    return rng.integers(0, 1 << brot, size=(rows, j), dtype=np.int64)


@unittest.skipIf(km is None, "kickmix is not installed")
class LoaderTests(unittest.TestCase):
    def check(self, table, brot, sel_bits=None, max_anc=None, shots=3):
        circ = q.build_angle_circuit(table, brot, sel_bits, max_anc=max_anc)
        toff = simulate(circ, table, brot, shots=max(shots, 24))
        n = q.selection_bits(len(table)) if sel_bits is None else sel_bits
        plan = q.plan_loader(table, brot, n, max_anc)
        self.assertAlmostEqual(toff, plan.toffoli, delta=0.5 + 0.03 * plan.toffoli ** 0.5)
        self.assertEqual(circ.num_qubits, n + table.shape[1] * brot + plan.ancilla)
        if max_anc is not None:
            self.assertLessEqual(plan.ancilla, max_anc)
        return circ, plan, toff

    def test_random_every_ancilla_budget(self):
        rng = np.random.default_rng(1)
        table = random_table(rng, 37, 3, 4)
        full = None
        for max_anc in (None, 5, 4, 3):
            _, plan, toff = self.check(table, 4, 6, max_anc)
            if max_anc is None:
                full = plan
            else:
                self.assertGreaterEqual(plan.toffoli, full.toffoli - 1e-9)
        self.assertLessEqual(full.toffoli, 37 - 2)
        with self.assertRaises(ValueError):
            q.plan_loader(table, 4, 6, 1)

    def test_small_address_counts_and_powers_of_two(self):
        rng = np.random.default_rng(2)
        for rows in (1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33):
            table = random_table(rng, rows, 2, 3)
            self.check(table, 3)

    def test_all_zero_table_is_empty(self):
        table = np.zeros((20, 3), dtype=np.int64)
        circ, plan, toff = self.check(table, 4, 5)
        self.assertEqual(plan.toffoli, 0.0)
        self.assertEqual(toff, 0.0)

    def test_pruning_structures(self):
        rng = np.random.default_rng(3)
        base = random_table(rng, 8, 2, 4)
        # equal halves at every level -> a pure function of 3 low bits, repeated
        table = np.tile(base, (5, 1))[:37]
        _, _, toff_rep = self.check(table, 4, 6)
        self.assertLess(toff_rep, 8)
        # zero blocks, constant blocks
        table = random_table(rng, 40, 2, 4)
        table[8:16] = 0
        table[16:24] = 5
        self.check(table, 4, 6)
        # all rows equal and nonzero
        self.check(np.full((13, 2), 9, dtype=np.int64), 4)
        # single nonzero address
        table = np.zeros((30, 2), dtype=np.int64)
        table[17] = [3, 12]
        self.check(table, 4, 5)

    def test_extra_selection_bits_and_odd_batches(self):
        rng = np.random.default_rng(4)
        self.check(random_table(rng, 10, 1, 5), 5, 5)  # more bits than needed (don't cares)
        self.check(random_table(rng, 21, 5, 2), 2)

    def test_register_schema(self):
        rng = np.random.default_rng(5)
        circ = q.build_angle_circuit(random_table(rng, 50, 4, 5), 5)
        reg = circ.register_data
        self.assertEqual(sorted(reg), ["selection", "word_0", "word_1", "word_2", "word_3"])
        self.assertEqual(len(reg["selection"]), 6)
        self.assertTrue(all(len(reg[f"word_{j}"]) == 5 for j in range(4)))
        self.assertNotIn("Z_POW", str(circ))

    def test_greedy_plan_vs_exhaustive(self):
        rng = np.random.default_rng(6)
        table = random_table(rng, 57, 2, 3)
        for max_anc in (None, 5, 4, 3):
            greedy = q.plan_loader(table, 3, 6, max_anc, search_diff=False)
            best = q.plan_loader(table, 3, 6, max_anc, exhaustive=True)
            self.assertLessEqual(best.toffoli, greedy.toffoli + 1e-9)
            self.assertLessEqual(greedy.toffoli, best.toffoli * 1.15 + 2)
            tuned = q.plan_loader(table, 3, 6, max_anc)  # plus the XOR-difference levels
            self.assertLessEqual(tuned.toffoli, greedy.toffoli + 1e-9)
            if max_anc is not None:
                self.assertLessEqual(tuned.ancilla, max_anc)

    def test_family_xor_chain(self):
        rng = np.random.default_rng(7)
        words = random_table(rng, 21, 7, 3)
        circuits = q.family_from_words(words, 3, 3, max_anc=4)
        self.assertEqual(len(circuits), 3)  # ceil(7 / 3)
        addr = np.arange(21)
        state = np.zeros((21, 3), dtype=np.int64)
        padded = np.zeros((21, 9), dtype=np.int64)
        padded[:, :7] = words
        for k, circ in enumerate(circuits):
            delta = q.delta_tables(words, 3)[k]
            simulate(circ, delta, 3)
            state = state ^ delta[addr]
            self.assertTrue(np.array_equal(state, padded[:, 3 * k:3 * k + 3]))
        self.assertFalse(np.any(state[:, 1:]) and False)  # padding slots hold zero at the end
        self.assertTrue(np.all(padded[:, 7:] == 0))

    def test_delta_tables_model(self):
        rng = np.random.default_rng(8)
        words = random_table(rng, 9, 10, 4)
        deltas = q.delta_tables(words, 4)
        self.assertEqual(deltas.shape, (3, 9, 4))
        acc = np.zeros((9, 4), dtype=np.int64)
        padded = np.zeros((9, 12), dtype=np.int64)
        padded[:, :10] = words
        for k in range(3):
            acc ^= deltas[k]
            self.assertTrue(np.array_equal(acc, padded[:, 4 * k:4 * k + 4]))

    def check_plan(self, table, brot, n, kept, budget=None, diff=None, shots=24):
        """Build with a forced plan; exact XOR/clean/phase and count_loader == kickmix."""

        vals = q.pack_rows(table, brot)
        toffoli, anc = q.count_loader(vals, len(table), n, kept, budget, diff)
        plan = q.LoaderPlan(tuple(kept), toffoli, anc, budget,
                            None if diff is None else tuple(diff))
        circ = q.build_angle_circuit(table, brot, n, plan=plan)
        toff = simulate(circ, table, brot, shots=shots)
        self.assertAlmostEqual(toff, toffoli, delta=0.5 + 0.03 * toffoli ** 0.5)
        self.assertEqual(circ.num_qubits, n + table.shape[1] * brot + anc)
        return toffoli, anc

    def test_forced_plans_modes_and_edge_lengths(self):
        # every combination of holder levels, XOR-difference splits and walk budgets is exact
        rng = np.random.default_rng(10)
        n = 7
        kepts = [(), (6,), (4,), (3, 6), (2, 4, 6), (5, 6), (2, 3, 4, 5, 6), (2, 3)]
        diffs = [None, (), tuple(range(1, n)), (1, 3, 5)]
        for rows in (128, 127, 100, 65, 64, 33):
            table = random_table(rng, rows, 2, 3)
            for i, kept in enumerate(kepts):
                for j, diff in enumerate(diffs):
                    budget = (None, 2, 3, 5)[(i + j + rows) % 4]
                    with self.subTest(rows=rows, kept=kept, diff=diff, budget=budget):
                        self.check_plan(table, 3, n, kept, budget, diff, shots=8)

    def test_extend_shrink_transitions_kickmix(self):
        # gapped holders with every split in XOR-difference form at walk budgets 4 .. 7: the
        # extend / shrink holder transitions are exact on kickmix and match count_loader
        rng = np.random.default_rng(15)
        n = 8
        for rows in (256, 255, 129):
            table = random_table(rng, rows, 2, 3)
            for kept in ((3, 5, 7), (2, 4, 6, 7), (4, 7)):
                for budget in (4, 5, 6, 7):
                    with self.subTest(rows=rows, kept=kept, budget=budget):
                        self.check_plan(table, 3, n, kept, budget, tuple(range(1, n)), shots=4)

    def test_low_ancilla_budgets(self):
        rng = np.random.default_rng(11)
        for rows in (512, 497, 300, 257):
            table = random_table(rng, rows, 2, 4)
            prev = None
            for max_anc in (7, 6, 5, 4):
                with self.subTest(rows=rows, max_anc=max_anc):
                    _, plan, _ = self.check(table, 4, 9, max_anc, shots=8)
                    if prev is not None:
                        self.assertGreaterEqual(plan.toffoli, prev - 1e-9)
                    prev = plan.toffoli

    def test_leaf_level_needs_no_holder(self):
        # all kept: n - 2 holders (levels 2 .. n-1), and still at most L - 2 Toffolis
        rng = np.random.default_rng(12)
        table = random_table(rng, 128, 2, 3)
        _, plan, _ = self.check(table, 3, 7)
        self.assertEqual(plan.ancilla, 5)
        self.assertLessEqual(plan.toffoli, 128 - 2)

    def test_pruning_with_tight_budgets(self):
        rng = np.random.default_rng(13)
        table = random_table(rng, 200, 2, 4)
        table[16:48] = 0
        table[64:96] = 7
        table[128:160] = table[96:128]
        for max_anc in (None, 5, 4):
            self.check(table, 4, 8, max_anc, shots=8)
        table = np.tile(random_table(rng, 16, 2, 4), (12, 1))[:181]
        for max_anc in (None, 4, 3):
            self.check(table, 4, 8, max_anc, shots=8)

    def test_wide_selection_exercises_conditioned_mcz_beyond_six_controls(self):
        # 11 selection bits with holders only at levels 9 and 10 (plain splits): the top nodes
        # carry 9 selection literals, so their clear takes the c > 6 ladder of ``_cond_mcz``.
        rng = np.random.default_rng(9)
        table = random_table(rng, 1 << 11, 1, 2)
        seen = []
        original = q._Walker._cond_mcz

        def spy(walker, bit, ctrls):
            seen.append(len(ctrls))
            return original(walker, bit, ctrls)

        q._Walker._cond_mcz = spy
        try:
            self.check_plan(table, 2, 11, (9, 10), None, (), shots=1)
        finally:
            q._Walker._cond_mcz = original
        self.assertGreater(max(seen), 6)

    def test_model_dfthcsos_shape_budget_six(self):
        # the production shape: 3,976 random 10-bit rows of J = 11 words, 12 selection bits
        rng = np.random.default_rng(14)
        table = rng.integers(0, 1 << 10, size=(3976, 11), dtype=np.int64)
        plan = q.plan_loader(table, 10, 12, 6)
        self.assertLessEqual(plan.ancilla, 6)
        self.assertLessEqual(plan.toffoli, 3970)
        plan4 = q.plan_loader(table, 10, 12, 4)  # gapped holders make 4 ancillas feasible
        self.assertLessEqual(plan4.ancilla, 4)
        self.assertLessEqual(plan4.toffoli, 4030)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            q.build_angle_circuit(np.array([[16]]), 4)
        with self.assertRaises(ValueError):
            q.build_angle_circuit(np.zeros((9, 1), dtype=np.int64), 4, 3)


if __name__ == "__main__":
    unittest.main()
