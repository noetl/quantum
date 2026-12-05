"""vqcc/dfthcsos_assign.py: slot order, trees, address order (synthetic data only)."""

from __future__ import annotations

import unittest

import numpy as np

from vqcc import dfthcsos_assign as asg
from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_plan as plan
from vqcc import dfthcsos_qrom as qrom
from vqcc.dfthcsos_baseline_words import angles_to_words, decode_words, vectors_to_angles


def _block_support(rows=200, cols=75, groups=5, seed=0):
    """Columns in ``groups`` hidden families; each family is nonzero on its own row block."""

    rng = np.random.default_rng(seed)
    fam = rng.permutation(np.arange(cols) % groups)
    s = np.zeros((rows, cols), bool)
    block = rows // groups
    for c in range(cols):
        f = fam[c]
        s[f * block:(f + 1) * block, c] = rng.random(block) < 0.9
    return s, fam


def _star(order):
    return np.array([[0, c] for c in order], dtype=np.int64)


class SlotOrderTests(unittest.TestCase):
    def test_support_cost_counts_union_of_consecutive_batches(self):
        s = np.zeros((8, 4), bool)
        s[0, 0] = s[1, 1] = s[2, 2] = s[3, 3] = True
        masks = asg.column_masks(s)
        # J=2: batch0 rows {0,1}, batch1 rows {2,3}; files: {0,1}, {0,1,2,3}
        self.assertEqual(asg.support_cost(masks, [0, 1, 2, 3], 2), (6, 2))
        self.assertEqual(asg.file_masks(masks, [0, 1, 2, 3], 2), [0b11, 0b1111])

    def test_order_slots_groups_families_and_is_deterministic(self):
        s, fam = _block_support()
        a = asg.order_slots(s, 15)
        b = asg.order_slots(s, 15)
        self.assertEqual(a.order, b.order)
        self.assertEqual(sorted(a.order), list(range(75)))
        self.assertLess(a.cost_after, a.cost_before)
        self.assertEqual(sum(a.m_after), a.cost_after[0])
        # every batch of 15 holds one hidden family
        for bt in asg.batches_of(a.order, 15):
            self.assertEqual(len({int(fam[c]) for c in bt}), 1)

    def test_short_batch_stays_last_and_start_is_respected(self):
        s, _ = _block_support(seed=1)
        res = asg.order_slots(s, 11, start=list(range(75))[::-1])
        sizes = [len(b) for b in asg.batches_of(res.order, 11)]
        self.assertEqual(sizes, [11] * 6 + [9])
        with self.assertRaises(ValueError):
            asg.order_slots(s, 11, start=[0, 1])

    def test_exact_model_follows_the_proxy(self):
        rng = np.random.default_rng(4)
        s, _ = _block_support(rows=120, seed=2)
        words = np.where(s, rng.integers(1, 256, size=s.shape), 0)
        res = asg.order_slots(s, 15)
        before = qrom.model_family(words, 15, 8)["toffoli_one_pass"]
        after = qrom.model_family(words[:, res.order], 15, 8)["toffoli_one_pass"]
        self.assertLess(after, before)
        pr = asg.price(words[:, res.order], 15, 8)
        self.assertEqual([f["m"] for f in pr["files"]], res.m_after)
        self.assertAlmostEqual(pr["toffoli_one_pass"], after)


class TreeTests(unittest.TestCase):
    def test_reorder_tree_star_ok_chain_refused(self):
        star = _star(range(1, 76))
        order = list(np.random.default_rng(0).permutation(75))
        t = asg.reorder_tree(star, order)
        self.assertTrue(asg.is_star(t))
        chain = np.array([[i, i + 1] for i in range(75)], dtype=np.int64)
        self.assertFalse(asg.is_star(chain))
        with self.assertRaises(ValueError):
            asg.reorder_tree(chain, [1, 0] + list(range(2, 75)))

    def test_reencode_keeps_zero_words_on_star_trees(self):
        rng = np.random.default_rng(3)
        g = rng.normal(size=(30, 76))
        v = np.sign(g) * (0.05 + np.abs(g))  # nonzero entries far from rounding to zero
        v[rng.random(v.shape) < 0.5] = 0.0
        v[:, 0] = np.abs(g[:, 0]) + 0.1
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        old = _star(range(1, 76))
        words = angles_to_words(vectors_to_angles(v, old), 10)
        order = list(rng.permutation(75))
        new = asg.reorder_tree(old, order)
        w2 = asg.reencode_words(words, old, new, 10)
        # zero pattern moves with the columns
        np.testing.assert_array_equal(w2 == 0, (words == 0)[:, order])
        # and the decoded vectors agree to quantization accuracy
        d1 = decode_words(words, old, 10)
        d2 = decode_words(w2, new, 10)
        self.assertLess(np.max(np.abs(d1 - d2)), 0.02)


class AddressOrderTests(unittest.TestCase):
    def _fac(self, r=3, b=5, c=4, seed=0):
        rng = np.random.default_rng(seed)
        u = rng.normal(size=(r, b, 76))
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        w = rng.normal(size=(r, b, c))
        h = rng.normal(size=(r, c))
        words = rng.integers(0, 256, size=(76 + r * b, 75))
        words[76:][rng.random((r * b, 75)) < 0.6] = 0
        return u, w, h, words

    def test_permutation_is_legal_and_leaves_x_invariant(self):
        r, b = 3, 5
        u, w, h, words = self._fac(r, b)
        ao = asg.order_addresses(words, r, b, 15)
        asg.check_address_order(ao, r, b)
        w2, ww, hh = asg.apply_address_order(words, w, h, ao)
        np.testing.assert_array_equal(w2, words[ao.perm])
        # permute U the same way and compare X^(rho c) summed over groups, Lambda_h2 pieces
        u2 = np.stack([u[g][ao.within[i]] for i, g in enumerate(ao.group_perm)])

        def xs(u, w):  # X^(rho c) of every group
            return np.einsum("rbc,rbp,rbq->rcpq", w, u, u)

        np.testing.assert_allclose(xs(u2, ww), xs(u, w)[ao.group_perm], atol=1e-12)
        lam = lambda w, h: np.sum((np.abs(h) + np.abs(w).sum(1)) ** 2)  # noqa: E731
        self.assertAlmostEqual(lam(ww, hh), lam(w, h))
        # two-body rows of new group i come from old group group_perm[i] in order within[i]
        for i, g in enumerate(ao.group_perm):
            for bb, old in enumerate(ao.within[i]):
                np.testing.assert_array_equal(w2[76 + i * b + bb], words[76 + g * b + old])

    def test_illegal_orders_are_refused(self):
        r, b = 2, 3
        ao = asg.identity_address_order(r, b)
        asg.check_address_order(ao, r, b)
        bad = asg.AddressOrder(perm=np.r_[np.arange(75), 76, 75, np.arange(77, 82)],
                               group_perm=np.arange(2), within=[np.arange(3)] * 2)
        with self.assertRaises(ValueError):
            asg.check_address_order(bad, r, b)

    def test_best_address_order_never_worse_and_many_files(self):
        r, b = 3, 5
        u, w, h, words = self._fac(r, b, seed=2)
        for j in (1, 15):  # J = 1: 75 files (activity masks wider than int64)
            ws, ww, hh, entry = asg.best_address_order(words, w, h, j, 8, max_anc=20)
            self.assertLessEqual(entry["ordered_toffoli_one_pass" if entry["kept"] == "ordered"
                                       else "given_toffoli_one_pass"],
                                 entry["given_toffoli_one_pass"])
            self.assertEqual(ws.shape, words.shape)
            perm, gp, within = cm.order_rows(words, 76, r, b, j)
            self.assertEqual(sorted(perm.tolist()), list(range(76 + r * b)))


class ExactPlannerTests(unittest.TestCase):
    def _words(self, rows=300, seed=0):
        rng = np.random.default_rng(seed)
        words = rng.integers(0, 256, size=(rows, 75))
        words[76:][rng.random((rows - 76, 75)) < 0.9] = 0
        return words

    def test_table_exact_prices_small_j_and_uses_the_model(self):
        words = self._words()
        heur = {"T": 1000.0, "persistent": 50, "temporary": 20}
        rows = plan.table_exact(8, words, heur=heur, exact_top=3)
        self.assertTrue(rows[0]["exact"])
        self.assertTrue(all(r["exact"] for r in rows[:3]))
        js = {r["J"] for r in rows}
        self.assertIn(1, js)  # many files are considered
        sel = plan.selection_bits(len(words))
        for r in rows:
            self.assertLessEqual(sel + r["J"] * 8 + r["ancilla_used"], plan.QUBIT_CAP)
            self.assertLessEqual(r["anc"], 20)  # budget below the temporary workspace
            self.assertEqual(r["Q"], 50 + r["J"] * 8 + max(20, r["ancilla_used"]))
        best = rows[0]
        fam = qrom.model_family(words, best["J"], 8, max_anc=best["anc"])
        self.assertAlmostEqual(best["T"], 2 * fam["toffoli_one_pass"] + 1000.0)
        products = [r["product"] for r in rows[:3]]
        self.assertEqual(products, sorted(products))
        j, anc, _ = plan.choose_exact(8, words, heur=heur, exact_top=3)
        self.assertEqual((j, anc), (best["J"], best["anc"]))

    def _brute_force(self, words, heur, brot, reorder=None):
        """Price EVERY feasible J (and, with ``reorder``, both orders) and pick the best."""

        sel = plan.selection_bits(len(words))
        best = None
        for jj in range(1, plan.NUM_ANGLES + 1):
            room = plan.QUBIT_CAP - sel - jj * brot
            a = min(room, max(int(heur["temporary"]), plan.MIN_ANCILLA))
            if a < plan.MIN_ANCILLA:
                continue
            tables = [("given", words)] + ([("ordered", reorder(jj))] if reorder else [])
            for name, tab in tables:  # given first: equal products keep the given order
                try:
                    fam = qrom.model_family(tab, jj, brot, max_anc=a)
                except ValueError:
                    continue
                t = 2 * fam["toffoli_one_pass"] + heur["T"]
                q = heur["persistent"] + jj * brot + max(heur["temporary"], fam["ancilla"])
                key = (t * q, a, jj)
                if best is None or key < best[0]:
                    best = (key, jj, a, name)
        return best

    def test_choose_exact_equals_brute_force_over_every_j(self):
        """Regression for the screened planner: the chooser must equal exhaustive pricing."""

        from unittest import mock

        real, memo = qrom.model_family, {}

        def cached(tab, jj, brot_, max_anc=None):  # same tables are priced by both sides
            key = (np.asarray(tab).tobytes(), jj, brot_, max_anc)
            if key not in memo:
                try:
                    memo[key] = real(tab, jj, brot_, max_anc=max_anc)
                except ValueError as exc:
                    memo[key] = exc
            if isinstance(memo[key], ValueError):
                raise memo[key]
            return memo[key]

        with mock.patch.object(qrom, "model_family", cached):
            self._check_brute_force()

    def _check_brute_force(self):
        r, b, brot = 3, 30, 10  # 166 addresses, J <= 11
        for seed in range(2):
            words = self._words(rows=76 + r * b, seed=10 + seed)
            w = np.random.default_rng(seed).normal(size=(r, b, 3))
            h = np.random.default_rng(seed + 1).normal(size=(r, 3))

            def reorder(jj):
                ao = asg.order_addresses(words, r, b, jj)
                return asg.apply_address_order(words, w, h, ao)[0]

            for heur in ({"T": 500.0, "persistent": 40, "temporary": 6},
                         {"T": 20000.0, "persistent": 300, "temporary": 30}):
                for ro in (None, reorder):
                    key, jb, ab, order = self._brute_force(words, heur, brot, ro)
                    j, anc, rows = plan.choose_exact(brot, words, heur=heur, reorder=ro)
                    self.assertEqual((j, anc, rows[0]["order"]), (jb, ab, order),
                                     (seed, heur, ro is not None))
                    self.assertAlmostEqual(rows[0]["product"], key[0])
                    self.assertTrue(all(x["exact"] for x in rows))
                    sel = plan.selection_bits(len(words))
                    feasible = {jj for jj in range(1, 76)
                                if plan.QUBIT_CAP - sel - jj * brot >= plan.MIN_ANCILLA}
                    self.assertEqual({x["J"] for x in rows}, feasible)

    def test_screened_mode_is_labelled_and_can_differ(self):
        words = self._words(rows=166, seed=3)
        heur = {"T": 1000.0, "persistent": 50, "temporary": 20}
        rows = plan.table_exact(10, words, heur=heur, exact_top=1)
        self.assertTrue(rows[0]["exact"])
        self.assertFalse(any(r["exact"] for r in rows[1:]))
        full = plan.table_exact(10, words, heur=heur)
        self.assertLessEqual(full[0]["product"], rows[0]["product"])

    def test_choose_exact_respects_fixed_values_and_cap(self):
        words = self._words(seed=1)
        heur = {"T": 0.0, "persistent": 0, "temporary": 8}
        j, anc, rows = plan.choose_exact(8, words, heur=heur, j=5, exact_top=2)
        self.assertEqual(j, 5)
        self.assertEqual(anc, 8)
        with self.assertRaises(ValueError):
            plan.choose_exact(8, words, heur=heur, j=15, anc=8)  # 9 + 120 + 8 > 128


class CoDesignTests(unittest.TestCase):
    def _sparse_u(self, r=4, b=20, seed=0, families=5):
        """Rows supported on one of ``families`` hidden orbital sets (plus the root)."""

        rng = np.random.default_rng(seed)
        fam_of_orb = rng.permutation(np.arange(1, 76) % families)
        u = np.zeros((r, b, 76))
        for g in range(r):
            for bb in range(b):
                f = rng.integers(families)
                orbs = 1 + np.flatnonzero(fam_of_orb == f)
                u[g, bb, orbs] = np.sign(rng.normal(size=len(orbs))) * (0.2 + rng.random(len(orbs)))
                u[g, bb, 0] = 1.0
        return u, fam_of_orb

    def test_estimated_words_support(self):
        u, _ = self._sparse_u()
        est = asg.estimated_words(u, 8, list(range(76)))
        self.assertEqual(est.shape, (76 + 80, 75))
        self.assertTrue(np.all(est[:76] != 0))
        np.testing.assert_array_equal(est[76:] != 0, u.reshape(-1, 76)[:, 1:] != 0)

    def test_star_assign_order_groups_orbital_families(self):
        u, fam = self._sparse_u()
        order, info = asg.star_assign_order(u, 8, 15)
        self.assertEqual(order[0], 0)
        self.assertEqual(sorted(order), list(range(76)))
        first, last = info["rounds"][0], info["rounds"][-1]
        self.assertLess(last["sum_m_after"], first["sum_m_before"])
        kids = order[1:]
        for k in range(5):
            self.assertEqual(len({int(fam[o - 1]) for o in kids[15 * k:15 * k + 15]}), 1)

    def test_predict_full_matches_exact_price(self):
        rng = np.random.default_rng(5)
        r, b, c = 3, 40, 4
        words = rng.integers(0, 256, size=(76 + r * b, 75))
        words[76:][rng.random((r * b, 75)) < 0.85] = 0
        w = rng.normal(size=(r, b, c))
        h = rng.normal(size=(r, c))
        heur = {"T": 500.0, "persistent": 40, "temporary": 30}
        full = asg.predict_full(words, w, h, 8, heur, 50.0, exact_top=3)
        self.assertAlmostEqual(full["T"], 2 * sum(f["toffoli"] for f in full["files"]) + 500.0)
        self.assertEqual(full["Q"], 40 + full["J"] * 8 + max(30, full["ancilla_used"]))
        self.assertAlmostEqual(full["score"], 50.0 * full["T"] * full["Q"])
        self.assertEqual(len(full["files"]), -(-75 // full["J"]))
        self.assertIn(full["address_order"]["kept"], ("given", "ordered"))


if __name__ == "__main__":
    unittest.main()
