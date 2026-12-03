"""The (J, ancilla) auto-selection model of vqcc/dfthcsos_plan.py."""

from __future__ import annotations

import unittest

from vqcc import dfthcsos_plan as plan


class AutoSelectionTests(unittest.TestCase):
    def test_expected_choices_per_brot(self):
        expected = {12: (9, 8), 11: (9, 11), 10: (10, 11), 9: (11, 11)}
        for brot, (j, anc) in expected.items():
            got_j, got_anc, rows = plan.choose(brot)
            self.assertEqual((got_j, got_anc), (j, anc), f"brot {brot}")
            self.assertEqual(rows[0]["J"], j)

    def test_baseline_point_matches_measured_table(self):
        row = plan.predict(9, 8, 12)
        self.assertAlmostEqual(row["T"], 2 * 9 * 4083.5 + 13757.0)  # 87,260 as measured
        self.assertEqual(row["Q"], 742)
        self.assertEqual(row["qubits"], 128)
        row = plan.predict(8, 11, 12)
        self.assertEqual((row["T"], row["Q"]), (93237.0, 730))  # the reference shape

    def test_cap_and_floor(self):
        self.assertIsNone(plan.predict(10, 8, 12))  # 12 + 120 > 128
        self.assertIsNone(plan.predict(9, 4, 12))  # fewer than 5 ancillas
        for rows in (plan.table(b) for b in (9, 10, 11, 12)):
            for r in rows:
                self.assertLessEqual(r["qubits"], plan.QUBIT_CAP)

    def test_fixed_j_picks_best_ancilla_and_fixed_anc_picks_best_j(self):
        self.assertEqual(plan.choose(12, j=8)[:2], (8, 11))
        self.assertEqual(plan.choose(12, j=9)[:2], (9, 8))
        j, anc, _ = plan.choose(12, anc=11)
        self.assertEqual((j, anc), (8, 11))

    def test_nothing_fits(self):
        with self.assertRaises(ValueError):
            plan.choose(40, j=4)


if __name__ == "__main__":
    unittest.main()
