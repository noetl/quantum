"""The (J, ancilla) auto-selection model of vqcc/dfthcsos_plan.py."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from vqcc import dfthcsos_plan as plan


class AutoSelectionTests(unittest.TestCase):
    def test_expected_choices_per_brot(self):
        expected = {12: (9, 6), 11: (10, 6), 10: (11, 6), 9: (11, 6)}
        for brot, (j, anc) in expected.items():
            got_j, got_anc, rows = plan.choose(brot)
            self.assertEqual((got_j, got_anc), (j, anc), f"brot {brot}")
            self.assertEqual(rows[0]["J"], j)

    def test_baseline_point_matches_measured_table(self):
        row = plan.predict(9, 8, 12)
        self.assertAlmostEqual(row["T"], 2 * 9 * plan.TOFFOLI_BY_ANCILLA[8] + 13757.0)
        self.assertEqual(row["Q"], 742)
        self.assertEqual(row["qubits"], 128)
        row = plan.predict(8, 11, 12)
        self.assertEqual((row["T"], row["Q"]), (93017.0, 730))  # the reference shape

    def test_cap_and_floor(self):
        self.assertIsNone(plan.predict(10, 8, 12))  # 12 + 120 > 128
        self.assertIsNone(plan.predict(9, 3, 12))  # fewer than 4 ancillas
        self.assertIsNotNone(plan.predict(9, 4, 12))
        for rows in (plan.table(b) for b in (9, 10, 11, 12)):
            for r in rows:
                self.assertLessEqual(r["qubits"], plan.QUBIT_CAP)

    def test_fixed_j_picks_best_ancilla_and_fixed_anc_picks_best_j(self):
        self.assertEqual(plan.choose(12, j=8)[:2], (8, 6))  # 6 .. 11 cost the same
        self.assertEqual(plan.choose(12, j=9)[:2], (9, 6))
        j, anc, _ = plan.choose(12, anc=11)
        self.assertEqual((j, anc), (8, 11))

    def test_nothing_fits(self):
        with self.assertRaises(ValueError):
            plan.choose(40, j=4)

    def test_injected_heuristic_changes_q_and_choice(self):
        heur = {"T": 20000.0, "persistent": 70, "temporary": 300}
        row = plan.predict(9, 8, 12, heur=heur)
        self.assertEqual(row["Q"], 70 + 9 * 12 + 300)
        self.assertAlmostEqual(row["T"], 2 * 9 * plan.TOFFOLI_BY_ANCILLA[8] + 20000.0)
        j, anc, rows = plan.choose(12, heur=heur)
        self.assertEqual(rows[0]["product"], min(r["product"] for r in rows))

    def test_exact_words_pricing_small_table(self):
        rng = np.random.default_rng(0)
        words = rng.integers(0, 1 << 6, size=(300, 75))
        heur = {"T": 1000.0, "persistent": 50, "temporary": 100}
        row = plan.predict(8, 6, 6, heur=heur, words=words)
        self.assertEqual(row["K"], 10)
        self.assertEqual(row["qubits"], 9 + 8 * 6 + 6)
        self.assertGreater(row["T"], 1000.0)
        j, anc, rows = plan.choose(6, heur=heur, words=words, exact_top=3)
        self.assertLessEqual(rows[0]["product"], rows[1]["product"] + 1e-9)

    @unittest.skipUnless(os.environ.get("VQCC_DATA_DIR") and (Path(os.environ.get("VQCC_DATA_DIR", ""))
                         / "verifiers/dfthcsos/scoreinfra/costs_prepare.py").is_file(),
                         "competition verifier not available")
    def test_official_heuristic_matches_legacy_baseline(self):
        h = plan.heuristic(os.environ["VQCC_DATA_DIR"], 65, 60, 60, 12)
        self.assertEqual((h["persistent"], h["temporary"]), (90, 544))
        self.assertAlmostEqual(h["T"], plan.HEURISTIC_T_BROT12, delta=1.0)
        h2 = plan.heuristic(os.environ["VQCC_DATA_DIR"], 24, 60, 30, 10)
        self.assertLess(h2["T"], h["T"])


if __name__ == "__main__":
    unittest.main()
