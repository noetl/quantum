"""Formula checks on caller-supplied numbers. Not competition results."""

from __future__ import annotations

import ast
import math
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.formulas import (
    DEFAULT_SOURCE,
    FormulaError,
    FormulaSource,
    dfthcsos_constraint_notes,
    dfthcsos_cost,
    dfthcsos_floor_violations,
    dqi_cost,
    dqi_repetition,
    geometric_mean_ratio,
    invsqrt_cost,
    invsqrt_official_cost,
    invsqrt_rotation_t_count,
    invsqrt_toffoli_equivalent,
    lambda_eff,
)

OFFICIAL = FormulaSource.OFFICIAL
REL = 1e-12

# Scalars documented in this repository (docs/tutorial/04-scoring.md) from the
# official verifiers' printed JSON on the baseline circuits.
DQI = {
    "eps_plus": 0.0008660587301657926,
    "R": 1.1912604648115832,
    "Q": 1893,
    "T": 5725109.125927734,
    "score": 24439466758900.453,
}
DFTHCSOS = {
    "Lambda": 308.4559397330944,
    "E_gap": 3.965477244291833,
    "lambda_eff": 49.301369250574396,
    "T": 93237,
    "Q": 730,
    "score": 3355599588.3155375,
}
INVSQRT = {"Q": 260, "toffoli_equivalent": 7987.593206597238, "score": 2076774.233715282}


class InvsqrtTests(unittest.TestCase):
    def test_shared_product(self) -> None:
        self.assertEqual(invsqrt_cost(2, 4, 4), 2 * (4 + 1))

    def test_rejects_negative(self) -> None:
        with self.assertRaises(FormulaError):
            invsqrt_cost(-1, 0, 0)


class DqiTests(unittest.TestCase):
    def test_paper_examples_from_arxiv(self) -> None:
        # Paper section III.2.3 quotes these R(eps+) values. They check the
        # transcription of equation 43. They are not a team submission.
        quoted = {
            1e-5: 1.02,
            1e-4: 1.06,
            1e-3: 1.21,
            1e-2: 1.94,
        }
        for epsilon, expected in quoted.items():
            got = dqi_repetition(epsilon, FormulaSource.PAPER)
            self.assertAlmostEqual(got, expected, delta=0.01)

    def test_hub_rendering_disagrees(self) -> None:
        for epsilon in (1e-5, 1e-4, 1e-3, 1e-2):
            hub = dqi_repetition(epsilon, FormulaSource.HUB)
            paper = dqi_repetition(epsilon, FormulaSource.PAPER)
            self.assertNotAlmostEqual(hub, paper, places=2)

    def test_paper_rejects_one_sixteenth(self) -> None:
        with self.assertRaises(FormulaError):
            dqi_repetition(1.0 / 16.0, FormulaSource.PAPER)


class DfthcsosTests(unittest.TestCase):
    def test_square_root_conflict(self) -> None:
        e_gap = 4.0
        lam = 50.0
        hub = lambda_eff(e_gap, lam, FormulaSource.HUB)
        paper = lambda_eff(e_gap, lam, FormulaSource.PAPER)
        self.assertAlmostEqual(hub, e_gap * (2 * lam - e_gap))
        self.assertAlmostEqual(paper, math.sqrt(hub))
        self.assertNotAlmostEqual(hub, paper)

    def test_cost_scales(self) -> None:
        value = dfthcsos_cost(4.0, 50.0, 2.0, 3.0, FormulaSource.PAPER)
        self.assertAlmostEqual(value, lambda_eff(4.0, 50.0, FormulaSource.PAPER) * 6.0)

    def test_floors_are_notes_not_scores(self) -> None:
        notes = dfthcsos_constraint_notes(qubits=129, lambda_ha=49.0, e_gap_ha=3.9)
        self.assertEqual(len(notes), 3)
        self.assertEqual(
            dfthcsos_constraint_notes(qubits=128, lambda_ha=49.1, e_gap_ha=3.92),
            [],
        )


class OfficialDqiTests(unittest.TestCase):
    def test_default_source_is_official(self) -> None:
        self.assertIs(DEFAULT_SOURCE, OFFICIAL)
        self.assertEqual(dqi_repetition(1e-3), dqi_repetition(1e-3, OFFICIAL))

    def test_reference_score(self) -> None:
        r = dqi_repetition(DQI["eps_plus"], OFFICIAL)
        self.assertTrue(math.isclose(r, DQI["R"], rel_tol=REL))
        cost = dqi_cost(DQI["Q"], DQI["T"], DQI["eps_plus"], OFFICIAL)
        self.assertTrue(math.isclose(cost, DQI["score"], rel_tol=REL))

    def test_paper_equals_official(self) -> None:
        for eps in (0.0, 1e-9, 1e-4, 0.0008660587301657926, 0.05, 0.0624):
            self.assertEqual(
                dqi_repetition(eps, OFFICIAL), dqi_repetition(eps, FormulaSource.PAPER)
            )

    def test_hub_rendering_is_not_the_verifier(self) -> None:
        hub = dqi_repetition(DQI["eps_plus"], FormulaSource.HUB)
        self.assertNotAlmostEqual(hub, DQI["R"], places=2)

    def test_domain_is_zero_to_one_sixteenth_exclusive(self) -> None:
        self.assertEqual(dqi_repetition(0.0, OFFICIAL), 1.0)
        for bad in (-1e-12, 1.0 / 16.0, 0.0625001, 0.5, float("nan"), float("inf")):
            with self.assertRaises(FormulaError, msg=repr(bad)):
                dqi_repetition(bad, OFFICIAL)
        with self.assertRaises(FormulaError):
            dqi_cost(10, 10, 1.0 / 16.0, OFFICIAL)


class OfficialDfthcsosTests(unittest.TestCase):
    def test_reference_lambda_eff(self) -> None:
        got = lambda_eff(DFTHCSOS["E_gap"], DFTHCSOS["Lambda"], OFFICIAL)
        self.assertTrue(math.isclose(got, DFTHCSOS["lambda_eff"], rel_tol=REL))
        self.assertEqual(got, lambda_eff(DFTHCSOS["E_gap"], DFTHCSOS["Lambda"]))

    def test_reference_score(self) -> None:
        self.assertTrue(
            math.isclose(
                DFTHCSOS["lambda_eff"] * DFTHCSOS["T"] * DFTHCSOS["Q"],
                DFTHCSOS["score"],
                rel_tol=REL,
            )
        )
        got = dfthcsos_cost(
            DFTHCSOS["E_gap"], DFTHCSOS["Lambda"], DFTHCSOS["T"], DFTHCSOS["Q"], OFFICIAL
        )
        self.assertTrue(math.isclose(got, DFTHCSOS["score"], rel_tol=REL))

    def test_hub_product_is_not_the_verifier(self) -> None:
        hub = lambda_eff(DFTHCSOS["E_gap"], DFTHCSOS["Lambda"], FormulaSource.HUB)
        self.assertGreater(abs(hub - DFTHCSOS["lambda_eff"]), 1.0)

    def test_strict_floors_equality_fails(self) -> None:
        ok_l, ok_g = 308.0, 4.0
        self.assertEqual(dfthcsos_floor_violations(lambda_ha=ok_l, e_gap_ha=ok_g), [])
        for lam, gap in ((49.0, ok_g), (ok_l, 3.914898), (48.0, ok_g), (ok_l, 3.0)):
            self.assertTrue(dfthcsos_floor_violations(lambda_ha=lam, e_gap_ha=gap))
            with self.assertRaises(FormulaError):
                dfthcsos_cost(gap, lam, 1.0, 1.0, OFFICIAL)
        just_above = math.nextafter(3.914898, 10.0)
        self.assertEqual(dfthcsos_floor_violations(lambda_ha=50.0, e_gap_ha=just_above), [])
        self.assertTrue(dfthcsos_floor_violations(lambda_ha=float("nan"), e_gap_ha=ok_g))

    def test_gap_domain(self) -> None:
        with self.assertRaises(FormulaError):
            lambda_eff(0.0, 50.0, OFFICIAL)
        with self.assertRaises(FormulaError):
            lambda_eff(101.0, 50.0, OFFICIAL)
        self.assertEqual(lambda_eff(100.0, 50.0, OFFICIAL), 0.0)  # 2*Lambda is allowed


class OfficialInvsqrtTests(unittest.TestCase):
    def test_rotation_formula(self) -> None:
        eps = 1e-10
        self.assertAlmostEqual(
            invsqrt_rotation_t_count(eps), 0.56 * math.log2(1 / eps) + 5.3, places=12
        )
        self.assertAlmostEqual(invsqrt_rotation_t_count(0.5), 0.56 + 5.3, places=12)
        for bad in (0.0, -1e-3, float("nan")):
            with self.assertRaises(FormulaError):
                invsqrt_rotation_t_count(bad)

    def test_cost_prices_rotations(self) -> None:
        q, tof, t_base, n_rot, eps = 100, 50.0, 8.0, 12.0, 1e-9
        t_total = t_base + n_rot * (0.56 * math.log2(1 / eps) + 5.3)
        want = q * (tof + t_total / 4)
        got = invsqrt_official_cost(q, tof, t_base, n_rot, eps)
        self.assertTrue(math.isclose(got, want, rel_tol=1e-15))
        self.assertTrue(
            math.isclose(
                invsqrt_toffoli_equivalent(tof, t_base, n_rot, eps), want / q, rel_tol=1e-15
            )
        )
        self.assertGreater(got, invsqrt_cost(q, tof, t_base))

    def test_no_rotations_ignores_eps(self) -> None:
        self.assertEqual(invsqrt_official_cost(2, 4, 4, 0, None), invsqrt_cost(2, 4, 4))
        with self.assertRaises(FormulaError):
            invsqrt_official_cost(2, 4, 4, 1, None)

    def test_reference_scalars_and_naive_mismatch(self) -> None:
        # score = Q * toffoli_equivalent (verifier JSON fields)
        self.assertTrue(
            math.isclose(
                INVSQRT["Q"] * INVSQRT["toffoli_equivalent"], INVSQRT["score"], rel_tol=REL
            )
        )
        # The old expression fed the printed fields (toffoli_equivalent as the
        # Toffoli count, base t_count 1) does not reproduce the score.
        naive = invsqrt_cost(INVSQRT["Q"], INVSQRT["toffoli_equivalent"], 1)
        self.assertFalse(math.isclose(naive, INVSQRT["score"], rel_tol=REL))

    def test_reference_official_json_fields(self) -> None:
        args = (7735.0, 1.0, 37.0, 1.5289254939242122e-12)
        got = invsqrt_official_cost(260, *args)
        self.assertTrue(math.isclose(got, 2076774.233715282, rel_tol=REL))
        self.assertTrue(
            math.isclose(invsqrt_toffoli_equivalent(*args), 7987.593206597238, rel_tol=REL)
        )

    def test_reference_dqi_r_and_dfthcsos_lambda_eff(self) -> None:
        self.assertTrue(
            math.isclose(
                dqi_repetition(0.0008660587301657926, OFFICIAL), 1.1912604648115832, rel_tol=REL
            )
        )
        self.assertTrue(
            math.isclose(
                lambda_eff(3.965477244291833, 308.45593973309445, OFFICIAL),
                49.30136925057439,
                rel_tol=REL,
            )
        )


def _load_official_defs(path: Path) -> dict:
    """Compile only the named defs/assignments of an official verifier file.

    The module itself imports kickmix, so it is never imported here.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"repetition_overhead", "rotation_t_count", "T_PER_TOFFOLI"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted for t in node.targets
        ):
            body.append(node)
    module = ast.Module(body=body, type_ignores=[])
    namespace: dict = {"math": math}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)  # noqa: S102
    return namespace


_DATA = os.environ.get("VQCC_DATA_DIR")
_VERIFIERS = Path(_DATA) / "verifiers" if _DATA else None


@unittest.skipUnless(
    _VERIFIERS is not None and _VERIFIERS.is_dir(),
    "set VQCC_DATA_DIR to the competition data root (contains verifiers/)",
)
class OfficialSourceAgreementTests(unittest.TestCase):
    """Compares vqcc.formulas with the official source text. Reads, never copies."""

    def test_dqi_repetition_matches_verifier(self) -> None:
        ns = _load_official_defs(_VERIFIERS / "dqi" / "verify_submission_dqi.py")
        grid = [0.0, 1e-12, 1e-9, 1e-6, 1e-5, 1e-4, 8.660587301657926e-4, 1e-3, 1e-2, 0.03, 0.0624]
        grid += [i / 2000.0 for i in range(1, 124)]
        for eps in grid:
            want = ns["repetition_overhead"](eps)
            got = dqi_repetition(eps, OFFICIAL)
            self.assertTrue(math.isclose(got, want, rel_tol=1e-15), (eps, got, want))
        for bad in (1.0 / 16.0, 0.07, -1e-9):
            with self.assertRaises(ValueError):
                ns["repetition_overhead"](bad)
            with self.assertRaises(FormulaError):
                dqi_repetition(bad, OFFICIAL)

    def test_invsqrt_rotation_and_constant_match_verifier(self) -> None:
        ns = _load_official_defs(_VERIFIERS / "invsqrt" / "verify_submission_invsqrt.py")
        from vqcc.formulas import T_PER_TOFFOLI

        self.assertEqual(ns["T_PER_TOFFOLI"], T_PER_TOFFOLI)
        for exp in range(-40, 0):
            eps = 10.0 ** (exp / 2.0)
            self.assertTrue(
                math.isclose(
                    invsqrt_rotation_t_count(eps), ns["rotation_t_count"](eps), rel_tol=1e-15
                ),
                eps,
            )

    def test_dfthcsos_source_has_sqrt_lambda_eff_and_strict_floors(self) -> None:
        verify = (_VERIFIERS / "dfthcsos" / "verify.py").read_text(encoding="utf-8")
        math_src = (_VERIFIERS / "dfthcsos" / "scoreinfra" / "dfthc_math.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("lambda_eff = sqrt(E_gap * (2 Lambda - E_gap))", verify)
        self.assertIn("np.sqrt(E_gap * (2.0 * Lambda - E_gap))", math_src)
        self.assertIn("LAMBDA_FLOOR = 49.0", verify)
        self.assertIn("E_GAP_FLOOR = 3.914898", verify)
        self.assertIn("value <= floor", verify)  # equality fails
        self.assertIn("float(metrics[\"lambda_eff\"]) * float(resources[\"toffoli\"])", verify)

    def test_no_aggregate_in_verifiers(self) -> None:
        pattern = ("geometric", "geomean", "gmean", "aggregate", "refcost")
        for path in _VERIFIERS.rglob("*"):
            if path.suffix not in {".py", ".md", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            for word in pattern:
                self.assertNotIn(word, text, f"{path} mentions {word!r}")


class AggregateTests(unittest.TestCase):
    def test_reference_ratio_is_one(self) -> None:
        costs = {"invsqrt": 2.0, "dqi": 3.0, "dfthcsos": 5.0}
        self.assertAlmostEqual(geometric_mean_ratio(costs, costs), 1.0)

    def test_known_cube(self) -> None:
        refs = {"invsqrt": 8.0, "dqi": 1.0, "dfthcsos": 1.0}
        costs = {"invsqrt": 1.0, "dqi": 1.0, "dfthcsos": 1.0}
        self.assertAlmostEqual(geometric_mean_ratio(refs, costs), 2.0)


if __name__ == "__main__":
    unittest.main()
