"""gu4: gate-level Psi scan (full 4,095 positions) and evaluator (cross block + whole in-place
evaluator), checked against the gu2 prototype; the updated cost model and projection."""

import unittest

try:  # pytest-style module; plain unittest (CI installs requirements-baseline.txt: no pytest)
    import pytest  # skips the whole module, as tests/test_dfthcsos_gpu.py does
except ImportError:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest("pytest-style tests: run them with pytest (MS-A2, kickmix build)")

import numpy as np

from vqcc.dqi_gu_model import GU4, NUM, Gu2Options, evaluator, summary2, timeline2

try:
    import kickmix  # noqa: F401
    from vqcc import dqi_gu_gates as G
except ImportError:  # pragma: no cover
    G = None

needs_km = pytest.mark.skipif(G is None, reason="kickmix not installed")

_SHOTS: dict = {}


def _shots():
    if "d" not in _SHOTS:
        _SHOTS["d"] = G.scan_shots(96, 41)
    return _SHOTS["d"]


def test_model_gu4_numbers():
    s = summary2()
    st = {x["stage"]: x for x in s["stages"]}
    assert st["scan"]["T"] == GU4["scan"] == 4025 * GU4["scan_per_pos"]
    assert st["evaluator"]["T"] == st["evaluator_rev"]["T"] == GU4["evaluator"] == evaluator()
    for k in ("scan", "evaluator", "evaluator_rev"):
        assert st[k]["basis"] == "measured"
    assert s["T"] == 472_048
    peaks = {p["phase"]: p["peak"] for p in timeline2()}
    assert peaks["scan"] == 1787 + GU4["scan_transient"] == 1810
    assert s["Q"] == peaks["euclid"] == 1819          # the scan is no longer the peak
    assert s["ratio"] >= 12.2 and abs(s["ratio"] - NUM / (1.2055843 * 1819 ** 2 * 472_048)) < 1e-9
    assert summary2(Gu2Options(scan_transient=36))["Q"] == 1823   # gu3's assumption


@needs_km
def test_linear_ops_square():
    f = kickmix.GF2Field(12)
    M = G._gf2_matrix(lambda x: f.square(x))
    ops = G._linear_ops(M)
    for x in (1, 2, 77, 4095, 2049):
        v = [(x >> a) & 1 for a in range(12)]
        for kind, a, t in ops:
            if kind == "cx":
                v[t] ^= v[a]
            else:
                v[a], v[t] = v[t], v[a]
        assert sum(b << a for a, b in enumerate(v)) == f.square(x)


@needs_km
def test_scan_full_gate_level():
    """All 4,095 positions: registers restored, ancillas clean, phase == verifier phase of the
    true error values under random masks; one flipped sigma^ bit breaks the phase."""

    d = _shots()
    r = G.check_scan(d, 0, G.SCAN_POSITIONS, seed=3)
    assert (r["toffoli"], r["transient"]) == (GU4["scan"], GU4["scan_transient"])
    assert (r["wrong"], r["dirty"], r["phase_mismatch"]) == (0, 0, 0), r
    assert r["shots_with_errors_in_window"] > 50
    c = G.check_scan(d, 0, G.SCAN_POSITIONS, seed=4, corrupt=True)
    assert c["phase_mismatch"] > 10


@needs_km
def test_scan_windows():
    d = _shots()
    for j0, j1 in ((60, 80), (4080, 4095)):
        r = G.check_scan(d, j0, j1, seed=5)
        assert (r["wrong"], r["dirty"], r["phase_mismatch"]) == (0, 0, 0), r
        assert r["toffoli"] == 23 * (j1 - max(j0, G.SCAN_SKIP))


@needs_km
def test_evaluator_cross_and_full():
    d = _shots()
    x = G.check_evaluator_cross(128, 7, d)
    assert (x["toffoli"], x["muls"], x["transient"]) == (GU4["evaluator_cross"], 69, 13)
    assert x["fwd"] == x["rev"] == dict(wrong=0, dirty=0, phase=0)
    e = G.check_evaluator(128, 7, d)
    assert e["proto_hi_zero"] and e["proto_omega_match"]
    for k in ("fwd", "rev"):
        assert (e[k]["toffoli"], e[k]["muls"], e[k]["transient"]) == (GU4["evaluator"], 363, 13)
        assert (e[k]["wrong"], e[k]["dirty"], e[k]["phase"]) == (0, 0, 0), e
