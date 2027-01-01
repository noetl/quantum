"""gu5: storage convention (sigma^_0 = 1 classical, word 0 = Lam_0), pad on the physical D
register, gate-level normalize / Euclid seed / finalize, the review P3 fixes, and the projection."""

import unittest

try:  # pytest-style module; plain unittest (CI installs requirements-baseline.txt: no pytest)
    import pytest  # skips the whole module, as tests/test_dfthcsos_gpu.py does
except ImportError:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest("pytest-style tests: run them with pytest (MS-A2, kickmix build)")

import numpy as np

from vqcc.dqi_decoder_model import Field, Params
from vqcc.dqi_gu_model import (GU3, GU4, GU5, NUM, Gu2Options, finalize2, normalize, pad_cost, ratio,
                               summary2, timeline2, topmask_round)
from vqcc.dqi_gu_proto import GF, highest
from vqcc.dqi_gu_proto2 import (Euclid2Options, _assert_vdeg, euclid2, pad, pad_polys,
                                topmask_round as proto_topmask, vdeg_bounds)

try:
    import kickmix  # noqa: F401
    from vqcc import dqi_gu_gates as G
except ImportError:  # pragma: no cover
    G = None

needs_km = pytest.mark.skipif(G is None, reason="kickmix not installed")


def test_model_gu5_numbers():
    s = summary2()
    st = {x["stage"]: x for x in s["stages"]}
    assert st["normalize"]["T"] == st["normalize_rev"]["T"] == GU5["normalize"] == normalize()
    assert st["pad"]["T"] == st["pad_rev"]["T"] == GU5["pad"] == pad_cost()
    assert st["euclid_final"]["T"] == GU5["finalize"] == finalize2(Gu2Options())
    assert st["euclid_final_rev"]["T"] == GU5["finalize_rev"] == finalize2(Gu2Options(), True)
    assert all(x["basis"] in ("measured", "exact-measured") for x in s["stages"])
    assert s["T"] == 468_172 and s["Q"] == 1819
    assert summary2(Gu2Options(bm_rev_carry=False))["T"] == 472_048     # gu6, before DQI-4
    peaks = {p["phase"]: p["peak"] for p in timeline2()}
    assert peaks["normalize"] == 1723 + 43 and peaks["euclid_final"] == 1787 + 19
    assert abs(s["ratio"] - 13.086) < 1e-3
    assert abs(ratio(1819, 468_172, 1.208374) - 13.056) < 1e-3          # R(expected 3.71)
    assert NUM / (1.2055843 * 1819 ** 2 * 468_172) >= 12.2


def test_topmask_rule_shared():
    """Review P3-2: the model uses the prototype's rule (one definition)."""

    for r in range(40):
        for sl in range(3):
            assert topmask_round(r, sl) == proto_topmask(r, sl)


def test_vdeg_bounds_and_dbits():
    """Review P3-1 / P3-3: the virtual-degree invariants are asserted inside euclid2 (it raises if
    one fails); delta stays in 4 bits; bounds at r = 0 are the start state."""

    assert Euclid2Options().dbits == 4
    b0 = vdeg_bounds(0, np.array([0]))
    assert (b0["f"][0], b0["g"][0], b0["vf"][0], b0["vg"][0]) == (17, 17, 0, 0)
    from vqcc.dqi_slotfree_batch import decode_ok, forward, sample
    from vqcc.dqi_slotfree_model import SlotFreeOptions
    f = Field(Params())
    g = GF(f)
    rng = np.random.default_rng(9)
    S, pos, w = sample(f, rng, np.ones(36) / 36, 3000)
    res = forward(f, S, SlotFreeOptions())
    ok = ~res["dirty"] & decode_ok(f, res["lam"], pos, w)
    lam = res["lam"][ok]
    sig = g.mul(lam, g.inv(lam[:, 0])[:, None])
    sh, _ = pad(g, sig, highest(sig), pad_polys(g))
    E, O = g.sqrt(sh[:, 0::2]), g.sqrt(sh[:, 1::2])
    eu = euclid2(g, E, O, Euclid2Options())           # asserts the invariants every round
    assert not eu["dwrap"].any()
    z = np.zeros((1, 40), np.int64)
    vg = z.copy()
    vg[0, 0] = 1
    f_ = z.copy()
    f_[0, 17] = 1
    _assert_vdeg(0, np.array([0]), f_, z, z, vg)       # the start state passes
    vf = z.copy()
    vf[0, 1] = 1
    with pytest.raises(AssertionError):                # deg vf 1 > (0 + 0) / 2 at r = 0
        _assert_vdeg(0, np.array([0]), f_, z, vf, vg)
    with pytest.raises(AssertionError):                # odd r + delta
        _assert_vdeg(1, np.array([0]), f_, z, z, vg)


@needs_km
def test_pad_physical_dreg_integration():
    """Review P2-2: BM end state (incl. nu <= 3, D wraps) -> pad on Dreg bits 2..5, NOT bit 6 ->
    proto2 pad(); word 0 (Lam_0) untouched; the literal j = D >> 2 wiring fails."""

    assert G.pad_controls() == [(2, False), (3, False), (4, False), (5, False), (6, True)]
    d = G.bm_end_shots(64, 7)
    small = np.zeros(36)
    small[:4] = 0.25
    ds = G.bm_end_shots(48, 8, small)
    assert (ds["nu"] <= 3).all()
    for dd in (d, ds):
        r = G.check_pad(dd)
        for k in ("fwd", "rev"):
            assert r[k]["toffoli"] == GU5["pad"] and r[k]["transient"] == GU5["pad_transient"]
            assert r[k]["wrong"] == r[k]["dirty"] == r[k]["phase"] == 0
    neg = G.check_pad(d, naive=True)
    assert neg["fwd"]["wrong"] == neg["shots"]


@needs_km
def test_pad_map_reverse():
    from vqcc.dqi_gu_proto import polymul_trunc
    g = GF(Field(Params()))
    Hi = pad_polys(g)[1]
    rng = np.random.default_rng(3)
    n = 64
    sig = rng.integers(0, 4096, size=(n, 36))
    sig[:, 0] = 1
    exp = polymul_trunc(g, sig, Hi[None, :].repeat(n, 0), 36)
    lam0 = rng.integers(1, 4096, size=n)
    for rev, src, dst in ((False, sig, exp), (True, exp, sig)):
        bt = G.pad_map_circuit([int(x) for x in Hi], 36, reverse=rev)
        assert (bt.toffoli, bt.transient) == (GU3["pad_map"], GU3["pad_transient"])
        inp = {f"sig{t}": src[:, t] for t in range(36)}
        inp["sig0"] = lam0
        inp["ctrl"] = np.ones(n, np.int64)
        o, dirty, phase = G.simulate(bt, inp, n)
        assert (o["sig0"] == lam0).all()
        assert all((o[f"sig{t}"] == dst[:, t]).all() for t in range(1, 36))
        assert not dirty.any() and not phase.any()


@needs_km
def test_normalize_gate_level():
    d = G.bm_end_shots(32, 5)
    r = G.check_normalize(64, 2, d)
    for k in ("fwd", "rev"):
        assert r[k]["toffoli"] == GU5["normalize"] and r[k]["transient"] == GU5["normalize_transient"]
        assert r[k]["wrong"] == r[k]["dirty"] == r[k]["phase"] == 0


@needs_km
def test_seed_and_finalize_gate_level():
    d = G.finalize_shots(96, 11)
    s = G.check_seed(d)
    assert s["toffoli"] == 0 and s["collisions"] == 0
    for k in ("fwd", "rev"):
        assert s[k]["wrong"] == s[k]["dirty"] == s[k]["phase"] == 0
    r = G.check_finalize(d)
    assert r["shots"] > 80 and r["collisions"] == 0
    assert (r["fwd"]["toffoli"], r["rev"]["toffoli"]) == (GU5["finalize"], GU5["finalize_rev"])
    for k in ("fwd", "rev"):
        assert r[k]["transient"] == GU5["finalize_transient"]
        assert r[k]["wrong"] == r[k]["dirty"] == r[k]["phase"] == 0


@needs_km
def test_scan_final_storage_form():
    """Review P2-1: Lam_0 in word 0 (never read), sigma^(beta) in sig1 with the bit-0 flip."""

    d = G.scan_shots(64, 43)
    r = G.check_scan(d, 0, G.SCAN_POSITIONS, seed=6)
    assert (r["toffoli"], r["transient"]) == (GU4["scan"], GU4["scan_transient"])
    assert r["wrong"] == r["dirty"] == r["phase_mismatch"] == 0
    c = G.check_scan(d, 0, G.SCAN_POSITIONS, seed=7, corrupt=True)
    assert c["phase_mismatch"] > 10
