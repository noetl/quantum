"""gu3: gate-level builds of the gu2 decoder pieces (BM reverse trick, Euclid round, pad map,
streamed Toeplitz), checked against the classical prototypes; the updated cost model."""

import unittest

try:  # pytest-style module; plain unittest (CI installs requirements-baseline.txt: no pytest)
    import pytest  # skips the whole module, as tests/test_dfthcsos_gpu.py does
except ImportError:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest("pytest-style tests: run them with pytest (MS-A2, kickmix build)")

import numpy as np

from vqcc.dqi_decoder_model import Field, Params
from vqcc.dqi_gu_model import (DQI4, GU3, P_lower, Gu2Options, bm_reverse, euclid2_round, GuOptions,
                               summary2, timeline2, triangular_muls)
from vqcc.dqi_gu_proto import GF, highest
from vqcc.dqi_gu_proto2 import Euclid2Options, euclid2, pad, pad_polys, topmask_round
from vqcc.dqi_slotfree_batch import decode_ok, forward, sample
from vqcc.dqi_slotfree_model import SlotFreeOptions

try:
    import kickmix  # noqa: F401
    from vqcc import dqi_gu_gates as G
except ImportError:  # pragma: no cover
    G = None

needs_km = pytest.mark.skipif(G is None, reason="kickmix not installed")


def _uniform():
    p = np.ones(Params().t + 1)
    return p / p.sum()


def _euclid_inputs(n, seed):
    f = Field(Params())
    g = GF(f)
    S, pos, w = sample(f, np.random.default_rng(seed), _uniform(), n)
    res = forward(f, S, SlotFreeOptions())
    ok = ~res["dirty"] & decode_ok(f, res["lam"], pos, w)
    lam = res["lam"][ok]
    sig = g.mul(lam, g.inv(lam[:, 0])[:, None])
    sh, _ = pad(g, sig, highest(sig), pad_polys(g))
    return g, g.sqrt(sh[:, 0::2]), g.sqrt(sh[:, 1::2])


def test_topmask_rule_and_ring_read():
    """19-word rings are one slot short on even rounds; the (delta_post >= 0) mask removes every
    static-window read of the other polynomial."""

    assert [r for r in range(35) if topmask_round(r)] == list(range(2, 33, 2))
    g, E, O = _euclid_inputs(6000, 11)
    on = euclid2(g, E, O, Euclid2Options())
    off = euclid2(g, E, O, Euclid2Options(topmask=False))
    assert not on["ring_read"].any()
    assert off["ring_read"].sum() > 0
    assert not euclid2(g, E, O, Euclid2Options(ring=20, topmask=False))["ring_read"].any()


def test_model_gu3_numbers():
    o = Gu2Options(scan_transient=36, bm_rev_carry=False)  # gu3's snapshot: scan transient assumed, no DQI-4
    s = summary2(o)
    st = {x["stage"]: x for x in s["stages"]}
    assert st["BM_rev"]["T"] == GU3["bm_rev_trick"] == bm_reverse(GuOptions(bm_rev_trick=True))
    assert st["BM_rev"]["basis"] == st["euclid"]["basis"] == st["pad"]["basis"] == "measured"
    assert st["euclid"]["T"] == 41_272 and st["euclid_rev"]["T"] == 42_707
    assert (s["Q"], s["T"]) == (1823, 472_048)
    assert s["T"] <= 482_888                      # the spike gate (Q <= 1,855, R(3))
    assert s["ratio"] >= 12.2
    gu2 = summary2(Gu2Options(topmask="off", rev_extra=42, scan_transient=36, bm_rev_carry=False))
    assert gu2["T"] == 469_171 and gu2["Q"] == 1823
    rd = summary2(Gu2Options(topmask="readable", bm_rev_carry=False))
    assert rd["Q"] == 1831 and rd["ratio"] < s["ratio"]
    assert max(p["peak"] for p in timeline2(o) if p["phase"] == "euclid") == 1775 + GU3["eu_transient"]


@needs_km
def test_bm_reverse_trick_gate_level():
    from vqcc.dqi_slotfree_batch import sample as smp
    f = Field(Params())
    S, _, _ = smp(f, np.random.default_rng(5), _uniform(), 48)
    st = G.bm_states(S)
    keep = [i for i, h in enumerate(st) if h is not None]
    S, st = S[keep], [st[i] for i in keep]
    for hi, lo in ((3, 0), (40, 36), (69, 66)):
        r = G.check_bm_reverse(S, st, hi, lo, True)
        assert (r["wrong"], r["dirty"], r["phase"]) == (0, 0, 0), (hi, lo, r)
        assert r["transient"] == GU3["bm_rev_transient"]
    o = GuOptions(bm_rev_trick=True)
    per = [G.bm_reverse_circuit(r, r, True).toffoli for r in range(Params().n)]
    assert sum(per) == GU3["bm_rev_trick"] == bm_reverse(o)
    assert per[0] == G.bm_reverse_circuit(0, 0, False).toffoli      # rounds 0-1 unchanged
    assert per[1] == G.bm_reverse_circuit(1, 1, False).toffoli


@needs_km
def test_bm_reverse_carry_inverse_gate_level():
    """DQI-4: 1/Lam_0 carried from reverse round r to r - 1 (12 ANDs instead of a masked
    inverse, 69 ANDs): same output state, clean ancillas and phase, 57 Toffoli less per carry."""

    from vqcc.dqi_slotfree_batch import sample as smp
    f = Field(Params())
    S, _, _ = smp(f, np.random.default_rng(5), _uniform(), 48)
    st = G.bm_states(S)
    keep = [i for i, h in enumerate(st) if h is not None]
    S, st = S[keep], [st[i] for i in keep]
    for hi, lo in ((3, 0), (40, 36), (69, 66)):
        r = G.check_bm_reverse(S, st, hi, lo, True, carry_inverse=True)
        assert (r["wrong"], r["dirty"], r["phase"]) == (0, 0, 0), (hi, lo, r)
        base = G.bm_reverse_circuit(hi, lo, True)
        # carries are produced by rounds >= 2 and consumed by the next lower round
        n_carry = sum(1 for k in range(lo + 1, hi + 1) if k >= 2)
        assert r["toffoli"] == base.toffoli - 57 * n_carry, (hi, lo)
        assert r["transient"] <= DQI4["bm_rev_transient"]


@needs_km
def test_bm_reverse_carry_model():
    """DQI-4: the model's BM reverse equals the built 70-round reverse, carry on and off."""

    for carry, t, transient in ((False, GU3["bm_rev_trick"], GU3["bm_rev_transient"]),
                                (True, DQI4["bm_rev"], DQI4["bm_rev_transient"])):
        bt = G.bm_reverse_circuit(Params().n - 1, 0, True, carry_inverse=carry)
        assert (bt.toffoli, bt.transient) == (t, transient)
        assert bm_reverse(GuOptions(bm_rev_carry=carry)) == t


@needs_km
def test_euclid_rounds_gate_level():
    snap, good, _ = G.euclid_shots(400, 3)
    o = Gu2Options()
    for r in range(35):
        x = G.check_euclid_round(snap, good, r)
        for d in ("fwd", "rev"):
            assert (x[d]["wrong"], x[d]["dirty"], x[d]["phase"]) == (0, 0, 0), (r, d, x)
            assert x[d]["transient"] == GU3["eu_transient"]
        assert x["fwd"]["toffoli"] == euclid2_round(r, o)
        assert x["rev"]["toffoli"] == euclid2_round(r, o, True)


@needs_km
def test_euclid_round_without_mask_fails():
    """gu2 as specified (no top mask) on the shots where a top read hits the other polynomial."""

    g, E, O = _euclid_inputs(6000, 11)
    snap: list = []
    eu = euclid2(g, E, O, Euclid2Options(topmask=False), snap=snap)
    bad = eu["ring_read"]
    assert bad.any()
    r_bad = None
    for r in range(2, 33, 2):
        one: list = []
        e1 = euclid2(g, E[bad], O[bad], Euclid2Options(topmask=False, rounds=r + 1), snap=one)
        if e1["ring_read"].any():
            r_bad = r
            break
    sub = [{k: v[bad] for k, v in snap[i].items()} for i in (r_bad, r_bad + 1)]
    a, _ = G.ring_inputs(sub[0], r_bad)
    b, _ = G.ring_inputs(sub[1], r_bad + 1)
    n = int(bad.sum())
    outs = {}
    for tm in (False, True):
        bt = G.euclid_circuit([r_bad], True, topmask=tm)
        o, dirty, phase = G.simulate(bt, a, n)
        wr = dirty | phase
        for k, v in b.items():
            wr |= o[k] != v
        outs[tm] = wr
    assert outs[False].any()
    assert outs[True].sum() < outs[False].sum()


@needs_km
def test_pad_map_gate_level():
    from vqcc.dqi_gu_proto import polymul_trunc
    g = GF(Field(Params()))
    Hi = pad_polys(g)[2]
    bt = G.pad_map_circuit([int(x) for x in Hi], 36)
    assert (bt.toffoli, bt.transient) == (GU3["pad_map"], GU3["pad_transient"])
    rng = np.random.default_rng(2)
    n = 128
    sig = rng.integers(0, 4096, size=(n, 36))
    sig[:, 0] = 1
    ctrl = rng.integers(0, 2, size=n)
    exp = np.where(ctrl[:, None] == 1, polymul_trunc(g, sig, Hi[None, :].repeat(n, 0), 36), sig)
    inp = {f"sig{t}": sig[:, t] for t in range(36)}
    inp["ctrl"] = ctrl
    o, dirty, phase = G.simulate(bt, inp, n)
    assert all((o[f"sig{t}"] == exp[:, t]).all() for t in range(36))
    assert not dirty.any() and not phase.any()


@needs_km
@pytest.mark.parametrize("n", [5, 19])
def test_streamed_toeplitz_gate_level(n):
    r = G.toeplitz_check(n, 256)
    for k, muls in (("apply", P_lower(n)), ("solve", triangular_muls(n))):
        x = r[k]
        assert (x["wrong"], x["dirty"], x["phase"]) == (0, 0, 0)
        assert x["muls"] == muls and x["toffoli"] == 42 * muls
        assert x["transient"] <= GU3["toeplitz_transient"]
    if n == 19:
        assert r["apply"]["toffoli"] == GU3["P19"] and r["solve"]["toffoli"] == GU3["R19"]
