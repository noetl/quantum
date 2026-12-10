"""gu2 (padded normal-orientation Euclid): prototype identities, streamed Toeplitz counts, the
gate-level inverse-select, measured delta primitives, cost model and register layout."""

import unittest

try:  # pytest-style module; plain unittest (CI installs requirements-baseline.txt: no pytest)
    import pytest  # skips the whole module, as tests/test_dfthcsos_gpu.py does
except ImportError:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest("pytest-style tests: run them with pytest (MS-A2, kickmix build)")

import importlib.util
import sys
from pathlib import Path

import numpy as np

from vqcc.dqi_decoder_model import Field, Params
from vqcc.dqi_gu_model import (PRIM, Gu2Options, P_lower, R_TABLE, finalize2, rate_R, stages2,
                               summary2, timeline2, triangular_muls)
from vqcc.dqi_gu_proto import GF, polymul_trunc, series_div
from vqcc.dqi_gu_proto2 import (FAIL_CLASSES, Euclid2Options, lower_apply, lower_solve_unit,
                                middle_product, pad_polys, run)
from vqcc.dqi_slotfree_batch import sample

ROOT = Path(__file__).resolve().parents[1]

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None


def _gf():
    return GF(Field(Params()))


def test_counts():
    assert P_lower(19) == 83 and triangular_muls(19) == 64
    assert [P_lower(n) for n in (1, 2, 3, 4, 5)] == [1, 3, 6, 9, 13]


def test_streamed_toeplitz_matches_reference():
    g = _gf()
    rng = np.random.default_rng(1)
    N = 64
    for n in (1, 2, 5, 9, 18, 19):
        h = rng.integers(0, 4096, size=(N, n))
        x = rng.integers(0, 4096, size=(N, n))
        c = [0]
        y = lower_apply(g, h, x, n, c)
        assert np.array_equal(y, polymul_trunc(g, h, x, n))
        assert c[0] == P_lower(n)
        h[:, 0] = 1
        c = [0]
        u = lower_solve_unit(g, h, x, n, c)
        assert np.array_equal(u, series_div(g, x, h, n))
        assert c[0] == triangular_muls(n)
    a, b = 4, 3
    h = rng.integers(0, 4096, size=(N, a + b))
    x = rng.integers(0, 4096, size=(N, a))
    c = [0]
    y = middle_product(g, h, x, a, b, c)
    ref = np.zeros((N, b), np.int64)
    for j in range(b):
        for i in range(a):
            ref[:, j] ^= g.mul(h[:, a + j - i], x[:, i])
    assert np.array_equal(y, ref) and c[0] == a + b - 1


def test_pad_polys_have_no_roots():
    g = _gf()
    H = pad_polys(g)
    assert [len(p) - 1 for p in H] == [2, 4, 8, 16, 32]
    xs = g.pow_alpha(np.arange(g.order))
    for p in H:
        assert p[0] == 1
        acc = np.zeros_like(xs)
        for c in p[::-1]:
            acc = g.mul(acc, xs) ^ c
        assert (acc != 0).all()


def test_prototype_small():
    f = Field(Params())
    probs = np.zeros(Params().t + 1)
    probs[10:] = 1.0
    probs /= probs.sum()
    rng = np.random.default_rng(7)
    S, pos, w, val = sample(f, rng, probs, 400, with_values=True)
    r = run(f, S, pos, w, val, Euclid2Options(depth=2), root_check=16)
    for k in FAIL_CLASSES:
        if k in ("bm_dirty", "bm_wrong"):
            continue
        assert not r[k].any(), k
    assert (r["bm_dirty"] | r["bm_wrong"]).sum() <= 2


def test_model_numbers():
    o = Gu2Options()
    st = {s["stage"]: s for s in stages2(o)}
    assert st["pad"]["T"] == 2100
    assert finalize2(o) == 42 * (19 + 83 + 64) + 66
    assert finalize2(o, True) == finalize2(o) + 42 * 17
    s = summary2(o)
    assert s["T"] == sum(x["T"] for x in s["stages"])
    assert s["Q"] == max(p["peak"] for p in timeline2(o)) <= 1855
    assert s["T"] <= 482_888                     # the spike gate at Q <= 1,855 and R(3)
    assert summary2(Gu2Options(select="masked"))["T"] - s["T"] == 2 * 35 * 48


def test_rate_table():
    pytest.importorskip("scipy")
    for k, v in R_TABLE.items():
        assert abs(rate_R(k) - v) < 2e-4


def test_layout_script():
    spec = importlib.util.spec_from_file_location("dqi_gu_layout", ROOT / "scripts" / "dqi_gu_layout.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dqi_gu_layout"] = mod
    spec.loader.exec_module(mod)
    rep = mod.simulate(Gu2Options())
    assert rep["ok"], rep["errors"]
    assert rep["peak"] == summary2()["Q"]


@pytest.mark.skipif(km is None, reason="kickmix not installed")
def test_delta_primitives_measured():
    for bits in (4,):
        b = km.CircuitBuilder()
        r = b.alloc_qubits(bits); c = b.alloc_qubits(1)
        b.reset(r); b.reset(c)
        base = b.num_allocated_qubits
        b.iadd(1, target=r, control=c[0])
        circ = b.finish_circuit()
        assert (int(circ.operation_statistics().num_toffoli_like), int(circ.num_qubits) - base) == PRIM["cinc%d" % bits]
        b = km.CircuitBuilder()
        r = b.alloc_qubits(bits)
        b.reset(r)
        base = b.num_allocated_qubits
        b.iadd(1, target=r)
        circ = b.finish_circuit()
        assert (int(circ.operation_statistics().num_toffoli_like), int(circ.num_qubits) - base) == PRIM["inc%d" % bits]


@pytest.mark.skipif(km is None, reason="kickmix not installed")
def test_inverse_select_gate_level():
    """M = w ? 1/alpha : alpha as readable inverse + cswap, used by g ^= M*f, then cswap back and
    MBU deletion: 66 + 12 + 42 + 12 = 132 Toffoli; alpha, w, f restored, workspace clean, no
    phase garbage, over all 4096 alpha x w in {0, 1}."""

    from vqcc import gf4096_inverse as gi
    from vqcc.gf4096_mul import ixor_mul42

    field = km.GF2Field(12)
    b = km.CircuitBuilder()
    a = b.create_quantum_register(12, "alpha")
    w = b.create_quantum_register(1, "w")
    f = b.create_quantum_register(12, "f")
    g = b.create_quantum_register(12, "g")
    base = b.num_allocated_qubits
    h = gi.init_gf_inverse(b, a, field, in_place=True, readable=True, streamed=True)
    for k in range(12):
        b.cswap(w[0], a[k], h.y[k])
    ixor_mul42(b, a, f, g, field=field)
    for k in range(12):
        b.cswap(w[0], a[k], h.y[k])
    gi.del_gf_inverse(b, a, h, field)
    circ = b.finish_circuit()
    assert int(circ.operation_statistics().num_toffoli_like) == 66 + 12 + 42 + 12
    assert b.num_allocated_qubits == base
    assert int(circ.num_qubits) - base <= PRIM["inv"][1] + PRIM["mul"][1]

    rng = np.random.default_rng(3)
    av = np.tile(np.arange(4096, dtype=np.int64), 2)
    wv = np.repeat(np.array([0, 1]), 4096)
    fv = rng.integers(0, 4096, size=av.size)
    gv = rng.integers(0, 4096, size=av.size)
    bits = np.arange(12)[:, None]
    sim = km.Simulator(batch_size=av.size, seed=5)
    sim.use_same_registers_as(circ)
    sim.write_across_shots(a, ((av[None, :] >> bits) & 1).astype(np.bool_))
    sim.write_across_shots(w, wv[None, :].astype(np.bool_))
    sim.write_across_shots(f, ((fv[None, :] >> bits) & 1).astype(np.bool_))
    sim.write_across_shots(g, ((gv[None, :] >> bits) & 1).astype(np.bool_))
    sim.do(circ)
    weights = (1 << np.arange(12, dtype=np.int64))[:, None]
    rd = lambda r: (sim.read_across_shots(r).astype(np.int64) * weights).sum(axis=0)  # noqa: E731
    assert np.array_equal(rd(a), av)
    assert np.array_equal(rd(f), fv)
    assert np.array_equal(sim.read_across_shots(w)[0], wv.astype(bool))
    # kickmix polynomial basis vs our table basis: compare through kickmix's own field
    expect = np.array([gv_ ^ field.mul(int(m_), int(f_)) for m_, f_, gv_ in
                       zip([field.invert(int(x)) if (ww and x) else (0 if ww else int(x))
                            for x, ww in zip(av, wv)], fv, gv)])
    assert np.array_equal(rd(g), expect)
    assert not sim.read_phase_flipped_across_shots().any()
