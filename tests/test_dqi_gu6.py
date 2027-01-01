"""gu6: the Gu-style decoder chained into one circuit (``DqiParams(decoder="gu")``, the default
since gu7; vqcc/dqi_gu_circuit.py): options, the preset circuits unchanged, Q / T of the chain, register
lifetimes at the block boundaries (allocation count, the Dreg / Bt guard, simulated registers vs
the prototype), and the gu5 review P3 fixes."""

import unittest

try:  # pytest-style module; plain unittest (CI installs requirements-baseline.txt: no pytest)
    import pytest  # skips the whole module, as tests/test_dfthcsos_gpu.py does
except ImportError:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest("pytest-style tests: run them with pytest (MS-A2, kickmix build)")

import hashlib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from vqcc.dqi_circuit import ROUND4, DqiParams

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import kickmix as km
    from vqcc import dqi_gu_gates as G
except ImportError:  # pragma: no cover
    km = G = None

needs_km = pytest.mark.skipif(G is None, reason="kickmix not installed")

PMJB_SHA = "36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719"  # CHIEN_SKIP, main a5edbc7
GU_SHA = "acadb164b07b4ed64a7d2d7abe0537461b29858dd90e07f3e9d7fefe65e53caf"    # gu6 + DQI-4 official run
ROUND4_SHA = "21c6b04dc314e3bff960ea7966e8b1db1aa2e00fa4ef597fa6a957205c592db1"   # PR #49
GU_Q, GU_T = 1819, 468_172  # DQI-4: 472,048 - 68 carried inverses x 57 (verified official 3-salt on MS-A2)


def _generate():
    spec = importlib.util.spec_from_file_location("dqi_generate_gu6", ROOT / "tasks" / "dqi" / "generate.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def _sha(circuit) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "c.kmb")
        circuit.to_file(path, format="kmb")
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ options (no kickmix needed)

def test_gu_params_and_validation():
    p = DqiParams(decoder="gu")
    assert p.decoder_impl == "gu" and p.chien_skip_impl == 70
    v = p.variant()
    assert (v["decoder"], v["bm"], v["bm_depth"], v["bm_dbits"], v["euclid_ring"]) == ("gu", "slotfree", 1, 7, 19)
    assert DqiParams().decoder_impl == "gu"                      # the default since gu7
    assert DqiParams().variant() == v == DqiParams(chien_skip=70).variant()
    assert DqiParams(chien_skip=70, decoder="gu") == DqiParams(decoder="gu", chien_skip=70)
    for kw in (dict(pmjb_m=7), dict(pmjb_rev=5, pmjb_qcap=None), dict(chien_skip=0),
               dict(inverse="kickmix")):                         # auto + pmjb options: pmjb
        assert DqiParams(**kw).decoder_impl == "pmjb", kw
    assert DqiParams(bm_depth=2).decoder_impl == "bm"
    with pytest.raises(ValueError, match="resolves to 'gu'"):    # review P3-3
        DqiParams(decoder="gu", pmjb_rev=5)
    for bad in (dict(bm_depth=2), dict(bm="bennett"), dict(chien_skip=0), dict(m=63, n=6, degree=6),
                dict(pmjb_m=7), dict(inverse="kickmix"), dict(multiplier="kickmix")):
        with pytest.raises(ValueError):
            DqiParams(decoder="gu", **bad)


@needs_km
def test_generate_decoder_gu_flag():
    gen = _generate()
    parse = gen.build_parser().parse_args
    p = gen.params_from_args(parse(["--decoder", "gu"]))
    assert p == DqiParams(decoder="gu")
    q = gen.params_from_args(parse(["--decoder", "gu", "--chien-skip", "70"]))
    assert q.chien_skip_impl == p.chien_skip_impl == 70 and q.variant() == p.variant()
    for argv in (["--decoder", "gu", "--bm-depth", "2"], ["--decoder", "gu", "--bm-exact"],
                 ["--decoder", "gu", "--pmjb-m", "7"]):
        assert gen.option_conflict(parse(argv)) is not None
        with pytest.raises(ValueError):
            gen.params_from_args(parse(argv))
    with pytest.raises(ValueError):
        gen.params_from_args(parse(["--decoder", "gu", "--chien-skip", "0"]))
    d = gen.params_from_args(parse([]))                         # no flag: gu (gu7 default)
    assert d == DqiParams() and d.variant() == p.variant()
    assert gen.params_from_args(parse(["--decoder", "auto"])).decoder_impl == "gu"
    assert gen.params_from_args(parse(["--pmjb-m", "5"])).decoder_impl == "pmjb"
    assert gen.params_from_args(parse(["--pmjb-rev", "6"])).decoder_impl == "pmjb"


# ------------------------------------------------------------------ circuits (kickmix)

@needs_km
def test_default_and_preset_bytes():
    """gu7: the default writes the officially verified gu .kmb (13.005361x); the CHIEN_SKIP preset
    (pinned to pmjb) still writes the .kmb of Kaggle submissions 10-12 (11.6289x) and ROUND4 the
    round-4 one, byte for byte."""

    from vqcc.dqi_circuit import CHIEN_SKIP, build_dqi_circuit
    assert _sha(build_dqi_circuit(DqiParams())) == GU_SHA
    assert _sha(build_dqi_circuit(DqiParams(**CHIEN_SKIP))) == PMJB_SHA
    assert _sha(build_dqi_circuit(DqiParams(**ROUND4))) == ROUND4_SHA


@needs_km
def test_gu_chain_counts_and_lifetimes():
    """Q and T of the whole chain equal the projection exactly; with the audit guard on, every
    block boundary holds exactly the live map (all transients freed), Dreg is untouched from the
    pad to the pad reverse and Bt / the BM stack from the BM to the BM reverse."""

    from vqcc.dqi_circuit import _Builder
    bl = _Builder(DqiParams(decoder="gu"))
    bl.gu_audit = True
    c = bl.build()
    assert (c.num_qubits, c.operation_statistics().num_toffoli_like) == (GU_Q, GU_T)
    b = dict(bl.gu.boundaries)
    base = 36 * 12 * 2 + 12 + 7                                  # Lam, Bt, BM stack, Dreg
    assert b["evaluator"] == b["final"] == base
    assert b["euclid"] == base + 3 * 12 + 12 + 4                 # + X, Euclid stack, delta
    assert b["scan"] == b["euclid"] + 12                         # + Y (A_18)
    assert b["euclid_free"] == base
    assert "Z_POW" not in str(c.operation_statistics())
    assert set(c.register_data) == {f"S{i}" for i in range(70)} | {f"E{j}" for j in range(4095)}


@needs_km
def test_guard_negative_control():
    """The lifetime guard really refuses a gate on a frozen qubit (and passes others)."""

    from vqcc.dqi_gu_circuit import _Guard
    b = km.CircuitBuilder()
    q = b.alloc_qubits(3)
    g = _Guard(b, {list(q)[0]: "Dreg"})
    g.x(km.array(list(q)[1:]))
    with pytest.raises(AssertionError, match="Dreg"):
        g.cx(list(q)[1], list(q)[0])
    with pytest.raises(AssertionError, match="Dreg"):       # review P3-1: nested lists too
        g._check("x", [[list(q)[1]], [km.array([list(q)[0]])]])
    g._check("x", [[list(q)[1]], (list(q)[2],)])


@needs_km
def test_gu_boundaries_vs_prototype():
    """Cut the build at the blocks around the Euclid / scan (where the sqrt form, the rings and
    Y live) and compare every live register with the prototype on its good shots."""

    from dqi_gu6_check import proto, run_cut
    P = proto(96, 12, np.ones(36) / 36)
    assert P["good"].sum() > 60
    for cut in ("seed", "finalize", "pad_rev"):
        r = run_cut(cut, P, 3, False)
        assert r["wrong_good"] == r["dirty_good"] == r["phase_good"] == 0, r


# ------------------------------------------------------------------ gu5 review P3 fixes

@needs_km
def test_p3a_evaluator_reads_no_h0():
    """P3-A: word 0 of sigma^ holds a random nonzero Lam_0; the evaluator neither reads nor
    changes it (expected values use the classical sigma^_0 = 1)."""

    d = G.scan_shots(24, 9)
    r = G.check_evaluator(32, 4, d)
    assert r["proto_hi_zero"] and r["proto_omega_match"]
    for k in ("fwd", "rev"):
        assert r[k]["wrong"] == r[k]["dirty"] == r[k]["phase"] == 0
    x = G.check_evaluator_cross(32, 5, d)
    for k in ("fwd", "rev"):
        assert x[k]["wrong"] == x[k]["dirty"] == x[k]["phase"] == 0


@needs_km
def test_p3c_p3d_finalize_single_pass_and_muls():
    """P3-C: the finalize data come from one prototype pass; P3-D: ``muls`` counts every
    multiply (166 forward, 183 reverse), ``toeplitz_muls`` the P(19) + R(19) part (147)."""

    one = {}
    snap, good, eu = G.euclid_shots(64, 11, extra=one)
    d = G.finalize_shots(64, 11)
    assert (d["sh"] == one["sh"]).all() and (d["lam0"] == one["lam0"]).all()
    r = G.check_finalize(d)
    assert (r["fwd"]["muls"], r["rev"]["muls"]) == (166, 183)
    assert r["fwd"]["toeplitz_muls"] == r["rev"]["toeplitz_muls"] == 147
    assert (r["fwd"]["toffoli"], r["rev"]["toffoli"]) == (42 * 166 + 66, 42 * 183 + 66)


def test_p3e_pad_controls_from_dgeom():
    if G is None:
        pytest.skip("kickmix not installed")
    assert G.pad_controls() == G.pad_controls(7) == [(2, False), (3, False), (4, False), (5, False), (6, True)]
    assert G.pad_controls(8) == [(2, False), (3, False), (4, False), (5, False), (6, False)]
