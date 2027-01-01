"""Gu-style decoder: cost model invariants and a small functional run of the prototype."""

import unittest

try:  # pytest-style module; plain unittest (CI installs requirements-baseline.txt: no pytest)
    import pytest  # skips the whole module, as tests/test_dfthcsos_gpu.py does
except ImportError:  # pragma: no cover - depends on the environment
    raise unittest.SkipTest("pytest-style tests: run them with pytest (MS-A2, kickmix build)")

import numpy as np

from vqcc.dqi_decoder_model import Field, Params
from vqcc.dqi_gu_model import (BM_FWD_MEASURED, PAPER, GuOptions, R_TABLE, bm_forward, bm_rev_carries,
                               bm_rev_carry_saving, bm_reverse,
                               evaluator, normalize, summary, triangular_muls)
from vqcc.dqi_gu_proto import EuclidOptions, run
from vqcc.dqi_slotfree_batch import sample


def test_triangular_recursion():
    assert [triangular_muls(n) for n in (1, 2, 3, 4, 5, 8, 9, 17, 18, 35)] == [0, 1, 3, 5, 8, 17, 21, 54, 59, 147]


def test_stage_costs():
    o = GuOptions()
    assert bm_forward(o) == BM_FWD_MEASURED
    assert evaluator() == PAPER["evaluator"] == 15_246
    assert normalize() == 1_536
    assert bm_reverse(o) < bm_reverse(GuOptions(bm_rev_trick=False)) == 146_302
    assert bm_rev_carries(o.bm) == 68 and bm_rev_carry_saving() == 57            # DQI-4
    assert bm_reverse(o) - bm_reverse(GuOptions(bm_rev_carry=True)) == 68 * 57


def test_summary_consistent():
    s = summary()
    assert s["T"] == sum(x["T"] for x in s["stages"])
    assert s["Q"] == max(p["peak"] for p in s["timeline"])
    assert s["Q"] >= 1770


def test_rate_table():
    pytest.importorskip("scipy")
    from vqcc.dqi_gu_model import rate_R

    for k, v in R_TABLE.items():
        assert abs(rate_R(k) - v) < 2e-4


def test_prototype_small():
    f = Field(Params())
    probs = np.zeros(Params().t + 1)
    probs[18:] = 1.0
    probs /= probs.sum()
    rng = np.random.default_rng(7)
    S, pos, w, val = sample(f, rng, probs, 300, with_values=True)
    r = run(f, S, pos, w, val, EuclidOptions(depth=2))
    bm_fail = r["bm_dirty"] | r["bm_wrong"]
    assert bm_fail.sum() <= 2
    for k in ("eu_wrong", "upper_nonzero", "recon_bad", "freeze_mismatch", "vg_not_prop", "psi_deg_bad"):
        assert not r[k].any(), k
    assert r["eu_dirty"].sum() <= 1
