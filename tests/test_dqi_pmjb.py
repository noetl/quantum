"""pmjb decoder (``DqiParams(decoder="pmjb")``, rounds 5 and 6): options, op-program model and circuit.

Round 6 (the default, ``pmjb_rev=6``, ``pmjb_qcap=1048``) lowers the peak qubits with the same
values as round 5 (``DqiParams(**ROUND5)``, rebuilt byte-identically) wherever its two value
assumptions hold (model probes ``cB`` / ``left``): checked row by row against the round-5 op
program on sampled and exhaustive small-field sets
(``PmjbModel.test_rev6_equals_rev5_row_by_row``); rows violating an assumption are dirty in
both (``test_rev6_assumption_violations_are_round5_dirty``) and value errors in the circuit
(``PmjbCircuit.test_rev6_assumption_violations_are_value_errors``).  Not a proof for every
GF(4096) row: see tasks/dqi/README.md "Round 6: equivalence with round 5".

Weight distribution: ``weight_probs(Params())`` (the verifier's w_k^2) derived at run time when
``VQCC_DATA_DIR`` holds the verifier, else ``SYNTHETIC_WEIGHT_PROBS`` (our own formula, no verifier
numbers; see ``shot_weight_probs``).  Nothing verifier-derived is stored in the repo.  The measured
failure shots are own-sampled error patterns in ``tests/dqi_pmjb_fixtures.py``; only
``FrozenFixtures`` (re-draws them from their seeds) needs the exact verifier distribution and is
skipped without ``VQCC_DATA_DIR``.

Model: the J-stage and continuant op programs (vqcc/dqi_pmjb_model.py) on the numpy executor
against the exact references (``j_forward`` cap 1, ``sigma_omega_from_tape``, ``omega``), the
measured failures replayed (deterministic: a failing error fails every time), the cost
counter's peak.
Circuit: the full-instance kickmix circuit against the op-program model, shot by shot (value
errors, raw phase vs the decoded error, the verifier's classified phase), on verifier shots,
random non-promise tapes (wrong decodes, gap/growth/null branches) and the measured failure
shots; the model-dirty shots under several HMR seeds; the model peak == the emitted peak; an
op-stream physical-validity scan of the forward half (J stage + continuants).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from tests.dqi_pmjb_fixtures import CASES  # noqa: E402
from vqcc.dqi_chien_skip import Rows  # noqa: E402
from vqcc.dqi_decoder_model import Field, Params, chien_fast, omega, random_error, syndromes  # noqa: E402
from vqcc.dqi_pmj_model import GF, j_forward, sigma_omega_from_tape  # noqa: E402
from vqcc.dqi_pmjb_model import (Exec, build_continuants2, build_j_stage, check_block_size,  # noqa: E402
                                 chunk_bases, concat, cost, lower_peaks, reverse_ops, run_tape,
                                 tape)

DEFAULT_QCAP = 1048     # DqiParams().pmjb_qcap (checked in PmjbParams)
ROUND5_SHA = "bb243cfa555cc85c7a02a25818656f6301a2b4d8b45da10b89e8023aa5c29c69"

_CACHE: dict = {}
_VERIFIER = (Path(os.environ["VQCC_DATA_DIR"]) / "verifiers" / "dqi" / "verify_submission_dqi.py"
             if os.environ.get("VQCC_DATA_DIR") else None)
HAVE_DATA = _VERIFIER is not None and _VERIFIER.is_file()


def _synthetic_weight_probs(t: int = 35, peak: float = 32.0, width: float = 2.5) -> np.ndarray:
    """SYNTHETIC (not the verifier's): a normalized discrete Gaussian over weights 0..t, peaked near
    the high weights.  Our own simple formula, used only so the tests run without the data."""
    k = np.arange(t + 1, dtype=np.float64)
    w = np.exp(-0.5 * ((k - peak) / width) ** 2)
    return w / w.sum()


SYNTHETIC_WEIGHT_PROBS = _synthetic_weight_probs()


def shot_weight_probs() -> np.ndarray:
    """Error-weight distribution for drawn shots: the verifier's ``weight_probs(Params())``
    derived at run time when the data is present, else ``SYNTHETIC_WEIGHT_PROBS``."""
    if "probs" not in _CACHE:
        if HAVE_DATA:
            from dqi_slotfree_rates import weight_probs
            _CACHE["probs"] = np.asarray(weight_probs(Params()), dtype=np.float64)
        else:
            _CACHE["probs"] = SYNTHETIC_WEIGHT_PROBS
    return _CACHE["probs"]


def setup_model():
    """The default circuit's op programs (round 6: rev 6 + the qcap rewrite) as PJ / PC, and
    round 5's as PJ5 / PC5 (same register names for G, Lambda, Omega)."""
    if "f" not in _CACHE:
        p = Params()
        f = Field(p)
        gf = GF(f)
        PJ, info = build_j_stage(gf, p.n, 5, rev=6)
        PC, lam, om, _ = build_continuants2(p.n, rev=6)
        lower_peaks([PJ, PC], DEFAULT_QCAP)
        PJ5, info5 = build_j_stage(gf, p.n, 5)
        PC5, lam5, om5, _ = build_continuants2(p.n)
        assert (info5["G"], lam5, om5) == (info["G"], lam, om)
        _CACHE.update(p=p, f=f, gf=gf, PJ=PJ, info=info, PC=PC, lam=lam, om=om, PJ5=PJ5, PC5=PC5)
    return _CACHE


def verifier_errors(f, p, rng, count):
    """``count`` errors drawn as the verifier does (weight k with probability ``shot_weight_probs``:
    the verifier's w_k^2 with the data, the synthetic distribution without)."""
    probs = shot_weight_probs()
    errors = [random_error(f, rng, int(rng.choice(len(probs), p=probs))) for _ in range(count)]
    return errors, np.array([syndromes(f, e) for e in errors], dtype=np.int64)


def case(f, name):
    """(error, syndromes [1, n], kind) of a frozen fixture."""
    c = CASES[name]
    e = dict(c["error"])
    return e, np.array([syndromes(f, e)], dtype=np.int64), c["kind"]


# Sparse random GF(4096) tapes (not promise inputs) on which the two round-6 assumptions
# (``Prog.probe``: the constant word of B is 1 where c is written into it; the leftover word
# is 0 or 1) fail while the row is still clean (found with ``Exec(probe=True)``, seed 61)
VIOL_SEED, VIOL_ROWS = 61, dict(cB=[23, 30, 48, 59, 94, 129], left=[1044, 1253, 1558, 1962,
                                                                       2322, 2648, 3902])


def sparse_tapes(seed, count, n=70, degree=12, density=0.3):
    rng = np.random.default_rng(seed)
    S = rng.integers(0, 1 << degree, size=(count, n), dtype=np.int64)
    return S * (rng.random((count, n)) < density)


def violating_tapes():
    S = sparse_tapes(VIOL_SEED, 4000)
    rows = VIOL_ROWS["cB"] + VIOL_ROWS["left"]
    return S[rows], ["cB"] * len(VIOL_ROWS["cB"]) + ["left"] * len(VIOL_ROWS["left"])


def run_outcomes(PJ, PC, gf, n, S, lam, om):
    """Exec(probe=True) on J + continuants: (dirty, Lambda, Omega, J tape, viol, viol_first)."""
    ex = Exec(gf, len(S), probe=True)
    for i in range(n):
        ex.word(tape(i), S[:, i])
    ex.run(PJ)
    W = np.stack([ex.R[tape(i)] for i in range(n)], 1)
    ex.run(PC)
    return (ex.dirty.copy(), np.stack([ex.R[r] for r in lam], 1),
            np.stack([ex.R[r] for r in om], 1), W, ex.viol, ex.viol_first)


def error_phase(e: dict, row) -> bool:
    """The verifier's phase of error ``e`` under the mask row M: parity of sum popcount(e_j & M_j)."""
    return bool(sum(bin(v & int(row[j])).count("1") for j, v in e.items()) & 1)


def model_run(c, S, rev=6):
    """-> (Lambda [N, t+1], Omega [N, t], dirty [N], growths [N]) of the forward programs."""
    ex = Exec(c["gf"], S.shape[0])
    for i in range(S.shape[1]):
        ex.word(tape(i), S[:, i])
    ex.run(c["PJ"] if rev == 6 else c["PJ5"])
    grown = np.stack([ex.R[g] for g in c["info"]["G"]], axis=1).sum(axis=1)
    ex.run(c["PC"] if rev == 6 else c["PC5"])
    L = np.stack([ex.R[r] for r in c["lam"]], axis=1)
    O = np.stack([ex.R[r] for r in c["om"]], axis=1)
    return L, O, ex.dirty.copy(), grown


class PmjbBlockSize(unittest.TestCase):
    N70 = [2, 3, 4, 5, 6, 7, 9, 11, 12, 13, 17, 18, 19, 20, 21, 22]

    def test_check_block_size(self):
        from vqcc.dqi_pmjb_model import supported_block_sizes
        self.assertEqual(supported_block_sizes(70), self.N70)
        for m in self.N70:
            check_block_size(70, m)
        # 8, 15, 16, 24+: build failure; 10, 14: clean mismatches; 23: 3m + 1 (see the docstring)
        for m in (0, -1, 1, 8, 10, 14, 15, 16, 23, 24, 33, 2.0, True, "5", None):
            with self.assertRaises(ValueError, msg=repr(m)):
                check_block_size(70, m)
        check_block_size(17, 5)                  # 3m + 2: the small-field boundary checks
        with self.assertRaises(ValueError):
            check_block_size(16, 5)              # 3m + 1: violations found on GF(4) / GF(8)

    def test_every_supported_size_is_exact_on_samples(self):
        """Each accepted m at n = 70: the J program equals the cap-1 J on clean rows with <= 1
        growth, and the decoder decodes (verifier-distributed shots and random tapes)."""
        from vqcc.dqi_slotfree_batch import decode_ok, sample
        c = setup_model()
        f, p, gf = c["f"], c["p"], c["gf"]
        S, pos, w = sample(f, np.random.default_rng(23), shot_weight_probs(), 300)
        Rt = np.random.default_rng(24).integers(0, 1 << p.degree, size=(100, p.n))
        ref, _ = j_forward(gf, S, 1)
        ref_r, _ = j_forward(gf, Rt, 1)
        for m, rev in [(m, rev) for m in self.N70 for rev in (5, 6)]:
            PJ, info = build_j_stage(gf, p.n, m, rev=rev)
            for X, rf in ((S, ref), (Rt, ref_r)):
                W, ex = run_tape(gf, PJ, X)
                grow = np.stack([ex.R[g] for g in info["G"]], axis=1).sum(axis=1)
                cl = ~ex.dirty & (grow <= 1)
                self.assertGreaterEqual(int(cl.sum()), len(X) - 2, m)
                self.assertTrue(np.all(W[cl] == rf[cl]), m)
            ex = Exec(gf, len(S))
            for i in range(p.n):
                ex.word(tape(i), S[:, i])
            ex.run(PJ)
            ex.run(c["PC"])
            L = np.stack([ex.R[r] for r in c["lam"]], axis=1)
            self.assertTrue(np.all(decode_ok(f, L, pos, w) & ~ex.dirty), m)

    def test_bad_block_size_is_rejected_not_a_hang(self):
        gf = GF(Field(Params()))
        for m in (0, -2, 1, 40):
            with self.assertRaises(ValueError):
                build_j_stage(gf, 70, m)
        with self.assertRaises(ValueError):
            chunk_bases(70, 0)



def _patterns(ref, t):
    """Per row of a cap-1 J tape: gap blocks [N, t], an inner null level (a null level with a
    nonzero word after it), adjacent gap blocks (gap blocks at levels k and k + 2)."""
    N = ref.shape[0]
    gap = np.zeros((N, t), bool)
    null = np.zeros((N, t), bool)
    inside = np.zeros(N, bool)
    for k in range(t):
        a, b = ref[:, 2 * k] != 0, ref[:, 2 * k + 1] != 0
        gap[:, k] = ~inside & ~a & b
        null[:, k] = ~inside & ~a & ~b
        inside = gap[:, k]
    after = np.zeros((N, t), bool)
    acc = np.zeros(N, bool)
    for k in reversed(range(t)):
        after[:, k] = acc
        acc = acc | (ref[:, 2 * k] != 0) | (ref[:, 2 * k + 1] != 0)
    adjacent = (gap[:, :-2] & gap[:, 2:]).any(axis=1) if t > 2 else np.zeros(N, bool)
    return gap, (null & after).any(axis=1), adjacent


class _CoverExec(Exec):
    """``Exec`` that records, per row, whether a chunk edge rotation (oa / ob) fired and whether
    a chunk terminated (its ``nterm`` bit was 0)."""

    def run(self, prog, ops=None):
        self.seen = getattr(self, "seen", {})
        for op in (prog.ops if ops is None else ops):
            super().run(prog, [op])
            if op[0] in ("ab", "xb"):
                stem = op[1].rstrip("0123456789#_")
                if stem in ("oa", "ob", "nterm"):
                    v = self.R[op[1]] if stem != "nterm" else ~self.R[op[1]]
                    self.seen[stem] = self.seen.get(stem, np.zeros(self.B, bool)) | v


def small_field_check(deg, n, m, S, errors=None, rev=6):
    """Run the J stage (+ continuants and the mirror) on a small field GF(2^deg) and return the
    claim violations and the case coverage.  Claim: every row whose cap-1 J tape has no inner
    null level and no adjacent gap blocks, and that grows at most once, is model-clean with the
    exact cap-1 J tape; with ``errors`` (promise inputs) it also decodes exactly (Lambda, Omega
    and the Forney values); every model-clean row round-trips exactly through the mirror."""
    import dqi_pmjb_decoder_rates as R
    from vqcc.dqi_slotfree_batch import Tables, decode_ok
    p = Params(m=(1 << deg) - 1, n=n, degree=deg)
    f = Field(p)
    gf = GF(f)
    t = p.t
    PJ, info = build_j_stage(gf, n, m, rev=rev)
    PC, lam, om, _ = build_continuants2(n, rev=rev)
    ex = _CoverExec(gf, len(S))
    for i in range(n):
        ex.word(tape(i), S[:, i])
    ex.run(PJ)
    W = np.stack([ex.R[tape(i)] for i in range(n)], axis=1)
    grow = np.stack([ex.R[g] for g in info["G"]], axis=1).sum(axis=1)
    dirty_j = ex.dirty.copy()
    ref, _ = j_forward(gf, S, 1)
    gap, inner_null, adjacent = _patterns(ref, t)
    claim = ~inner_null & ~adjacent & (grow <= 1)
    out = dict(rows=len(S), claim_rows=int(claim.sum()),
               j_violations=int((claim & (dirty_j | ~np.all(W == ref, axis=1))).sum()),
               grow1=int((grow == 1).sum()), grow2=int((grow >= 2).sum()),
               adjacent=int(adjacent.sum()), inner_null=int(inner_null.sum()),
               last_two_gap=int(gap[:, t - 2].sum()), **{k: int(v.sum()) for k, v in ex.seen.items()})
    ex.run(PC)
    if errors is not None:
        pos, val = errors
        L = np.stack([ex.R[r] for r in lam], axis=1)
        O = np.stack([ex.R[r] for r in om], axis=1)
        w = (pos >= 0).sum(axis=1)
        tb = Tables(f)
        ok = (~ex.dirty & decode_ok(f, L, pos, w) & (L[:, 0] == 1) & R.omega_ok(tb, L, O, S, t)
              & R.values_ok(tb, L, O, pos, val))
        out["decode_violations"] = int((claim & ~ok).sum())
    ex.run(PC, reverse_ops(PC.ops))
    ex.run(PJ, reverse_ops(PJ.ops))
    back = np.stack([ex.R[tape(i)] for i in range(n)], axis=1)
    out["roundtrip_violations"] = int((~ex.dirty & ~np.all(back == S, axis=1)).sum())
    return out


def all_errors(deg, n):
    """Every error of weight <= min(t, 2^deg - 1) over GF(2^deg): (S [N, n], pos [N, t], val [N, t])."""
    import itertools
    from vqcc.dqi_slotfree_batch import Tables
    p = Params(m=(1 << deg) - 1, n=n, degree=deg)
    tb = Tables(Field(p))
    rows = []
    for w in range(min(p.t, p.m) + 1):
        for ps in itertools.combinations(range(p.m), w):
            for vs in itertools.product(range(1, 1 << deg), repeat=w):
                rows.append((ps, vs))
    pos = np.full((len(rows), p.t), -1, dtype=np.int64)
    val = np.zeros((len(rows), p.t), dtype=np.int64)
    for r, (ps, vs) in enumerate(rows):
        pos[r, :len(ps)] = ps
        val[r, :len(vs)] = vs
    S = np.zeros((len(rows), n), dtype=np.int64)
    for k in range(p.t):
        live = pos[:, k] >= 0
        for i in range(n):
            e = (tb.log[np.where(live, val[:, k], 1)] + (i + 1) * np.where(live, pos[:, k], 0)) % p.order
            S[:, i] ^= np.where(live, tb.exp[e], 0)
    return S, pos, val


class PmjbSmallField(unittest.TestCase):
    """Exhaustive / dense op-program coverage on GF(4) and GF(8), where zero pivots are common
    (on GF(4096) they are rare): null termination, both chunk-edge rotations (oa, ob), one and
    two growths, adjacent gap blocks, a gap block on the last two levels."""

    def test_gf4_every_tape(self):
        import itertools
        S = np.array(list(itertools.product(range(4), repeat=10)), dtype=np.int64)
        r = small_field_check(2, 10, 2, S)
        self.assertEqual((r["j_violations"], r["roundtrip_violations"]), (0, 0), r)
        for k in ("oa", "ob", "nterm", "grow1", "adjacent", "inner_null", "last_two_gap"):
            self.assertGreater(r[k], 1000, k)

    def test_gf4_two_growths(self):
        S = np.random.default_rng(11).integers(0, 4, size=(1 << 17, 20))
        r = small_field_check(2, 20, 2, S)
        self.assertEqual((r["j_violations"], r["roundtrip_violations"]), (0, 0), r)
        self.assertGreater(r["grow2"], 1000)

    def test_last_chunk_boundary(self):
        """n - b_last = 3m + 2 (the smallest accepted last chunk), m = 5 as in the default."""
        S = np.random.default_rng(12).integers(0, 8, size=(1 << 17, 17))
        r = small_field_check(3, 17, 5, S)
        self.assertEqual((r["j_violations"], r["roundtrip_violations"]), (0, 0), r)
        self.assertGreater(min(r["oa"], r["ob"], r["nterm"], r["grow1"]), 1000, r)

    def test_gf8_every_promise_error(self):
        S, pos, val = all_errors(3, 10)
        self.assertEqual(len(S), 450_066)
        r = small_field_check(3, 10, 2, S, (pos, val))
        self.assertEqual((r["j_violations"], r["decode_violations"], r["roundtrip_violations"]),
                         (0, 0, 0), r)
        self.assertGreater(r["claim_rows"], 400_000)
        for k in ("oa", "ob", "nterm", "grow1", "adjacent", "last_two_gap"):
            self.assertGreater(r[k], 1000, k)


@unittest.skipIf(km is None, "kickmix not installed")
class PmjbParams(unittest.TestCase):
    """BM-only options select the BM decoder under decoder="auto" and are rejected with
    decoder="pmjb"; pmjb_m is validated and rejected where it would be ignored."""

    def test_bennett_rejects_slotfree_options(self):
        from vqcc.dqi_circuit import ROUND3B, SLOTFREE_ONLY, DqiParams

        DqiParams(**ROUND3B)
        for k in SLOTFREE_ONLY:
            with self.assertRaises(ValueError):
                DqiParams(bm="bennett", **{k: None})

    def test_auto(self):
        from vqcc.dqi_circuit import BM_ONLY, DqiParams

        self.assertEqual(DqiParams().decoder_impl, "gu")             # the default since gu7
        for kw in (dict(pmjb_m=4), dict(pmjb_rev=5, pmjb_qcap=None), dict(pmjb_qcap=None),
                   dict(chien_skip=0), dict(inverse="kickmix")):       # pmjb options keep pmjb
            self.assertEqual(DqiParams(**kw).decoder_impl, "pmjb", kw)
        for k, v in (("bm", "slotfree"), ("bm", "bennett"), ("bm_depth", 2), ("bm_depth", None),
                     ("bm_dbits", None), ("bm_dslack", None), ("bm_sslack", 1),
                     ("bm_bound", "full"), ("omega_inverse", "copy")):
            self.assertIn(k, BM_ONLY)
            p = DqiParams(**{k: v})
            self.assertEqual(p.decoder_impl, "bm", k)
            self.assertEqual(p.variant()["decoder"], "bm")
            self.assertNotIn("pmjb_m", p.variant())

    def test_variant_reports_only_used_options(self):
        from vqcc.dqi_circuit import BM_ONLY, DqiParams

        v = DqiParams(pmjb_m=4).variant()
        self.assertEqual((v["decoder"], v["pmjb_m"], v["pmjb_rev"], v["pmjb_qcap"]),
                         ("pmjb", 4, 6, DEFAULT_QCAP))
        self.assertEqual(DqiParams(decoder="pmjb").pmjb_qcap, DEFAULT_QCAP)
        from vqcc.dqi_circuit import ROUND5
        v = DqiParams(**ROUND5).variant()
        self.assertEqual((v["pmjb_rev"], v["pmjb_qcap"]), (5, None))
        self.assertFalse(set(BM_ONLY) & set(v))
        v = DqiParams(decoder="bm").variant()
        self.assertEqual((v["bm"], v["bm_depth"], v["bm_dbits"]), ("slotfree", 1, 7))
        self.assertFalse({"pmjb_m", "pmjb_rev", "pmjb_qcap"} & set(v))

    def test_rejected(self):
        from vqcc.dqi_circuit import DqiParams

        bad = [dict(decoder="pmjb", bm_depth=2), dict(decoder="pmjb", bm="slotfree"),
               dict(decoder="pmjb", bm_dbits=None), dict(decoder="pmjb", bm_bound="full"),
               dict(decoder="bm", pmjb_m=4), dict(bm_depth=None, pmjb_m=4),
               dict(m=15, n=6, degree=4, pmjb_m=3), dict(m=15, n=6, degree=4, decoder="pmjb"),
               dict(pmjb_m=0), dict(pmjb_m=-1), dict(pmjb_m=1), dict(pmjb_m=33),
               dict(decoder="pmjb", pmjb_m=0), dict(decoder="bogus"),
               dict(pmjb_rev=4), dict(pmjb_rev=True), dict(pmjb_rev=5, pmjb_qcap=1048),
               dict(pmjb_qcap="1048"), dict(pmjb_qcap=True), dict(decoder="bm", pmjb_rev=5),
               dict(decoder="bm", pmjb_qcap=None), dict(bm_depth=None, pmjb_qcap=1040)]
        for kw in bad:
            with self.assertRaises(ValueError, msg=kw):
                DqiParams(**kw)


class PmjbModel(unittest.TestCase):
    def test_j_stage_matches_reference_and_mirrors(self):
        c = setup_model()
        f, p, gf = c["f"], c["p"], c["gf"]
        rng = np.random.default_rng(3)
        _, S1 = verifier_errors(f, p, rng, 1500)
        S2 = rng.integers(0, 1 << p.degree, size=(300, p.n), dtype=np.int64)
        for S in (S1, S2):
            ref, _ = j_forward(gf, S, 1)
            W, ex = run_tape(gf, c["PJ"], S)
            grown = np.stack([ex.R[g] for g in c["info"]["G"]], axis=1).sum(axis=1)
            ok = (grown <= 1) & ~ex.dirty
            self.assertGreaterEqual(int(ok.sum()), len(S) - 2)
            self.assertTrue(np.all(W[ok] == ref[ok]))
            ex.run(c["PJ"], reverse_ops(c["PJ"].ops))
            back = np.stack([ex.R[tape(i)] for i in range(p.n)], axis=1)
            # exact reversal (and every release at zero) is claimed for model-clean rows only
            self.assertTrue(np.all(back[ok] == S[ok]))
            self.assertFalse(ex.dirty[ok].any())

    def test_continuants_exact_with_gap_rows(self):
        c = setup_model()
        f, p, gf = c["f"], c["p"], c["gf"]
        rng = np.random.default_rng(5)
        errors, S = verifier_errors(f, p, rng, 3000)
        W, _ = j_forward(gf, S, 1)
        w = [len(e) for e in errors]
        gap_rows = sum(any(W[i, 2 * j] == 0 for j in range(w[i])) for i in range(len(W)))
        self.assertGreater(gap_rows, 5)          # zero pivots (gap blocks) are exercised
        _, ex = run_tape(gf, c["PC"], W)
        self.assertFalse(ex.dirty.any())
        L = np.stack([ex.R[r] for r in c["lam"]], axis=1)
        O = np.stack([ex.R[r] for r in c["om"]], axis=1)
        for i in range(len(W)):
            sg, _ = sigma_omega_from_tape(gf, W[i].tolist(), 1)
            i0 = f.inv(sg[0])
            self.assertEqual(L[i].tolist(), [f.mul(i0, x) for x in sg])
            self.assertEqual(O[i].tolist(), omega(f, L[i].tolist(), S[i].tolist())[:p.t])
            self.assertEqual(chien_fast(f, L[i].tolist(), O[i].tolist()), errors[i])
        ex.run(c["PC"], reverse_ops(c["PC"].ops))
        back = np.stack([ex.R[tape(i)] for i in range(p.n)], axis=1)
        self.assertTrue(np.all(back == W))
        self.assertFalse(ex.dirty.any())

    def test_gap_block_on_the_last_two_levels(self):
        """A weight-35 verifier shot whose J tape has a gap block on levels 33, 34: a counted
        failure before the merged continuants supported it."""
        c = setup_model()
        f, p = c["f"], c["p"]
        e, S, kind = case(f, "last_levels_gap")
        W, _ = j_forward(c["gf"], S, 1)
        self.assertEqual((len(e), kind), (35, "ok"))
        self.assertTrue(W[0, 66] == 0 and W[0, 67] != 0 and W[0, 64] != 0)
        L, O, dirty, _ = model_run(c, S)
        self.assertFalse(dirty[0])
        self.assertEqual(O[0].tolist(), omega(f, L[0].tolist(), S[0].tolist())[:p.t])
        self.assertEqual(chien_fast(f, L[0].tolist(), O[0].tolist()), e)

    def test_measured_failures_replay(self):
        """The measured approximation failures are deterministic: replaying the error fails
        every time (an adversary choosing these errors fails with certainty).  Dirty ones are
        value errors; a second chunk growth decodes cleanly to a wrong error."""
        c = setup_model()
        f = c["f"]
        names = [k for k in CASES if CASES[k]["kind"] != "ok"]
        S = np.concatenate([case(f, k)[1] for k in names])
        L, O, dirty, grown = model_run(c, S)
        for i, k in enumerate(names):
            e, _, kind = case(f, k)
            self.assertEqual(bool(dirty[i]), kind == "dirty", k)
            if kind == "wrong":
                self.assertEqual(int(grown[i]), 2, k)
                self.assertNotEqual(chien_fast(f, L[i].tolist(), O[i].tolist()), e, k)
        self.assertEqual(int(dirty.sum()), 2)

    def test_stage_costs_and_peak(self):
        c = setup_model()
        tof = lambda P, ops=None: sum(s.toffoli for s in cost(P, ops)[0].values())  # noqa: E731
        # round 5
        st, peak, _ = cost(c["PJ5"])
        self.assertEqual(tof(c["PJ5"]), 502_442)
        self.assertEqual(peak, 1084)
        self.assertEqual(tof(c["PC5"]), 164_265)
        # the continuants run with the J stage's growth bits live: count both together
        self.assertEqual(cost(concat(c["PJ5"], c["PC5"]))[1], 1084)
        # round 6 (rev 6 + qcap 1048): the mirrored passes cost differently (mk <-> dl)
        self.assertEqual(tof(c["PJ"]), 509_276)
        self.assertEqual(tof(c["PJ"], reverse_ops(c["PJ"].ops)), 509_276)
        self.assertEqual((tof(c["PC"]), tof(c["PC"], reverse_ops(c["PC"].ops))), (130_665, 127_732))
        self.assertEqual(cost(concat(c["PJ"], c["PC"]))[1], 1048)

    def test_rev6_equals_rev5_row_by_row(self):
        """Round 6 changes no value: dirty flags (after J, after the continuants, after the
        mirror), J tape, growth bits, Lambda, Omega and the round trip equal round 5's on
        verifier shots, random tapes, the measured failures and every GF(4) n = 10 tape."""
        c = setup_model()
        f, p, gf = c["f"], c["p"], c["gf"]
        rng = np.random.default_rng(41)
        _, S1 = verifier_errors(f, p, rng, 3000)
        S2 = rng.integers(0, 1 << p.degree, size=(500, p.n), dtype=np.int64)
        S3 = np.concatenate([case(f, k)[1] for k in CASES])

        def run(PJ, PC, gf_, n, S, G, lam, om):
            ex = Exec(gf_, len(S))
            for i in range(n):
                ex.word(tape(i), S[:, i])
            ex.run(PJ)
            out = [ex.dirty.copy(), np.stack([ex.R[tape(i)] for i in range(n)], 1),
                   np.stack([ex.R[g] for g in G], 1)]
            ex.run(PC)
            out += [ex.dirty.copy(), np.stack([ex.R[r] for r in lam], 1),
                    np.stack([ex.R[r] for r in om], 1)]
            ex.run(PC, reverse_ops(PC.ops))
            ex.run(PJ, reverse_ops(PJ.ops))
            return out + [ex.dirty.copy(), np.stack([ex.R[tape(i)] for i in range(n)], 1)]

        def same(a, b, S):
            for k in (0, 3, 6):                       # dirty flags
                self.assertTrue(np.array_equal(a[k], b[k]), k)
            cl = ~a[3]
            for k in (1, 2, 4, 5):                    # values on clean rows
                self.assertTrue(np.array_equal(a[k][cl], b[k][cl]), k)
            self.assertTrue(np.array_equal(b[7][~b[6]], S[~b[6]]))
            return int(a[6].sum())

        for S in (S1, S2, S3):
            a = run(c["PJ5"], c["PC5"], gf, p.n, S, c["info"]["G"], c["lam"], c["om"])
            b = run(c["PJ"], c["PC"], gf, p.n, S, c["info"]["G"], c["lam"], c["om"])
            same(a, b, S)
        import itertools
        ps = Params(m=3, n=10, degree=2)
        g4 = GF(Field(ps))
        S = np.array(list(itertools.product(range(4), repeat=10)), dtype=np.int64)
        res = []
        for rev in (5, 6):
            PJ, info = build_j_stage(g4, 10, 2, rev=rev)
            PC, lam, om, _ = build_continuants2(10, rev=rev)
            res.append(run(PJ, PC, g4, 10, S, info["G"], lam, om))
        self.assertGreater(same(res[0], res[1], S), 100_000)    # dirty rows agree too


    def test_rev6_assumption_violations_are_round5_dirty(self):
        """The two round-6 assumptions (``Prog.probe``) fail only on rows that round 5 already
        marks dirty, and round 6 marks them dirty too: on sparse random GF(4096) tapes (both
        assumptions fail on some rows), GF(8) / GF(16) tapes (thousands of c-in-B failures)
        the dirty sets are equal and the values agree on every clean row; on verifier shots
        neither assumption ever fails."""
        c = setup_model()
        f, p, gf = c["f"], c["p"], c["gf"]

        def compare(PJ6, PC6, PJ5, PC5, gf_, n, S, lam, om, want=()):
            d6, L6, O6, W6, v6, _ = run_outcomes(PJ6, PC6, gf_, n, S, lam, om)
            d5, L5, O5, W5, _, _ = run_outcomes(PJ5, PC5, gf_, n, S, lam, om)
            self.assertTrue(np.array_equal(d6, d5))
            cl = ~d5
            for a, b in ((L6, L5), (O6, O5), (W6, W5)):
                self.assertTrue(np.array_equal(a[cl], b[cl]))
            for tag in want:
                self.assertGreater(int(v6[tag].sum()), 0, tag)
            for tag, bad in v6.items():
                self.assertFalse((bad & ~d5).any(), tag)
                self.assertFalse((bad & ~d6).any(), tag)
            return v6

        S = sparse_tapes(VIOL_SEED, 4000)
        v = compare(c["PJ"], c["PC"], c["PJ5"], c["PC5"], gf, p.n, S, c["lam"], c["om"],
                    ("cB", "left"))
        _, _, _, _, _, first = run_outcomes(c["PJ"], c["PC"], gf, p.n, S, c["lam"], c["om"])
        for tag, rows in VIOL_ROWS.items():
            self.assertEqual(np.flatnonzero(first[tag])[:len(rows)].tolist(), rows, tag)
        for deg, n, m in ((3, 14, 3), (4, 20, 4)):
            g = GF(Field(Params(m=(1 << deg) - 1, n=n, degree=deg)))
            rng = np.random.default_rng(deg)
            S = rng.integers(0, 1 << deg, size=(1 << 14, n), dtype=np.int64)
            S *= rng.random(S.shape) < 0.5
            progs = []
            for rev in (6, 5):
                PJ, _ = build_j_stage(g, n, m, rev=rev)
                PC, lam, om, _ = build_continuants2(n, rev=rev)
                progs += [PJ, PC]
            compare(*progs, g, n, S, lam, om, ("cB",))
        _, S = verifier_errors(f, p, np.random.default_rng(43), 3000)
        v = compare(c["PJ"], c["PC"], c["PJ5"], c["PC5"], gf, p.n, S, c["lam"], c["om"])
        self.assertEqual({t: int(b.sum()) for t, b in v.items()}, dict(cB=0, iG=0, left=0))


class RatesScript(unittest.TestCase):
    """scripts/dqi_pmjb_decoder_rates.py: the per-row checks and the interval arithmetic."""

    def test_row_checks_on_a_small_run(self):
        """The script measures ``DqiParams(decoder="pmjb")``'s programs (round 6 + the qcap
        rewrite)."""
        import dqi_pmjb_decoder_rates as R
        R.init(5, shot_weight_probs())
        self.assertEqual(R._G["variants"], [(6, DEFAULT_QCAP)])
        kinds = {op[0] for op in R._G["PJ"].ops}
        self.assertIn("xq", kinds)                                  # qcap rewrite applied
        self.assertTrue(any(op[-1] == "lean" for op in R._G["PJ"].ops))
        self.assertEqual(R._G["PJ"].rev, 6)
        r = R.work((20261204, 0, 300))
        self.assertEqual(r["shots"], 300)
        self.assertEqual(r["clean_checked"], 300 - r["dirty"])
        self.assertEqual((r["omega_bad"], r["values_bad"]), (0, 0))
        self.assertEqual(r["dirty"] + r["wrong"], len(r["cases"]))
        self.assertEqual(r["probes"]["cB_viol"] + r["probes"]["left_viol"], 0)
        self.assertNotIn("cmp", r)

    def test_round5_and_compare_modes(self):
        import dqi_pmjb_decoder_rates as R
        probs = shot_weight_probs()
        R.init(5, probs, round5=True)
        self.assertEqual(R._G["variants"], [(5, None)])
        self.assertEqual(R._G["PJ"].rev, 5)
        R.init(5, probs, compare=True)
        self.assertEqual(R._G["variants"], [(6, DEFAULT_QCAP), (5, None)])
        r = R.work((20261204, 0, 300))
        cmp = r["cmp"]
        self.assertEqual(cmp["dirty_ref"], r["dirty"])
        self.assertEqual(cmp["wrong_ref"], r["wrong"])
        for k in ("dirty_new", "dirty_gone", "wrong_new", "wrong_gone", "clean_value_diff"):
            self.assertEqual(cmp[k], 0, k)
        self.assertEqual(cmp["outcome_diff_rows"], [])
        pooled = R.merge(R.merge(None, r), R.work((20261204, 1, 200)))
        self.assertEqual(pooled["shots"], 500)
        self.assertIn("compare_with_round5", R.summary(pooled))

    def test_compare_finds_differing_rows(self):
        """``--compare`` flags rows whose outcome differs (here: a round-5 program with one
        op removed on the reference side)."""
        import dqi_pmjb_decoder_rates as R
        R.init(5, shot_weight_probs(), compare=True)
        PJ5 = R._G["progs"][1][0]
        saved = list(PJ5.ops)
        try:
            i = next(i for i, op in enumerate(PJ5.ops) if op[0] == "xm" and op[4])
            del PJ5.ops[i]
            r = R.work((20261204, 0, 100))
        finally:
            PJ5.ops[:] = saved
        self.assertGreater(len(r["cmp"]["outcome_diff_rows"]) + r["cmp"]["clean_value_diff"], 0)

    def test_omega_and_value_checks_catch_faults(self):
        import dqi_pmjb_decoder_rates as R
        from vqcc.dqi_slotfree_batch import Tables
        c = setup_model()
        f, p = c["f"], c["p"]
        e, S, _ = case(f, "last_levels_gap")
        L, O, _, _ = model_run(c, S)
        tb = Tables(f)
        pos = np.array([sorted(e)], dtype=np.int64)
        val = np.array([[e[j] for j in sorted(e)]], dtype=np.int64)
        self.assertTrue(R.omega_ok(tb, L, O, S, p.t)[0])
        self.assertTrue(R.values_ok(tb, L, O, pos, val)[0])
        O2 = O.copy()
        O2[0, 7] ^= 1
        self.assertFalse(R.omega_ok(tb, L, O2, S, p.t)[0])
        self.assertFalse(R.values_ok(tb, L, O2, pos, val)[0])

    def test_clopper_pearson(self):
        from dqi_pmjb_decoder_rates import clopper_pearson
        lo, hi = clopper_pearson(7, 10**6)
        self.assertAlmostEqual(lo, 2.81e-6, delta=0.02e-6)
        self.assertAlmostEqual(hi, 14.42e-6, delta=0.05e-6)
        lo, hi = clopper_pearson(0, 1000)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.003682, delta=2e-6)


@unittest.skipUnless(HAVE_DATA, "competition data (VQCC_DATA_DIR) not available")
class FrozenFixtures(unittest.TestCase):
    """Needs the exact verifier distribution (derived here, never stored): the own-sampled
    ``CASES`` re-draw from their seeds."""

    def test_cases_replay_from_their_seeds(self):
        from dqi_slotfree_rates import weight_probs
        from vqcc.dqi_slotfree_batch import sample
        p = Params()
        f = Field(p)
        probs = weight_probs(p)
        for k, c in CASES.items():
            S, pos, w = sample(f, np.random.default_rng(c["seed"]), probs, c["count"])
            r = c["row"]
            self.assertEqual(sorted(c["error"]), sorted(pos[r, :w[r]].tolist()), k)
            self.assertEqual(syndromes(f, c["error"]), S[r].tolist(), k)


@unittest.skipIf(km is None, "kickmix not installed")
class PmjbCircuit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
        cls.c = setup_model()
        cls.circuit = build_dqi_circuit(DqiParams(decoder="pmjb"))

    def test_counts(self):
        self.assertEqual(self.circuit.num_qubits, 1048)
        # J 509,276 + continuants 130,665 + Chien (4095 - 70) x 80 + continuants reverse 127,732
        # + J 509,276 (chien_skip=70 omits 70 bodies; ROUND6: 1,604,549)
        self.assertEqual(self.circuit.operation_statistics().num_toffoli_like, 1_598_949)
        self.assertNotIn("Z_POW", str(self.circuit.operation_statistics()))

    def test_round5_preset_is_byte_identical(self):
        """``DqiParams(**ROUND5)`` writes the round-5 .kmb (main 06b0f90) byte for byte."""
        import hashlib
        from vqcc.dqi_circuit import ROUND5, DqiParams, build_dqi_circuit
        circuit = build_dqi_circuit(DqiParams(**ROUND5))
        self.assertEqual(circuit.num_qubits, 1084)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 1_631_621)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "r5.kmb")
            circuit.to_file(path, format="kmb")
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
        self.assertEqual(h.hexdigest(), ROUND5_SHA)

    def test_model_peak_equals_emitted_peak(self):
        from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
        c = self.c
        j = build_dqi_circuit(DqiParams(decoder="pmjb"), stop_after="j_forward").num_qubits
        self.assertEqual(j, cost(c["PJ"])[1])
        jc = build_dqi_circuit(DqiParams(decoder="pmjb"), stop_after="continuants").num_qubits
        self.assertEqual(jc, cost(concat(c["PJ"], c["PC"]))[1])
        self.assertEqual(self.circuit.num_qubits, max(j, jc))

    def test_shot_by_shot(self):
        from dqi_pmjb_full_check import simulate
        c = self.c
        f, p = c["f"], c["p"]
        rng = np.random.default_rng(17)
        errors, _ = verifier_errors(f, p, rng, 40)
        errors += [random_error(f, rng, k) for k in (0, 1, p.t)]
        errors.append(case(f, "last_levels_gap")[0])
        names = [k for k in CASES if CASES[k]["kind"] != "ok"]   # measured failures
        n_ok = len(errors)
        errors += [case(f, k)[0] for k in names]
        S1 = np.array([syndromes(f, e) for e in errors], dtype=np.int64)
        S2 = rng.integers(0, 1 << p.degree, size=(40, p.n), dtype=np.int64)
        S = np.concatenate([S1, S2])
        mbuc = rng.integers(0, 1 << p.degree, size=(S.shape[0], p.m)).astype(np.int64)
        L, O, dirty, _ = model_run(c, S)
        val, flipped, _ = simulate(self.circuit, p, S, mbuc, 99)
        # the default folds 70 positions: phase = <S, a> + <decoded error, M'>
        folded, Mp = Rows(f, 70).fold(S, mbuc)
        self.assertTrue(np.array_equal(val, dirty))       # value error <=> model dirty
        counts = dict(ok=0, wrong_fixture=0, dirty_fixture=0, random_clean=0, random_dirty=0)
        for s in range(S.shape[0]):
            if s < len(errors):
                true = error_phase(errors[s], mbuc[s])
                raw = bool(flipped[s]) != true            # raw phase vs the true error
                classified = raw and not val[s]           # the verifier's phase error
            if dirty[s]:
                self.assertTrue(val[s], f"shot {s}")
                if s < len(errors):
                    self.assertFalse(classified)          # a value error, never a phase error
                    self.assertEqual(CASES[names[s - n_ok]]["kind"], "dirty")
                    counts["dirty_fixture"] += 1
                else:
                    counts["random_dirty"] += 1
                continue
            # model-clean: the circuit applies the phase of the error decoded from (Lambda, Omega)
            dec = chien_fast(f, L[s].tolist(), O[s].tolist())
            got = bool(folded[s] ^ error_phase(dec, Mp[s]))
            self.assertEqual(bool(flipped[s]), got, f"shot {s}")
            if s < n_ok:
                self.assertEqual(dec, errors[s], f"shot {s}")     # every promise shot decodes
                self.assertFalse(raw, f"shot {s}")
                self.assertFalse(classified, f"shot {s}")
                counts["ok"] += 1
            elif s < len(errors):
                self.assertNotEqual(dec, errors[s])               # second growth: wrong error
                # its phase error is mask-dependent: the parity of (dec - e) under M'
                self.assertEqual(classified, got != true)
                counts["wrong_fixture"] += 1
            else:
                counts["random_clean"] += 1
        self.assertEqual((counts["ok"], counts["wrong_fixture"], counts["dirty_fixture"]),
                         (n_ok, 5, 2))
        self.assertGreater(counts["random_clean"], 20)

    def test_dirty_shots_under_hmr_seeds(self):
        """Model-dirty shots (the two measured dirty failures) under several simulator seeds
        (HMR outcome draws; every row is an independent draw): the value error is raised every
        time, so the verifier never classifies a phase error there.  The raw phase of a dirty
        shot is measurement-dependent: the release HMR of the nonzero scratch register has no
        phase fix-up (it is fix-up free because the register is |0> on every model-clean row),
        so its outcome flips the phase at random."""
        from dqi_pmjb_full_check import simulate
        c = self.c
        f, p = c["f"], c["p"]
        dirty_names = [k for k in CASES if CASES[k]["kind"] == "dirty"]
        reps = 24
        errs = [case(f, k)[0] for k in dirty_names for _ in range(reps)]
        S = np.array([syndromes(f, e) for e in errs], dtype=np.int64)
        _, _, dirty, _ = model_run(c, S)
        self.assertTrue(dirty.all())
        raw_all = []
        for seed in (5, 6, 7):
            rng = np.random.default_rng(seed)
            mbuc = rng.integers(0, 1 << p.degree, size=(S.shape[0], p.m)).astype(np.int64)
            val, flipped, _ = simulate(self.circuit, p, S, mbuc, 1000 + seed)
            true = np.array([error_phase(e, mbuc[i]) for i, e in enumerate(errs)])
            raw = flipped != true
            self.assertTrue(val.all(), seed)                 # value error raised
            self.assertFalse((raw & ~val).any(), seed)       # classified phase: 0
            raw_all.append(raw)
        raw_all = np.concatenate(raw_all)
        # raw phase: random (both outcomes occur for each dirty syndrome)
        for i, k in enumerate(dirty_names):
            sel = np.concatenate([np.arange(i * reps, (i + 1) * reps) + j * len(errs)
                                  for j in range(3)])
            self.assertTrue(0 < int(raw_all[sel].sum()) < len(sel), k)

    def test_rev6_assumption_violations_are_value_errors(self):
        """Constructed inputs on which a round-6 assumption fails while the row is still
        clean (c-in-B: the constant word is not 1; leftover: the word is >= 2, so its high
        bits are HMR-released): the circuit raises a VALUE error on every one, under several
        HMR seeds, so the verifier never sees a phase-only error there."""
        from dqi_pmjb_full_check import simulate
        c = self.c
        p = c["p"]
        S, tags = violating_tapes()
        d, _, _, _, _, first = run_outcomes(c["PJ"], c["PC"], c["gf"], p.n, S, c["lam"], c["om"])
        self.assertTrue(d.all())
        for i, t in enumerate(tags):
            self.assertTrue(first[t][i], (t, i))
        for seed in (5, 6, 7):
            rng = np.random.default_rng(seed)
            mbuc = rng.integers(0, 1 << p.degree, size=(S.shape[0], p.m)).astype(np.int64)
            val, _, _ = simulate(self.circuit, p, S, mbuc, 2000 + seed)
            self.assertTrue(np.asarray(val).all(), (seed, np.flatnonzero(~np.asarray(val))))

    def test_op_stream_forward_half(self):
        """J stage + continuants (the reverse half is the mirrored op list; Chien is the
        existing scanned code): allowed ops only; HMR never on a syndrome qubit; every condition
        reads an E bit or an HMR outcome; every reset follows HMR/R or is a first use."""

        from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
        from vqcc.kickmix_file import _parse_kmb, iter_kmb_ops, open_kmb
        from tests.test_dqi_circuit import OpStreamProvenance

        circuit = build_dqi_circuit(DqiParams(decoder="pmjb"), stop_after="continuants")
        regs = circuit.register_data
        syn = {q.id for i in range(70) for q in regs[f"S{i}"]}
        written = {b.id for j in range(4095) for b in regs[f"E{j}"]}
        last, hmr, resets, nops = {}, 0, 0, 0
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.kmb")
            circuit.to_file(path, format="kmb")
            mapped, handle = open_kmb(path, 1 << 30)
            try:
                view = _parse_kmb(mapped)
                for op in iter_kmb_ops(view):
                    nops += 1
                    self.assertIn(op.name, OpStreamProvenance.ALLOWED)
                    if op.condition is not None:
                        self.assertIn(op.condition, written)
                    if op.name == "HMR":
                        hmr += 1
                        self.assertNotIn(op.qubits[0], syn)
                        written.add(op.bits[0])
                    elif op.name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                        written.add(op.bits[0])
                    elif op.name == "R":
                        resets += 1
                        q = op.qubits[0]
                        self.assertNotIn(q, syn)
                        self.assertIn(last.get(q), (None, "HMR", "R"))
                    for q in op.qubits:
                        last[q] = op.name
                del view
            finally:
                mapped.close()
                handle.close()
        self.assertTrue(nops > 100_000 and hmr and resets)


if __name__ == "__main__":
    unittest.main()
