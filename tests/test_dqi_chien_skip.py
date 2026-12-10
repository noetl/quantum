"""``DqiParams.chien_skip`` (vqcc/dqi_chien_skip.py): the Chien body is omitted at positions
``0..k-1`` and their mask words are folded into a syndrome phase and the other masks.

Claims tested: ``<e, M> = <S, a> + <e, M'>`` with ``M'_J = 0`` for every error; the circuit equals
round 6 in qubit values on every input and in phase on every correctly decoded one; on any
model-clean input the two phases differ by exactly ``<S + H ee, a>`` (``ee`` = the decoder's
output), so they do differ on inputs the decoder gets wrong.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from tests.dqi_pmjb_fixtures import CASES
from tests.test_dqi_pmjb import case, error_phase, model_run, setup_model, verifier_errors
from vqcc.dqi_chien_skip import Rows
from vqcc.dqi_decoder_model import Field, Params, chien_fast, random_error, syndromes
from vqcc.dqi_pmjb_model import total_cost

ROUND6_SHA = "371bc5725a716078b442552b0c8fecad200d0e9c48cfb90bd734e113b2c5ec2f"
SKIP_SHA = "36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719"
K = 70


def dot(S_row, a_row) -> bool:
    return bool(sum(bin(int(s) & int(a)).count("1") for s, a in zip(S_row, a_row)) & 1)


def transform(rows: Rows, M: np.ndarray):
    """-> (a [shots, k], M' [shots, m]) of the mask rows M [shots, m]."""
    a = rows.apply(rows.a, M)
    Mp = M.copy()
    Mp[:, rows.k:] ^= rows.apply(rows.corr, M)
    Mp[:, :rows.k] = 0
    return a, Mp


def errors_at(f, rng, positions):
    return {int(j): int(rng.integers(1, f.p.order + 1)) for j in positions}


def skipped_errors(f, p, rng):
    """Errors on the skipped positions: a single one at each, 35 inside J, mixed, the borders."""
    out = [errors_at(f, rng, [j]) for j in range(K)]
    out += [errors_at(f, rng, rng.choice(K, size=p.t, replace=False)) for _ in range(8)]
    out += [errors_at(f, rng, list(rng.choice(K, size=17, replace=False))
                      + list(K + rng.choice(p.m - K, size=18, replace=False))) for _ in range(8)]
    out += [errors_at(f, rng, [0, K - 1, K, p.m - 1])]
    return out


class Fold(unittest.TestCase):
    def check(self, p, k, errors, seed):
        f = Field(p)
        rows = Rows(f, k)
        rng = np.random.default_rng(seed)
        M = rng.integers(0, 1 << p.degree, size=(len(errors), p.m)).astype(np.int64)
        a, Mp = transform(rows, M)
        for s, e in enumerate(errors):
            S = syndromes(f, e)
            self.assertEqual(error_phase(e, M[s]), dot(S[:k], a[s]) ^ error_phase(e, Mp[s]), s)
        # (H^T a)_j = M_j on J: M' really vanishes there
        for q in range(k):
            for bit in range(p.degree):
                S = syndromes(f, {q: 1 << bit})[:k]
                for s in range(min(len(errors), 4)):
                    self.assertEqual(dot(S, a[s]), bool(M[s, q] >> bit & 1))

    def test_small_fields_every_k(self):
        for m, n, degree in ((15, 6, 4), (31, 8, 5)):
            p = Params(m=m, n=n, degree=degree)
            f = Field(p)
            rng = np.random.default_rng(1)
            errors = [{j: v} for j in range(m) for v in (1, m)]
            errors += [random_error(f, rng, w) for w in range(p.t + 1) for _ in range(5)]
            errors += [random_error(f, rng, m)]          # any e, not only <= t errors
            for k in range(n + 1):
                with self.subTest(degree=degree, k=k):
                    self.check(p, k, errors, k)

    def test_full_instance(self):
        p = Params()
        f = Field(p)
        rng = np.random.default_rng(2)
        errors = skipped_errors(f, p, rng)[::5] + [random_error(f, rng, p.t) for _ in range(6)]
        errors += [random_error(f, rng, 500)]
        self.check(p, K, errors, 3)

    def test_k_out_of_range(self):
        f = Field(Params(m=15, n=6, degree=4))
        for k in (-1, 7):
            with self.assertRaises(ValueError):
                Rows(f, k)


@unittest.skipIf(km is None, "kickmix not installed")
class SmallCircuits(unittest.TestCase):
    def check(self, m, n, degree, k, shots, **kw):
        from tests.test_dqi_circuit import simulate
        from vqcc.dqi_circuit import DqiParams, build_dqi_circuit

        p = Params(m=m, n=n, degree=degree)
        f = Field(p)
        kw.setdefault("inverse", "kickmix")
        base = build_dqi_circuit(DqiParams(m=m, n=n, degree=degree, **kw))   # auto = 0 here
        skip = build_dqi_circuit(DqiParams(m=m, n=n, degree=degree, chien_skip=k, **kw))
        rng = np.random.default_rng(10 + k)
        errors = [{j: int(rng.integers(1, m + 1))} for j in range(min(m, 31))]
        errors += [random_error(f, rng, int(rng.integers(0, p.t + 1))) for _ in range(shots)]
        errors += [errors_at(f, rng, rng.choice(max(k, p.t), size=p.t, replace=False))
                   for _ in range(8)]
        mbuc = rng.integers(0, 1 << degree, size=(len(errors), m)).astype(np.int64)
        val, ph, tof = simulate(skip, p, f, errors, mbuc)
        self.assertEqual((val, ph), (0, 0))
        self.assertEqual(skip.num_qubits, base.num_qubits)
        per_body, rem = divmod(base.operation_statistics().num_toffoli_like
                               - skip.operation_statistics().num_toffoli_like, k)
        self.assertEqual(rem, 0)
        self.assertGreater(per_body, 0)
        return per_body

    def test_gf16_bennett_every_k(self):
        for k in range(1, 7):
            with self.subTest(k=k):
                self.check(15, 6, 4, k, 60, bm="bennett")

    def test_gf16_slotfree(self):
        self.check(15, 6, 4, 6, 100, decoder="bm", bm_depth=None, bm_dslack=None,
                   bm_sslack=None, bm_dbits=None)

    def test_gf32(self):
        self.check(31, 8, 5, 8, 80, bm="bennett")

    def test_degree12_masked_chien_80_per_position(self):
        self.assertEqual(self.check(4095, 6, 12, 6, 12, inverse="codex", bm="bennett"), 80)

    def test_op_stream(self):
        from tests.test_dqi_circuit import OpStreamProvenance
        scan = OpStreamProvenance("test_scan")
        scan._scan(6, 15, 4, "kickmix", chien_skip=6)
        scan._scan(4, 4095, 12, "auto", inverse="codex", chien_skip=4)


@unittest.skipIf(km is None, "kickmix not installed")
class FullInstance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vqcc.dqi_circuit import CHIEN_SKIP, ROUND6, DqiParams, build_dqi_circuit
        cls.c = setup_model()
        cls.base = build_dqi_circuit(DqiParams(**ROUND6))
        cls.skip = build_dqi_circuit(DqiParams(**CHIEN_SKIP))

    def test_model_counts_equal_circuit(self):
        c = self.c
        for circuit, k, want in ((self.base, 0, 1_604_549), (self.skip, K, 1_598_949)):
            T, Q = total_cost(c["PJ"], c["PC"], chien_skip=k)
            self.assertEqual((T, Q), (want, 1048))
            self.assertEqual(circuit.operation_statistics().num_toffoli_like, T)
            self.assertEqual(circuit.num_qubits, Q)
        self.assertNotIn("Z_POW", str(self.skip.operation_statistics()))

    def test_round6_and_chien_skip_preset_bytes(self):
        """``DqiParams(**ROUND6)`` writes the round-6 .kmb (main c7660c9) byte for byte, and
        ``DqiParams(**CHIEN_SKIP)`` (pinned to pmjb since gu7 made gu the default) the officially
        verified chien_skip=70 one of Kaggle submissions 10-12."""
        with tempfile.TemporaryDirectory() as tmp:
            for circuit, want in ((self.base, ROUND6_SHA), (self.skip, SKIP_SHA)):
                path = os.path.join(tmp, "c.kmb")
                circuit.to_file(path, format="kmb")
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 24), b""):
                        h.update(chunk)
                self.assertEqual(h.hexdigest(), want)

    def test_equivalence_with_round6(self):
        from dqi_pmjb_full_check import simulate
        c = self.c
        f, p = c["f"], c["p"]
        rows = Rows(f, K)
        rng = np.random.default_rng(71)
        errors, _ = verifier_errors(f, p, rng, 100)
        errors += skipped_errors(f, p, rng)
        errors += [random_error(f, rng, w) for w in (0, 1, p.t)]
        errors.append(case(f, "last_levels_gap")[0])
        n_ok = len(errors)
        names = [n for n in CASES if CASES[n]["kind"] != "ok"]   # measured failures
        reps = 12                                                # several masks per failure
        errors += [case(f, n)[0] for n in names for _ in range(reps)]
        S = np.array([syndromes(f, e) for e in errors], dtype=np.int64)
        S = np.concatenate([S, rng.integers(0, 1 << p.degree, size=(100, p.n))])
        M = rng.integers(0, 1 << p.degree, size=(len(S), p.m)).astype(np.int64)
        a, Mp = transform(rows, M)
        L, O, dirty, _ = model_run(c, S)
        val0, ph0, _ = simulate(self.base, p, S, M, 5)
        val1, ph1, _ = simulate(self.skip, p, S, M, 5)
        self.assertTrue(np.array_equal(val0, dirty))
        self.assertTrue(np.array_equal(val1, dirty))             # values: equal on every row
        differ = {"wrong": 0, "tape": 0}
        for s in range(len(S)):
            if dirty[s]:
                continue                                         # value error in both
            dec = chien_fast(f, L[s].tolist(), O[s].tolist())
            delta = dot(S[s] ^ np.array(syndromes(f, dec)), a[s])
            self.assertEqual(bool(ph0[s]), error_phase(dec, M[s]), s)
            self.assertEqual(bool(ph1[s]), dot(S[s], a[s]) ^ error_phase(dec, Mp[s]), s)
            self.assertEqual(bool(ph1[s] ^ ph0[s]), delta, s)
            if s < n_ok:
                self.assertEqual(dec, errors[s], s)
                self.assertEqual(bool(ph1[s]), error_phase(errors[s], M[s]), s)
                self.assertEqual(bool(ph1[s]), bool(ph0[s]), s)
            elif s < len(errors):
                self.assertNotEqual(dec, errors[s])
                differ["wrong"] += delta
            else:
                differ["tape"] += delta
        # not equivalent where the decoder is wrong / the tape is not a syndrome
        self.assertGreater(differ["wrong"], 0)
        self.assertGreater(differ["tape"], 0)

    def test_op_stream_fold_and_forward_half(self):
        from tests.test_dqi_circuit import OpStreamProvenance
        from vqcc.dqi_circuit import CHIEN_SKIP, DqiParams, build_dqi_circuit
        from vqcc.kickmix_file import _parse_kmb, iter_kmb_ops, open_kmb

        circuit = build_dqi_circuit(DqiParams(**CHIEN_SKIP), stop_after="continuants")
        regs = circuit.register_data
        syn = {q.id for i in range(70) for q in regs[f"S{i}"]}
        inputs = {b.id for j in range(4095) for b in regs[f"E{j}"]}
        written, phased = set(inputs), set()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.kmb")
            circuit.to_file(path, format="kmb")
            mapped, handle = open_kmb(path, 1 << 30)
            try:
                view = _parse_kmb(mapped)
                for op in iter_kmb_ops(view):
                    self.assertIn(op.name, OpStreamProvenance.ALLOWED)
                    if op.condition is not None:
                        self.assertIn(op.condition, written)
                    if op.name == "HMR":
                        self.assertNotIn(op.qubits[0], syn)
                        written.add(op.bits[0])
                    elif op.name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                        self.assertNotIn(op.bits[0], inputs)     # the E registers stay intact
                        written.add(op.bits[0])
                    elif op.name == "Z" and op.qubits[0] in syn:
                        phased.add(op.qubits[0])
                del view
            finally:
                mapped.close()
                handle.close()
        self.assertEqual(phased, syn)


class Options(unittest.TestCase):
    def test_params(self):
        from vqcc.dqi_circuit import CHIEN_SKIP, ROUND5, ROUND6, DqiParams
        from vqcc.dqi_circuit import ROUND4
        self.assertEqual(DqiParams().chien_skip_impl, 70)
        self.assertEqual(DqiParams().variant()["chien_skip"], 70)
        self.assertEqual(DqiParams(**CHIEN_SKIP).chien_skip_impl, 70)
        for preset in (CHIEN_SKIP, ROUND5, ROUND6):          # gu7: the presets pin pmjb
            self.assertEqual(DqiParams(**preset).decoder_impl, "pmjb", preset)
        self.assertEqual(DqiParams(**CHIEN_SKIP).variant(),
                         dict(DqiParams(decoder="pmjb").variant()))
        self.assertEqual(DqiParams(**ROUND6).variant()["chien_skip"], 0)
        for kw in (ROUND4, ROUND5, dict(m=15, n=4, degree=4), dict(m=4095, n=4, degree=12)):
            self.assertEqual(DqiParams(**kw).chien_skip_impl, 0, kw)
        for bad in (-1, 71, True, 1.0, "auto"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                DqiParams(chien_skip=bad)
        with self.assertRaises(ValueError):
            DqiParams(m=15, n=4, degree=4, chien_skip=5)

    def test_generator_flag(self):
        import importlib.util
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "tasks" / "dqi" / "generate.py"
        spec = importlib.util.spec_from_file_location("dqi_generate_skip", path)
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        parse = gen.build_parser().parse_args
        from vqcc.dqi_circuit import ROUND5, ROUND6, DqiParams
        params = lambda *argv: gen.params_from_args(parse(list(argv)))
        from vqcc.dqi_circuit import CHIEN_SKIP
        self.assertEqual(params(), DqiParams())
        self.assertEqual(params().decoder_impl, "gu")                # the default since gu7
        self.assertEqual(params().chien_skip_impl, 70)
        self.assertEqual(params("--chien-skip", "0"), DqiParams(**ROUND6))
        self.assertEqual(params("--chien-skip", "70").chien_skip_impl, 70)
        self.assertEqual(params("--decoder", "pmjb"), DqiParams(decoder="pmjb"))
        self.assertEqual(params("--decoder", "pmjb", "--chien-skip", "70"),
                         DqiParams(**CHIEN_SKIP))
        self.assertEqual(params("--pmjb-m", "5"), DqiParams(decoder="pmjb", pmjb_m=5))
        self.assertEqual(params("--pmjb-rev", "5"), DqiParams(**ROUND5))
        self.assertEqual(params("--pmjb-rev", "5").chien_skip_impl, 0)
        with self.assertRaises(ValueError):
            gen.params_from_args(parse(["--chien-skip", "71"]))


if __name__ == "__main__":
    unittest.main()
