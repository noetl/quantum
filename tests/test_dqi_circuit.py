"""Small-instance simulation of the original dqi decoder circuit (kickmix required)."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from vqcc.dqi_decoder_model import Field, Params, random_error, syndromes

if km is not None:
    from vqcc.dqi_circuit import (ROUND2, ROUND3A, ROUND3B, ROUND3B_B2, DqiParams, _Builder,
                                   build_dqi_circuit)


def simulate(circuit, p: Params, f: Field, errors, mbuc, batch=None):
    """Run ``circuit`` on shots (error dicts + M matrix); return (value_err, phase_err, toffoli)."""

    batch = len(errors)
    regs = circuit.register_data
    sq = km.array([q for i in range(p.n) for q in regs[f"S{i}"]])
    eq = km.array([q for j in range(p.m) for q in regs[f"E{j}"]])
    synd = np.array([syndromes(f, e) for e in errors], dtype=np.int64)
    sset = set(sq)
    anc = km.array([km.q(k) for k in range(circuit.num_qubits) if km.q(k) not in sset])

    def bits(vals):
        return ((vals[:, :, None] >> np.arange(p.degree)) & 1 == 1).transpose(1, 2, 0).reshape(-1, len(vals))

    sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=True, seed=1234)
    sim.use_same_registers_as(circuit)
    sim.write_across_shots(sq, bits(synd))
    sim.write_across_shots(eq, bits(mbuc))
    sim.do(circuit)
    phase = sim.read_phase_flipped_across_shots()
    diff = sim.read_across_shots(sq) ^ bits(synd)
    junk = sim.read_across_shots(anc) if len(anc) else np.zeros((0, batch), dtype=bool)
    val = diff.any(axis=0) | junk.any(axis=0)
    expect = np.array([sum(bin(v & int(mbuc[s, j])).count("1") for j, v in e.items()) & 1
                       for s, e in enumerate(errors)], dtype=bool)
    perr = (phase ^ expect) & ~val
    return int(val.sum()), int(perr.sum()), sim.operation_statistics().num_toffoli_like


@unittest.skipIf(km is None, "kickmix not installed")
class SmallInstances(unittest.TestCase):
    def check(self, m, n, degree, shots, inverse="kickmix", seed=0, **kw):
        p = Params(m=m, n=n, degree=degree)
        f = Field(p)
        kw.setdefault("bm", "bennett")  # this file covers the round-3 BM family
        circuit = build_dqi_circuit(DqiParams(m=m, n=n, degree=degree, inverse=inverse, **kw))
        rng = np.random.default_rng(seed)
        errors = [random_error(f, rng, int(rng.integers(0, p.t + 1))) for _ in range(shots)]
        errors += [random_error(f, rng, w) for w in range(p.t + 1)]
        mbuc = rng.integers(0, 1 << degree, size=(len(errors), m)).astype(np.int64)
        val, ph, tof = simulate(circuit, p, f, errors, mbuc)
        self.assertEqual((val, ph), (0, 0))
        return circuit, tof

    def test_gf16(self):
        self.check(15, 6, 4, 150)

    def test_gf32(self):
        self.check(31, 8, 5, 100, seed=1)

    def test_gf16_n4(self):
        self.check(15, 4, 4, 100, seed=2)

    def test_gf16_own_multiplier(self):
        """Same engine as mul42 (schoolbook table for GF(16)): d-sums, the BM update with the
        HMR-deleted c, and the in-place Omega rescale all go through ixor_mul42."""
        _, tof = self.check(15, 6, 4, 150, seed=4, multiplier="mul42")
        _, tof_k = self.check(15, 6, 4, 20, seed=4)
        self.assertNotEqual(tof, tof_k)

    def test_gf32_own_multiplier(self):
        self.check(31, 8, 5, 60, seed=5, multiplier="mul42")

    def test_bm_bound_full_and_half(self):
        """B1: both update ranges simulate correctly; "half" has fewer Toffoli."""
        _, t_full = self.check(15, 6, 4, 80, seed=8, bm_bound="full")
        _, t_half = self.check(15, 6, 4, 80, seed=8, bm_bound="half")
        self.assertLess(t_half, t_full)
        self.check(31, 8, 5, 60, seed=9, multiplier="mul42", bm_bound="half")

    def test_codex_inverse_degree12_small_n(self):
        """Integrated circuit through the Codex/tower inverse path (degree 12 forces m = 4095;
        n = 4, t = 2 keeps the simulation small)."""
        circuit, tof = self.check(4095, 4, 12, 12, inverse="codex", seed=3, **ROUND2)
        self.assertGreater(tof, 0)

    def test_degree12_round3_small_n(self):
        """Round 3 at degree 12 (n = 4 and n = 6): mul42 everywhere, masked Chien inverse in
        place on u, readable in-place 1/Lam_0 for the Omega pass."""
        dp = DqiParams(m=4095, n=4, degree=12, bm="bennett")
        self.assertEqual((dp.mul_impl, dp.chien_impl, dp.omega_inverse_impl),
                         ("mul42", "masked", "readable"))
        new, _ = self.check(4095, 4, 12, 40, inverse="codex", seed=6, **ROUND3A)
        self.check(4095, 6, 12, 30, inverse="codex", seed=7)
        old = build_dqi_circuit(DqiParams(m=4095, n=4, degree=12, inverse="codex", **ROUND2))
        t_new = new.operation_statistics().num_toffoli_like
        t_old = old.operation_statistics().num_toffoli_like
        self.assertEqual((t_old - 4095 * 98 - (t_new - 4095 * 89)) % 21, 0)  # 63 -> 42 per product
        self.assertGreater(t_old - 4095 * 98, t_new - 4095 * 89)

    def test_degree12_rank15_inverse_small_n(self):
        """B2: the 66-AND inverse (rank-15 GF(64) products) in every inverse site (BM 2n, Omega 2,
        Chien 4095) saves exactly 9 Toffoli per inverse and simulates correctly."""
        self.assertEqual(DqiParams().inverse_gf64_impl, "rank15")
        c66, _ = self.check(4095, 4, 12, 40, inverse="codex", seed=10, **ROUND3B_B2)
        c75, _ = self.check(4095, 4, 12, 10, inverse="codex", seed=10, inverse_gf64="karatsuba")
        t66 = c66.operation_statistics().num_toffoli_like
        t75 = c75.operation_statistics().num_toffoli_like
        n = 4
        self.assertEqual(t75 - t66, 9 * (2 * n + 2 + 4095))

    def test_degree12_streamed_inverse_small_n(self):
        """B4: streamed inverse everywhere (n = 4 and n = 6); same Toffoli as B2 plus one extra
        inverse in each Omega pass (+132), fewer qubits."""
        self.assertTrue(DqiParams().inverse_streamed_impl)
        cs, _ = self.check(4095, 4, 12, 40, inverse="codex", seed=11)
        self.check(4095, 6, 12, 30, inverse="codex", seed=12)
        cb = build_dqi_circuit(DqiParams(m=4095, n=4, degree=12, inverse="codex", **ROUND3B_B2))
        self.assertEqual(cs.operation_statistics().num_toffoli_like
                         - cb.operation_statistics().num_toffoli_like, 2 * 66)
        self.assertLess(cs.num_qubits, cb.num_qubits)

    def test_variant_report(self):
        """B3: the report records every option as used (round 3b defaults, ROUND2, ROUND3A)."""
        v = DqiParams(**ROUND3B).variant()
        self.assertEqual(DqiParams(decoder="bm").variant()["bm"], "slotfree")
        self.assertNotIn("bm", DqiParams(decoder="pmjb").variant())  # pmjb: no BM option reported
        self.assertEqual({k: v[k] for k in ("inverse", "inverse_gf64", "multiplier", "chien",
                                            "omega_inverse", "bm_bound")},
                         {"inverse": "codex", "inverse_gf64": "rank15", "multiplier": "mul42",
                          "chien": "masked", "omega_inverse": "copy_recompute",
                          "bm_bound": "half"})
        self.assertEqual(DqiParams(**ROUND3B_B2).variant()["omega_inverse"], "readable")
        v2 = DqiParams(**ROUND2).variant()
        self.assertEqual((v2["multiplier"], v2["chien"], v2["omega_inverse"], v2["bm_bound"],
                          v2["inverse_gf64"]), ("kickmix", "mu", "copy", "full", "karatsuba"))
        v3 = DqiParams(**ROUND3A).variant()
        self.assertEqual((v3["bm_bound"], v3["inverse_gf64"], v3["inverse_streamed"]),
                         ("full", "karatsuba", False))
        self.assertTrue(DqiParams(decoder="bm").variant()["inverse_streamed"])
        self.assertFalse(DqiParams(**ROUND3B_B2).variant()["inverse_streamed"])
        with self.assertRaises(ValueError):
            DqiParams(inverse_gf64="karatsuba", inverse_streamed="on").inverse_streamed_impl
        self.assertIsNone(DqiParams(m=15, n=4, degree=4).variant()["inverse_gf64"])

    def test_option_validation(self):
        with self.assertRaises(ValueError):
            build_dqi_circuit(DqiParams(m=15, n=4, degree=4, chien="masked"))
        with self.assertRaises(ValueError):
            build_dqi_circuit(DqiParams(m=15, n=4, degree=4, omega_inverse="readable"))
        with self.assertRaises(ValueError):
            build_dqi_circuit(DqiParams(m=15, n=4, degree=4, multiplier="bogus"))
        with self.assertRaises(ValueError):
            build_dqi_circuit(DqiParams(m=15, n=4, degree=4, bm_bound="bogus", bm="bennett"))
        with self.assertRaises(ValueError):
            DqiParams(inverse_gf64="bogus").inverse_gf64_impl

    def test_rejects_m_not_field_order(self):
        for m in (14, 16, 30, 4095):
            with self.assertRaises(ValueError):
                build_dqi_circuit(DqiParams(m=m, n=6, degree=4, inverse="kickmix"))

    def test_registers_small(self):
        circuit = build_dqi_circuit(DqiParams(m=15, n=6, degree=4, inverse="kickmix"))
        self.assertEqual(set(circuit.register_data),
                         {f"S{i}" for i in range(6)} | {f"E{j}" for j in range(15)})


@unittest.skipIf(km is None, "kickmix not installed")
class RescaleScratch(unittest.TestCase):
    def test_tmp_exactly_zero_before_free(self):
        for mult in ("kickmix", "mul42"):
            with self.subTest(multiplier=mult):
                self._check(mult)

    def _check(self, mult):
        """``rescale`` on its own: S0 := c*S0 for every nonzero c and every S0 value, and the
        scratch register ``tmp`` is exactly 0 afterwards (read before anything frees it)."""
        dp = DqiParams(m=15, n=4, degree=4, inverse="kickmix", multiplier=mult)
        f = Field(Params(m=15, n=4, degree=4))
        bd = _Builder(dp)
        tmp = bd.alloc(4)
        bd.rescale(bd.S[0], bd.S[1], bd.S[2], tmp)
        circuit = bd.b.finish_circuit()
        cs = [c for c in range(1, 16) for _ in range(16)]
        xs = [x for _ in range(1, 16) for x in range(16)]
        batch = len(cs)

        def bits(vals):
            v = np.array(vals, dtype=np.int64)
            return ((v[:, None] >> np.arange(4)) & 1 == 1).T

        regs = circuit.register_data
        sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=True, seed=7)
        sim.use_same_registers_as(circuit)
        for name, vals in (("S0", xs), ("S1", cs), ("S2", [f.inv(c) for c in cs])):
            sim.write_across_shots(km.array(list(regs[name])), bits(vals))
        sim.do(circuit)
        self.assertFalse(sim.read_across_shots(km.array(list(tmp))).any(), "tmp not zero")
        out = sim.read_across_shots(km.array(list(regs["S0"])))
        expect = bits([f.mul(c, x) for c, x in zip(cs, xs)])
        self.assertTrue((out == expect).all())


@unittest.skipIf(km is None, "kickmix not installed")
class OpStreamProvenance(unittest.TestCase):
    """Scan every operation of a full small circuit.

    The kickmix op set has no Z-basis measurement: HMR (measure-reset in X basis, used for
    measurement-based uncomputation) is the only measuring op.  Checks, as far as the stream
    shows: HMR never targets a syndrome qubit; every classical condition reads only an E_j input
    bit or a bit written earlier by an HMR outcome / BIT_* op (never an unwritten bit); R only
    hits a never-used qubit or one whose last op was HMR/R (a clean, fresh ancilla) and never an S
    qubit."""

    ALLOWED = {"CX", "CZ", "CCX", "SWAP", "CSWAP", "X", "Z", "R", "HMR", "BIT_STORE0",
               "BIT_STORE1", "BIT_INVERT", "PUSH_CONDITION", "POP_CONDITION", "NEG", "INFO_TAG"}

    def test_scan(self):
        self._scan(6, 15, 4, "kickmix")

    def test_scan_own_multiplier(self):
        self._scan(6, 15, 4, "mul42")

    def test_scan_degree12_round3b_b2(self):
        self._scan(4, 4095, 12, "auto", inverse="codex", **ROUND3B_B2)

    def test_scan_degree12_round3a(self):
        self._scan(4, 4095, 12, "auto", inverse="codex", inverse_gf64="karatsuba")

    def test_scan_degree12_round3(self):
        """n = 4, m = 4095, degree 12: mul42, masked Chien inverse, readable Omega inverse."""
        self._scan(4, 4095, 12, "auto", inverse="codex")

    def _scan(self, n, m, degree, multiplier, inverse="kickmix", **kw):
        from vqcc.kickmix_file import _parse_kmb, iter_kmb_ops, open_kmb

        kw.setdefault("bm", "bennett")
        circuit = build_dqi_circuit(DqiParams(m=m, n=n, degree=degree, inverse=inverse,
                                              multiplier=multiplier, **kw))
        regs = circuit.register_data
        syn = {q.id for i in range(n) for q in regs[f"S{i}"]}
        written = {b.id for j in range(m) for b in regs[f"E{j}"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.kmb")
            circuit.to_file(path, format="kmb")
            mapped, handle = open_kmb(path, 1 << 30)
            try:
                view = _parse_kmb(mapped)
                ops = list(iter_kmb_ops(view))
                del view
            finally:
                mapped.close()
                handle.close()
        self.assertGreater(len(ops), 1000)
        last, hmr, resets, conds = {}, 0, 0, 0
        swapped_with = {}
        for k, op in enumerate(ops):
            self.assertIn(op.name, self.ALLOWED, f"op {k}")
            if op.condition is not None:
                conds += 1
                self.assertIn(op.condition, written, f"op {k} {op.name} reads an unwritten bit")
            if op.name == "HMR":
                hmr += 1
                self.assertNotIn(op.qubits[0], syn, f"op {k}: HMR on a syndrome qubit")
                written.add(op.bits[0])
            elif op.name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                written.add(op.bits[0])
            elif op.name == "R":
                resets += 1
                q = op.qubits[0]
                self.assertNotIn(q, syn, f"op {k}: R on a syndrome qubit")
                if last.get(q) == "SWAP":
                    # in-place Omega: a scratch qubit that just swapped with an S qubit holds
                    # what that S qubit held, which is |0> after ``S ^= g*tmp`` (checked directly
                    # in RescaleScratch; the shot simulations only corroborate it end to end).
                    self.assertIn(swapped_with[q], syn, f"op {k}: R after a non-S SWAP")
                else:
                    self.assertIn(last.get(q), (None, "HMR", "R"), f"op {k}: R on a dirty qubit")
            if op.name == "SWAP":
                swapped_with[op.qubits[0]], swapped_with[op.qubits[1]] = op.qubits[1], op.qubits[0]
            for q in op.qubits:
                last[q] = op.name
        self.assertTrue(hmr and resets and conds)
        self.assertTrue(any(op.name == "SWAP" for op in ops))  # the in-place Omega relabel swaps
        self.assertTrue(syn.isdisjoint(q for op in ops if op.name == "HMR" for q in op.qubits))


@unittest.skipIf(km is None, "kickmix not installed")
class FullInstanceSchema(unittest.TestCase):
    def test_register_schema_and_forward_cost(self):
        circuit = build_dqi_circuit(DqiParams(**ROUND3B), stop_after="bm_forward")
        regs = circuit.register_data
        self.assertEqual(set(regs), {f"S{i}" for i in range(70)} | {f"E{j}" for j in range(4095)})
        for name, reg in regs.items():
            self.assertEqual(len(reg), 12)
            self.assertTrue(all(isinstance(x, km.q if name[0] == "S" else km.b) for x in reg))
        # d-sums 1890 + updates 1295 (B1: i <= ceil(r/2)) + c 70 products x 42, 70 inverses x 66
        # (B2), 69 flags
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 166441)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like,
                         193531 - 630 * 42 - 70 * 9)
        # streamed inverse 30 (+1 rolling AND ancilla, not live together with c), c 12, AND anc
        self.assertEqual(circuit.num_qubits, 2631 + 30 + 12 + 1)
        self.assertNotIn("Z_POW", str(circuit.operation_statistics()))

    def test_b2_forward_cost_reproduced(self):
        circuit = build_dqi_circuit(DqiParams(**ROUND3B_B2), stop_after="bm_forward")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 166441)
        self.assertEqual(circuit.num_qubits, 2631 + 66 + 12 + 1)

    def test_b1_only_forward_cost_reproduced(self):
        circuit = build_dqi_circuit(DqiParams(inverse_gf64="karatsuba", bm="bennett"),
                                    stop_after="bm_forward")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 167071)

    def test_round3a_forward_cost_reproduced(self):
        circuit = build_dqi_circuit(DqiParams(**ROUND3A), stop_after="bm_forward")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 193531)
        self.assertEqual(circuit.num_qubits, 2631 + 75 + 12 + 1)

    def test_round2_forward_cost_reproduced(self):
        circuit = build_dqi_circuit(DqiParams(**ROUND2), stop_after="bm_forward")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 275116)
        self.assertEqual(circuit.num_qubits, 2718)

    def test_inplace_omega_cost(self):
        """Stage B: 595 products + 35 rescales (2 products) x 42 + two streamed 66-AND inverse
        computations (1/Lam_0 copied out, then recomputed to erase the copy)."""
        circuit = build_dqi_circuit(DqiParams(**ROUND3B), stop_after="omega")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like - 166441,
                         (595 + 70) * 42 + 2 * 66)  # B4: 1/Lam_0 computed, copied, recomputed
        # alloc 2631 + copy of 1/Lam_0 12 + streamed inverse 30 + rolling ancilla 1 (the 12-qubit
        # tmp + 1 multiplier ancilla only after the inverse is deleted)
        self.assertEqual(circuit.num_qubits, 2631 + 12 + 30 + 1)

    def test_masked_chien_and_total_cost(self):
        """Stage C: 4095 x (zero test 11 + masked in-place inverse 69); Q peak 2,631 + 11 + 33 + 1
        (streamed masked inverse + rolling AND ancilla)."""
        chien = build_dqi_circuit(DqiParams(**ROUND3B), stop_after="chien")
        omega = 166441 + (595 + 70) * 42 + 2 * 66
        self.assertEqual(chien.operation_statistics().num_toffoli_like - omega, 4095 * 80)
        self.assertEqual(chien.num_qubits, 2631 + 11 + 33 + 1)
        full = build_dqi_circuit(DqiParams(**ROUND3B))
        self.assertEqual(full.operation_statistics().num_toffoli_like,
                         728147 - 1260 * 42 - 4237 * 9 + 2 * 66)
        self.assertEqual(full.num_qubits, 2676)


if __name__ == "__main__":
    unittest.main()
