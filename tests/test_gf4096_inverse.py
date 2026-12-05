"""Exhaustive tests for the original tower-field GF(4096) inverse."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import kickmix as km
except ImportError:  # pragma: no cover - kickmix is available on MS-A2
    km = None


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseTests(unittest.TestCase):
    IN_PLACE = False
    EXTRA = "PEAK_EXTRA_QUBITS"
    GF64 = "rank15"
    STREAMED = False

    @classmethod
    def setUpClass(cls) -> None:
        from vqcc import gf4096_inverse as gi

        cls.gi = gi
        cls.field = km.GF2Field(12)

        builder = km.CircuitBuilder()
        cls.x = builder.create_quantum_register(12, "x")
        cls.copy = builder.create_quantum_register(12, "inverse_copy")
        baseline = builder.num_allocated_qubits

        cls.handle = gi.init_gf_inverse(builder, cls.x, cls.field, in_place=cls.IN_PLACE,
                                        gf64=cls.GF64, streamed=cls.STREAMED)
        cls.init_circuit = builder.finish_circuit()
        cls.peak_extra = builder.num_allocated_qubits - baseline

        builder.cx(cls.handle.y, cls.copy)
        cls.before_del_circuit = builder.finish_circuit()
        gi.del_gf_inverse(builder, cls.x, cls.handle, cls.field)
        cls.circuit = builder.finish_circuit()
        cls.allocated_after_del = builder.num_allocated_qubits

    def test_basis_isomorphism_for_every_element(self) -> None:
        gi = self.gi
        seen = {gi._poly_to_tower_int(value) for value in range(4096)}
        self.assertEqual(len(seen), 4096)
        for value in range(4096):
            mapped = gi._poly_to_tower_int(value)
            self.assertEqual(gi._tower_to_poly_int(mapped), value)
            # Bilinearity means checking the twelve polynomial basis elements proves
            # map(a*b) == map(a)*map(b) for every possible b, not merely samples.
            for bit in range(12):
                basis = 1 << bit
                self.assertEqual(
                    gi._poly_to_tower_int(gi._poly_mul_int(value, basis)),
                    gi._tower_mul_int(mapped, gi._poly_to_tower_int(basis)),
                )

    def test_cost_qubits_and_measurement_structure(self) -> None:
        gi = self.gi
        init_toffoli = self.init_circuit.operation_statistics().num_toffoli_like
        total_toffoli = self.circuit.operation_statistics().num_toffoli_like
        tof, extra = gi.inverse_cost(self.GF64, self.IN_PLACE, streamed=self.STREAMED)
        self.assertEqual(init_toffoli, tof)
        self.assertEqual(total_toffoli, tof)
        self.assertEqual(total_toffoli - init_toffoli, 0)
        if self.STREAMED:
            self.assertEqual(tof, 66)
            self.assertEqual(extra, 30 if self.IN_PLACE else 42)
            # the rolling AND ancilla is the only transient qubit
            self.assertEqual(self.circuit.num_qubits - 24, extra + 1)
        elif self.GF64 == "rank15":
            self.assertEqual((tof, extra), (gi.INVERSE_TOFFOLI, getattr(gi, self.EXTRA)))
        else:
            self.assertEqual(tof, 75)
            self.assertEqual(extra, 75 if self.IN_PLACE else 87)
        self.assertEqual(self.peak_extra, extra)
        self.assertEqual(self.handle.extra_qubits, extra)
        self.assertEqual(self.allocated_after_del, 24)  # x and inverse_copy only

        before_lines = str(self.before_del_circuit).splitlines()
        full_lines = str(self.circuit).splitlines()
        self.assertEqual(full_lines[: len(before_lines)], before_lines)
        deletion = "\n".join(full_lines[len(before_lines) :])
        # streamed: the ANDs are measurement-uncomputed during init; deletion HMRs the nodes
        self.assertEqual(len(re.findall(r"(?m)^HMR ", deletion)), 30 if self.STREAMED else tof)
        self.assertIsNone(re.search(r"(?m)^M(?: |$)", deletion), deletion)

    def test_all_inputs_and_clean_measurement_uncompute(self) -> None:
        values = np.arange(4096, dtype=np.uint16)
        bits = ((values[None, :] >> np.arange(12, dtype=np.uint16)[:, None]) & 1).astype(
            np.bool_
        )
        expected = np.array([self.field.invert(int(value)) for value in values], dtype=np.uint16)

        simulator = km.Simulator(batch_size=4096, seed=12345)
        simulator.write_across_shots(self.x, bits)
        simulator.do(self.circuit)

        got_x_bits = simulator.read_across_shots(self.x)
        got_copy_bits = simulator.read_across_shots(self.copy)
        weights = (1 << np.arange(12, dtype=np.uint16))[:, None]
        got_x = (got_x_bits.astype(np.uint16) * weights).sum(axis=0)
        got_inverse = (got_copy_bits.astype(np.uint16) * weights).sum(axis=0)

        self.assertTrue(np.array_equal(got_x, values), "input x changed")
        self.assertTrue(np.array_equal(got_inverse, expected), "inverse output is wrong")
        workspace = km.array(list(self.handle._qubits))
        self.assertFalse(simulator.read_across_shots(workspace).any(), "workspace is not clean")
        self.assertFalse(
            simulator.read_phase_flipped_across_shots().any(),
            "measurement uncomputation left phase garbage",
        )


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseInPlaceTests(GF4096InverseTests):
    """Destructive-input variant: x is rewritten in place, restored on deletion (-12 Q)."""

    IN_PLACE = True
    EXTRA = "PEAK_EXTRA_QUBITS_IN_PLACE"

    def test_saves_twelve_qubits(self) -> None:
        self.assertEqual(self.gi.PEAK_EXTRA_QUBITS - self.gi.PEAK_EXTRA_QUBITS_IN_PLACE, 12)


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseKaratsubaTests(GF4096InverseTests):
    """The previous 75-AND inverse (round 2 / round 3a), out of place."""

    GF64 = "karatsuba"


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseKaratsubaInPlaceTests(GF4096InverseTests):
    IN_PLACE = True
    EXTRA = "PEAK_EXTRA_QUBITS_IN_PLACE"
    GF64 = "karatsuba"


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseStreamedTests(GF4096InverseTests):
    """B4: streamed semantic nodes, out of place (42 held qubits)."""

    STREAMED = True


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseStreamedInPlaceTests(GF4096InverseTests):
    IN_PLACE = True
    EXTRA = "PEAK_EXTRA_QUBITS_IN_PLACE"
    STREAMED = True


class Rank15Model(unittest.TestCase):
    """Pure-Python checks of the rank-15 GF(64) formula (no kickmix needed)."""

    def test_formula_all_pairs(self):
        from vqcc import gf4096_inverse as gi

        self.assertEqual(len(gi._F64_RANK15), 15)
        for a in range(64):
            for b in range(64):
                z = 0
                for fx, fy, out in gi._F64_RANK15:
                    if ((fx & a).bit_count() & (fy & b).bit_count()) & 1:
                        z ^= out
                self.assertEqual(z, gi._gf64_mul_int(a, b), (a, b))

    def test_gf8_triples_all_pairs(self):
        """The six-AND GF(8) product as (form, form, out) triples (streamed nodes)."""
        from vqcc import gf4096_inverse as gi

        for a in range(8):
            for b in range(8):
                z = 0
                for fx, fy, out in gi._F8_TRIPLES:
                    if ((fx & a).bit_count() & (fy & b).bit_count()) & 1:
                        z ^= out
                self.assertEqual(z, gi._gf8_mul_int(a, b), (a, b))
            z = gi._apply_rows_int(a, gi._F8_INV_LINEAR_ROWS)
            for l, r, out in gi._F8_INV_TERMS:
                if (a & l) and (a & r):
                    z ^= out
            self.assertEqual(z, next((y for y in range(1, 8) if gi._gf8_mul_int(a, y) == 1), 0), a)

    def test_costs(self):
        from vqcc import gf4096_inverse as gi

        self.assertEqual(gi.inverse_cost("rank15", True, False), (66, 66))
        self.assertEqual(gi.inverse_cost("rank15", False, False), (66, 78))
        self.assertEqual(gi.inverse_cost("rank15", True, True), (69, 69))
        self.assertEqual(gi.inverse_cost("karatsuba", True, True), (78, 78))
        self.assertEqual(gi.inverse_cost("karatsuba", False, False), (75, 87))
        self.assertEqual(gi.inverse_cost("rank15", True, True, streamed=True), (69, 33))
        self.assertEqual(gi.inverse_cost("rank15", False, False, streamed=True), (66, 42))
        with self.assertRaises(ValueError):
            gi.inverse_cost("karatsuba", True, False, streamed=True)


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseReadableAndMaskedTests(unittest.TestCase):
    """``readable=True`` (x back in the polynomial basis while the handle lives) and
    ``mask=flag`` (y = flag ? 1/x : 0), over all 4096 inputs x flag in {0, 1}, for both GF(64)
    variants."""

    GF64 = "rank15"
    STREAMED = False

    def _run(self, readable: bool, masked: bool):
        from vqcc import gf4096_inverse as gi

        field = km.GF2Field(12)
        b = km.CircuitBuilder()
        x = b.create_quantum_register(12, "x")
        flag = b.create_quantum_register(1, "flag")
        ycopy = b.create_quantum_register(12, "ycopy")
        xcopy = b.create_quantum_register(12, "xcopy")
        base = b.num_allocated_qubits
        h = gi.init_gf_inverse(b, x, field, in_place=True, readable=readable,
                               mask=flag[0] if masked else None, gf64=self.GF64,
                               streamed=self.STREAMED)
        init_t = b.finish_circuit().operation_statistics().num_toffoli_like
        b.cx(h.y, ycopy)
        b.cx(x, xcopy)  # what x holds while the handle lives
        gi.del_gf_inverse(b, x, h, field)
        circuit = b.finish_circuit()
        self.assertEqual(b.num_allocated_qubits, base)
        tof, extra = gi.inverse_cost(self.GF64, True, masked, self.STREAMED)
        self.assertEqual(circuit.num_qubits - base, extra + (1 if self.STREAMED else 0))
        self.assertEqual(h.extra_qubits, extra)
        self.assertEqual(init_t, tof)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, tof)

        values = np.tile(np.arange(4096, dtype=np.int64), 2)
        flags = np.repeat(np.array([0, 1]), 4096)
        w = np.arange(12)[:, None]
        sim = km.Simulator(batch_size=len(values), seed=9)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(x, ((values[None, :] >> w) & 1).astype(np.bool_))
        sim.write_across_shots(flag, flags[None, :].astype(np.bool_))
        sim.do(circuit)
        weights = (1 << np.arange(12, dtype=np.int64))[:, None]
        rd = lambda r: (sim.read_across_shots(r).astype(np.int64) * weights).sum(axis=0)  # noqa: E731
        inv = np.array([field.invert(int(v)) if v else 0 for v in values])
        expect = np.where(flags == 1, inv, 0) if masked else inv
        self.assertTrue(np.array_equal(rd(x), values), "x not restored")
        self.assertTrue(np.array_equal(sim.read_across_shots(flag)[0], flags.astype(bool)))
        self.assertTrue(np.array_equal(rd(ycopy), expect), "wrong y")
        if readable:
            self.assertTrue(np.array_equal(rd(xcopy), values), "x not readable while live")
        self.assertFalse(sim.read_across_shots(km.array(list(h._qubits))).any(), "dirty workspace")
        self.assertFalse(sim.read_phase_flipped_across_shots().any(), "phase garbage")
        text = str(circuit)
        self.assertIsNone(re.search(r"(?m)^M(?: |$)", text))

    def test_readable(self):
        self._run(readable=True, masked=False)

    def test_masked_in_place(self):
        self._run(readable=False, masked=True)

    def test_masked_readable(self):
        self._run(readable=True, masked=True)

    def test_argument_checks(self):
        from vqcc import gf4096_inverse as gi

        field = km.GF2Field(12)
        b = km.CircuitBuilder()
        x = b.create_quantum_register(12, "x")
        with self.assertRaises(ValueError):
            gi.init_gf_inverse(b, x, field, in_place=False, readable=True)
        with self.assertRaises(ValueError):
            gi.init_gf_inverse(b, x, field, in_place=True, mask=x[3])
        with self.assertRaises(ValueError):
            gi.init_gf_inverse(b, x, field, in_place=True, gf64="bogus")


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseReadableAndMaskedKaratsubaTests(GF4096InverseReadableAndMaskedTests):
    GF64 = "karatsuba"


@unittest.skipIf(km is None, "kickmix is not installed")
class GF4096InverseReadableAndMaskedStreamedTests(GF4096InverseReadableAndMaskedTests):
    STREAMED = True


@unittest.skipIf(km is None, "kickmix is not installed")
class XorGFInverseTests(unittest.TestCase):
    """dqi round 6 ``xor_gf_inverse``: target ^= 1/x (masked), x restored, every input x every
    target pattern; fused (19 / 22 extra qubits, 66 / 69 Toffoli) and lean (16, 72 / 78)."""

    def _run(self, masked: bool, lean: bool):
        from vqcc import gf4096_inverse as gi

        field = km.GF2Field(12)
        b = km.CircuitBuilder()
        x = b.create_quantum_register(12, "x")
        flag = b.create_quantum_register(1, "flag")
        tgt = b.create_quantum_register(12, "t")
        base = b.num_allocated_qubits
        gi.xor_gf_inverse(b, x, tgt, field, mask=flag[0] if masked else None, lean=lean)
        circuit = b.finish_circuit()
        self.assertEqual(b.num_allocated_qubits, base)
        extra = gi.LEAN_EXTRA_QUBITS if lean else (
            gi.FUSED_EXTRA_QUBITS + 1 + (gi.MASK_EXTRA if masked else 0))
        self.assertEqual(circuit.num_qubits - base, extra)
        tof = (78 if masked else 72) if lean else (69 if masked else 66)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, tof)

        values = np.tile(np.arange(4096, dtype=np.int64), 2)
        flags = np.repeat(np.array([0, 1]), 4096)
        rng = np.random.default_rng(5)
        tv = rng.integers(0, 4096, size=len(values))
        w = np.arange(12)[:, None]
        sim = km.Simulator(batch_size=len(values), seed=9)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(x, ((values[None, :] >> w) & 1).astype(np.bool_))
        sim.write_across_shots(flag, flags[None, :].astype(np.bool_))
        sim.write_across_shots(tgt, ((tv[None, :] >> w) & 1).astype(np.bool_))
        sim.do(circuit)
        weights = (1 << np.arange(12, dtype=np.int64))[:, None]
        rd = lambda r: (sim.read_across_shots(r).astype(np.int64) * weights).sum(axis=0)  # noqa: E731
        inv = np.array([field.invert(int(v)) if v else 0 for v in values])
        expect = tv ^ (np.where(flags == 1, inv, 0) if masked else inv)
        self.assertTrue(np.array_equal(rd(x), values), "x not restored")
        self.assertTrue(np.array_equal(rd(tgt), expect), "wrong target")
        self.assertFalse(sim.read_phase_flipped_across_shots().any(), "phase garbage")
        self.assertIsNone(re.search(r"(?m)^M(?: |$)", str(circuit)))

    def test_fused(self):
        self._run(masked=False, lean=False)

    def test_fused_masked(self):
        self._run(masked=True, lean=False)

    def test_lean(self):
        self._run(masked=False, lean=True)

    def test_lean_masked(self):
        self._run(masked=True, lean=True)

    def test_argument_checks(self):
        from vqcc import gf4096_inverse as gi

        field = km.GF2Field(12)
        b = km.CircuitBuilder()
        x = b.create_quantum_register(12, "x")
        t = b.create_quantum_register(12, "t")
        with self.assertRaises(ValueError):
            gi.xor_gf_inverse(b, x, x, field)
        with self.assertRaises(ValueError):
            gi.xor_gf_inverse(b, x, t, field, mask=t[0])
        with self.assertRaises(ValueError):
            gi.xor_gf_inverse(b, x, t, field, mask=x[2])


if __name__ == "__main__":
    unittest.main()
