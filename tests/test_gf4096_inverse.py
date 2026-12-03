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

    @classmethod
    def setUpClass(cls) -> None:
        from vqcc import gf4096_inverse as gi

        cls.gi = gi
        cls.field = km.GF2Field(12)

        builder = km.CircuitBuilder()
        cls.x = builder.create_quantum_register(12, "x")
        cls.copy = builder.create_quantum_register(12, "inverse_copy")
        baseline = builder.num_allocated_qubits

        cls.handle = gi.init_gf_inverse(builder, cls.x, cls.field, in_place=cls.IN_PLACE)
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
        self.assertEqual(init_toffoli, gi.INVERSE_TOFFOLI)
        self.assertEqual(total_toffoli, gi.INVERSE_TOFFOLI)
        self.assertEqual(total_toffoli - init_toffoli, 0)
        extra = getattr(gi, self.EXTRA)
        self.assertEqual(self.peak_extra, extra)
        self.assertEqual(self.handle.extra_qubits, extra)
        self.assertEqual(self.allocated_after_del, 24)  # x and inverse_copy only

        before_lines = str(self.before_del_circuit).splitlines()
        full_lines = str(self.circuit).splitlines()
        self.assertEqual(full_lines[: len(before_lines)], before_lines)
        deletion = "\n".join(full_lines[len(before_lines) :])
        self.assertEqual(len(re.findall(r"(?m)^HMR ", deletion)), gi.INVERSE_TOFFOLI)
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


if __name__ == "__main__":
    unittest.main()
