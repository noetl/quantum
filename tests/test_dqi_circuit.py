"""Small-instance simulation of the original dqi decoder circuit (kickmix required)."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

from vqcc.dqi_decoder_model import Field, Params, random_error, syndromes

if km is not None:
    from vqcc.dqi_circuit import DqiParams, build_dqi_circuit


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
    def check(self, m, n, degree, shots, inverse="kickmix", seed=0):
        p = Params(m=m, n=n, degree=degree)
        f = Field(p)
        circuit = build_dqi_circuit(DqiParams(m=m, n=n, degree=degree, inverse=inverse))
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

    def test_registers_small(self):
        circuit = build_dqi_circuit(DqiParams(m=15, n=6, degree=4, inverse="kickmix"))
        self.assertEqual(set(circuit.register_data),
                         {f"S{i}" for i in range(6)} | {f"E{j}" for j in range(15)})


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(km is None, "kickmix not installed")
class FullInstanceSchema(unittest.TestCase):
    def test_register_schema_and_forward_cost(self):
        circuit = build_dqi_circuit(DqiParams(), stop_after="bm_forward")
        regs = circuit.register_data
        self.assertEqual(set(regs), {f"S{i}" for i in range(70)} | {f"E{j}" for j in range(4095)})
        for name, reg in regs.items():
            self.assertEqual(len(reg), 12)
            self.assertTrue(all(isinstance(x, km.q if name[0] == "S" else km.b) for x in reg))
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 275584)
        self.assertNotIn("Z_POW", str(circuit.operation_statistics()))
