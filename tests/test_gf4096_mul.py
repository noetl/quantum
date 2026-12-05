"""Tests for the own 42-AND GF(2^12) multiplier (``vqcc/gf4096_mul.py``)."""

from __future__ import annotations

import re
import unittest

import numpy as np

try:
    import kickmix as km
except ImportError:  # pragma: no cover - kickmix is available on MS-A2
    km = None

if km is not None:
    from vqcc import gf4096_mul as gm


def _bits(values, width):
    v = np.asarray(values, dtype=np.int64)
    return ((v[None, :] >> np.arange(width)[:, None]) & 1).astype(np.bool_)


def _ints(bits):
    width = bits.shape[0]
    return (bits.astype(np.int64) * (1 << np.arange(width))[:, None]).sum(axis=0)


def _parity(v: int) -> int:
    return bin(v).count("1") & 1


@unittest.skipIf(km is None, "kickmix is not installed")
class Mul42Table(unittest.TestCase):
    def test_bilinear_identity_on_all_basis_pairs(self):
        """Both sides are bilinear, so the 144 basis pairs prove x*y for all 2^24 pairs."""
        self.assertEqual(len(gm.MUL42_TRIPLES), 42)
        for i in range(12):
            for j in range(12):
                x, y = 1 << i, 1 << j
                v = 0
                for fx, fy, out in gm.MUL42_TRIPLES:
                    if _parity(fx & x) & _parity(fy & y):
                        v ^= out
                self.assertEqual(v, gm.poly_mul_int(x, y, 12, 4179), (i, j))

    def test_table_matches_kickmix_field_on_random_pairs(self):
        field = km.GF2Field(12)
        rng = np.random.default_rng(5)
        for x, y in rng.integers(0, 4096, size=(500, 2)):
            v = 0
            for fx, fy, out in gm.MUL42_TRIPLES:
                if _parity(fx & int(x)) & _parity(fy & int(y)):
                    v ^= out
            self.assertEqual(v, field.mul(int(x), int(y)))

    def test_derivation_is_reproducible(self):
        """Re-derive the 42 triples from the stated construction (GF(8)[z]/(z^4+z^3+1),
        7 evaluation points, Karatsuba forms) and compare with the constants."""

        def m(a, b, mod, deg):
            r = 0
            while b:
                if b & 1:
                    r ^= a
                b >>= 1
                a <<= 1
                if (a >> deg) & 1:
                    a ^= mod
            return r

        m8 = lambda a, b: m(a, b, 0b1011, 3)  # noqa: E731
        inv8 = lambda a: next(z for z in range(1, 8) if m8(a, z) == 1)  # noqa: E731
        Q = [1, 0, 0, 1, 1]  # z^4 + z^3 + 1

        def pmul(A, B):
            C = [0] * (len(A) + len(B) - 1)
            for i, a in enumerate(A):
                for j, b in enumerate(B):
                    C[i + j] ^= m8(a, b)
            return C

        def pmod(A):
            A = list(A)
            for i in range(len(A) - 1, 3, -1):
                c = A[i]
                if c:
                    for j in range(5):
                        A[i - 4 + j] ^= m8(c, Q[j])
            return (A + [0] * 4)[:4]

        def kmul(A, B):
            return pmod(pmul(A, B))

        theta = [0, 3, 0, 5]
        powers = [[1, 0, 0, 0]]
        for _ in range(12):
            powers.append(kmul(powers[-1], theta))
        root = [0, 0, 0, 0]
        for e in (12, 6, 4, 1, 0):
            root = [a ^ b for a, b in zip(root, powers[e])]
        self.assertEqual(root, [0, 0, 0, 0], "theta is not a root of the kickmix modulus")

        def phi(x):
            acc = [0, 0, 0, 0]
            for i in range(12):
                if (x >> i) & 1:
                    acc = [a ^ b for a, b in zip(acc, powers[i])]
            return acc

        table = {tuple(phi(x)): x for x in range(4096)}
        self.assertEqual(len(table), 4096)
        pw = lambda a, e: 1 if e == 0 else m8(pw(a, e - 1), a)  # noqa: E731
        pts = [0, 1, 2, 3, 4, 5, "inf"]

        def ev(A, p):
            if p == "inf":
                return A[3]
            v = 0
            for i, c in enumerate(A):
                v ^= m8(c, pw(p, i))
            return v

        def interp(vals):
            d6 = vals["inf"]
            E = [0] * 6
            for p in range(6):
                ep = vals[p] ^ m8(d6, pw(p, 6))
                num, den = [1], 1
                for q in range(6):
                    if q != p:
                        num = pmul(num, [q, 1])
                        den = m8(den, p ^ q)
                f = m8(ep, inv8(den))
                E = [a ^ m8(f, c) for a, c in zip(E, num)]
            return pmod(E + [d6])

        forms = [0b001, 0b010, 0b100, 0b011, 0b101, 0b110]
        contrib = [7, 5, 1, 2, 4, 3]  # GF(8) Karatsuba: a*b = XOR_k <F_k,a><F_k,b> contrib_k
        for a in range(8):
            for b in range(8):
                v = 0
                for f, e in zip(forms, contrib):
                    if _parity(f & a) & _parity(f & b):
                        v ^= e
                self.assertEqual(v, m8(a, b))
        derived = []
        for p in pts:
            for f, e in zip(forms, contrib):
                vals = {q: 0 for q in pts}
                vals[p] = e
                out = table[tuple(interp(vals))]
                fx = 0
                for bit in range(3):
                    if (f >> bit) & 1:
                        for i in range(12):
                            if (ev(phi(1 << i), p) >> bit) & 1:
                                fx ^= 1 << i
                derived.append((fx, fx, out))
        self.assertEqual(tuple(derived), gm.MUL42_TRIPLES)

    def test_schedule_is_consistent(self):
        forms = tuple(t[0] for t in gm.MUL42_TRIPLES)
        steps, restore = gm.operand_schedule(forms, 12)
        rows = [1 << i for i in range(12)]
        for (cx, q), form in zip(steps, forms):
            for c, t in cx:
                rows[t] ^= rows[c]
            self.assertEqual(rows[q], form)
        for c, t in restore:
            rows[t] ^= rows[c]
        self.assertEqual(rows, [1 << i for i in range(12)])


@unittest.skipIf(km is None, "kickmix is not installed")
class Mul42Circuit(unittest.TestCase):
    @staticmethod
    def _build(degree, use_kickmix=False, ancilla=False):
        field = km.GF2Field(degree)
        b = km.CircuitBuilder()
        x = b.create_quantum_register(degree, "x")
        y = b.create_quantum_register(degree, "y")
        t = b.create_quantum_register(degree, "t")
        anc = b.create_quantum_register(1, "a") if ancilla else None
        base = b.num_allocated_qubits
        if use_kickmix:
            b.ixor_gf2_mul(x, y, target=t, field=field)
        else:
            gm.ixor_mul42(b, x, y, t, field=field, ancillas=anc)
        circuit = b.finish_circuit()
        self_check = b.num_allocated_qubits - base
        assert self_check == 0, "multiplier leaked qubits"
        return circuit, (x, y, t, anc), circuit.num_qubits - base

    def _run(self, circuit, regs, xs, ys, ts, degree):
        x, y, t, anc = regs
        sim = km.Simulator(batch_size=len(xs), seed=3)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(x, _bits(xs, degree))
        sim.write_across_shots(y, _bits(ys, degree))
        sim.write_across_shots(t, _bits(ts, degree))
        sim.do(circuit)
        out = [_ints(sim.read_across_shots(r)) for r in (x, y, t)]
        clean = not sim.read_across_shots(anc).any() if anc is not None else True
        return out, sim.read_phase_flipped_across_shots(), clean, sim

    def test_random_pairs_match_kickmix_multiplier(self):
        rng = np.random.default_rng(11)
        n = 20000
        xs, ys, ts = (rng.integers(0, 4096, size=n) for _ in range(3))
        ours = self._build(12, ancilla=True)
        ref = self._build(12, use_kickmix=True)
        (ox, oy, ot), phase, clean, _ = self._run(*ours[:2], xs, ys, ts, 12)
        (rx, ry, rt), rphase, _, _ = self._run(*ref[:2], xs, ys, ts, 12)
        self.assertTrue(np.array_equal(ox, xs) and np.array_equal(oy, ys), "operands changed")
        self.assertTrue(np.array_equal(ot, rt), "differs from kickmix ixor_gf2_mul")
        field = km.GF2Field(12)
        self.assertTrue(all(int(o) == int(t0) ^ field.mul(int(a), int(b0))
                            for o, t0, a, b0 in zip(ot[:500], ts, xs, ys)))
        self.assertTrue(clean, "AND ancilla not |0>")
        self.assertFalse(phase.any(), "phase garbage")
        self.assertFalse(rphase.any())

    def test_all_x_for_structured_y(self):
        """Every x against y in {0, 1, alpha, 2^11, 4095, random}: exhaustive in x."""
        ys_list = [0, 1, 2, 1 << 11, 4095, 1234, 3001]
        xs = np.tile(np.arange(4096), len(ys_list))
        ys = np.repeat(ys_list, 4096)
        ts = np.zeros_like(xs)
        circuit, regs, _ = self._build(12)
        (ox, oy, ot), phase, _, _ = self._run(circuit, regs, xs, ys, ts, 12)
        field = km.GF2Field(12)
        expect = np.array([field.mul(int(a), int(b)) for a, b in zip(xs, ys)])
        self.assertTrue(np.array_equal(ot, expect))
        self.assertTrue(np.array_equal(ox, xs) and np.array_equal(oy, ys))
        self.assertFalse(phase.any())

    def test_cost_and_structure(self):
        circuit, _, peak = self._build(12)
        stats = circuit.operation_statistics()
        self.assertEqual(stats.num_toffoli_like, gm.MUL42_TOFFOLI)
        self.assertEqual(peak, 1)  # one fresh AND ancilla, freed afterwards
        text = str(circuit)
        names = {line.split()[0] for line in text.splitlines() if line.strip()}
        self.assertLessEqual(names, {"CX", "CCX", "R", "HMR", "CZ", "REGISTER", "APPEND_TO_REGISTER"}, names)
        self.assertEqual(len(re.findall(r"(?m)^CCX ", text)), 42)
        self.assertEqual(len(re.findall(r"(?m)^HMR ", text)), 42)
        self.assertIsNone(re.search(r"(?m)^M(?: |$)", text))
        # every HMR hits the ancilla, never x / y / t
        _, (x, y, t, _), _ = self._build(12)
        data = {str(q) for r in (x, y, t) for q in r}
        for line in text.splitlines():
            if line.startswith("HMR "):
                self.assertNotIn(line.split()[1], data)
        self.assertEqual(len(re.findall(r"(?m)^CX ", text)), gm.cnot_count(km.GF2Field(12)))

    def test_with_caller_ancilla_uses_no_new_qubit(self):
        _, _, peak = self._build(12, ancilla=True)
        self.assertEqual(peak, 0)

    def test_distinct_registers_required(self):
        b = km.CircuitBuilder()
        x = b.create_quantum_register(12, "x")
        t = b.create_quantum_register(12, "t")
        with self.assertRaises(ValueError):
            gm.ixor_mul42(b, x, x, t)
        with self.assertRaises(ValueError):
            gm.ixor_mul42(b, x, t, t)
        y = b.create_quantum_register(12, "y")
        with self.assertRaises(ValueError):
            gm.ixor_mul42(b, x, y, t, ancillas=[x[0]])

    def test_schoolbook_small_field_exhaustive(self):
        for degree in (4, 5):
            n = 1 << degree
            xs = np.repeat(np.arange(n), n)
            ys = np.tile(np.arange(n), n)
            ts = (xs * 7 + ys) % n
            circuit, regs, _ = self._build(degree)
            self.assertEqual(circuit.operation_statistics().num_toffoli_like, degree * degree)
            (ox, oy, ot), phase, _, _ = self._run(circuit, regs, xs, ys, ts, degree)
            field = km.GF2Field(degree)
            expect = np.array([int(t0) ^ field.mul(int(a), int(b0))
                               for a, b0, t0 in zip(xs, ys, ts)])
            self.assertTrue(np.array_equal(ot, expect), degree)
            self.assertFalse(phase.any())


@unittest.skipIf(km is None, "kickmix not installed")
class CMul63Circuit(unittest.TestCase):
    """dqi round 6 ``ixor_cmul63``: target ^= ctrl * x * y, 63 Toffoli, 4 extra qubits."""

    def test_groups(self):
        groups = gm.ctrl_groups(gm.MUL42_TRIPLES)
        self.assertEqual([len(b) for b, _ in groups], [3] * 7)
        self.assertEqual(sum(len(t) for _, t in groups), 42)

    def test_random_against_field(self):
        field = km.GF2Field(12)
        b = km.CircuitBuilder()
        x = b.create_quantum_register(12, "x")
        y = b.create_quantum_register(12, "y")
        t = b.create_quantum_register(12, "t")
        c = b.create_quantum_register(1, "c")
        base = b.num_allocated_qubits
        gm.ixor_cmul63(b, c[0], x, y, t, field=field)
        circuit = b.finish_circuit()
        self.assertEqual(b.num_allocated_qubits, base)
        self.assertEqual(circuit.num_qubits - base, 4)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, gm.CMUL63_TOFFOLI)
        rng = np.random.default_rng(21)
        n = 20000
        xs, ys, ts = (rng.integers(0, 4096, size=n) for _ in range(3))
        xs[:4096] = np.arange(4096)
        cs = rng.integers(0, 2, size=n)
        sim = km.Simulator(batch_size=n, seed=4)
        sim.use_same_registers_as(circuit)
        for r, v in ((x, xs), (y, ys), (t, ts)):
            sim.write_across_shots(r, _bits(v, 12))
        sim.write_across_shots(c, cs[None, :].astype(np.bool_))
        sim.do(circuit)
        ox, oy, ot = (_ints(sim.read_across_shots(r)) for r in (x, y, t))
        expect = np.array([int(t0) ^ (field.mul(int(a), int(b0)) if cc else 0)
                           for t0, a, b0, cc in zip(ts, xs, ys, cs)])
        self.assertTrue(np.array_equal(ox, xs) and np.array_equal(oy, ys), "operands changed")
        self.assertTrue(np.array_equal(sim.read_across_shots(c)[0], cs.astype(bool)))
        self.assertTrue(np.array_equal(ot, expect))
        self.assertFalse(sim.read_phase_flipped_across_shots().any(), "phase garbage")

    def test_distinct_qubits(self):
        field = km.GF2Field(12)
        b = km.CircuitBuilder()
        x = b.create_quantum_register(12, "x")
        y = b.create_quantum_register(12, "y")
        with self.assertRaises(ValueError):
            gm.ixor_cmul63(b, x[0], x, y, b.create_quantum_register(12, "t"), field=field)


if __name__ == "__main__":
    unittest.main()
