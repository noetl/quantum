"""The dfthcsos loader on an exact basis-state + phase simulator (no kickmix needed).

Every gate the loader emits is a basis permutation (X, CNOT, CCX, AND-init), a diagonal phase
(Z, CZ, CCZ, conditioned on classical bits) or ``HMR``.  On a computational basis input each
shot therefore stays one basis state with a +-1 sign, and ``HMR`` on a qubit holding ``v`` gives
a uniformly random outcome ``m``, the sign ``(-1)^(m v)`` and the qubit reset to ``|0>``.  This
simulator plugs into the emitter interface ``_walk`` uses, so it checks the real gate sequence
of forced and planned loaders exactly (XOR result, clean workspace, no phase, selection never
touched by a measurement) and the expected Toffoli count of ``_CountEmit``.  It does not model
kickmix's own gate semantics; ``test_dfthcsos_qrom`` covers those when kickmix is installed.
"""

from __future__ import annotations

import unittest

import numpy as np

from vqcc import dfthcsos_qrom as q


class BasisSim:
    """Vectorised over shots: one basis state, one sign bit and one Toffoli tally per shot."""

    counting = False  # emit the full Clifford fan-out

    def __init__(self, shots: int, rng, protected=()) -> None:
        self.n = shots
        self.rng = rng
        self.v: dict = {}  # qubit -> bool[shots]
        self.bits: dict = {}  # classical bit -> bool[shots]
        self.phase = np.zeros(shots, dtype=bool)
        self.toff = np.zeros(shots, dtype=np.int64)
        self.cond: list = []
        self.protected = set(protected)  # never measured (selection)
        self.free_ids: list = []
        self.next_id = 0
        self.next_bit = 0
        self.alive = 0
        self.peak = 0

    # -- helpers ---------------------------------------------------------------------------
    def active(self):
        a = np.ones(self.n, dtype=bool)
        for b in self.cond:
            a &= self.bits[b]
        return a

    def _tally(self, act) -> None:
        self.toff += act

    # -- qubits ----------------------------------------------------------------------------
    def alloc(self):
        if self.free_ids:  # reuse freed ids, as a real allocator does
            qid = ("a", self.free_ids.pop())
        else:
            qid = ("a", self.next_id)
            self.next_id += 1
        self.v[qid] = np.zeros(self.n, dtype=bool)
        self.alive += 1
        self.peak = max(self.peak, self.alive)
        return qid

    def free(self, qb) -> None:
        assert not self.v[qb].any(), f"ancilla {qb} freed dirty"
        del self.v[qb]
        self.free_ids.append(qb[1])
        self.alive -= 1

    def x(self, qb) -> None:
        self.v[qb] ^= self.active()

    def cx(self, c, t) -> None:
        self.v[t] ^= self.active() & self.v[c]

    def cz(self, a, b) -> None:
        self.phase ^= self.active() & self.v[a] & self.v[b]

    def ccz(self, a, b, c) -> None:
        act = self.active()
        self.phase ^= act & self.v[a] & self.v[b] & self.v[c]
        self._tally(act)

    def ccx(self, a, b, t) -> None:
        act = self.active()
        self.v[t] ^= act & self.v[a] & self.v[b]
        self._tally(act)

    def and_init(self, a, b, t) -> None:
        act = self.active()
        assert not (act & self.v[t]).any(), "AND-init target not clean"
        self.v[t] = np.where(act, self.v[a] & self.v[b], self.v[t])
        self._tally(act)

    def z(self, qb) -> None:
        self.phase ^= self.active() & self.v[qb]

    def hmr(self, qb):
        assert qb not in self.protected, f"measured protected qubit {qb}"
        act = self.active()
        m = self.rng.integers(0, 2, self.n).astype(bool) & act
        self.phase ^= m & self.v[qb]
        self.v[qb] = np.where(act, False, self.v[qb])
        bit = ("m", self.next_bit)
        self.next_bit += 1
        self.bits[bit] = m
        return bit

    # -- classical bits --------------------------------------------------------------------
    def new_bit(self):
        bit = ("m", self.next_bit)
        self.next_bit += 1
        self.bits[bit] = np.zeros(self.n, dtype=bool)
        return bit

    def free_bit(self, bit) -> None:
        del self.bits[bit]

    def bit_zero(self, bit) -> None:
        self.bits[bit] = np.where(self.active(), False, self.bits[bit])

    def bit_xor(self, src, dst) -> None:
        self.bits[dst] = self.bits[dst] ^ (self.active() & self.bits[src])

    def push(self, bit) -> None:
        self.cond.append(bit)

    def pop(self) -> None:
        self.cond.pop()

    def neg_if(self, bit) -> None:
        self.phase ^= self.active() & self.bits[bit]


def run_basis(table, brot, n, kept, budget=None, diff=None, reps=4, seed=0):
    """Simulate the loader on every address ``reps`` times; returns (toffolis[shots], peak).

    Asserts the XOR result, clean workspace, no phase and an unchanged selection register.
    """

    table = np.asarray(table, dtype=np.int64)
    rng = np.random.default_rng(seed)
    num_addresses, j_count = table.shape
    vals = q.pack_rows(table, brot)
    addr = np.tile(np.arange(num_addresses, dtype=np.int64), reps)
    shots = len(addr)
    sel = [("s", i) for i in range(n)]
    targets = [("t", i) for i in range(j_count * brot)]
    em = BasisSim(shots, rng, protected=sel)
    for i, s in enumerate(sel):
        em.v[s] = ((addr >> i) & 1).astype(bool)
    z = rng.integers(0, 1 << brot, size=(shots, j_count), dtype=np.int64)
    zpack = np.zeros(shots, dtype=object)
    for j in range(j_count):
        zpack = zpack + (z[:, j].astype(object) << (j * brot))
    for i, t in enumerate(targets):
        em.v[t] = np.array([(int(w) >> i) & 1 for w in zpack], dtype=bool)
    sel_before = {s: em.v[s].copy() for s in sel}
    q._walk(em, vals, num_addresses, n, sel, targets, kept, budget, diff)
    assert not em.cond, "condition stack not empty"
    assert em.alive == 0, "ancillas left allocated"
    assert not em.phase.any(), "phase kickback"
    for s in sel:
        assert np.array_equal(em.v[s], sel_before[s]), "selection changed"
    out = np.zeros(shots, dtype=object)
    for i, t in enumerate(targets):
        out = out + (em.v[t].astype(object) << i)
    expect = [int(zp) ^ vals[a] for zp, a in zip(zpack, addr)]
    assert list(out) == expect, "wrong XOR"
    return em.toff, em.peak


def random_case_table(rng, rows, j, brot):
    kind = rng.integers(0, 4)
    if kind == 0:  # random
        return rng.integers(0, 1 << brot, size=(rows, j), dtype=np.int64)
    if kind == 1:  # repeating block
        block = rng.integers(0, 1 << brot, size=(int(rng.integers(1, 5)), j), dtype=np.int64)
        return np.tile(block, (rows // len(block) + 1, 1))[:rows]
    if kind == 2:  # sparse
        t = rng.integers(0, 1 << brot, size=(rows, j), dtype=np.int64)
        return t * (rng.random((rows, 1)) < 0.2)
    return rng.integers(0, 2, size=(rows, j), dtype=np.int64)  # 0/1


class BasisSimLoaderTests(unittest.TestCase):
    def check(self, table, brot, n, kept, budget=None, diff=None, reps=4, seed=0):
        vals = q.pack_rows(table, brot)
        toffoli, anc = q.count_loader(vals, len(vals), n, kept, budget, diff)
        toff, peak = run_basis(table, brot, n, kept, budget, diff, reps, seed)
        mean = toff.mean()
        se = toff.std() / np.sqrt(len(toff))
        tol = 6 * max(se, 0.5 * np.sqrt(max(toffoli, 1.0) / len(toff))) + 1e-9
        self.assertLessEqual(abs(mean - toffoli), tol, f"simulated {mean} vs model {toffoli}")
        self.assertEqual(peak, anc)
        return toffoli, anc

    def test_random_forced_plans(self):
        rng = np.random.default_rng(2024)
        cases = 0
        for n in range(1, 8):
            for _ in range(40):
                choices = sorted({1, 2, 2 ** (n - 1) + 1 if n > 1 else 1, 2 ** n,
                                  int(rng.integers(1, 2 ** n + 1))})
                rows = int(rng.choice(choices))
                brot = int(rng.integers(1, 5))
                table = random_case_table(rng, rows, int(rng.integers(1, 3)), brot)
                kept = tuple(lv for lv in range(1, n + 1) if rng.random() < 0.5)
                diff = (None if rng.random() < 0.3 else
                        tuple(lv for lv in range(0, n + 1) if rng.random() < 0.5))
                budget = None if rng.random() < 0.3 else int(rng.integers(0, 6))
                reps = max(2, 256 // rows)
                with self.subTest(n=n, rows=rows, kept=kept, diff=diff, budget=budget):
                    self.check(table, brot, n, kept, budget, diff, reps, seed=cases)
                cases += 1
        self.assertEqual(cases, 280)

    def test_planned_loaders_within_budget(self):
        rng = np.random.default_rng(7)
        for rows, n in ((37, 6), (64, 6), (100, 8), (200, 8)):
            table = random_case_table(rng, rows, 2, 3)
            for max_anc in (None, 4, 3):
                plan = q.plan_loader(table, 3, n, max_anc)
                with self.subTest(rows=rows, n=n, max_anc=max_anc):
                    _, anc = self.check(table, 3, n, plan.kept, plan.budget, plan.diff, 4)
                    self.assertEqual(anc, plan.ancilla)
                    if max_anc is not None:
                        self.assertLessEqual(anc, max_anc)

    def test_extra_selection_bits(self):
        rng = np.random.default_rng(8)
        table = rng.integers(0, 8, size=(10, 2), dtype=np.int64)
        self.assertLess(q.selection_bits(10), 6)
        for kept in ((), (2, 3, 4, 5), (5,)):
            self.check(table, 3, 6, kept, None, None, 8)

    def test_wide_selection_conditioned_mcz_beyond_six_controls(self):
        rng = np.random.default_rng(9)
        table = rng.integers(0, 4, size=(1 << 10, 1), dtype=np.int64)
        self.check(table, 2, 10, (8, 9), None, (), 1)

    def test_extend_and_shrink_transitions(self):
        # gapped holder levels with every split in XOR-difference form: the walker moves a
        # lingering holder by *extend* (AND(holder, literal) into a fresh qubit, then the old
        # holder is cleared) and *shrink* (a fresh AND of the smaller set, then the old holder is
        # cleared by a free CZ), as far as the walk budget leaves room for the extra qubits
        rng = np.random.default_rng(11)
        used = {"_extend": 0, "_shrink": 0}
        originals = {k: getattr(q._Walker, k) for k in used}

        def spy(name):
            def wrapped(walker, *args):
                used[name] += 1
                return originals[name](walker, *args)
            return wrapped

        for k in used:
            setattr(q._Walker, k, spy(k))
        n = 9
        all_diff = tuple(range(1, n))
        cases = 0
        try:
            for rows in (512, 511, 385, 257, 130):
                table = random_case_table(rng, rows, 2, 3) if rows < 300 else \
                    rng.integers(0, 8, size=(rows, 2), dtype=np.int64)
                for kept in ((3, 5, 7, 8), (2, 4, 6, 8), (4, 7, 8), (1, 3, 6, 8), (5, 7)):
                    for budget in (4, 5, 6, 7, None):
                        diff = all_diff if (cases % 3) else None
                        with self.subTest(rows=rows, kept=kept, budget=budget, diff=diff):
                            self.check(table, 3, n, kept, budget, diff, reps=2, seed=cases)
                        cases += 1
        finally:
            for k, f in originals.items():
                setattr(q._Walker, k, f)
        self.assertGreater(used["_extend"], 0)
        self.assertGreater(used["_shrink"], 0)

    def test_planned_low_budgets_fit_and_use_transitions(self):
        # planned loaders at budgets 4 .. 7 (edge lengths included) never exceed the budget
        rng = np.random.default_rng(12)
        for rows in (512, 509, 257, 300):
            table = rng.integers(0, 16, size=(rows, 2), dtype=np.int64)
            free = q.plan_loader(table, 4, 9, None).toffoli
            for max_anc in (7, 6, 5, 4):
                plan = q.plan_loader(table, 4, 9, max_anc)
                with self.subTest(rows=rows, max_anc=max_anc):
                    _, anc = self.check(table, 4, 9, plan.kept, plan.budget, plan.diff, 2)
                    self.assertEqual(anc, plan.ancilla)
                    self.assertLessEqual(anc, max_anc)
                    self.assertGreaterEqual(plan.toffoli, free - 1e-9)

    def test_plan_loader_is_deterministic(self):
        rng = np.random.default_rng(10)
        table = rng.integers(0, 1 << 4, size=(300, 3), dtype=np.int64)
        for max_anc in (None, 6, 5):
            first = q.plan_loader(table, 4, 9, max_anc)
            again = q.plan_loader(table.copy(), 4, 9, max_anc)
            self.assertEqual(first, again)


if __name__ == "__main__":
    unittest.main()
