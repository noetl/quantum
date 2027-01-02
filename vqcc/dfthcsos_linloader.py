"""Linear shared-pool ANGLE loader for dfthcsos (de-risk cpl5): delta tables, constructor, emitter.

Original code (written for this repository; no competition sample or third-party code).

A file ``k`` of the ANGLE family is an XOR oracle ``|a>|z> -> |a>|z XOR delta_k[a]>`` with
``delta_0 = batch_0`` and ``delta_k = batch_k XOR batch_{k-1}`` (the word registers hold batch
``k-1`` on entry; :func:`file_bits` uses ``vqcc.dfthcsos_qrom.delta_tables``, the same tables
``tasks/dfthcsos/generate.py`` loads).  Its bits are loaded by an AND circuit of the
``vqcc.dfthcsos_mcsearch`` model, class ``pool``, built by ``linear_construct``:

* ``K`` *pool* gates ``g_i = (u_i . s) AND (v_i . s)`` over the address bits and earlier pool
  gates, each on its own clean ancilla, all kept live until the end;
* *product* gates ``(u . s) AND (v . s)`` over the constant, the address bits and the pool, never
  read by another gate, XOR-ed into every output bit whose form contains them;
* each output bit is the XOR of its products plus a linear form over the constant, address bits
  and pool (CNOT / X onto the target).

Emission (:func:`emit`, emitter interface of ``vqcc.dfthcsos_qrom``):

* an affine form is built **in place** on one of its signals (CNOTs from the others, an ``X``
  for the constant) and undone afterwards.  For two forms ``A``, ``B`` the first one built has a
  pivot outside the other form, so the second form's CNOT sources are never modified signals;
* a pool gate is ``and_init`` onto a fresh ancilla; a product is one ``CCX`` onto one target
  bit, CNOT-conjugated onto its other targets (no ancilla);
* degenerate gates (``u`` and ``v`` with the same linear part, or a constant form) are linear:
  ``(a + x)(b + x) = ab + (a + b + 1) x``.  They are emitted with CNOT / X only and cost no
  Toffoli; :func:`count` reports how many there were;
* the pool is cleared in reverse order by measurement-based uncomputation: ``HMR`` of the gate
  qubit, then ``CZ`` between the two in-place forms conditioned on the outcome (the phase
  ``(-1)^{m u v}`` is removed).  A linear pool gate is cleared with its CNOTs.

Width: ``n + J*brot + K`` (no other ancilla).  Toffolis per pass: the number of non-degenerate
gates.
"""

from __future__ import annotations

import numpy as np

from vqcc import dfthcsos_mcsearch as ms
from vqcc import dfthcsos_qrom as qrom

QUBIT_CAP = 128


# --------------------------------------------------------------------------------------------
# Tables and construction
# --------------------------------------------------------------------------------------------


def file_tables(words, batch_size: int) -> np.ndarray:
    """``(K, L, J)`` word tables the ANGLE files load (deltas, generate.py's column order)."""

    return qrom.delta_tables(words, batch_size)


def file_bits(words, batch_size: int, brot: int) -> list:
    """Per file the ``(L, J*brot)`` bit matrix (column ``j*brot + b`` = bit ``b`` of word ``j``)."""

    return [ms.table_bits(t, brot) for t in file_tables(words, batch_size)]


def pool_width(n: int, batch_size: int, brot: int, cap: int = QUBIT_CAP) -> int:
    return cap - n - batch_size * brot


def construct(F, n: int, K: int, *, tries: int = 6, seed: int = 0, bilinear_d: int = 0):
    """Best of ``tries`` linear shared-pool circuits for the bit table ``F`` (verified exactly)."""

    if bilinear_d < 0:
        raise ValueError("bilinear_d must be >= 0")
    if bilinear_d > ms.MAX_BILINEAR_D:
        raise ValueError(f"bilinear_d must be <= {ms.MAX_BILINEAR_D}")
    F = np.asarray(F, dtype=np.uint8)
    m = F.shape[1]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        c = ms.linear_construct(F, n, "pool", K, K=K, pool_kind="rand", rng=rng,
                                order=rng.permutation(m), bilinear_d=bilinear_d)
        v = ms.verify(c, F)
        if not v["ok"] or v["peak_live"] > K:
            raise AssertionError(f"constructor produced an invalid circuit: {v}")
        if best is None or c.num_ands < best.num_ands:
            best = c
    return best


# --------------------------------------------------------------------------------------------
# Emission
# --------------------------------------------------------------------------------------------


def _split(form):
    """``(const bit, frozenset of non-constant signals)`` of a signal tuple (XOR semantics)."""

    const = 0
    lin = set()
    for s in form:
        if s == 0:
            const ^= 1
        else:
            lin ^= {s}
    return const, frozenset(lin)


def gate_kind(u, v):
    """``("and", (cu, U), (cv, V))`` or ``("lin", c, X)``: the gate is ``c + X`` (linear)."""

    cu, U = _split(u)
    cv, V = _split(v)
    if not U:
        return ("lin", 0, frozenset()) if cu == 0 else ("lin", cv, V)
    if not V:
        return ("lin", 0, frozenset()) if cv == 0 else ("lin", cu, U)
    if U == V:  # (a + x)(b + x) = ab + (a + b + 1) x
        return ("lin", cu & cv, U if (cu ^ cv ^ 1) else frozenset())
    return ("and", (cu, U), (cv, V))


class _Emitter:
    def __init__(self, em, circ, sel, targets) -> None:
        self.em, self.c, self.sel, self.targets = em, circ, sel, targets
        self.n = circ.n
        self.q: dict = {}  # signal index -> qubit (address bits and pool)
        for i in range(self.n):
            self.q[1 + i] = sel[i]
        self.counting = getattr(em, "counting", False)
        self.pool = [i for i, k in enumerate(circ.kinds) if k == "p"]
        self.prods = [i for i, k in enumerate(circ.kinds) if k != "p"]
        if self.pool != list(range(len(self.pool))):
            raise ValueError("pool gates must come first")
        # outputs containing each product, and the linear part of each output
        self.fan: dict = {}
        self.lin_out: list = []
        first_prod = 1 + self.n + len(self.pool)
        for j, o in enumerate(circ.outs):
            lin = []
            for s in o:
                if s >= first_prod:
                    self.fan.setdefault(s - 1 - self.n, []).append(j)
                else:
                    lin.append(s)
            self.lin_out.append(lin)
        self.degenerate = 0

    # -- in-place affine forms ------------------------------------------------------------
    def _build(self, const, lin, avoid=frozenset()):
        """Form ``const + XOR lin`` in place on a pivot (preferably outside ``avoid``)."""

        cand = [s for s in sorted(lin) if s not in avoid] or sorted(lin)
        piv = cand[0]
        others = [s for s in sorted(lin) if s != piv]
        if not self.counting:
            for s in others:
                self.em.cx(self.q[s], self.q[piv])
            if const:
                self.em.x(self.q[piv])
        return piv, others, const

    def _unbuild(self, rec) -> None:
        piv, others, const = rec
        if not self.counting:
            if const:
                self.em.x(self.q[piv])
            for s in reversed(others):
                self.em.cx(self.q[s], self.q[piv])

    def _pair(self, a, b):
        """Build the two forms ``a``, ``b`` = (const, lin) in place: ``(qa, qb, undo)``."""

        (ca, A), (cb, B) = a, b
        if not (A - B):  # A subset of B: build B first (its pivot outside A)
            rb = self._build(cb, B, avoid=A)
            ra = self._build(ca, A, avoid=frozenset((rb[0],)))
            first, second = rb, ra
            qa, qb = ra[0], rb[0]
        else:
            ra = self._build(ca, A, avoid=B)
            rb = self._build(cb, B, avoid=frozenset((ra[0],)))
            first, second = ra, rb
            qa, qb = ra[0], rb[0]
        if qa == qb or first[0] in (set(second[1]) | {second[0]}):
            raise AssertionError("in-place forms share a modified pivot")
        return self.q[qa], self.q[qb], (first, second)

    def _unpair(self, undo) -> None:
        first, second = undo
        self._unbuild(second)
        self._unbuild(first)

    def _lin_into(self, const, lin, dst_qubits) -> None:
        if self.counting:
            return
        for t in dst_qubits:
            for s in sorted(lin):
                self.em.cx(self.q[s], t)
            if const:
                self.em.x(t)

    # -- pool -----------------------------------------------------------------------------
    def build_pool(self) -> None:
        em = self.em
        self.pool_kind = []
        for i in self.pool:
            u, v = self.c.gates[i]
            kind = gate_kind(u, v)
            qb = em.alloc()
            sig = 1 + self.n + i
            if kind[0] == "lin":
                self.degenerate += 1
                self._lin_into(kind[1], kind[2], [qb])
            else:
                qa, qv, undo = self._pair(kind[1], kind[2])
                em.and_init(qa, qv, qb)
                self._unpair(undo)
            self.q[sig] = qb
            self.pool_kind.append(kind)

    def clear_pool(self) -> None:
        em = self.em
        for i in reversed(self.pool):
            sig = 1 + self.n + i
            qb = self.q.pop(sig)
            kind = self.pool_kind[i]
            if kind[0] == "lin":
                self._lin_into(kind[1], kind[2], [qb])
            else:
                bit = em.hmr(qb)
                qa, qv, undo = self._pair(kind[1], kind[2])
                em.push(bit)
                em.cz(qa, qv)
                em.pop()
                self._unpair(undo)
                em.free_bit(bit)
            em.free(qb)

    # -- outputs --------------------------------------------------------------------------
    def outputs(self) -> None:
        for j, lin in enumerate(self.lin_out):
            c, L = _split(lin)
            if c or L:
                self._lin_into(c, L, [self.targets[j]])
        for i in self.prods:
            outs = self.fan.get(i)
            if not outs:
                continue
            u, v = self.c.gates[i]
            kind = gate_kind(u, v)
            tq = [self.targets[j] for j in outs]
            if kind[0] == "lin":
                self.degenerate += 1
                self._lin_into(kind[1], kind[2], tq)
                continue
            qa, qv, undo = self._pair(kind[1], kind[2])
            t0, rest = tq[0], tq[1:]
            if not self.counting:
                for t in rest:
                    self.em.cx(t0, t)
            self.em.ccx(qa, qv, t0)
            if not self.counting:
                for t in rest:
                    self.em.cx(t0, t)
            self._unpair(undo)

    def run(self) -> None:
        self.build_pool()
        self.outputs()
        self.clear_pool()


def emit(em, circ, sel, targets) -> int:
    """Emit ``circ`` (a ``dfthcsos_mcsearch.Circuit`` of class pool); returns #degenerate gates."""

    e = _Emitter(em, circ, sel, targets)
    e.run()
    return e.degenerate


def count(circ, m: int) -> dict:
    """Exact Toffolis per pass and width (no kickmix)."""

    em = qrom._CountEmit()
    sel = [("s", i) for i in range(circ.n)]
    targets = [("t", i) for i in range(m)]
    deg = emit(em, circ, sel, targets)
    return {"toffoli": em.toffoli, "ancilla": em.peak, "qubits": circ.n + m + em.peak,
            "ands": circ.num_ands, "degenerate": deg,
            "pool": circ.kinds.count("p"), "products": circ.num_ands - circ.kinds.count("p")}


def build_circuit(circ, batch_size: int, brot: int):
    """The kickmix XOR oracle (verifier register contract: ``selection``, ``word_j``)."""

    import kickmix as km

    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(circ.n, qrom.SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, qrom.word_register(j))
             for j in range(batch_size)]
    sel = [selection[i] for i in range(circ.n)]
    targets = [words[j][b] for j in range(batch_size) for b in range(brot)]
    emit(qrom._KmEmit(builder), circ, sel, targets)
    return builder.finish_circuit()


# --------------------------------------------------------------------------------------------
# Family (opt-in generator loader, ``tasks/dfthcsos/generate.py --loader linear``)
# --------------------------------------------------------------------------------------------

DEFAULT_TRIES = 16
FILE_SEED_STRIDE = 1000


def file_seed(seed: int, k: int) -> int:
    """Seed of file ``k``'s constructor (independent of the worker count / scheduling)."""

    return int(seed) + FILE_SEED_STRIDE * int(k)


class LinearPlan:
    """Constructions of every ANGLE file of one ``(words, J, brot)`` family."""

    def __init__(self, batch_size: int, brot: int, n: int, pool: int, circuits, files) -> None:
        self.batch_size, self.brot, self.n, self.pool = batch_size, brot, n, pool
        self.circuits = circuits
        self.files = files

    @property
    def toffoli_one_pass(self) -> float:
        return float(sum(f["toffoli"] for f in self.files))

    @property
    def ancilla(self) -> int:
        return max(int(f["ancilla"]) for f in self.files)

    @property
    def qubits(self) -> int:
        return max(int(f["qubits"]) for f in self.files)

    def report(self) -> list:
        return [dict(f) for f in self.files]


def _construct_file(job):
    k, F, n, K, tries, seed, bilinear_d = job
    c = construct(F, n, K, tries=tries, seed=seed, bilinear_d=bilinear_d)
    cnt = count(c, F.shape[1])
    if cnt["toffoli"] != cnt["ands"] - cnt["degenerate"]:
        raise AssertionError(f"file {k}: Toffoli count {cnt} inconsistent")
    return k, c.to_json(), cnt


def plan_family(words, batch_size: int, brot: int, *, tries: int = DEFAULT_TRIES, seed: int = 0,
                jobs: int = 1, cap: int = QUBIT_CAP, bilinear_d: int = 0) -> LinearPlan:
    """Linear shared-pool constructions of all ``K = ceil(W / J)`` ANGLE files of ``words``.

    ``words`` must be the FINAL table the generator writes (after any address order); file
    ``k`` loads ``delta_k`` (:func:`file_tables`).  File ``k`` is the best of ``tries``
    constructions seeded with :func:`file_seed` ``(seed, k)``, every one verified exactly on all
    rows, so the result does not depend on ``jobs``.
    """

    words = np.asarray(words)
    if words.size and (words.min() < 0 or words.max() >= (1 << brot)):
        raise ValueError(f"words must lie in [0, 2**{brot})")
    if tries < 1:
        raise ValueError("tries must be >= 1")
    if bilinear_d < 0:
        raise ValueError("bilinear_d must be >= 0")
    if bilinear_d > ms.MAX_BILINEAR_D:
        raise ValueError(f"bilinear_d must be <= {ms.MAX_BILINEAR_D}")
    n = qrom.selection_bits(words.shape[0])
    K = pool_width(n, batch_size, brot, cap)
    if K < 1:
        raise ValueError(f"selection {n} + J*brot {batch_size * brot} leaves no pool under "
                         f"the {cap}-qubit cap")
    bits = file_bits(words, batch_size, brot)
    work = [(k, F, n, K, int(tries), file_seed(seed, k), int(bilinear_d))
            for k, F in enumerate(bits)]
    if jobs > 1 and len(work) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(int(jobs), len(work))) as ex:
            done = list(ex.map(_construct_file, work))
    else:
        done = [_construct_file(w) for w in work]
    done.sort(key=lambda r: r[0])
    circuits, files = [], []
    for (k, cj, cnt), w in zip(done, work):
        circuits.append(ms.Circuit.from_json(cj))
        files.append({"file": k, "seed": w[5], "tries": int(tries), "m": int(bits[k].shape[1]),
                      "ands": int(cnt["ands"]), "pool": int(cnt["pool"]),
                      "products": int(cnt["products"]), "degenerate": int(cnt["degenerate"]),
                      "toffoli": float(cnt["toffoli"]), "ancilla": int(cnt["ancilla"]),
                      "qubits": int(cnt["qubits"])})
    return LinearPlan(batch_size, brot, n, K, circuits, files)


def family_circuits(plan: LinearPlan) -> list:
    """The kickmix ANGLE_k circuits of a :class:`LinearPlan`."""

    return [build_circuit(c, plan.batch_size, plan.brot) for c in plan.circuits]


def price(plan: LinearPlan, heur: dict) -> dict:
    """Official resource formula with the verifier heuristic ``heur`` (``dfthcsos_plan.heuristic``):
    ``T = heur.T + 2 * pass``, ``Q = heur.persistent + J*brot + max(heur.temporary, ancilla)``."""

    t = int(heur["T"]) + 2 * plan.toffoli_one_pass
    q = int(heur["persistent"]) + plan.batch_size * plan.brot + max(int(heur["temporary"]),
                                                                     plan.ancilla)
    return {"J": plan.batch_size, "toffoli_one_pass": plan.toffoli_one_pass, "T": t, "Q": q,
            "product": t * q, "ancilla": plan.ancilla, "qubits": plan.qubits,
            "circuits": len(plan.files)}


# --------------------------------------------------------------------------------------------
# Score model (official resource formula, see docs/dfthcsos_cploader_spike.md)
# --------------------------------------------------------------------------------------------

REF_NUM = 3_355_599_588.3155375
HEUR_T = 7_784
HEUR_PERSIST = 87
HEUR_TEMP = 304


def score(pass_toffoli: float, batch_size: int, brot: int, lam: float = 47.2721776,
          n: int = 11, invsqrt: float = 11.0899, dqi: float = 12.8986) -> dict:
    # dqi default: the spike-time ratio, kept so the recorded figures reproduce (now 13.005361x)
    T = HEUR_T + 2 * pass_toffoli
    Q = HEUR_PERSIST + batch_size * brot + max(HEUR_TEMP, QUBIT_CAP - n - batch_size * brot)
    x = REF_NUM / (lam * T * Q)
    return {"T": T, "Q": Q, "x": x, "geomean": (invsqrt * dqi * x) ** (1 / 3)}


__all__ = ["file_tables", "file_bits", "pool_width", "construct", "gate_kind", "emit", "count",
           "build_circuit", "score", "file_seed", "LinearPlan", "plan_family", "family_circuits",
           "price"]
