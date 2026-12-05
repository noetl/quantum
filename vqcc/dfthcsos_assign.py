"""Slot -> ANGLE-file assignment and address order for dfthcsos tables (E2 of the compact path).

What the official verifier fixes and what it leaves free (read from
``<data>/verifiers/dfthcsos/scoreinfra/circuits.py`` and ``dfthc_math.py``):

* **File grouping is fixed by column index.**  File ``k`` must XOR ``batch[k-1] ^ batch[k]`` into
  ``word_0 .. word_{J-1}``, where batch ``k`` is angle columns ``k*J .. k*J+J-1`` (zero padded
  past column 74; the padding must be zero, so a short batch can only be the last one), ``J`` is
  the same for every file and ``K = ceil(75 / J)`` exactly.  So "which slots share a file" and
  "which slot sits in which ``word_j``" are chosen only through the **column order**, i.e. the
  order of ``tree_edges`` (column ``t`` is the angle of edge ``t``).
* **Edge order changes the decode.**  ``reconstruct_u_vectors`` applies the Givens rotations in
  edge order, and two edges that share a vertex do not commute, so permuting the columns of a
  quantized table is NOT free: the words must be re-encoded (``vectors_to_angles`` on the new
  order) and re-rounded, which moves error_1/error_2.  On a **star** tree rooted at 0 any order
  is a valid tree, and a zero component stays a zero angle in every order (the angle of edge
  ``t`` is ``atan2(v_child, partial norm)``), so the zero pattern -- which is what the loaders
  pay for -- is invariant; only the nonzero words change.  ``order_slots`` therefore optimises
  the support pattern and the caller re-quantizes on ``star_tree(order)``.
* **Bit order is fixed**: ``selection`` and every ``word_j`` are little endian, the selection
  width is exactly ``ceil(log2(76 + R*B))``.
* **Address order is partly free and exactly invariant.**  Row ``a`` is loaded at address ``a``.
  Rows ``0..75`` are the one-body rows: the verifier matches them to the eigenvectors of
  ``h1_prime`` by a one-to-one assignment, so their order (and sign) is free.  Rows ``76 + rho*B
  + b`` are the two-body vectors in ``(rho, b)`` order: permuting ``b`` inside a group together
  with ``W[rho, b, :]``, or permuting groups together with ``W[rho]`` and ``H2_I[rho]``, leaves
  ``X^(rho c)``, error_2, Lambda and E_gap unchanged (sums are reordered only).  One-body and
  two-body rows cannot interleave and a group's ``B`` rows stay contiguous.
  ``order_addresses`` uses this freedom; ``apply_address_order`` permutes the table and weights.
* The tree itself (any rooted spanning tree, parents before children) is free, as are the
  ``C`` columns of ``W``/``H2_I`` (they do not touch the words).

Costs: the loader of file ``k`` pays for the addresses whose delta row is nonzero, ``m_k =
|S_{k-1} u S_k|`` (``S_k`` the rows with a nonzero word in batch ``k``), less what the address
tree prunes (all-zero or equal subtrees).  ``order_slots`` minimises ``sum_k m_k`` (ties: the
number of runs) by a deterministic greedy chain plus column swaps and batch swaps; the result is
then priced with the exact counting model (``vqcc.dfthcsos_qrom.model_family``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

import numpy as np

NUM_ANGLES = 75
NUM_ONE_BODY = 76


# --------------------------------------------------------------------------------------------
# Supports
# --------------------------------------------------------------------------------------------


def column_masks(support) -> list[int]:
    """One Python int per column: bit ``a`` set iff row ``a`` is nonzero in that column."""

    s = np.asarray(support, dtype=bool)
    out = []
    for col in s.T:
        idx = np.flatnonzero(col)
        v = 0
        for a in idx.tolist():
            v |= 1 << a
        out.append(v)
    return out


def _popcount(v: int) -> int:
    return v.bit_count()


def _runs_of_mask(v: int) -> int:
    # number of maximal runs of set bits
    return (v & ~(v << 1)).bit_count()


def batches_of(order, batch_size: int) -> list[list[int]]:
    order = list(order)
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def file_masks(masks, order, batch_size: int) -> list[int]:
    """Delta-activity masks ``S_{k-1} | S_k`` of the ``K`` files for a column order."""

    unions = []
    for b in batches_of(order, batch_size):
        u = 0
        for c in b:
            u |= masks[c]
        unions.append(u)
    out, prev = [], 0
    for u in unions:
        out.append(prev | u)
        prev = u
    return out


def support_cost(masks, order, batch_size: int) -> tuple[int, int]:
    """``(sum_k m_k, sum_k runs_k)`` of a column order (the proxy ``order_slots`` minimises)."""

    fm = file_masks(masks, order, batch_size)
    return sum(_popcount(v) for v in fm), sum(_runs_of_mask(v) for v in fm)


# --------------------------------------------------------------------------------------------
# Slot order
# --------------------------------------------------------------------------------------------


@dataclass
class SlotOrder:
    order: list[int]  # new column t = old column order[t]
    batch_size: int
    cost_before: tuple[int, int]
    cost_after: tuple[int, int]
    m_before: list[int] = field(default_factory=list)
    m_after: list[int] = field(default_factory=list)
    moves: int = 0


def _greedy_chain(masks, batch_size: int) -> list[int]:
    """Batches built one at a time: seed with the densest free column, then add the column that
    grows the batch union least (ties: larger overlap, lower index); the next batch starts from
    the free column closest to the previous batch's union."""

    n = len(masks)
    free = list(range(n))
    order: list[int] = []
    prev_union = 0
    while free:
        if prev_union:
            seed = min(free, key=lambda c: (_popcount(prev_union | masks[c])
                                            - _popcount(prev_union), -_popcount(masks[c]), c))
        else:
            seed = min(free, key=lambda c: (-_popcount(masks[c]), c))
        batch, union = [seed], masks[seed]
        free.remove(seed)
        while len(batch) < batch_size and free:
            c = min(free, key=lambda c: (_popcount(union | masks[c]) - _popcount(union),
                                         -_popcount(union & masks[c]), c))
            batch.append(c)
            union |= masks[c]
            free.remove(c)
        order += sorted(batch)
        prev_union = union
    return order


def order_slots(support, batch_size: int, *, max_passes: int = 20,
                start: list[int] | None = None) -> SlotOrder:
    """Deterministic column order minimising ``sum_k m_k`` (then runs) for ``batch_size``.

    ``support`` is the ``(L, n)`` nonzero pattern of the table (``n`` = 75 angle columns).
    Starts from the better of the identity, ``start`` (if given) and a greedy chain, then runs
    first-improvement passes of (a) swapping two columns in different batches and (b) swapping
    two whole full batches, until a pass changes nothing or ``max_passes`` is reached.
    """

    masks = column_masks(support)
    n = len(masks)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    ident = list(range(n))
    cands = [ident, _greedy_chain(masks, batch_size)]
    if start is not None:
        if sorted(start) != ident:
            raise ValueError("start must be a permutation of the columns")
        cands.append(list(start))
    before = support_cost(masks, ident, batch_size)
    order = min(cands, key=lambda o: (support_cost(masks, o, batch_size), o))
    cur = support_cost(masks, order, batch_size)
    k = ceil(n / batch_size)
    moves = 0
    for _ in range(max_passes):
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                if i // batch_size == j // batch_size:
                    continue
                order[i], order[j] = order[j], order[i]
                c = support_cost(masks, order, batch_size)
                if c < cur:
                    cur, improved, moves = c, True, moves + 1
                else:
                    order[i], order[j] = order[j], order[i]
        full = k if n % batch_size == 0 else k - 1  # a short batch must stay last
        for a in range(full):
            for b in range(a + 1, full):
                trial = batches_of(order, batch_size)
                trial[a], trial[b] = trial[b], trial[a]
                flat = [c for bt in trial for c in bt]
                c = support_cost(masks, flat, batch_size)
                if c < cur:
                    order, cur, improved, moves = flat, c, True, moves + 1
        if not improved:
            break
    # canonical slot positions inside each batch (sorted old index): deterministic output
    order = [c for bt in batches_of(order, batch_size) for c in sorted(bt)]
    cur = support_cost(masks, order, batch_size)
    return SlotOrder(order=order, batch_size=batch_size, cost_before=before, cost_after=cur,
                     m_before=[_popcount(v) for v in file_masks(masks, ident, batch_size)],
                     m_after=[_popcount(v) for v in file_masks(masks, order, batch_size)],
                     moves=moves)


# --------------------------------------------------------------------------------------------
# Trees
# --------------------------------------------------------------------------------------------


def is_star(tree_edges, root: int = 0) -> bool:
    t = np.asarray(tree_edges)
    return bool(t.ndim == 2 and t.shape[1] == 2 and np.all(t[:, 0] == root))


def reorder_tree(tree_edges, order) -> np.ndarray:
    """``tree_edges[order]``; raises ``ValueError`` unless parents still precede children."""

    t = np.asarray(tree_edges, dtype=np.int64)[list(order)]
    seen = {0}
    for p, c in t.tolist():
        if p not in seen or c in seen:
            raise ValueError("the column order breaks parent-before-child order of the tree")
        seen.add(c)
    return t


def reencode_words(words, tree_old, tree_new, brot: int) -> np.ndarray:
    """Decode ``words`` on ``tree_old`` and re-round them on ``tree_new`` (nearest).

    On star trees an exact-zero word stays exactly zero; the nonzero words change, so the
    result must be re-evaluated (error_1/error_2) before use.
    """

    from vqcc.dfthcsos_baseline_words import angles_to_words, decode_words, vectors_to_angles

    vec = decode_words(np.asarray(words, dtype=np.int64), tree_old, brot)
    return angles_to_words(vectors_to_angles(vec, tree_new), brot)


# --------------------------------------------------------------------------------------------
# Address order (exactly invariant)
# --------------------------------------------------------------------------------------------


@dataclass
class AddressOrder:
    perm: np.ndarray  # new row i = old row perm[i]
    group_perm: np.ndarray  # new group g = old group group_perm[g]
    within: list  # within[g][b'] = old atom index of new atom b' of new group g


def identity_address_order(r: int, b: int, n_one: int = NUM_ONE_BODY) -> AddressOrder:
    return AddressOrder(perm=np.arange(n_one + r * b), group_perm=np.arange(r),
                        within=[np.arange(b) for _ in range(r)])


def order_addresses(words, r: int, b: int, batch_size: int,
                    n_one: int = NUM_ONE_BODY) -> AddressOrder:
    """Verifier-legal row order clustering the files' delta activity (``order_rows``)."""

    from vqcc.dfthcsos_compact import order_rows

    perm, gp, within = order_rows(np.asarray(words, dtype=np.int64), n_one, r, b, batch_size)
    return AddressOrder(perm=np.asarray(perm), group_perm=np.asarray(gp),
                        within=[np.asarray(w) for w in within])


def check_address_order(ao: AddressOrder, r: int, b: int, n_one: int = NUM_ONE_BODY) -> None:
    """Raise ``ValueError`` unless ``ao`` only permutes one-body rows, groups and atoms."""

    perm = np.asarray(ao.perm)
    if sorted(perm[:n_one].tolist()) != list(range(n_one)):
        raise ValueError("one-body rows must stay in the first 76 addresses")
    if sorted(np.asarray(ao.group_perm).tolist()) != list(range(r)):
        raise ValueError("group_perm is not a permutation")
    expect = [n_one + int(g) * b + np.asarray(ao.within[i])
              for i, g in enumerate(ao.group_perm)]
    for i, w in enumerate(ao.within):
        if sorted(np.asarray(w).tolist()) != list(range(b)):
            raise ValueError(f"within[{i}] is not a permutation")
    if not np.array_equal(perm[n_one:], np.concatenate(expect) if expect else perm[n_one:]):
        raise ValueError("perm does not match group_perm/within")


def apply_address_order(words, w, h2_i, ao: AddressOrder, n_one: int = NUM_ONE_BODY):
    """``(words, W, H2_I)`` with rows, groups and atoms permuted consistently."""

    w = np.asarray(w)
    r, b = w.shape[:2]
    check_address_order(ao, r, b, n_one)
    words = np.asarray(words)[np.asarray(ao.perm)]
    w_new = np.stack([w[int(g)][np.asarray(ao.within[i])]
                      for i, g in enumerate(ao.group_perm)])
    h_new = np.asarray(h2_i)[np.asarray(ao.group_perm)]
    return words, w_new.astype(w.dtype), h_new.astype(np.asarray(h2_i).dtype)


# --------------------------------------------------------------------------------------------
# Exact pricing
# --------------------------------------------------------------------------------------------


def price(words, batch_size: int, brot: int, max_anc: int | None = None) -> dict:
    """Exact loader model of a table in its given order: per file ``m``, runs, Toffolis."""

    from vqcc.dfthcsos_compact import sparsity_report

    rep = sparsity_report(words, brot, batch_size, max_anc=max_anc, exact=True)
    files = [dict(f, toffoli=t) for f, t in zip(rep["files"], rep["toffoli_per_circuit"])]
    return {"J": batch_size, "brot": brot, "max_anc": max_anc, "files": files,
            "sum_m": rep["sum_m"], "toffoli_one_pass": rep["toffoli_one_pass"],
            "ancilla": rep["ancilla"], "qubits": rep["qubits"]}


def best_address_order(words, w, h2_i, batch_size: int, brot: int, max_anc: int | None = None,
                       n_one: int = NUM_ONE_BODY):
    """Keep the cheaper (exact model) of the given row order and ``order_addresses``.

    Returns ``(words, W, H2_I, entry)``; ``entry`` records both prices and which was kept.
    """

    w = np.asarray(w)
    r, b = w.shape[:2]
    base = price(words, batch_size, brot, max_anc)
    ao = order_addresses(words, r, b, batch_size, n_one)
    w2, ww2, h2 = apply_address_order(words, w, h2_i, ao, n_one)
    alt = price(w2, batch_size, brot, max_anc)
    keep = alt["toffoli_one_pass"] < base["toffoli_one_pass"] - 1e-9
    entry = {"given_toffoli_one_pass": base["toffoli_one_pass"],
             "ordered_toffoli_one_pass": alt["toffoli_one_pass"],
             "given_sum_m": base["sum_m"], "ordered_sum_m": alt["sum_m"],
             "kept": "ordered" if keep else "given"}
    if keep:
        return w2, ww2, h2, entry
    return np.asarray(words), w, np.asarray(h2_i), entry


# --------------------------------------------------------------------------------------------
# Co-design helpers: star order before quantization, full cost prediction
# --------------------------------------------------------------------------------------------


def estimated_words(u, brot: int, order, n_one: int = NUM_ONE_BODY) -> np.ndarray:
    """Nearest-rounded table of the two-body rows of ``u`` (``R x B x N``) on the star tree with
    child order ``order[1:]`` (``order[0]`` = root 0), one-body rows set dense (all ones: they
    are eigenvectors of ``h1_prime`` and not known before quantization).  For support estimates
    only (``order_slots``), not for submission."""

    from vqcc.dfthcsos_baseline_words import angles_to_words, vectors_to_angles
    from vqcc.dfthcsos_compact import sign_gauge_root

    u = np.asarray(u, dtype=np.float64)
    rows = sign_gauge_root(u.reshape(-1, u.shape[-1]))
    rows = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    tree = np.asarray([(0, int(c)) for c in list(order)[1:]], dtype=np.int64)
    two = angles_to_words(vectors_to_angles(rows, tree), brot)
    return np.vstack([np.ones((n_one, two.shape[1]), dtype=np.int64), two])


def star_assign_order(u, brot: int, batch_size: int, *, start_order=None,
                      rounds: int = 2) -> tuple[list[int], dict]:
    """Star child order (root first) whose column grouping minimises ``sum_k m_k`` of the
    nearest-rounded support of ``u`` at ``batch_size``.  The zero pattern on a star tree does not
    depend on the order, but rounding to zero does a little, so the support is re-estimated on
    the new order for ``rounds`` rounds.  Returns ``(order, info)``."""

    n = np.shape(u)[-1]
    order = list(range(n)) if start_order is None else [int(x) for x in start_order]
    info: dict = {"J": int(batch_size), "rounds": []}
    for _ in range(max(1, rounds)):
        words = estimated_words(u, brot, order)
        res = order_slots(words != 0, batch_size)
        kids = order[1:]
        new = [0] + [kids[t] for t in res.order]
        info["rounds"].append({"sum_m_before": res.cost_before[0], "sum_m_after": res.cost_after[0],
                               "m_after": res.m_after, "moves": res.moves})
        if new == order:
            break
        order = new
    return order, info


def predict_full(words, w, h2_i, brot: int, heur: dict, lambda_eff: float, *,
                 exact_top: int | None = None, address_order: bool = True,
                 reference_score: float = 3_355_599_588.3155) -> dict:
    """E1 + E2 cost prediction of a table: exact planner over every ``J``, each ``J`` priced
    (optionally) also in its verifier-legal address order (kept if cheaper) before ``J`` is
    chosen; exact per-file model.  ``exact_top=N`` makes the planner a screened search.

    Returns ``{J, anc, K, T, Q, score, ratio, files: [{m, runs, distinct, toffoli}], address_order,
    plan_rows}``; ``score = lambda_eff * T * Q`` as the verifier computes it."""

    from vqcc import dfthcsos_plan as plan

    w = np.asarray(w)
    r, b = w.shape[:2]
    orders: dict = {}

    def reorder(jj):
        orders[jj] = order_addresses(words, r, b, jj)
        return apply_address_order(words, w, h2_i, orders[jj])[0]

    rows = plan.table_exact(brot, words, heur=heur, exact_top=exact_top,
                            reorder=reorder if address_order else None)
    if not rows or not rows[0].get("exact"):
        raise ValueError("no feasible (J, anc) for this table")
    best = rows[0]
    j, anc = best["J"], best["anc"]
    entry = {"kept": "given"}
    if address_order:
        entry = {"kept": best["order"], "given_product": best.get("given_product"),
                 "ordered_product": best.get("ordered_product")}
        if best["order"] == "ordered":
            words, w, h2_i = apply_address_order(words, w, h2_i, orders[j])
    pr = price(words, j, brot, max_anc=anc)
    used = int(pr["ancilla"])
    t_total = 2 * float(pr["toffoli_one_pass"]) + float(heur["T"])
    q_total = int(heur["persistent"]) + j * brot + max(int(heur["temporary"]), used)
    score = float(lambda_eff) * t_total * q_total
    return {"J": j, "anc": anc, "K": best["K"], "ancilla_used": used,
            "qubits": plan.selection_bits(len(words)) + j * brot + used,
            "T": t_total, "Q": q_total, "lambda_eff": float(lambda_eff), "score": score,
            "ratio": reference_score / score, "files": pr["files"], "sum_m": pr["sum_m"],
            "toffoli_one_pass": pr["toffoli_one_pass"], "address_order": entry,
            "heuristic": heur,
            "plan_rows": [{k: v for k, v in r.items() if k != "toffoli_per_circuit"}
                          for r in rows[:8]]}
