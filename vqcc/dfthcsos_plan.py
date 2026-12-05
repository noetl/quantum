"""Pick ``(J, ancilla budget)`` for the dfthcsos generator from a measured cost model.

Score is ``lambda_eff * T_total * Q_total``; ``lambda_eff`` does not depend on ``(J, anc)``, so the
planner minimises ``T_total * Q_total`` with

* ``T_total = 2 * K * T_circuit(anc) + heuristic(brot)``, ``K = ceil(75 / J)``;
* ``Q_total = 90 + J * brot + 544`` (the verifier charges ``max(544, angles_temp)``; the angle
  ancillas only matter through the 128-qubit cap ``sel + J*brot + anc <= 128``);
* ``T_circuit(anc)``: Toffolis per ANGLE_k of our budgeted loader (``vqcc/dfthcsos_qrom.py``),
  measured on random 10-bit tables of 3,976 addresses (12 selection bits); fewer than 4 ancillas
  is infeasible;
* ``heuristic(brot) = 13,757 + 300 * (brot - 12)`` (846 + 9,461 + Givens), the two measured points
  being brot 12 and 13.

The model is calibrated at 12 selection bits (3,976 addresses); for other table sizes the loader
cost is scaled by ``(L - 2) / 3,974``.  It is a predictor for choosing parameters, not a verifier.

Shape-generic prediction (any factorization ``(R, B, C)``): ``heuristic(data_dir, R, B, C, brot)``
runs the OFFICIAL cost model (``SpinFreeData_V1`` of ``<data>/verifiers/dfthcsos/scoreinfra/
costs_prepare.py``, ``chi = 10``, ``N = 76``) imported at run time from ``--data-dir`` (its code
is not copied here) and gives the heuristic Toffolis and the persistent/temporary qubits;
``Q = hp + J*brot + max(ht, anc)``.  The loader Toffolis per circuit come from the calibrated
table above scaled to the table's address count, or, with ``words=`` (the real table), from the
exact counting model of ``vqcc/dfthcsos_qrom.py`` (``exact_top`` re-ranks the best candidates that
way).  Without ``heur`` the legacy ``(65, 60, 60)`` constants are used.

:func:`table_exact` / :func:`choose_exact` price every feasible ``J`` with that exact model
(optionally each in its best verifier-legal address order); ``exact_top=N`` there selects a
cheaper *screened* mode that exact-prices only the ``N`` best of a floor estimate.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

QUBIT_CAP = 128
NUM_ANGLES = 75
BASE_QUBITS = 90 + 544  # Q_total = BASE_QUBITS + J * brot
MIN_ANCILLA = 4
#: measured Toffolis per circuit (one pass) by ancilla budget, 3,976 addresses, 12 selection bits
#: (random 10-bit tables, J = 10 and 11, identical over seeds; holder-free leaf level, holder
#: transitions incl. extend / shrink, and XOR-difference splits of ``vqcc/dfthcsos_qrom.py``)
TOFFOLI_BY_ANCILLA = {4: 4017.0, 5: 3965.5, 6: 3963.0, 7: 3963.0, 8: 3963.0, 9: 3963.0,
                      10: 3963.0, 11: 3963.0}
REF_ADDRESSES = 3976
HEURISTIC_T_BROT12 = 13757.0
HEURISTIC_T_PER_BIT = 300.0
KEEP_BITS = 10  # chi of the verifier's cost model
NUM_ORBITALS = 76
#: the legacy heuristic of the (65, 60, 60) baseline shape: persistent 90, temporary 544 qubits
LEGACY_HEURISTIC = {"persistent": 90, "temporary": 544}


def heuristic(data_dir, r: int, b: int, c: int, brot: int) -> dict:
    """The verifier's heuristic costs for shape ``(r, b, c)`` at ``brot`` (official code, at run time).

    Returns ``{"T", "persistent", "temporary", "outer_T", "inner_T", "givens_T", "shape", "brot"}``.
    """

    path = Path(data_dir) / "verifiers" / "dfthcsos" / "scoreinfra" / "costs_prepare.py"
    spec = importlib.util.spec_from_file_location("_dfthcsos_costs_prepare", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up by name
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    model = mod.SpinFreeData_V1(R=int(r), B=int(b), C=int(c), N=NUM_ORBITALS, chi=KEEP_BITS,
                                beta=int(brot))
    oq, iq = model.outer_state_prep_qubit_cost(), model.inner_state_prep_qubit_cost()
    outer, inner, giv = (int(model.outer_state_prep()), int(model.inner_state_prep()),
                         int(model.givens_rotations()))
    return {"T": outer + inner + giv, "outer_T": outer, "inner_T": inner, "givens_T": giv,
            "persistent": int(oq["persistent"]) + int(iq["persistent"]),
            "temporary": max(int(oq["temporary"]), int(iq["temporary"])),
            "shape": [int(r), int(b), int(c)], "brot": int(brot)}


def legacy_heuristic(brot: int) -> dict:
    return {"T": HEURISTIC_T_BROT12 + HEURISTIC_T_PER_BIT * (brot - 12), **LEGACY_HEURISTIC}


def selection_bits(num_addresses: int) -> int:
    return max(1, (int(num_addresses) - 1).bit_length())


def toffoli_per_circuit(anc: int, num_addresses: int = REF_ADDRESSES) -> float | None:
    """Modelled Toffolis of one ANGLE_k with ``anc`` ancillas (``None`` if infeasible)."""

    if anc < MIN_ANCILLA:
        return None
    base = TOFFOLI_BY_ANCILLA[min(anc, max(TOFFOLI_BY_ANCILLA))]
    return base * (num_addresses - 2) / (REF_ADDRESSES - 2)


def _exact_circuit_toffolis(words, j: int, brot: int, anc: int) -> list[float] | None:
    """Per-circuit Toffolis of the real table from the counting model (``None`` if infeasible)."""

    from vqcc import dfthcsos_qrom as qrom

    try:
        return list(qrom.model_family(words, j, brot, max_anc=anc)["toffoli_per_circuit"])
    except ValueError:
        return None


def predict(j: int, anc: int, brot: int, num_addresses: int = REF_ADDRESSES, *,
            heur: dict | None = None, words=None) -> dict | None:
    """Predicted ``{J, anc, K, qubits, T, Q, product}`` or ``None`` if (J, anc) is infeasible.

    ``heur`` is :func:`heuristic` (default: the legacy baseline-shape constants); ``words`` the
    actual table, whose exact modelled loader cost replaces the calibrated one.
    """

    heur = heur or legacy_heuristic(brot)
    if words is not None:
        num_addresses = len(words)
    sel = selection_bits(num_addresses)
    if anc < MIN_ANCILLA or j < 1 or sel + j * brot + anc > QUBIT_CAP:
        return None
    k = math.ceil(NUM_ANGLES / j)
    if words is not None:
        per = _exact_circuit_toffolis(words, j, brot, anc)
        if per is None:
            return None
        loader = 2 * sum(per)
    else:
        loader = 2 * k * toffoli_per_circuit(anc, num_addresses)
    t_total = loader + heur["T"]
    q_total = heur["persistent"] + j * brot + max(heur["temporary"], anc)
    return {"J": j, "anc": anc, "K": k, "qubits": sel + j * brot + anc,
            "T": t_total, "Q": q_total, "product": t_total * q_total}


def table(brot: int, num_addresses: int = REF_ADDRESSES, *, j: int | None = None,
          anc: int | None = None, heur: dict | None = None, words=None,
          exact_top: int = 0) -> list[dict]:
    """All feasible candidates (optionally with J and/or anc fixed), best first.

    An explicit ``anc`` is a budget: the loader may use fewer, but the model charges that count.
    Ties go to fewer ancillas, then smaller J.  With ``words`` and ``exact_top > 0`` the best
    ``exact_top`` calibrated candidates are re-priced with the exact counting model and re-ranked
    (``words`` alone with ``exact_top = 0`` prices everything exactly: slow).
    """

    if words is not None:
        num_addresses = len(words)
    js = [j] if j is not None else range(1, NUM_ANGLES + 1)
    ancs = [anc] if anc is not None else range(MIN_ANCILLA, max(TOFFOLI_BY_ANCILLA) + 1)
    exact_all = words is not None and exact_top <= 0
    rows = [r for jj in js for aa in ancs
            if (r := predict(jj, aa, brot, num_addresses, heur=heur,
                             words=words if exact_all else None)) is not None]
    rows.sort(key=lambda r: (r["product"], r["anc"], r["J"]))
    best: dict[int, dict] = {}  # keep only the best anc per J for display and selection
    for r in rows:
        best.setdefault(r["J"], r)
    out = sorted(best.values(), key=lambda r: (r["product"], r["anc"], r["J"]))
    if words is not None and exact_top > 0:
        head = [r for r in out[:exact_top]]
        repriced = [x for r in head
                    if (x := predict(r["J"], r["anc"], brot, num_addresses, heur=heur,
                                     words=words)) is not None]
        repriced.sort(key=lambda r: (r["product"], r["anc"], r["J"]))
        out = repriced + out[exact_top:]
    return out


def choose(brot: int, num_addresses: int = REF_ADDRESSES, *, j: int | None = None,
           anc: int | None = None, heur: dict | None = None, words=None,
           exact_top: int = 0) -> tuple[int, int, list[dict]]:
    """``(J, anc, predicted table)``; raises ``ValueError`` if nothing fits under the cap."""

    rows = table(brot, num_addresses, j=j, anc=anc, heur=heur, words=words, exact_top=exact_top)
    if not rows:
        n = len(words) if words is not None else num_addresses
        raise ValueError(f"no (J, ancilla) fits {QUBIT_CAP} qubits at brot {brot} "
                         f"(J={j or 'auto'}, ancillas={anc or 'auto'}; "
                         f"{selection_bits(n)} selection bits, >= {MIN_ANCILLA} "
                         "ancillas needed)")
    return rows[0]["J"], rows[0]["anc"], rows


def format_table(rows: list[dict], limit: int = 8) -> str:
    lines = ["  J  anc  K  qubits  pred T_total  pred Q_total  pred T*Q"]
    for r in rows[:limit]:
        lines.append(f"{r['J']:3d} {r['anc']:4d} {r['K']:2d} {r['qubits']:7d} "
                     f"{r['T']:13,.1f} {r['Q']:13d} {r['product']:12.4e}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Exact planner for arbitrary shapes (sparse / compact tables, small J, many files)
# (the cheap floor estimate below is only used by the opt-in screened mode)
# --------------------------------------------------------------------------------------------


def _floor_estimate(words, j: int, brot: int, anc: int) -> tuple[float, int, bool]:
    """Cheap per-J estimate: every holder level kept (one counting walk per file, both default
    XOR-difference sets).  Returns ``(Toffolis one pass, peak ancillas, fits)``; when the peak
    exceeds ``anc`` the Toffolis are scaled by the calibrated dense penalty of that budget."""

    from vqcc import dfthcsos_qrom as qrom

    n = qrom.selection_bits(len(words))
    total, peak = 0.0, 0
    for table in qrom.delta_tables(words, j):
        vals = qrom.pack_rows(table, brot)
        best = None
        for d in (None, frozenset(range(1, n))):
            t, a = qrom.count_loader(vals, len(vals), n, range(2, n), anc, d)
            if best is None or t < best[0]:
                best = (t, a)
        total += best[0]
        peak = max(peak, best[1])
    fits = peak <= anc
    if not fits:
        top = max(TOFFOLI_BY_ANCILLA)
        a = max(MIN_ANCILLA, min(anc, top))
        total *= TOFFOLI_BY_ANCILLA[a] / TOFFOLI_BY_ANCILLA[top]
    return total, peak, fits


def _exact_row(words, jj: int, brot: int, a: int, heur: dict, sel: int) -> dict | None:
    """Exact row of ``J = jj`` at ancilla budget ``a`` (``None`` if no loader plan fits)."""

    from vqcc import dfthcsos_qrom as qrom

    try:
        fam = qrom.model_family(words, jj, brot, max_anc=a)
    except ValueError:
        return None
    used = int(fam["ancilla"])
    t_total = 2 * float(fam["toffoli_one_pass"]) + heur["T"]
    q_total = heur["persistent"] + jj * brot + max(heur["temporary"], used)
    return {"J": jj, "anc": a, "K": math.ceil(NUM_ANGLES / jj), "qubits": sel + jj * brot + used,
            "T": t_total, "Q": q_total, "product": t_total * q_total, "exact": True,
            "ancilla_used": used, "toffoli_one_pass": float(fam["toffoli_one_pass"]),
            "toffoli_per_circuit": [float(t) for t in fam["toffoli_per_circuit"]]}


def _rank(r: dict):
    return (r["product"], r["anc"], r["J"])


def table_exact(brot: int, words, *, heur: dict | None = None, j: int | None = None,
                anc: int | None = None, exact_top: int | None = None,
                reorder=None) -> list[dict]:
    """Exact planner for any table: every feasible ``J`` (``1 .. 75``) is priced with the exact
    counting model (``model_family``, the plans the circuits are built from) at ancilla budget
    ``anc`` or, by default, ``min(cap room, heuristic temporary)`` (ancillas below the
    heuristic's temporary workspace cost no qubits in ``Q_total``), charging the ancillas the
    loaders actually use.  Rows: ``J, anc, K, qubits, T, Q, product, exact, ancilla_used,
    toffoli_one_pass, toffoli_per_circuit, order``, best first (ties: fewer ancillas, then
    smaller ``J``).

    ``reorder``: optional callable ``J -> words`` returning a verifier-legal re-ordering of the
    table for that ``J`` (e.g. ``dfthcsos_assign.order_addresses``); each ``J`` is then priced in
    both orders and the reordered table is kept only if its ``T*Q`` is strictly lower
    (``order`` is ``"given"`` or ``"ordered"``; ``given_product``/``ordered_product`` record
    both).  The choice of ``J`` therefore already includes its best legal order.

    ``exact_top=N`` (N > 0) is the cheaper *screened* mode (not exact): stage 1 prices each ``J``
    with :func:`_floor_estimate` and only the ``N`` best are re-priced exactly (rows of the
    rest have ``exact=False``); the winner is exact-priced but need not be the exact optimum.
    """

    import numpy as np

    words = np.asarray(words, dtype=np.int64)
    heur = heur or legacy_heuristic(brot)
    sel = selection_bits(len(words))
    cands = []
    for jj in ([j] if j is not None else range(1, NUM_ANGLES + 1)):
        room = QUBIT_CAP - sel - jj * brot
        a = anc if anc is not None else min(room, max(int(heur["temporary"]), MIN_ANCILLA))
        if jj < 1 or a < MIN_ANCILLA or a > room:
            continue
        cands.append((jj, a))
    screened = exact_top is not None and exact_top > 0
    rest: list[dict] = []
    if screened:
        est = []
        for jj, a in cands:
            one, peak, _ = _floor_estimate(words, jj, brot, a)
            used = min(peak, a)
            t_total = 2 * one + heur["T"]
            q_total = heur["persistent"] + jj * brot + max(heur["temporary"], used)
            est.append({"J": jj, "anc": a, "K": math.ceil(NUM_ANGLES / jj),
                        "qubits": sel + jj * brot + used, "T": t_total, "Q": q_total,
                        "product": t_total * q_total, "exact": False, "ancilla_used": used})
        est.sort(key=_rank)
        cands = [(r["J"], r["anc"]) for r in est[:exact_top]]
        rest = est[exact_top:]
    head = []
    for jj, a in cands:
        row = _exact_row(words, jj, brot, a, heur, sel)
        if reorder is not None:
            alt_words = np.asarray(reorder(jj), dtype=np.int64)
            alt = (None if np.array_equal(alt_words, words)
                   else _exact_row(alt_words, jj, brot, a, heur, sel))
            given_p = None if row is None else row["product"]
            alt_p = None if alt is None else alt["product"]
            if alt is not None and (row is None or alt["product"] < row["product"]):
                row = dict(alt, order="ordered")
            elif row is not None:
                row = dict(row, order="given")
            if row is not None:
                row.update(given_product=given_p, ordered_product=alt_p)
        elif row is not None:
            row["order"] = "given"
        if row is not None:
            head.append(row)
    head.sort(key=_rank)
    return head + rest


def choose_exact(brot: int, words, *, heur: dict | None = None, j: int | None = None,
                 anc: int | None = None, exact_top: int | None = None,
                 reorder=None) -> tuple[int, int, list[dict]]:
    """``(J, anc, rows)`` of :func:`table_exact` (``rows[0]["order"]`` says whether the
    ``reorder`` table won); raises ``ValueError`` if nothing fits."""

    rows = table_exact(brot, words, heur=heur, j=j, anc=anc, exact_top=exact_top,
                       reorder=reorder)
    if not rows or not rows[0].get("exact", False):
        raise ValueError(f"no (J, ancilla) fits {QUBIT_CAP} qubits at brot {brot} with an exact "
                         f"loader plan (J={j or 'auto'}, ancillas={anc or 'auto'}; "
                         f"{selection_bits(len(words))} selection bits)")
    return rows[0]["J"], rows[0]["anc"], rows
