"""Pick ``(J, ancilla budget)`` for the dfthcsos generator from a measured cost model.

Score is ``lambda_eff * T_total * Q_total``; ``lambda_eff`` does not depend on ``(J, anc)``, so the
planner minimises ``T_total * Q_total`` with

* ``T_total = 2 * K * T_circuit(anc) + heuristic(brot)``, ``K = ceil(75 / J)``;
* ``Q_total = 90 + J * brot + 544`` (the verifier charges ``max(544, angles_temp)``; the angle
  ancillas only matter through the 128-qubit cap ``sel + J*brot + anc <= 128``);
* ``T_circuit(anc)``: Toffolis per ANGLE_k of our budgeted loader, measured on the real
  3,976-address baseline tables (``vqcc/dfthcsos_qrom.py``); fewer than 5 ancillas is infeasible;
* ``heuristic(brot) = 13,757 + 300 * (brot - 12)`` (846 + 9,461 + Givens), the two measured points
  being brot 12 and 13.

The model is calibrated at 12 selection bits (3,976 addresses); for other table sizes the loader
cost is scaled by ``(L - 2) / 3,974``.  It is a predictor for choosing parameters, not a verifier.
"""

from __future__ import annotations

import math

QUBIT_CAP = 128
NUM_ANGLES = 75
BASE_QUBITS = 90 + 544  # Q_total = BASE_QUBITS + J * brot
MIN_ANCILLA = 5
#: measured Toffolis per circuit (one pass) by ancilla budget, 3,976 addresses, 12 selection bits
TOFFOLI_BY_ANCILLA = {5: 5820.0, 6: 4704.0, 7: 4270.0, 8: 4083.5, 9: 4011.0, 10: 3984.5,
                      11: 3974.0}
REF_ADDRESSES = 3976
HEURISTIC_T_BROT12 = 13757.0
HEURISTIC_T_PER_BIT = 300.0


def selection_bits(num_addresses: int) -> int:
    return max(1, (int(num_addresses) - 1).bit_length())


def toffoli_per_circuit(anc: int, num_addresses: int = REF_ADDRESSES) -> float | None:
    """Modelled Toffolis of one ANGLE_k with ``anc`` ancillas (``None`` if infeasible)."""

    if anc < MIN_ANCILLA:
        return None
    base = TOFFOLI_BY_ANCILLA[min(anc, max(TOFFOLI_BY_ANCILLA))]
    return base * (num_addresses - 2) / (REF_ADDRESSES - 2)


def predict(j: int, anc: int, brot: int, num_addresses: int = REF_ADDRESSES) -> dict | None:
    """Predicted ``{J, anc, K, qubits, T, Q, product}`` or ``None`` if (J, anc) is infeasible."""

    sel = selection_bits(num_addresses)
    t_circuit = toffoli_per_circuit(anc, num_addresses)
    if t_circuit is None or j < 1 or sel + j * brot + anc > QUBIT_CAP:
        return None
    k = math.ceil(NUM_ANGLES / j)
    t_total = 2 * k * t_circuit + HEURISTIC_T_BROT12 + HEURISTIC_T_PER_BIT * (brot - 12)
    q_total = BASE_QUBITS + j * brot
    return {"J": j, "anc": anc, "K": k, "qubits": sel + j * brot + anc,
            "T": t_total, "Q": q_total, "product": t_total * q_total}


def table(brot: int, num_addresses: int = REF_ADDRESSES, *, j: int | None = None,
          anc: int | None = None) -> list[dict]:
    """All feasible candidates (optionally with J and/or anc fixed), best first.

    An explicit ``anc`` is a budget: the loader may use fewer, but the model charges that count.
    Ties go to fewer ancillas, then smaller J.
    """

    sel = selection_bits(num_addresses)
    js = [j] if j is not None else range(1, NUM_ANGLES + 1)
    ancs = [anc] if anc is not None else range(MIN_ANCILLA, max(TOFFOLI_BY_ANCILLA) + 1)
    rows = [r for jj in js for aa in ancs
            if (r := predict(jj, aa, brot, num_addresses)) is not None]
    rows.sort(key=lambda r: (r["product"], r["anc"], r["J"]))
    # keep only the best anc per J for display and selection
    best: dict[int, dict] = {}
    for r in rows:
        best.setdefault(r["J"], r)
    return sorted(best.values(), key=lambda r: (r["product"], r["anc"], r["J"]))


def choose(brot: int, num_addresses: int = REF_ADDRESSES, *, j: int | None = None,
           anc: int | None = None) -> tuple[int, int, list[dict]]:
    """``(J, anc, predicted table)``; raises ``ValueError`` if nothing fits under the cap."""

    rows = table(brot, num_addresses, j=j, anc=anc)
    if not rows:
        raise ValueError(f"no (J, ancilla) fits {QUBIT_CAP} qubits at brot {brot} "
                         f"(J={j or 'auto'}, ancillas={anc or 'auto'}; "
                         f"{selection_bits(num_addresses)} selection bits, >= {MIN_ANCILLA} "
                         "ancillas needed)")
    return rows[0]["J"], rows[0]["anc"], rows


def format_table(rows: list[dict], limit: int = 8) -> str:
    lines = ["  J  anc  K  qubits  pred T_total  pred Q_total  pred T*Q"]
    for r in rows[:limit]:
        lines.append(f"{r['J']:3d} {r['anc']:4d} {r['K']:2d} {r['qubits']:7d} "
                     f"{r['T']:13,.1f} {r['Q']:13d} {r['product']:12.4e}")
    return "\n".join(lines)
