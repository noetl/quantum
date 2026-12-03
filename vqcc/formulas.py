"""Labeled cost formulas for the three VQCC tasks.

Every function evaluates the inputs it is given under a named source.

* ``OFFICIAL`` (the default) follows the competition verifier source in the
  dataset's ``verifiers/`` directory. Spec FR-004 says the verifier overrides
  the other two sources. Paths below are relative to the dataset root.
* ``PAPER`` is the companion paper (arXiv:2610.23832). For dqi equation 43 and
  dfthcsos equation 44 it is numerically identical to ``OFFICIAL``; it is kept
  as a separate label for history and is an alias in behaviour.
* ``HUB`` is the team hub rendering. It disagrees with the verifier on dqi
  ``R`` and on dfthcsos ``lambda_eff``. It is kept for history only.

Nothing here is a leaderboard score or a result produced by this repository.
The verifiers print one score per task and define no aggregate (FR-008).
"""

from __future__ import annotations

import math
from enum import Enum

# Strict floors, verifiers/dfthcsos/verify.py:129-130 (equality fails):
# Lambda must be greater than 49.0 Ha and E_gap greater than 3.914898 Ha.
# The hub and the paper list the same two numbers.
LAMBDA_FLOOR_HA = 49.0
E_GAP_FLOOR_HA = 3.914898
QUBIT_CAP = 128
FROBENIUS_TOLERANCE_HA = 0.020  # 20 mHa

# verifiers/invsqrt/verify_submission_invsqrt.py:65, a T gate is priced at 1/4 Toffoli.
T_PER_TOFFOLI = 4
# verifiers/dqi/verify_submission_dqi.py:133, R is defined only below this error rate.
DQI_EPS_LIMIT = 1.0 / 16.0

TASKS = ("invsqrt", "dqi", "dfthcsos")


class FormulaSource(str, Enum):
    """Which published write-up a formula follows."""

    HUB = "hub"
    PAPER = "paper"
    OFFICIAL = "official"


#: Documented default for dqi_repetition, dqi_cost, lambda_eff, dfthcsos_cost.
DEFAULT_SOURCE = FormulaSource.OFFICIAL


class FormulaError(ValueError):
    """The inputs do not define a finite cost under the chosen source."""


def invsqrt_cost(qubits: int, toffoli: float, t_gates: float) -> float:
    """Return Q × (Toffoli + T/4).

    This is the shared expression only. The verifier prices non-Clifford
    rotations into the T count first (``invsqrt_official_cost``). This
    function does not do that pricing; pass a T count that already includes
    it, or use ``invsqrt_official_cost``.
    """

    _nonnegative("qubits", qubits)
    _nonnegative("toffoli", toffoli)
    _nonnegative("t_gates", t_gates)
    return float(qubits) * (float(toffoli) + float(t_gates) / 4.0)


def invsqrt_rotation_t_count(eps: float) -> float:
    """Return the T cost of one synthesized rotation with error ``eps`` radians.

    ``0.56 * log2(1/eps) + 5.3``, verifiers/invsqrt/verify_submission_invsqrt.py:148-149.
    """

    if not (math.isfinite(eps) and eps > 0.0):
        raise FormulaError("rotation eps must be a positive finite number")
    return 0.56 * math.log2(1.0 / float(eps)) + 5.3


def invsqrt_official_t_count(
    t_base: float, rotation_count: float, rotation_eps: float | None
) -> float:
    """Return ``t_base + rotation_count * rotation_t_count(rotation_eps)``.

    ``t_base`` is the JSON ``t_count`` field (the verifier prints the base,
    not the total). With no rotations ``rotation_eps`` is not used.
    """

    _nonnegative("t_base", t_base)
    _nonnegative("rotation_count", rotation_count)
    if not rotation_count:
        return float(t_base)
    if rotation_eps is None:
        raise FormulaError("rotation_eps is required when rotation_count > 0")
    return float(t_base) + float(rotation_count) * invsqrt_rotation_t_count(rotation_eps)


def invsqrt_toffoli_equivalent(
    toffoli_count: float,
    t_base: float,
    rotation_count: float,
    rotation_eps: float | None,
) -> float:
    """Return ``toffoli_count + t_count / 4`` with rotations priced (JSON ``toffoli_equivalent``)."""

    _nonnegative("toffoli_count", toffoli_count)
    t_total = invsqrt_official_t_count(t_base, rotation_count, rotation_eps)
    return float(toffoli_count) + t_total / T_PER_TOFFOLI


def invsqrt_official_cost(
    qubits: int,
    toffoli_count: float,
    t_base: float,
    rotation_count: float,
    rotation_eps: float | None,
) -> float:
    """Return the verifier's invsqrt score ``Q * toffoli_equivalent``.

    verifiers/invsqrt/verify_submission_invsqrt.py:316-328.
    """

    _nonnegative("qubits", qubits)
    return float(qubits) * invsqrt_toffoli_equivalent(
        toffoli_count, t_base, rotation_count, rotation_eps
    )


def dqi_repetition(
    epsilon: float, source: FormulaSource = DEFAULT_SOURCE
) -> float:
    """Return R(ε) under one source.

    Official (and paper equation 43), verifiers/dqi/verify_submission_dqi.py:130-136:
        R(ε) = ln 2 / (−ln(1/2 + 2√ε)),  0 ≤ ε < 1/16, R(0) = 1
    Hub, historical, disagrees with the verifier:
        R(ε) = ln 2 − ln(1/2 + 2ε)
    ε outside [0, 1/16) raises ``FormulaError`` under OFFICIAL and PAPER.
    """

    source = _source(source)
    if not math.isfinite(epsilon) or epsilon < 0:
        raise FormulaError("epsilon must be finite and non-negative")
    if source is FormulaSource.HUB:
        # The hub marks this rendering unconfirmed.
        argument = 0.5 + 2.0 * float(epsilon)
        if argument <= 0.0:
            raise FormulaError("hub R is undefined for this epsilon")
        return math.log(2.0) - math.log(argument)
    if float(epsilon) >= DQI_EPS_LIMIT:
        raise FormulaError(
            "R is defined only for 0 <= epsilon < 1/16 "
            "(verifiers/dqi/verify_submission_dqi.py:133; arXiv:2610.23832 section III.2.3)"
        )
    if float(epsilon) == 0.0:
        return 1.0  # verifier returns exactly 1.0
    inside = 0.5 + 2.0 * math.sqrt(float(epsilon))
    if inside >= 1.0:
        raise FormulaError("paper R is undefined for this epsilon")
    return math.log(2.0) / (-math.log(inside))


def dqi_cost(
    qubits: int,
    toffoli: float,
    epsilon_plus: float,
    source: FormulaSource = DEFAULT_SOURCE,
) -> float:
    """Return R(ε⁺) × Q² × T under one source.

    Official: ``T`` is the mean per-shot Toffoli count over the verified shots
    (JSON ``toffoli_count``), not ``max_toffoli_count``; ``ε⁺`` is the
    Clopper-Pearson upper bound (JSON ``effective_error_rate``), not the
    empirical rate. verifiers/dqi/verify_submission_dqi.py:395-436.
    """

    _nonnegative("qubits", qubits)
    _nonnegative("toffoli", toffoli)
    repetition = dqi_repetition(epsilon_plus, source)
    return repetition * (float(qubits) ** 2) * float(toffoli)


def lambda_eff(
    e_gap_ha: float,
    lambda_ha: float,
    source: FormulaSource = DEFAULT_SOURCE,
) -> float:
    """Return λ_eff in Hartree under one source.

    Official (and paper equation 44),
    verifiers/dfthcsos/scoreinfra/dfthc_math.py:361-363 and verify.py:54:
        λ_eff = sqrt(E_gap (2Λ − E_gap)),  valid for 0 < E_gap ≤ 2Λ
    Hub, historical, no square root:
        λ_eff = E_gap (2Λ − E_gap)

    The verifier also reports NaN when a high-precision cross-check of
    λ_eff disagrees (rel 1e-6); that needs the full factorization and cannot
    be reproduced from the two scalars.
    """

    source = _source(source)
    if not (math.isfinite(e_gap_ha) and math.isfinite(lambda_ha)):
        raise FormulaError("E_gap and Lambda must be finite")
    if source is not FormulaSource.HUB and not (
        0.0 < float(e_gap_ha) <= 2.0 * float(lambda_ha)
    ):
        raise FormulaError("E_gap must lie in (0, 2*Lambda] (verifier gap_in_domain)")
    product = float(e_gap_ha) * (2.0 * float(lambda_ha) - float(e_gap_ha))
    if product < 0.0:
        raise FormulaError("E_gap * (2*Lambda - E_gap) is negative")
    if source is FormulaSource.HUB:
        return product
    return math.sqrt(product)


def dfthcsos_cost(
    e_gap_ha: float,
    lambda_ha: float,
    t_count: float,
    qubits: float,
    source: FormulaSource = DEFAULT_SOURCE,
) -> float:
    """Return λ_eff × T_total × Q_total under one source.

    T_total and Q_total (JSON ``toffoli_count`` and ``num_qubits``) include
    the verifier's heuristic costs for Outer, Inner and Givens rotations plus
    the simulated angle circuits (verifiers/dfthcsos/verify.py:50-70). This
    function does not build those pieces. Pass the totals you already have.

    Under OFFICIAL and PAPER the strict floors are enforced as in the
    verifier (verify.py:120-130, 363-381): ``Lambda <= 49.0`` or
    ``E_gap <= 3.914898`` (equality included) raises ``FormulaError``.
    The 128-qubit cap applies to each ANGLE_k circuit, not to ``qubits``
    here, so it is not checked.
    """

    _nonnegative("t_count", t_count)
    _nonnegative("qubits", qubits)
    if _source(source) is not FormulaSource.HUB:
        hits = dfthcsos_floor_violations(lambda_ha=lambda_ha, e_gap_ha=e_gap_ha)
        if hits:
            raise FormulaError("; ".join(hits))
    return lambda_eff(e_gap_ha, lambda_ha, source) * float(t_count) * float(qubits)


def dfthcsos_floor_violations(*, lambda_ha: float, e_gap_ha: float) -> list[str]:
    """Return the strict-floor failures exactly as the verifier decides them.

    verifiers/dfthcsos/verify.py:363-370: a value that is not finite or is
    ``<=`` its floor is rejected, so equality fails.
    """

    reasons = []
    for name, value, floor in (
        ("Lambda", lambda_ha, LAMBDA_FLOOR_HA),
        ("E_gap", e_gap_ha, E_GAP_FLOOR_HA),
    ):
        if not math.isfinite(value) or value <= floor:
            reasons.append(f"{name} = {value!r} must be finite and > {floor} (strict floor)")
    return reasons


def dfthcsos_constraint_notes(
    *,
    qubits: int | None = None,
    lambda_ha: float | None = None,
    e_gap_ha: float | None = None,
) -> list[str]:
    """Return human-readable constraint hits. Empty means no hit was detected.

    These compare the caller's numbers with the published caps. They are not
    a measurement of a circuit in this repository.
    """

    notes: list[str] = []
    if qubits is not None and qubits > QUBIT_CAP:
        notes.append(
            f"qubit cap: {qubits} exceeds {QUBIT_CAP} "
            "(hub and arXiv:2610.23832)"
        )
    if lambda_ha is not None and lambda_ha <= LAMBDA_FLOOR_HA:
        notes.append(
            f"paper floor: Lambda {lambda_ha} Ha is not greater than "
            f"{LAMBDA_FLOOR_HA} Ha"
        )
    if e_gap_ha is not None and e_gap_ha <= E_GAP_FLOOR_HA:
        notes.append(
            f"paper floor: E_gap {e_gap_ha} Ha is not greater than "
            f"{E_GAP_FLOOR_HA} Ha"
        )
    return notes


# specs/001-noetl-pipeline/spec.md FR-008, FR-009, and FR-016.
# The hub expression is not a leaderboard return, and the spec defines no
# numeric refcost constants.
HUB_AGGREGATE_GAP = (
    "FR-008 is resolved with a residual in specs/001-noetl-pipeline/spec.md: "
    "the official verifiers/ print one score per task and define no "
    "aggregate; the leaderboard aggregate is computed by Kaggle's hosted "
    "metric, which is not in the dataset. The hub geometric mean of "
    "refcost/cost over invsqrt, dqi, and dfthcsos stays unconfirmed, and the "
    "paper states no aggregate. FR-009 emits that mean "
    "only on an explicit request, labels it unconfirmed, and forbids writing "
    "it to the LB column. FR-016 keeps leaderboard_score null when no "
    "leaderboard return was supplied. The spec does not define numeric "
    "refcost values, so they are not filled in here."
)


def geometric_mean_ratio(refcosts: dict[str, float], costs: dict[str, float]) -> float:
    """Evaluate the hub's aggregate expression.

    The hub writes

        Score = (Π_b refcost_b / cost_b) ^ (1/3)

    over invsqrt, dqi, and dfthcsos, and marks it unconfirmed. The paper
    does not state this aggregate, and no file under verifiers/ defines one.
    Opt-in only: callers must label the result unconfirmed and must not store
    it as a leaderboard score (FR-008, FR-009, FR-016).
    """

    product = 1.0
    for task in TASKS:
        if task not in refcosts or task not in costs:
            raise FormulaError(f"missing refcost or cost for {task}")
        ref = float(refcosts[task])
        cost = float(costs[task])
        if ref <= 0.0 or cost <= 0.0:
            raise FormulaError("refcost and cost must be positive")
        product *= ref / cost
    return product ** (1.0 / 3.0)


def unconfirmed_hub_aggregate(
    refcosts: dict[str, float],
    costs: dict[str, float],
) -> dict[str, object]:
    """Return the hub geometric mean without calling it a leaderboard score.

    ``refcosts`` and ``costs`` must be supplied by the caller. This function
    does not invent reference costs. ``leaderboard_score`` is always null
    (spec FR-009 and FR-016).
    """

    value = geometric_mean_ratio(refcosts, costs)
    return {
        "requested": True,
        "computed": True,
        "unconfirmed": True,
        "source": "hub",
        "expression": "(prod refcost/cost) ** (1/3)",
        "inputs": {
            "refcosts": {task: float(refcosts[task]) for task in TASKS},
            "costs": {task: float(costs[task]) for task in TASKS},
        },
        "value": value,
        "leaderboard_score": None,
        "spec": "specs/001-noetl-pipeline/spec.md FR-008, FR-009, FR-016",
        "note": (
            "Hub geometric mean of caller-supplied refcosts and costs. "
            "Unconfirmed. Not written to leaderboard_score."
        ),
    }


def _source(source: FormulaSource | str) -> FormulaSource:
    if isinstance(source, FormulaSource):
        return source
    try:
        return FormulaSource(source)
    except ValueError as exc:
        raise FormulaError("source must be 'official', 'paper' or 'hub'") from exc


def _nonnegative(name: str, value: float) -> None:
    if value < 0:
        raise FormulaError(f"{name} must be non-negative")
