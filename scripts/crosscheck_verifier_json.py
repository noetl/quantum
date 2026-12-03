#!/usr/bin/env python3
"""Recompute an official verifier's score from its own stdout JSON.

Give one or more files, each the stdout JSON of one official verifier run
(one task per file). The task is inferred from the keys, or pass ``--task``.
The score is recomputed with ``vqcc.formulas`` (OFFICIAL source) from the
JSON's scalar fields and compared with the JSON ``score`` at rel 1e-12.

Fields read (names from the verifier source, paths relative to the dataset root):

* invsqrt, verifiers/invsqrt/verify_submission_invsqrt.py:321-345:
  ``num_qubits``, ``toffoli_count``, ``t_count`` (the base count, not the
  total), ``rotation_count``, ``rotation_eps``; ``toffoli_equivalent`` is
  checked as an intermediate.
* dqi, verifiers/dqi/verify_submission_dqi.py:411-436: ``num_qubits``,
  ``toffoli_count``, ``effective_error_rate`` (the Clopper-Pearson bound);
  ``repetition_factor`` is checked as an intermediate.
* dfthcsos, verifiers/dfthcsos/verify.py:640-670: ``toffoli_count``,
  ``num_qubits``, and ``metrics.Lambda`` / ``metrics.E_gap``. When
  ``metrics`` is absent, ``lambda_eff`` is taken as printed and the report
  says so under ``note``. The verifier's NaN cross-check of ``lambda_eff``
  needs the full factorization and is not reproduced.

Output: one JSON object ``{task, verifier_score, recomputed, rel_error, ok,
...}`` for one file, a JSON list of them for several. Exit 0 only when every
file is ok, 1 on a mismatch, 2 on an unreadable or non-PASS document.
This reads no competition data and imports no kickmix.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.formulas import (  # noqa: E402
    FormulaError,
    FormulaSource,
    dfthcsos_cost,
    dqi_cost,
    dqi_repetition,
    invsqrt_official_cost,
    invsqrt_toffoli_equivalent,
    lambda_eff,
)

REL_TOL = 1e-12
OFFICIAL = FormulaSource.OFFICIAL


class CrosscheckError(ValueError):
    """The JSON cannot be cross-checked."""


def infer_task(doc: dict) -> str:
    if "rotation_count" in doc or "toffoli_equivalent" in doc:
        return "invsqrt"
    if "repetition_factor" in doc or "effective_error_rate" in doc:
        return "dqi"
    if "lambda_eff" in doc or "brot" in doc:
        return "dfthcsos"
    raise CrosscheckError("cannot infer the task from the keys; pass --task")


def _need(doc: dict, *names: str) -> None:
    missing = [n for n in names if n not in doc or doc[n] is None]
    if missing:
        raise CrosscheckError(f"missing field(s): {', '.join(missing)}")


def _close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=REL_TOL)


def recompute(task: str, doc: dict) -> tuple[float, dict]:
    """Return ``(recomputed score, extra report fields)``."""
    extra: dict = {}
    if task == "invsqrt":
        _need(doc, "num_qubits", "toffoli_count", "t_count")
        n_rot = doc.get("rotation_count") or 0
        eps = doc.get("rotation_eps")
        value = invsqrt_official_cost(
            doc["num_qubits"], doc["toffoli_count"], doc["t_count"], n_rot, eps
        )
        extra["inputs"] = {
            "num_qubits": doc["num_qubits"],
            "toffoli_count": doc["toffoli_count"],
            "t_base": doc["t_count"],
            "rotation_count": n_rot,
            "rotation_eps": eps,
        }
        if "toffoli_equivalent" in doc:
            equiv = invsqrt_toffoli_equivalent(doc["toffoli_count"], doc["t_count"], n_rot, eps)
            extra["toffoli_equivalent_ok"] = _close(equiv, doc["toffoli_equivalent"])
        return value, extra
    if task == "dqi":
        _need(doc, "num_qubits", "toffoli_count", "effective_error_rate")
        eps = doc["effective_error_rate"]
        value = dqi_cost(doc["num_qubits"], doc["toffoli_count"], eps, OFFICIAL)
        extra["inputs"] = {
            "num_qubits": doc["num_qubits"],
            "toffoli_count": doc["toffoli_count"],
            "effective_error_rate": eps,
        }
        if "repetition_factor" in doc:
            extra["repetition_factor_ok"] = _close(
                dqi_repetition(eps, OFFICIAL), doc["repetition_factor"]
            )
        return value, extra
    if task == "dfthcsos":
        _need(doc, "num_qubits", "toffoli_count")
        metrics = doc.get("metrics")
        if isinstance(metrics, dict) and "Lambda" in metrics and "E_gap" in metrics:
            lam, gap = metrics["Lambda"], metrics["E_gap"]
            value = dfthcsos_cost(gap, lam, doc["toffoli_count"], doc["num_qubits"], OFFICIAL)
            recomputed_lambda_eff = lambda_eff(gap, lam, OFFICIAL)
            extra["inputs"] = {
                "Lambda": lam,
                "E_gap": gap,
                "toffoli_count": doc["toffoli_count"],
                "num_qubits": doc["num_qubits"],
            }
            if "lambda_eff" in doc:
                extra["lambda_eff_ok"] = _close(recomputed_lambda_eff, doc["lambda_eff"])
            return value, extra
        _need(doc, "lambda_eff")
        extra["note"] = (
            "metrics.Lambda and metrics.E_gap not in the JSON; recomputed from "
            "the printed lambda_eff, so the sqrt expression was not re-evaluated"
        )
        extra["inputs"] = {
            "lambda_eff": doc["lambda_eff"],
            "toffoli_count": doc["toffoli_count"],
            "num_qubits": doc["num_qubits"],
        }
        return float(doc["lambda_eff"]) * float(doc["toffoli_count"]) * float(doc["num_qubits"]), extra
    raise CrosscheckError(f"unknown task {task!r}")


def check_document(doc: object, task: str | None = None) -> dict:
    if not isinstance(doc, dict):
        raise CrosscheckError("verifier output is not a JSON object")
    if doc.get("status") != "PASS":
        raise CrosscheckError(f"status is {doc.get('status')!r}, not PASS")
    if "score" not in doc:
        raise CrosscheckError("missing field: score")
    task = task or infer_task(doc)
    try:
        recomputed, extra = recompute(task, doc)
    except FormulaError as exc:
        raise CrosscheckError(f"formula refused the inputs: {exc}") from exc
    score = float(doc["score"])
    denom = abs(score) if score else 1.0
    rel_error = abs(recomputed - score) / denom
    ok = math.isclose(recomputed, score, rel_tol=REL_TOL)
    for key in ("toffoli_equivalent_ok", "repetition_factor_ok", "lambda_eff_ok"):
        if key in extra and not extra[key]:
            ok = False
    report = {
        "task": task,
        "verifier_score": score,
        "recomputed": recomputed,
        "rel_error": rel_error,
        "ok": ok,
        "source": OFFICIAL.value,
        "leaderboard_score": None,
    }
    report.update(extra)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="verifier stdout JSON files")
    parser.add_argument("--task", choices=("invsqrt", "dqi", "dfthcsos"),
                        help="task for every file (default: inferred per file)")
    args = parser.parse_args(argv)
    reports = []
    code = 0
    for path in args.files:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            report = check_document(doc, args.task)
        except (OSError, json.JSONDecodeError, CrosscheckError) as exc:
            reports.append({"file": str(path), "ok": False, "error": str(exc)})
            code = max(code, 2)
            continue
        report["file"] = str(path)
        reports.append(report)
        if not report["ok"]:
            code = max(code, 1)
    print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
