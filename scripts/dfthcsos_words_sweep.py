#!/usr/bin/env python3
"""Sweep compressed DFTHC-SOS factorizations and angle widths on MS-A2.

Run this on MS-A2; the default output is outside the repository::

    python scripts/dfthcsos_words_sweep.py --profile balanced

Every ``comp_R*_C30.npz`` currently present in ``~/scratch/dfth2`` is
processed. Re-running the command naturally picks up later files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.dfthcsos_words import (  # noqa: E402
    E_GAP_FEASIBLE_FLOOR,
    ERROR1_FEASIBLE_LIMIT,
    ERROR2_FEASIBLE_LIMIT,
    LAMBDA_FEASIBLE_FLOOR,
    build_table,
    load_factorization_arrays,
)


def _artifact_hash(result: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in ("words", "tree_edges", "W", "H2_I"):
        array = np.ascontiguousarray(result[key])
        digest.update(key.encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _metrics(metrics: dict[str, Any]) -> dict[str, float | bool]:
    return {
        key: (bool(value) if isinstance(value, (bool, np.bool_)) else float(value))
        for key, value in metrics.items()
    }


def _save(path: Path, result: dict[str, Any]) -> None:
    """Write exactly the compact ``--words-npz`` table contract."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        words=np.asarray(result["words"], dtype=np.int64),
        tree_edges=np.asarray(result["tree_edges"], dtype=np.int64),
        W=np.asarray(result["W"], dtype=np.float32),
        H2_I=np.asarray(result["H2_I"], dtype=np.float32),
        brot=np.asarray(result["brot"], dtype=np.int64),
    )


def _parse_brots(text: str) -> list[int]:
    values = sorted({int(value) for value in text.split(",")})
    if not values or values[0] < 8 or values[-1] > 12:
        raise argparse.ArgumentTypeError("brots must be comma-separated values in 8..12")
    return values


def _parse_ranks(text: str) -> set[int]:
    try:
        values = {int(value) for value in text.split(",") if value.strip()}
    except ValueError as error:
        raise argparse.ArgumentTypeError("ranks must be comma-separated integers") from error
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("ranks must be positive")
    return values


def _factorization_shape(path: Path) -> tuple[int, int, int]:
    params = load_factorization_arrays(path)
    return tuple(int(value) for value in params["W"].shape)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA", "")),
    )
    parser.add_argument("--brots", type=_parse_brots, default=_parse_brots("8,9,10"))
    parser.add_argument("--profile", choices=("fast", "balanced", "thorough"), default="balanced")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path.home() / "scratch" / "dfth2",
        help="directory containing comp_R*_C30.npz research checkpoints",
    )
    parser.add_argument("--pattern", default="comp_R*_C30.npz")
    parser.add_argument("--ranks", type=_parse_ranks, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / "scratch" / "dfth2" / "tables",
    )
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--check-determinism",
        action="store_true",
        help="build every requested width twice and require identical array hashes",
    )
    args = parser.parse_args(argv)
    if not str(args.data_dir):
        parser.error("--data-dir or VQCC_DATA_DIR/DATA is required")

    data_dir = args.data_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.json or args.output_dir / f"sweep-{args.profile}.json"
    rows: list[dict[str, Any]] = []

    payload = {
        "profile": args.profile,
        "data_dir": str(data_dir),
        "acceptance_margins": {
            "max_error_1_ha": ERROR1_FEASIBLE_LIMIT,
            "max_error_2_ha": ERROR2_FEASIBLE_LIMIT,
            "min_E_gap": E_GAP_FEASIBLE_FLOOR,
            "min_Lambda": LAMBDA_FEASIBLE_FLOOR,
        },
        "rows": rows,
    }

    factorizations = sorted(args.input_dir.expanduser().glob(args.pattern))
    if args.ranks is not None:
        rank_pattern = re.compile(r"(?:^|_)R(\d+)(?:_|\.)")
        factorizations = [
            path
            for path in factorizations
            if (match := rank_pattern.search(path.name)) and int(match.group(1)) in args.ranks
        ]
    if not factorizations:
        parser.error(f"no {args.pattern!r} files found in {args.input_dir.expanduser()}")

    for factorization in factorizations:
        rank, bases, copies = _factorization_shape(factorization)
        for brot in args.brots:
            try:
                result = build_table(
                    data_dir,
                    brot,
                    args.profile,
                    factorization=factorization,
                )
                digest = _artifact_hash(result)
                deterministic = None
                if args.check_determinism:
                    repeated = build_table(
                        data_dir,
                        brot,
                        args.profile,
                        factorization=factorization,
                    )
                    repeated_digest = _artifact_hash(repeated)
                    deterministic = digest == repeated_digest
                    if not deterministic:
                        raise RuntimeError(
                            f"R{rank} brot {brot} is not deterministic: "
                            f"{digest} != {repeated_digest}"
                        )
                path = args.output_dir / f"R{rank}_b{brot}.npz"
                _save(path, result)
                row = {
                    "R": rank,
                    "B": bases,
                    "C": copies,
                    "brot": brot,
                    "factorization": str(factorization),
                    "profile": args.profile,
                    "tree": "baseline_log_depth",
                    "with_refit": _metrics(result["metrics"]),
                    "without_refit": _metrics(result["metrics_without_refit"]),
                    "feasible": bool(result["feasible"]),
                    "runtime_s": float(result["runtime_s"]),
                    "sha256_words_weights": digest,
                    "deterministic_repeat": deterministic,
                    "diagnostics": result.get("diagnostics", {}),
                    "npz": str(path),
                }
                rows.append(row)
                metrics = row["with_refit"]
                print(
                    f"R={rank:2d} B={bases:3d} C={copies:2d} b={brot:2d}  "
                    f"e1={1000*metrics['error_1']:8.4f}  "
                    f"e2={1000*metrics['error_2']:8.4f} mHa  "
                    f"Lambda={metrics['Lambda']:10.5f}  gap={metrics['E_gap']:8.5f}  "
                    f"lambda_eff={metrics['lambda_eff']:9.5f}  "
                    f"feasible={row['feasible']}  runtime={row['runtime_s']:.1f}s",
                    flush=True,
                )
            except Exception as error:  # keep a long sweep useful when one point fails
                row = {
                    "R": rank,
                    "B": bases,
                    "C": copies,
                    "brot": brot,
                    "factorization": str(factorization),
                    "profile": args.profile,
                    "error": f"{type(error).__name__}: {error}",
                }
                rows.append(row)
                print(f"R={rank} b={brot} ERROR {row['error']}", flush=True)
            payload["rows"] = rows
            _write_json(json_path, payload)

    _write_json(json_path, payload)
    print(f"json={json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
