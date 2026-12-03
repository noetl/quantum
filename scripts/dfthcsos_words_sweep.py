#!/usr/bin/env python3
"""Build and officially evaluate deterministic DFTHC-SOS angle-word tables.

Run this on MS-A2; the default output is outside the repository::

    python scripts/dfthcsos_words_sweep.py --profile balanced
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.dfthcsos_words import build_table, load_factorization_arrays  # noqa: E402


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


def _save(path: Path, baseline: Path, result: dict[str, Any]) -> None:
    params = load_factorization_arrays(baseline)
    params.update(
        W=np.asarray(result["W"], dtype=np.float32),
        H2_I=np.asarray(result["H2_I"], dtype=np.float32),
        tree_edges=np.asarray(result["tree_edges"], dtype=np.int64),
        angle_words=np.asarray(result["words"], dtype=np.int64),
        brot=np.asarray(result["brot"], dtype=np.int64),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **params)


def _parse_brots(text: str) -> list[int]:
    values = sorted({int(value) for value in text.split(",")})
    if not values or values[0] < 8 or values[-1] > 12:
        raise argparse.ArgumentTypeError("brots must be comma-separated values in 8..12")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA", "")),
    )
    parser.add_argument("--brots", type=_parse_brots, default=_parse_brots("8,9,10,11,12"))
    parser.add_argument("--profile", choices=("fast", "balanced", "thorough"), default="balanced")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / "scratch" / "vqcc-runs" / "dfthcsos" / "words",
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
    baseline = data_dir / "sample_submission" / "dfthcsos" / "submission.npz"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.json or args.output_dir / f"sweep-{args.profile}.json"
    rows: list[dict[str, Any]] = []

    for brot in args.brots:
        result = build_table(data_dir, brot, args.profile)
        digest = _artifact_hash(result)
        deterministic = None
        if args.check_determinism:
            repeated = build_table(data_dir, brot, args.profile)
            repeated_digest = _artifact_hash(repeated)
            deterministic = digest == repeated_digest
            if not deterministic:
                raise RuntimeError(
                    f"brot {brot} is not deterministic: {digest} != {repeated_digest}"
                )
        path = args.output_dir / f"brot{brot}-{args.profile}-best.npz"
        _save(path, baseline, result)
        row = {
            "brot": brot,
            "profile": args.profile,
            "tree": "baseline_log_depth",
            "with_refit": _metrics(result["metrics"]),
            "without_refit": _metrics(result["metrics_without_refit"]),
            "feasible_19p5mHa": bool(result["feasible"]),
            "runtime_s": float(result["runtime_s"]),
            "sha256_words_weights": digest,
            "deterministic_repeat": deterministic,
            "npz": str(path),
        }
        rows.append(row)
        metrics = row["with_refit"]
        print(
            f"{brot:2d}  e1={1000*metrics['error_1']:8.4f}  "
            f"e2={1000*metrics['error_2']:8.4f} mHa  "
            f"Lambda={metrics['Lambda']:10.5f}  gap={metrics['E_gap']:8.5f}  "
            f"lambda_eff={metrics['lambda_eff']:9.5f}  "
            f"feasible={row['feasible_19p5mHa']}  runtime={row['runtime_s']:.1f}s",
            flush=True,
        )

    payload = {
        "profile": args.profile,
        "data_dir": str(data_dir),
        "acceptance_margins": {"max_error_ha": 0.0195, "min_E_gap": 3.9200, "min_Lambda": 49.0},
        "rows": rows,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"json={json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
