#!/usr/bin/env python3
"""Refit the invsqrt coefficient tables and (re)write the committed frozen file.

Only run this when the parameters or the fitter change on purpose; it changes the circuit
hash.  Usage: python scripts/freeze_invsqrt_coeffs.py [--k 9 --degree 2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.invsqrt_circuit import InvSqrtParams, freeze_tables  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    path = freeze_tables(InvSqrtParams())
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
