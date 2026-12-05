#!/usr/bin/env python3
"""Compress the baseline dfthcsos factorization: C-truncation, then group dropping with refits.

    python scripts/dfthcsos_compress.py --data-dir $DATA --C 30 --targets 56,48,40,32,24 \\
        --out ~/scratch/dfth2/comp

Writes ``<out>_R<R>_C<C>.npz`` (U, w, Woff, err2) outside the repo (see vqcc/dfthcsos_fit.py;
group dropping with refits is the technique published by Ahmed Berat Ozer, own implementation).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from vqcc import dfthcsos_fit as fit
    from vqcc.generate_common import _data_dir

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir")
    ap.add_argument("--C", type=int, default=30)
    ap.add_argument("--targets", default="56,48,40,36,32,28,26,24")
    ap.add_argument("--per-drop-iters", type=int, default=150)
    ap.add_argument("--save-iters", type=int, default=1500)
    ap.add_argument("--maxcor", type=int, default=30, help="L-BFGS memory of every refit")
    ap.add_argument("--out", required=True, help="output prefix (outside the repository)")
    a = ap.parse_args(argv)
    root = _data_dir(a.data_dir, ROOT)
    targets = [int(t) for t in a.targets.split(",") if t]  # "" = only the C-truncated start
    fit.compress(root, a.C, targets, a.per_drop_iters, a.save_iters, os.path.expanduser(a.out),
                 maxcor=a.maxcor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
