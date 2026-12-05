#!/usr/bin/env python3
"""Per-stage static Toffoli and qubit counts of the full dqi circuit (one build per stage).

    python scripts/dqi_stage_costs.py bm=slotfree bm_depth=1
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.dqi_circuit import DqiParams, build_dqi_circuit  # noqa: E402


def conv(v: str):
    if v == "None":
        return None
    try:
        return int(v)
    except ValueError:
        return v


def main():
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    kw = {k: conv(v) for k, v in kw.items()}
    stages = [a for a in sys.argv[1:] if "=" not in a] or [
        "alloc", "bm_forward", "omega", "chien", "omega_del", "bm_reverse", None]
    p = DqiParams(**kw)
    rows, prev = [], 0
    for st in stages:
        t0 = time.time()
        c = build_dqi_circuit(p, stop_after=st)
        tof = c.operation_statistics().num_toffoli_like
        rows.append({"stage": st or "total", "toffoli": tof, "delta": tof - prev,
                     "qubits": c.num_qubits, "ops": len(c), "build_s": round(time.time() - t0, 1)})
        prev = tof
        print(json.dumps(rows[-1]), flush=True)
    print(json.dumps({"params": p.variant(), "stages": rows}))


if __name__ == "__main__":
    main()
