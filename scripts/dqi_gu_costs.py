#!/usr/bin/env python3
"""Print the Gu-style decoder cost table (``vqcc/dqi_gu_model.py``), the score against current
main under three R / knob scenarios, and the sensitivity (break-even T, +5 %, +15 %).

    python scripts/dqi_gu_costs.py [--json]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.dqi_gu_model import (CURRENT, NUM, PAPER, R_TABLE, GuOptions, Gu2Options, geomean,  # noqa: E402
                               rate_R, ratio, summary, summary2)

# gu2 failure rate (scripts/dqi_gu_rates.py --proto 2, 2.4e6 shots, depth 1): 66 BM dirty + 21
# stack overflows = 87 -> 3.71 expected failures per 102,400 verifier shots.  gu3 rerun with the
# new ``ring_read`` class and the even-round top mask (same seeds): unchanged, 87 (the 6 ring_read
# shots of the 2e6 run are all stack overflows already).
GU2_EXPECTED = 87 * 102_400 / 2_400_000

# measured failure rates (scripts/dqi_gu_rates.py, 4e5 shots): BM 9 / 4e5 (dirty), Euclid with
# depth 1: 1 / 4e5 stack overflow, depth 2: 0; no wrong values.  Expected failures in the
# verifier's 102,400 shots ~ 2.3 -> R between R(1) (lucky) and R(3) (unlucky).
SCENARIOS = {
    "optimistic": (dataclasses.replace(GuOptions(), product_muls=100, eu_rev_extra=0), R_TABLE[1]),
    "central": (GuOptions(), R_TABLE[2]),
    "conservative": (GuOptions(eu_depth=2), 1.2055843),   # R(3)
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--design", choices=("gu1", "gu2"), default="gu2")
    args = ap.parse_args()
    if args.design == "gu2":
        return main_gu2(args)
    out = {}
    for name, (o, R) in SCENARIOS.items():
        s = summary(o, R)
        be_T = NUM / (CURRENT_RATIO() * R * s["Q"] ** 2)
        out[name] = dict(Q=s["Q"], T=s["T"], R=R, ratio=s["ratio"], geomean=s["geomean"],
                         breakeven_T=be_T, margin=be_T / s["T"] - 1,
                         ratio_T5=ratio(s["Q"], 1.05 * s["T"], R), ratio_T15=ratio(s["Q"], 1.15 * s["T"], R),
                         geomean_T5=geomean(ratio(s["Q"], 1.05 * s["T"], R)),
                         geomean_T15=geomean(ratio(s["Q"], 1.15 * s["T"], R)),
                         stages=s["stages"], timeline=s["timeline"])
    if args.json:
        print(json.dumps(out, indent=1))
        return
    c = out["central"]
    print(f"{'stage':18s} {'T':>9s} {'paper':>9s}  basis     note")
    for st in c["stages"]:
        print(f"{st['stage']:18s} {st['T']:9,d} {PAPER.get(st['stage'], ''):>9}  {st['basis']:9s} {st['note']}")
    print(f"{'total':18s} {c['T']:9,d} {PAPER['total']:9,d}")
    print()
    for p in c["timeline"]:
        print(f"  {p['phase']:16s} live {p['live']:5d} + transient {p['transient']:3d} = {p['peak']:5d}")
    print()
    cur = ratio(CURRENT["Q"], CURRENT["T"], CURRENT["R"])
    print(f"current main: Q {CURRENT['Q']} T {CURRENT['T']:,} R {CURRENT['R']} -> {cur:.4f}x, geomean {geomean(cur):.4f}")
    for name, d in out.items():
        print(f"{name:12s}: Q {d['Q']} T {d['T']:,} R {d['R']:.5f} -> {d['ratio']:.4f}x geomean {d['geomean']:.4f}; "
              f"break-even T {d['breakeven_T']:,.0f} (margin {100 * d['margin']:+.1f}%); "
              f"+5% T {d['ratio_T5']:.3f}x, +15% T {d['ratio_T15']:.3f}x")


def main_gu2(args):
    o = Gu2Options()
    s = summary2(o)
    lam = GU2_EXPECTED
    Rs = {"R(3)": R_TABLE[3], "R(4)": R_TABLE[4], "R(expected %.2f)" % lam: rate_R(lam),
          "R(+1 sigma %.2f)" % (lam + lam ** 0.5): rate_R(lam + lam ** 0.5)}
    out = dict(Q=s["Q"], T=s["T"], stages=s["stages"], timeline=s["timeline"],
               scores={k: dict(R=v, ratio=ratio(s["Q"], s["T"], v), geomean=geomean(ratio(s["Q"], s["T"], v)))
                       for k, v in Rs.items()},
               gate_T_at_Q=NUM / (R_TABLE[3] * s["Q"] ** 2 * 12.2))
    if args.json:
        print(json.dumps(out, indent=1))
        return
    print(f"{'stage':18s} {'T':>9s} {'paper':>9s}  basis                  note")
    for st in s["stages"]:
        print(f"{st['stage']:18s} {st['T']:9,d} {PAPER.get(st['stage'], ''):>9}  {st['basis']:22s} {st['note']}")
    print(f"{'total':18s} {s['T']:9,d} {PAPER['total']:9,d}")
    for p in s["timeline"]:
        print(f"  {p['phase']:16s} live {p['live']:5d} + transient {p['transient']:3d} = {p['peak']:5d}")
    cur = ratio(CURRENT["Q"], CURRENT["T"], CURRENT["R"])
    print(f"current main: {cur:.4f}x geomean {geomean(cur):.4f}")
    for k, d in out["scores"].items():
        print(f"gu2 Q {s['Q']} T {s['T']:,} {k:22s} R {d['R']:.6f} -> {d['ratio']:.4f}x geomean {d['geomean']:.4f}")
    print(f"gate (12.2x at R(3)) T <= {out['gate_T_at_Q']:,.0f} at Q {s['Q']}")


def CURRENT_RATIO():
    return ratio(CURRENT["Q"], CURRENT["T"], CURRENT["R"])


if __name__ == "__main__":
    main()
