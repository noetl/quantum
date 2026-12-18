"""Bounded dfthcsos R10 / B129 / C48-C52 GPU sweep.

Research script, not part of the default pipeline.  Arms, in priority order:

  1. C48: continuous floor from a column *drop* (R10 C52 start) and from a column *pad* (R10 C44
     start); the lower floor is snapped with word240x6, and, if that lands <= 20.2 mHa with budget
     left, again with the stronger word320x6 arm.
  2. C50 (conditional): only if no C48 arm snapped to <= 19.7 mHa; drop from C52, word240x6.
  3. C52 strong: longer continuous refit of the C52 start, then word320x6.

Snapped tables under the polish thresholds are queued for the background hard-grid polish and
lambda refit (CPU, runs while the GPU fits).  Every stage appends a row to OUT/results.jsonl; wall
time guards skip optional arms instead of overrunning.  Importing this module has no side effects
(no DATA, CUDA or torch needed).

usage (DATA exported):
    python sweep_driver.py [--out DIR] [--src REPO] [--c52 NAME] [--c44 NAME] [--smoke]
                           [--c48-budget-min 32] [--c50-budget-min 42] [--c52-budget-min 42]
inputs OUT/inputs/<name>.npz hold arrays U (R,B,76) and w (R,B,C).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sub12  # noqa: E402

SHAPE_C48, SHAPE_C50, SHAPE_C52 = (10, 129, 48), (10, 129, 50), (10, 129, 52)
SNAP_GATE_CONT = 14.8        # skip quantisation when the continuous floor is above this (mHa)
POLISH_C48, POLISH_C50, POLISH_C52 = 21.0, 21.0, 19.5   # queue for polish when snapped <= this
C48_STRONG_IF = 20.2         # try the 320x6 arm if the 240x6 snap landed here or lower
C48_STRONG_POLISH = 20.5
C50_FALLBACK_IF = 19.7       # C50 runs only if the best C48 snap is above this


class Budget:
    """Wall-clock minutes since construction (injectable clock for tests)."""

    def __init__(self, clock=time.time):
        self.clock, self.t0 = clock, clock()

    def minutes(self) -> float:
        return (self.clock() - self.t0) / 60.0

    def left(self, limit_min: float) -> bool:
        return self.minutes() < limit_min


def should_snap(cont_err2: float, gate: float = SNAP_GATE_CONT) -> bool:
    return cont_err2 <= gate


def pick_best(arms):
    """arms: list of (err2, label, state); lowest continuous floor first."""
    return sorted(arms, key=lambda a: a[0])[0]


def want_c50(c48_best_snap: float, budget: Budget, limit_min: float) -> bool:
    """Fallback C50 arm: no clean C48 snap (including none at all) and wall time left."""
    return c48_best_snap > C50_FALLBACK_IF and budget.left(limit_min)


def load_cont(name):
    import numpy as np
    rf = sub12._rf()
    z = np.load(sub12.inputs_dir() / name)
    return {"u": rf.unit(rf.t64(z["U"])), "w": rf.t64(z["w"])}


def save_cont(label, st):
    import numpy as np
    np.savez(sub12.runs_dir() / f"{label}_cont.npz", U=st["u"].cpu().numpy(), w=st["w"].cpu().numpy())
    sub12.record(label=label, shape=list(st["shape"]), stage="continuous", err2=st["e"], lam_h2=st["lh2"],
                 secs=st["secs"])
    sub12.log(f"  CONTINUOUS FLOOR {label}: {st['e']:.4f} mHa lam_h2 {st['lh2']:.1f} ({st['secs']}s)")


def _empty_cache():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(args, budget=None):
    import numpy as np  # noqa: F401
    import torch
    budget = budget or Budget()
    q = sub12.PolishQueue().start()
    smoke = args.smoke
    cont_steps, cont_cap = (4, 20) if smoke else (600, 240)
    s240, s320 = (8, 8) if smoke else (240, 320)
    nsteps = 1 if smoke else 6
    try:
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        sub12.log(f"=== R10 C48-C52 SWEEP START torch {torch.__version__} {dev} smoke={smoke} ===")
        c52_src, c44_src = load_cont(args.c52), load_cont(args.c44)
        sub12.log(f"inputs: {args.c52} {sub12.pb_for(*SHAPE_C52).err(c52_src['u'], c52_src['w']):.4f} mHa, "
                  f"{args.c44} {sub12.pb_for(10, 129, 44).err(c44_src['u'], c44_src['w']):.4f} mHa")

        def derive_arm(label, src, shape):
            t = time.time()
            sub12.log(f"=== {label} {shape} ===")
            st = sub12.derive(src, shape, cont_steps=cont_steps, cont_cap=cont_cap,
                              **({"screen_steps": 2, "screen_cap": 10, "keep_top": 1} if smoke else {}))
            st.update(shape=shape, secs=round(time.time() - t))
            save_cont(label, st)
            _empty_cache()
            return st

        def maybe_snap(label, st, shape, stages, nu_frac, polish_below):
            """Snap st if its floor passes the gate; queue for polish. Returns snapped err2 or None."""
            if not should_snap(st["e"]):
                sub12.log(f"{label}: continuous {st['e']:.4f} > {SNAP_GATE_CONT} mHa -> skip snap")
                sub12.record(label=label, shape=list(shape), stage="skipped",
                             reason=f"continuous {st['e']:.4f} > {SNAP_GATE_CONT}")
                return None
            c = sub12.snap(label, st, shape, stages=stages, steps=nsteps, nu_frac=nu_frac)
            _empty_cache()
            if c is None:
                return None
            if c["snapped"] <= polish_below:
                q.put(c)
            return c["snapped"]

        # 1. C48: drop vs pad floors, snap the better one
        arms = []
        for label, src in (("R10C48_drop", c52_src), ("R10C48_pad", c44_src)):
            st = derive_arm(label, src, SHAPE_C48)
            arms.append((st["e"], label, st))
        e48, lbl48, st48 = pick_best(arms)
        sub12.log(f"best C48 continuous: {lbl48} {e48:.4f} mHa ({budget.minutes():.1f}m)")
        best_snap = float("inf")
        s = maybe_snap(lbl48, st48, SHAPE_C48, s240, 0.3, POLISH_C48)
        if s is not None:
            best_snap = s
            if s <= C48_STRONG_IF and budget.left(args.c48_budget_min):
                s2 = maybe_snap(f"{lbl48}_s2", st48, SHAPE_C48, s320, 0.25, C48_STRONG_POLISH)
                if s2 is not None:
                    best_snap = min(best_snap, s2)
            else:
                why = (f"240x6 snap {s:.4f} > {C48_STRONG_IF}" if s > C48_STRONG_IF else "wall-time guard")
                sub12.log(f"{lbl48}_s2 (word320x6) skipped: {why}")
                sub12.record(label=f"{lbl48}_s2", shape=list(SHAPE_C48), stage="skipped", reason=why)

        # 2. C50 fallback
        if want_c50(best_snap, budget, args.c50_budget_min):
            st50 = derive_arm("R10C50_drop", c52_src, SHAPE_C50)
            maybe_snap("R10C50_drop", st50, SHAPE_C50, s240, 0.3, POLISH_C50)
        else:
            why = (f"best C48 snap {best_snap:.4f} <= {C50_FALLBACK_IF}" if best_snap <= C50_FALLBACK_IF
                   else "wall-time guard")
            sub12.log(f"C50 fallback skipped: {why}")
            sub12.record(label="R10C50_drop", shape=list(SHAPE_C50), stage="skipped", reason=why)

        # 3. stronger C52 arm
        if budget.left(args.c52_budget_min):
            t = time.time()
            sub12.log("=== R10C52_strong ===")
            pb52 = sub12.pb_for(*SHAPE_C52)
            u, w, obj, e, lh = sub12.cont(pb52, c52_src["u"], c52_src["w"], 4 if smoke else 800,
                                          20 if smoke else 300, "R10C52_strong")
            st52 = {"u": u, "w": w, "e": e, "lh2": lh, "obj": obj, "shape": SHAPE_C52, "secs": round(time.time() - t)}
            save_cont("R10C52_strong", st52)
            _empty_cache()
            maybe_snap("R10C52_strong", st52, SHAPE_C52, s320, 0.25, POLISH_C52)
        else:
            sub12.log(f"C52 strong skipped: over {args.c52_budget_min} min")
            sub12.record(label="R10C52_strong", stage="skipped", reason="wall-time guard")
        sub12.log(f"GPU phases done at {budget.minutes():.1f}m; waiting for the polish/refit queue")
    except BaseException:
        sub12.log("sweep aborted")
        raise
    finally:
        q.finish()
    sub12.log(f"=== R10 C48-C52 SWEEP ALL DONE ({budget.minutes():.1f}m) ===")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", help="work directory (env SUB12_OUT)")
    ap.add_argument("--src", help="repo checkout for vqcc / polish / refit CLIs (env SUB12_SRC)")
    ap.add_argument("--c52", default="R10C52s_cont.npz", help="C52 continuous start under OUT/inputs")
    ap.add_argument("--c44", default="R10C44_cont.npz", help="C44 continuous start under OUT/inputs")
    ap.add_argument("--smoke", action="store_true", help="tiny schedule to check the plumbing; output goes to OUT/smoke (unless --out) and rows carry smoke=true")
    ap.add_argument("--c48-budget-min", type=float, default=32.0, help="no 320x6 C48 arm after this many minutes")
    ap.add_argument("--c50-budget-min", type=float, default=42.0, help="no C50 fallback after this many minutes")
    ap.add_argument("--c52-budget-min", type=float, default=42.0, help="no C52 strong arm after this many minutes")
    return ap.parse_args(argv)


def apply_smoke_isolation(args) -> None:
    """--smoke: flag every row (sub12.SMOKE) and, unless --out is given, write to OUT/smoke, keeping the
    real inputs (SUB12_INPUTS defaults to the un-suffixed OUT/inputs)."""
    if not args.smoke:
        return
    sub12.SMOKE = True
    if not args.out:
        os.environ.setdefault("SUB12_INPUTS", str(sub12.inputs_dir()))
        os.environ["SUB12_OUT"] = str(sub12.out_dir() / "smoke")


def main(argv=None):
    args = parse_args(argv)
    if args.out:
        os.environ["SUB12_OUT"] = args.out
    apply_smoke_isolation(args)
    if args.src:
        os.environ["SUB12_SRC"] = args.src
    sub12.data_dir()          # fail fast with a clear message if DATA is unset
    sub12.ensure_dirs()
    run(args)


if __name__ == "__main__":
    main()
