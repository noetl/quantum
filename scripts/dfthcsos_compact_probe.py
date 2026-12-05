"""Probe compact shapes on MS-A2: rank floors, init quality (merge / DF / core solve), timing.

usage: python scripts/dfthcsos_compact_probe.py SRC.npz R,B,C [R,B,C ...]
Prints a short report; writes nothing.  Reads the target via --data-dir ($VQCC_DATA_DIR).
"""
import os
import sys
import time

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc.dfthcsos_fit import FitModel, load_target


def main():
    src = np.load(sys.argv[1])
    shapes = [tuple(int(v) for v in s.split(",")) for s in sys.argv[2:]]
    _, _, m = load_target(os.environ["VQCC_DATA_DIR"])
    base = FitModel(m, *src["w"].shape[:2], src["w"].shape[2])
    mp = cm.packed_target(base)
    print(f"source {src['w'].shape} err2 {base.err_mha(src['U'], src['w']):.3f}", flush=True)
    for k in (352, 440, 704, 1290, 1950):
        print("rank floor", cm.rank_bound(mp, k), flush=True)
    for r, b, c in shapes:
        model = FitModel(m, r, b, c)
        model._mp = mp
        x = model.pack(np.random.default_rng(0).standard_normal((r, b, 76)), np.ones((r, b, c)))
        t = time.time(); model.fg(x); model.fg(x); print(f"({r},{b},{c}) fg {(time.time()-t)/2:.3f}s", flush=True)
        t = time.time(); mi = cm.merge_init(src["U"], src["w"], r, b, c)
        e1 = model.err_mha(mi["U"], mi["w"])
        t1 = time.time() - t
        core = cm.solve_core(mp, mi["U"], c, m2=model.M2)
        print(f"  merge {t1:.0f}s clusters {[len(q) for q in mi['clusters']]} somp {e1:.2f} "
              f"core-unc {cm._err(core['loss_core']):.2f} core-rank{c} {model.err_mha(mi['U'], core['w']):.2f} "
              f"({time.time()-t:.0f}s)", flush=True)
        t = time.time(); di = cm.df_init(mp, r, b, c)
        core = cm.solve_core(mp, di["U"], c, m2=model.M2)
        print(f"  df somp {model.err_mha(di['U'], di['w']):.2f} core-unc {cm._err(core['loss_core']):.2f} "
              f"core-rank{c} {model.err_mha(di['U'], core['w']):.2f} ({time.time()-t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
