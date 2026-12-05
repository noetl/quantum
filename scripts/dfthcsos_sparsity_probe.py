"""Natural angle-word sparsity of factorizations on star trees (research, MS-A2).

usage: python scripts/dfthcsos_sparsity_probe.py STATE.npz [STATE.npz ...]
Per brot 8/9/10: zero-word fraction of the two-body rows (nearest rounding, root sign gauge)
for the identity star order and the co-support (Fiedler) order.  Prints only.
"""
import sys

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_words as wm

for path in sys.argv[1:]:
    z = np.load(path)
    u = cm.sign_gauge_root(cm.unit_rows(z["U"]))
    n = u.shape[2]
    f = u.reshape(-1, n)
    print(f"{path.split('/')[-1]} shape {z['w'].shape}: |u|<0.012 {np.mean(np.abs(f) < 0.012):.3f}, "
          f"|u|<0.05 {np.mean(np.abs(f) < 0.05):.3f}", flush=True)
    order = cm.star_order_by_cosupport(np.where(np.abs(u) > 0.05, u, 0.0))
    for name, tree in (("star", wm.star_tree(n)), ("star-co", wm.star_tree(n, order))):
        for b in (8, 9, 10):
            wd = wm.angles_to_words(wm.vectors_to_angles(f, tree), b)
            nz = (wd != 0).sum(1)
            print(f"  {name} b{b}: zero words {np.mean(wd == 0):.3f}, median nonzero/row "
                  f"{int(np.median(nz))}, rows<=10 nz {np.mean(nz <= 10):.3f}", flush=True)
