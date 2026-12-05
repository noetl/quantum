"""LM vs L-BFGS probe from a checkpoint: python scripts/dfthcsos_lm_probe.py IN.npz OUT.npz STEPS CG"""
import os
import sys

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc.dfthcsos_fit import FitModel, load_target

src = np.load(sys.argv[1])
u, w = src["U"], src["w"]
_, _, m = load_target(os.environ["VQCC_DATA_DIR"])
model = FitModel(m, *w.shape)
print("start err2", model.err_mha(u, w), flush=True)
cm.lm_fit(m, u, w, int(sys.argv[3]), cg_iters=int(sys.argv[4]), every=1, ckpt=sys.argv[2],
          model=model, log=lambda s: print(s, flush=True))
