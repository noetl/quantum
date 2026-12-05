"""error_1 vs one-body word search settings for a saved table (research, MS-A2).

usage: python scripts/dfthcsos_onebody_probe.py TABLE.npz
Re-quantizes only the 76 one-body rows (two-body rows, W, H2_I fixed) with several
(radius, passes) settings and prints the official error_1/error_2.  Writes nothing.
"""
import importlib
import os
import sys
import time

import numpy as np

from vqcc import dfthcsos_words as wm

data = os.environ["VQCC_DATA_DIR"]
z = np.load(sys.argv[1])
words, tree, W, H2_I, brot = z["words"], z["tree_edges"], z["W"], z["H2_I"], int(z["brot"])
r, b, c = W.shape
n = words.shape[1] + 1
wm._build_inputs(data)
verifier = importlib.import_module("dfthcsos.verify")
fac = {"U": wm.words_to_vectors(words[n:], tree, brot).reshape(r, b, n), "W": W, "H2_I": H2_I}
params = wm._complete_submission_arrays(fac)
inputs = verifier.load_inputs(params)
two = fac["U"]
offs = np.asarray(H2_I, np.float64) - np.asarray(W, np.float64).sum(1)
factors = wm.reconstruct_x(two, np.asarray(W, np.float64))
ev, evec = wm.h1_prime_eigensystem(inputs.ref["h1_thc"], inputs.S, inputs.beta_1,
                                   inputs.ref["electrons"], offs, factors)
print(f"h1' eigenvalues: min {ev.min():.3f} max {ev.max():.3f} sum|.| {np.abs(ev).sum():.2f}", flush=True)
for radius, passes in ((2, 2), (2, 6), (3, 4), (4, 6)):
    t = time.time()
    q = wm.quantize_vectors(evec, tree, brot, radius=radius)
    q = wm.refine_projector_group(q, evec, ev, tree, brot, radius=radius, passes=passes)
    trial = np.vstack((q, words[n:]))
    met = wm.evaluate(params, trial, tree, brot, verifier_root=os.path.join(data, "verifiers"))
    print(f"radius {radius} passes {passes}: error_1 {1e3 * met['error_1']:.3f} error_2 "
          f"{1e3 * met['error_2']:.3f} ({time.time() - t:.0f}s)", flush=True)
