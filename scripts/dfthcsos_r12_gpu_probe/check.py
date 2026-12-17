"""Parity checks of r12fit against the repo code + step-33 numbers, then optional timed arms."""
import os, sys, time
from pathlib import Path
import numpy as np
import torch
import r12fit as rf

W = (Path.home() / "scratch/dfth-r12-gpu").resolve()
sys.path.insert(0, str(W / "src"))  # vqcc lives in the repo checkout and is not installed

from vqcc import dfthcsos_compact as cm, dfthcsos_words as wm
from vqcc.dfthcsos_fit import load_target, FitModel


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


D = str(Path(os.environ["DATA"]).expanduser().resolve())
_, _, m = load_target(D)
tree = wm._build_inputs(D)[4]
fm = FitModel(m, 12, 129, 36)
pb = rf.Problem(cm.packed_target(fm), fm.M2, tree, 8)
s = np.load(W / "inputs/a12_p0.npz")
u, w = rf.t64(s["U"]), rf.t64(s["w"])
print("a12_p0 gpu err2", pb.err(rf.unit(u), w), "repo", fm.err_mha(s["U"], s["w"]))
x = pb.to_words_real(u)
print("roundtrip", float((pb.decode(x) - rf.unit(u)).abs().max()),
      "vs repo angles", float(np.abs(x.cpu().numpy().reshape(-1, 75) / 128 - wm.vectors_to_angles(s["U"].reshape(-1, 76), tree)).max()))
xi = pb.aware_round(x, rf.unit(u))
words = np.mod(xi.cpu().numpy().astype(np.int64), 256)
print("decode vs repo", float(np.abs(pb.decode(xi).cpu().numpy().reshape(-1, 76) - wm.words_to_vectors(words.reshape(-1, 75), tree, 8)).max()))
ref = wm.quantize_vectors(s["U"].reshape(-1, 76)[:200], tree, 8, radius=2, try_global_sign=False)
U = rf.unit(u).reshape(-1, 76)[:200].cpu().numpy()
for name, ww in (("nearest", np.mod(x.round().cpu().numpy().astype(np.int64), 256).reshape(-1, 75)[:200]), ("repo aware", ref), ("gpu aware", words.reshape(-1, 75)[:200])):
    v = wm.words_to_vectors(ww, tree, 8)
    print(name, "mean projector loss", float(np.mean(1 - np.sum(v * U, 1) ** 2)))
# Jacobian finite difference
dec, J = pb.decode(x, jac=True)
dx = torch.randn_like(x) * 1e-6
fd = (pb.decode(x + dx) - pb.decode(x - dx)) / 2
an = torch.bmm(dx.reshape(-1, 1, 75), J).reshape(fd.shape)
print("jac rel err", float((fd - an).norm() / an.norm()))
t = time.time()
u2, w2, f = rf.lm(pb, "u", u, w, 5)
sync()
print(f"5 u-steps {time.time()-t:.1f}s -> {rf.mha(f):.4f} lam_h2 {rf.lam_h2(w2):.1f}")
t = time.time()
x2, w3, f = rf.lm(pb, "x", x, w, 5, free=torch.ones_like(x, dtype=torch.bool))
sync()
print(f"5 x-steps {time.time()-t:.1f}s -> {rf.mha(f):.4f}")
nu = rf.nu_for_fraction(pb, rf.unit(u), w, 0.3)
t = time.time()
u4, w4, f = rf.lm(pb, "u", u, w, 5, nu=nu)
sync()
print(f"nu {nu:.3e}: 5 u-steps {time.time()-t:.1f}s -> {rf.mha(f):.4f}")
for spec in sys.argv[1:]:
    kind, stages, steps, frac, tau, order = spec.split(":")
    t = time.time()
    uu, ww = u, w
    nu = rf.nu_for_fraction(pb, rf.unit(u), w, float(frac))
    if nu:
        uu, ww, f = rf.lm(pb, "u", u, w, 60, nu=nu)
        print(f"{spec}: nu prefit -> err2 {rf.mha(f):.3f} lam_h2 {rf.lam_h2(ww):.1f} ({time.time()-t:.0f}s)", flush=True)
    xi, wq, f = rf.quantize(pb, uu, ww, unit_kind=kind, stages=int(stages), steps=int(steps), mu=6e-6, nu=nu, tau_max=float(tau), order=order, log=lambda s_: print(s_, flush=True))
    print(f"== {spec}: snapped {rf.mha(f):.3f} mHa lam_h2 {rf.lam_h2(wq):.1f} in {time.time()-t:.0f}s", flush=True)
