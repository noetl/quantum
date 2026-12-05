#!/usr/bin/env python3
"""GPU fit of a dfthcsos factorization from a given start (vqcc/dfthcsos_gpu.py).

Writes ``<out>/state.npz`` (``U, w, Woff, err2, history`` plus the optimizer's resume keys),
``<out>/fit.log`` and ``<out>/meta.json``: the layout of ``python -m vqcc.dfthcsos_compact
--out``, so a GPU state can be continued by the CPU pipeline and vice versa.

    python scripts/dfthcsos_gpu_fit.py --init init.npz --shape 16,129,44 --method lm \\
        --steps 350 --lm-cg 60 --cg-dtype fp64 --out ~/runs/m16_gpu

``--init`` is an ``.npz`` with ``U`` and ``w`` (and optionally ``Woff``, kept as is; an LM or
Adam checkpoint resumes exactly when ``--resume`` is given and the file carries the
``lm_*`` / ``adam_*`` keys).  A ``mask`` key (``R x B x N`` booleans, ``True`` = free; what the
CPU pipeline's pruning rounds save) is honoured with or without ``--resume``: the masked vector
components stay pinned at zero in every method and ``mask`` is written back into every
checkpoint, so a pruned state round-trips between the CPU and GPU fitters (``--drop-mask``
discards it).  The target ``M`` is read from ``--data-dir`` at run time; keep ``--out`` outside
the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc import dfthcsos_gpu as gpu  # noqa: E402


def _load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    ap.add_argument("--init", required=True, help="npz with U, w[, Woff] (or a checkpoint)")
    ap.add_argument("--shape", help="R,B,C: refuse an --init of another shape")
    ap.add_argument("--method", choices=["lm", "adam", "lbfgs"], default="lm")
    ap.add_argument("--steps", type=int, required=True,
                    help="LM outer steps / Adam steps / L-BFGS iterations")
    ap.add_argument("--resume", action="store_true",
                    help="continue the optimizer state stored in --init (lm_* / adam_* keys) "
                         "and its history; without it the run starts fresh from U, w")
    ap.add_argument("--lm-cg", type=int, default=60, help="CG iterations per LM step")
    ap.add_argument("--lm-lam", type=float, default=1e-2, help="initial LM damping")
    ap.add_argument("--cg-dtype", choices=["fp32", "fp64"], default="fp64",
                    help="precision of the LM's CG matvecs (loss/gradient/accept are fp64)")
    ap.add_argument("--lambda-penalty", type=float, default=0.0,
                    help="LM: mu of the smooth Lambda proxy mu/4 sum_rc (sum_b |w_rbc|)^2")
    ap.add_argument("--penalty-eps", type=float, default=1e-8)
    ap.add_argument("--adam-lr", type=float, default=2e-3)
    ap.add_argument("--adam-lr-end", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=500, help="L-BFGS chunk (checkpoint period)")
    ap.add_argument("--maxcor", type=int, default=30)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="LM: stop after this long")
    ap.add_argument("--drop-mask", action="store_true",
                    help="ignore a mask key in --init (unpin the pruned components)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt-every", type=int, default=10,
                    help="LM/Adam: checkpoint state.npz every this many steps")
    ap.add_argument("--out", required=True, help="output directory (outside the repository)")
    args = ap.parse_args(argv)

    torch = gpu._torch()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "fit.log", "a", buffering=1)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")

    st = _load_npz(Path(args.init).expanduser())
    u, w = st["U"].astype(np.float64), st["w"].astype(np.float64)
    r, b, c = w.shape
    if args.shape:
        want = tuple(int(v) for v in args.shape.split(","))
        if want != (r, b, c):
            raise SystemExit(f"--init has shape {(r, b, c)}, --shape says {want}")
    if u.shape[:2] != (r, b):
        raise SystemExit(f"U {u.shape} does not match w {w.shape}")
    woff = st["Woff"].astype(np.float64) if "Woff" in st else np.zeros((r, c))
    history = st.get("history") if args.resume else None
    mask = None
    if "mask" in st and not args.drop_mask:
        mask = st["mask"].astype(bool)
        if mask.shape != u.shape:
            raise SystemExit(f"mask {mask.shape} does not match U {u.shape}")

    from vqcc.dfthcsos_fit import load_target

    t0 = time.time()
    _, _, m = load_target(args.data_dir)
    if m.shape[0] != u.shape[2] ** 2:
        raise SystemExit(f"U has N={u.shape[2]} but the target is {m.shape}")
    mp, _ = gpu.packed_target_torch(m, args.device)
    m2 = float(np.sum(m * m))  # same float64 sum as FitModel.M2
    del m
    model = gpu.GPUModel(mp, m2, r, b, c, device=args.device, cg_dtype=args.cg_dtype)
    e0 = model.err_mha(u, w)
    dev_name = torch.cuda.get_device_name(0) if model.device.type == "cuda" else "cpu"
    log(f"args {vars(args)}")
    log(f"target N={model.N} P={model.P} on {dev_name} ({time.time() - t0:.1f}s); "
        f"init {args.init} shape {(r, b, c)} err2 {e0:.4f} mHa")
    if mask is not None:
        log(f"mask from --init: {int((~mask).sum())} of {mask.size} vector components pinned "
            f"to zero (density {float(mask.mean()):.3f})")
    elif "mask" in st:
        log("mask in --init dropped (--drop-mask)")
    meta = {"shape": [r, b, c], "args": vars(args), "torch": torch.__version__,
            "device": dev_name, "init_err2": e0, "fitter": "vqcc.dfthcsos_gpu",
            "mask_density": None if mask is None else float(mask.mean())}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    ckpt = out / "state.npz"
    opt_state: dict = {}
    t1 = time.time()
    if args.method == "lm":
        state = st if args.resume and "lm_lam" in st else None
        u, w, e, history = gpu.lm_fit_gpu(
            mp, m2, u, w, args.steps, cg_iters=args.lm_cg, lam=args.lm_lam,
            cg_dtype=args.cg_dtype,
            lambda_penalty=args.lambda_penalty, penalty_eps=args.penalty_eps,
            every=args.ckpt_every, ckpt=ckpt, log=log, max_seconds=args.max_seconds or None,
            woff=woff, history=history, state=state, state_out=opt_state, model=model,
            mask=mask)
    elif args.method == "adam":
        state = st if args.resume and "adam_t" in st else None
        u, w, e, history = gpu.adam_fit_gpu(
            mp, m2, u, w, args.steps, lr=args.adam_lr, lr_end=args.adam_lr_end, ckpt=ckpt,
            every=args.ckpt_every, woff=woff, history=history, log=log, state=state,
            state_out=opt_state, model=model, mask=mask)
    else:
        u, w, e, history = gpu.lbfgs_fit_gpu(
            mp, m2, u, w, args.steps, chunk=args.chunk, woff=woff, ckpt=ckpt,
            history=history, log=log, maxcor=args.maxcor, model=model, mask=mask)
    e = model.err_mha(u, w)
    extra = dict(opt_state)
    if mask is not None:
        extra["mask"] = mask
    gpu.save_state(ckpt, u, w, woff, e, history, extra=extra or None)
    meta.update({"err2": e, "seconds": time.time() - t1})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"done err2 {e:.4f} mHa in {time.time() - t1:.0f}s -> {ckpt}")
    logf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
