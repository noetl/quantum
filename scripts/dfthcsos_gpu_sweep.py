#!/usr/bin/env python3
"""Compact dfthcsos shape pipeline with every Levenberg-Marquardt call on the GPU (research).

Uses the compact-factorization code (``vqcc/dfthcsos_compact.py``: ``merge_init``,
``solve_core``, ``offsets_from``; ``scripts/dfthcsos_compact_table.py``) and
``vqcc/dfthcsos_gpu.py``.  The ``lmq`` and ``polish`` stages also use
``dfthcsos_compact.lm_quantize`` and the hard-grid module ``vqcc/dfthcsos_polish.py``, both in
main; :func:`research_api` is a compatibility check for older trees without them, where those
stages stop with a clear error before any long fit.  Stages (each
resumable from the files in ``--out``):

``init``   merge-before-drop init of ``--shape`` from ``--src`` (CPU), rank-C core solve
           weights, a weight-only LM refit on the GPU (all vectors frozen) -> ``init.npz``.
``fit``    GPU LM phases ``--phases mu:max_steps,...`` (e.g. ``0:3000,1e-7:2000,5e-7:3000``)
           in chunks; a phase ends at ``max_steps`` or when err2 improves by less than
           ``--plateau WINDOW:REL`` (relative, over WINDOW steps).  Low precision CG
           (``--cg-dtype``) for the phases (no plateau stop before ``--min-phase-steps``),
           then ``--polish-steps`` float64-CG steps at the last ``mu``.  -> ``fit_<k>.npz``
           per phase, ``fit.npz`` (with recomputed offsets).
``lmq``    the LM progressive row quantizer of the compact module at ``--brot`` with its
           ``lm_fit`` routed to :func:`vqcc.dfthcsos_gpu.lm_fit_gpu` (frozen rows), then
           ``--lmq-wfinal`` float64 weight-only GPU steps on the grid -> ``grid_b<brot>.npz``.
``table``  ``scripts/dfthcsos_compact_table.py`` on the grid factorization (CPU:
           ``build_table`` + official ``evaluate`` + exact-loader cost prediction)
           -> ``table_b<brot>.npz`` / ``.json``.

An interrupted fit phase resumes from its ``fit_<k>_ckpt.npz`` under the versioned LM schema
(:mod:`vqcc.dfthcsos_lmstate`); a phase checkpoint written before that schema has no
``lm_version`` and is refused: delete it to rerun the phase (or continue its ``U``/``w`` with
``scripts/dfthcsos_gpu_fit.py --resume --lm-restart``).

Progress and per-stage numbers (err2, ``lam_h2``, wall time) go to ``<out>/sweep.log`` and
``<out>/results.json``.  ``--out`` must be outside any repository: every file there is
derived from competition data.

``polish`` (between ``lmq`` and ``table``): hard-grid word descent of the LMQ grid
(``vqcc/dfthcsos_polish.py``, in main) with the weight refits on the GPU; it moves words on
the LMQ grid's rows -> ``grid_b<brot>_pol.npz``.  ``table`` runs on each grid present
(``grid_b<brot>.npz``, ``grid_b<brot>_pol.npz``) -> ``table_<tag>.npz`` / ``.json``; the
official verifier needs ``kickmix`` (x86 only), so on an aarch64 GPU host run that stage on
another machine (copy the grids there first).

Example: the b8 recipe found by this sweep (official PASS: q1 3.6843x, q2 3.8312x, q3
3.9009x).  One long fit of shape (16,129,44) from the C30 65-group seed (run ``16_129_44_L``);
q1 takes ``fit_1.npz`` (end of the mu 1e-7 phase, err2 6.976 mHa), q2 the phase-2 checkpoint
at step 2550 (mu 5e-7, err2 6.708 mHa).  ``$SEED`` is the C30 65-group seed npz (``--src`` is
required by every invocation), ``$RUNS`` a directory outside the repository; the first
command starts from an empty ``--out``::

    python scripts/dfthcsos_gpu_sweep.py --shape 16,129,44 --src $SEED \\
        --out $RUNS/16_129_44_L --stages init,fit --phases 0:5000,1e-7:3000,5e-7:10000 \\
        --plateau 400:0.002 --min-phase-steps 600
    # q1: LMQ b8 (40 x 20 GPU LM steps, aware 2) at mu 1e-7 on the phase-1 fit
    python scripts/dfthcsos_gpu_sweep.py --shape 16,129,44 --src $SEED --out $RUNS/q1 \\
        --stages lmq --lmq-from $RUNS/16_129_44_L/fit_1.npz --lmq-mu 1e-7
    # q2: the same at mu 5e-7 on the phase-2 step-2550 checkpoint
    python scripts/dfthcsos_gpu_sweep.py --shape 16,129,44 --src $SEED --out $RUNS/q2 \\
        --stages lmq --lmq-from <phase-2 step-2550 fit npz> --lmq-mu 5e-7
    # on an x86 host, per run (q1 shown): the table, then the official circuit
    python scripts/dfthcsos_gpu_sweep.py --shape 16,129,44 --src $SEED --out $RUNS/q1 \\
        --stages table
    python tasks/dfthcsos/generate.py --loader unary --factorization $RUNS/q1/table_b8.npz --brot 8 \\
        --batch-size auto --ancillas auto --gauge global

The verified q1/q2 artifacts are these LMQ-grid tables ``table_b8.npz``.  Optional: ``--stages
polish`` then ``--stages table`` on the same ``--out`` adds ``table_b8_pol.npz`` from the
hard-grid polish; it did not beat the LMQ grid (q2: polish 3.789x predicted, LMQ 3.7925x).
q3 is a branch run: the driver has no flag to start from another run's checkpoint, so its
``init.npz`` was a copy of the ``U``/``w``/``Woff`` of a later 16_129_44_L phase-2 checkpoint
(err2 ~6.42), then ``--stages fit --phases 2e-6:1500`` (plateau stop at err2 6.689, lam_h2
143.9) with the fp64 polish (``--polish-steps 60``) and ``--stages lmq`` at mu 2e-6 (grid
err2 16.455, lam_h2 143.6) -> table_b8.npz -> official PASS 3.9009x.

An earlier headline, R=14 table 14_Lm5 (official PASS 4.4257x, error_2 19.107 mHa: 0.89 mHa of
margin; PR #60), is a branch run of the same kind at shape
(14,129,44): its ``init.npz`` is the phase-2 (mu 5e-7) state of run 14_129_44 at step 4000
(err2 7.725, lam_h2 ~161).  Run sequentially, phase 2 is capped at 4000 steps
(``5e-7:4000``) and its end state ``fit_2.npz`` (written at the phase end, before the fp64
polish, which goes only into ``fit.npz``) is the branch point.  The fit stage reads only
``U``/``w``/``Woff`` from ``init.npz`` and ``fit_2.npz`` holds them, so it is copied as it is.
The verified run instead ran ``5e-7:6000`` and copied its phase-2 checkpoint ``fit_2_ckpt.npz``
by hand at step 4000; phase 2 was not plateau-stopped before then, so that is the same state
(fp32 GPU CG is not bit-exact anyway).  Then one strong-penalty phase at mu
6e-6 (all 1500 steps, err2 8.549; fp64 polish 8.530, lam_h2 135.3) and ``lmq`` at the same mu
(grid err2 19.107, lam_h2 135.4).  The first R=14 table, b6 (4.4181x, margin 0.54 mHa),
branched from ``fit_1.npz`` (end of phase 1) instead.  The 14_Lm5 commands, in order::

    export DATA=/path/to/competition/data  # or VQCC_DATA_DIR, or --data-dir on each command
    python scripts/dfthcsos_gpu_sweep.py --shape 14,129,44 --src $SEED \\
        --out $RUNS/14_129_44 --stages init,fit --phases 0:5000,1e-7:3000,5e-7:4000 \\
        --plateau 400:0.002 --min-phase-steps 600 --cg-dtype float32 --polish-steps 100
    mkdir -p $RUNS/14_Lm5 && cp $RUNS/14_129_44/fit_2.npz $RUNS/14_Lm5/init.npz
    python scripts/dfthcsos_gpu_sweep.py --shape 14,129,44 --src $SEED --out $RUNS/14_Lm5 \\
        --stages fit --phases 6e-6:1500 --plateau 400:0.002 --min-phase-steps 600 \\
        --polish-steps 60
    python scripts/dfthcsos_gpu_sweep.py --shape 14,129,44 --src $SEED --out $RUNS/14_Lm5 \\
        --stages lmq --brot 8 --lmq-stages 40 --lmq-steps 20 --aware 2 --lmq-cg 44 \\
        --lmq-cg-dtype float32 --lmq-mu 6e-6
    # on an x86 host: the table, then generate.py --brot 8 --gauge global as above
    python scripts/dfthcsos_gpu_sweep.py --shape 14,129,44 --src $SEED --out $RUNS/14_Lm5 \\
        --stages table --brot 8

The current headline is the refit table G94 (official PASS 5.0008x, error_2 19.940 mHa): a
lambda_eff weight refit of the (13,129,36) table (4.8810x, error_2 19.720 mHa), which is a
C-truncation of the run below.  Both tables are frozen and not regenerated (commands and hashes
in ``tasks/dfthcsos/README.md``).

The previous headline, R=13 table 13_Lm5_pol (official PASS 4.7037x, error_2 18.931 mHa: 1.07
mHa of margin; see ``tasks/dfthcsos/README.md``), is the 14_Lm5 recipe at shape (13,129,44),
run sequentially as written (all three phases ran to max_steps, ending at err2 / lam_h2
10.284 / 484.0, 9.627 / 282.6 and 9.050 / 168.4; ``fit_2.npz``, the phase-2 end state, is
copied as the branch's ``init.npz``; the 100-step fp64 polish, 9.035 / 167.7 in ``fit.npz``,
is not used), plus the ``polish`` stage: the branch phase ends (all 1500 steps) at err2 9.696
(lam_h2 135.3), 9.683 (lam_h2 135.1) after its 60-step fp64 polish, the LMQ grid at err2
20.339 (lam_h2 135.1) is infeasible alone, and the hard-grid polish with the driver defaults
(``--gp-rounds 8``, radius 1, refit 20, CG 40, mu 0, min gain 1e-3; it moves words on the
grid's 1,677 rows) brings it to err2 18.931 (lam_h2 138.2) -> ``table_b8_pol.npz`` (the
headline, L = 1,753 addresses in its table words; the table stage also writes
``table_b8.npz`` from the infeasible LMQ grid).  The 13_Lm5_pol commands, in
order::

    export DATA=/path/to/competition/data  # or VQCC_DATA_DIR, or --data-dir on each command
    python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED \\
        --out $RUNS/13_129_44 --stages init,fit --phases 0:5000,1e-7:3000,5e-7:4000 \\
        --plateau 400:0.002 --min-phase-steps 600 --cg-dtype float32 --polish-steps 100
    mkdir -p $RUNS/13_Lm5 && cp $RUNS/13_129_44/fit_2.npz $RUNS/13_Lm5/init.npz
    python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \\
        --stages fit --phases 6e-6:1500 --plateau 400:0.002 --min-phase-steps 600 \\
        --polish-steps 60
    python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \\
        --stages lmq --brot 8 --lmq-stages 40 --lmq-steps 20 --aware 2 --lmq-cg 44 \\
        --lmq-cg-dtype float32 --lmq-mu 6e-6
    python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \\
        --stages polish --brot 8
    # on the x86 host: bring the grids over from the GPU host (or share the filesystem);
    # the sha256 of grid_b8_pol.npz must match on both hosts
    mkdir -p $RUNS/13_Lm5 && rsync -a spark:$RUNS/13_Lm5/grid_b8_pol.npz \\
        spark:$RUNS/13_Lm5/grid_b8.npz $RUNS/13_Lm5/
    sha256sum $RUNS/13_Lm5/grid_b8_pol.npz  # compare with the GPU host
    # the tables, then the official circuit from the polished one (generate.py reads
    # VQCC_DATA_DIR, not DATA, hence --data-dir)
    python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \\
        --stages table --brot 8
    python tasks/dfthcsos/generate.py --loader unary --factorization $RUNS/13_Lm5/table_b8_pol.npz \\
        --brot 8 --batch-size auto --ancillas auto --gauge global --kickmix official \\
        --salts ",noetl-s1,noetl-s2" --data-dir "$DATA"

A plain sweep point::

    python scripts/dfthcsos_gpu_sweep.py --shape 8,129,44 --src comp_R65_C30.npz \\
        --out ~/projects/quantum-gpu/runs/sweep/8_129_44 --stages init,fit,lmq
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# imports without torch (lazy); only the GPU stages need it, the table stage runs on any host
from vqcc import dfthcsos_gpu as gpu  # noqa: E402

STAGES = ("init", "fit", "lmq", "polish", "table")


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def lam_h2(w) -> float:
    """``1/4 sum_rc (sum_b |w_rbc|)^2``: the two-body LCU norm proxy (no offset term)."""

    return 0.25 * float(np.sum(np.abs(np.asarray(w)).sum(axis=1) ** 2))


def research_api(module: str, name: str | None = None, *, stage: str):
    """``vqcc.<module>`` (or its attribute ``name``) for a stage that needs it: a
    compatibility check for older trees that lack the API (both users are in main); SystemExit
    with a clear message when it is missing."""

    import importlib

    what = f"vqcc.{module}" + (f".{name}" if name else "")
    try:
        mod = importlib.import_module(f"vqcc.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"vqcc.{module}":
            raise
        mod = None
    if mod is not None and (name is None or hasattr(mod, name)):
        return getattr(mod, name) if name else mod
    raise SystemExit(f"stage {stage} needs {what}, which this tree does not have (a research "
                     f"API that is not on main): run the stage in a research tree that has it, "
                     f"or leave it out of --stages")


def phase_end(so, errs, done, *, win, rel, min_steps=0):
    """End-of-phase predicate after a chunk: ``"lm_stalled"`` when the fitter's damping
    ``so["lm_lam"]`` exceeds 1e6, ``"plateau"`` when err2 at ``done`` (the last plateau sample)
    improved by less than ``rel`` (relative) over ``win`` steps, else ``None``.  No plateau
    stop before ``min_steps`` steps of the phase (err2 rises for a while when a penalty
    ``mu`` starts, which would otherwise read as a plateau)."""

    if float(so.get("lm_lam", 0.0)) > 1e6:
        return "lm_stalled"
    if done < min_steps:
        return None
    if not errs or int(errs[-1][0]) != done:
        return None
    e = errs[-1][1]
    old = [ev for (d, ev) in errs if d <= done - win]
    if old and (old[-1] - e) < rel * old[-1]:
        return "plateau"
    return None


def run_phase(step, on_chunk, st, history, errs, *, max_steps, chunk, win, rel,
              min_steps=0):
    """One fit phase in LM chunks with plateau / stall detection (resumable, data-free).

    ``step(n, st, history) -> (state_out, err2, history)`` runs up to ``n`` LM steps from the
    resume state ``st["lm"]`` (``None`` at the start of a phase); its ``state_out["lm_step"]``
    (steps done in this phase, counted by the fitter) is authoritative: the fitter may stop
    early when its damping exceeds 1e6.  ``errs`` are the phase's ``(lm_step, err2)`` plateau
    samples so far (restored from the checkpoint's ``phase_errs`` on resume, so a resumed
    phase ends exactly where an uninterrupted one does; ``None`` = a fresh phase without
    history).  ``on_chunk(state_out, err2, history, errs, st)`` runs after every chunk (the
    checkpoint; it is written before the end checks).  A restored state is first checked with
    :func:`phase_end`, so a checkpoint of the chunk that ended the phase is not stepped again.
    ``min_steps``: no plateau stop before that many steps (see :func:`phase_end`).  Returns
    ``(steps done, end reason, history)``.
    """

    errs = list(errs or [])
    done = int(st["lm"]["lm_step"]) if st.get("lm") is not None else 0
    reason = None
    if st.get("lm") is not None:  # resume: the saved chunk may already have ended the phase
        reason = phase_end(st["lm"], errs, done, win=win, rel=rel, min_steps=min_steps)
    while reason is None and done < max_steps:
        so, e, history = step(min(chunk, max_steps - done), st, history)
        done = int(so["lm_step"])
        st["lm"] = so
        errs.append((done, e))
        on_chunk(so, e, history, errs, st)
        reason = phase_end(so, errs, done, win=win, rel=rel, min_steps=min_steps)
    return done, reason or "max_steps", history


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out).expanduser().resolve()
        if (ROOT in self.out.parents) or self.out == ROOT:
            raise SystemExit(f"{self.out} is inside the code tree; outputs are data-derived")
        self.out.mkdir(parents=True, exist_ok=True)
        self.shape = tuple(int(v) for v in args.shape.split(","))
        self.logf = open(self.out / "sweep.log", "a", buffering=1)
        self.res_path = self.out / "results.json"
        self.res = json.loads(self.res_path.read_text()) if self.res_path.exists() else {}
        self.res.setdefault("shape", list(self.shape))
        self._m = None
        self._model = None

    # -- helpers -----------------------------------------------------------------------------
    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")

    def save_res(self):
        tmp = self.res_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.res, indent=1, default=float))
        os.replace(tmp, self.res_path)

    def official_tree(self):
        """Tree edges of the official baseline factorization (no verifier import needed)."""

        base = Path(self.args.data_dir) / "sample_submission" / "dfthcsos" / "submission.npz"
        with np.load(base, allow_pickle=False) as z:
            return np.asarray(z["tree_edges"], dtype=np.int64)

    def target(self):
        if self._m is None:
            from vqcc.dfthcsos_fit import load_target

            _, _, self._m = load_target(self.args.data_dir)
        return self._m

    def model(self):
        if self._model is None:
            m = self.target()
            mp, _ = gpu.packed_target_torch(m, self.args.device)
            m2 = float(np.sum(m * m))
            r, b, c = self.shape
            self._model = gpu.GPUModel(mp, m2, r, b, c, device=self.args.device,
                                       cg_dtype=self.args.cg_dtype)
        return self._model

    def lm(self, u, w, steps, *, mu=0.0, cg_dtype=None, cg=None, frozen=None, state=None,
           history=None, log=None, state_out=None, ckpt=None):
        a = self.args
        cgd = cg_dtype or a.cg_dtype
        if cg is None:
            cg = a.cg32 if cgd == "float32" else a.cg64
        return gpu.lm_fit_gpu(None, None, u, w, steps, cg_iters=cg, cg_dtype=cgd,
                              lambda_penalty=mu, frozen=frozen, state=state, history=history,
                              log=log or (lambda *_: None), state_out=state_out, ckpt=ckpt,
                              every=a.ckpt_every, model=self.model())

    # -- stages ------------------------------------------------------------------------------
    def stage_init(self):
        from vqcc import dfthcsos_compact as cm

        path = self.out / "init.npz"
        if path.exists():
            self.log(f"init: reuse {path}")
            return
        r, b, c = self.shape
        t0 = time.time()
        src = _load(Path(self.args.src).expanduser())
        a = self.args
        init = cm.merge_init(src["U"], src["w"], r, b, c, eig_per_dir=a.eig_per_dir,
                             max_size=a.max_size or None)
        u, w = init["U"], init["w"]
        if a.init_noise > 0:  # multistart: relative Gaussian perturbation of the vectors
            rng = np.random.default_rng(a.seed)
            u = u + a.init_noise * rng.standard_normal(u.shape) / np.sqrt(u.shape[-1])
            u = u / np.linalg.norm(u, axis=-1, keepdims=True)
        model = self.model()
        e_somp = model.err_mha(u, w)
        core = cm.solve_core(gpu.packed_target_numpy(self.target()), u, c)
        e_core = model.err_mha(u, core["w"])
        if e_core < e_somp:
            w = core["w"]
        self.log(f"init merge clusters {init['clusters']}; err2 pursuit {e_somp:.3f}, "
                 f"core {e_core:.3f} mHa ({time.time() - t0:.0f}s)")
        frz = np.ones((r, b), bool)
        uu, ww, e, _ = self.lm(u, w, self.args.init_wsteps, cg_dtype="float64", frozen=frz)
        woff = cm.offsets_from(src["U"], src["w"], src["Woff"], uu, ww)
        gpu.save_state(path, uu, ww, woff, e, [])
        self.res["init"] = {"err2_pursuit": e_somp, "err2_core": e_core, "err2": e,
                            "lam_h2": lam_h2(ww), "clusters": init["clusters"],
                            "max_size": a.max_size, "eig_per_dir": a.eig_per_dir,
                            "init_noise": a.init_noise, "seed": a.seed,
                            "seconds": time.time() - t0}
        self.save_res()
        self.log(f"init: weight-only GPU LM {self.args.init_wsteps} -> {e:.4f} mHa, lam_h2 "
                 f"{lam_h2(ww):.1f} ({time.time() - t0:.0f}s) -> {path}")

    def _phases(self):
        out = []
        for item in self.args.phases.split(","):
            mu, steps = item.split(":")
            out.append((float(mu), int(steps)))
        return out

    def stage_fit(self):
        from vqcc import dfthcsos_compact as cm

        final = self.out / "fit.npz"
        if final.exists():
            self.log(f"fit: reuse {final}")
            return
        st = _load(self.out / "init.npz")
        u, w, woff = st["U"], st["w"], st["Woff"]
        win, rel = self.args.plateau.split(":")
        win, rel = int(win), float(rel)
        phases = self._phases()
        fr = self.res.setdefault("fit", {})
        history = None
        for k, (mu, max_steps) in enumerate(phases):
            ppath = self.out / f"fit_{k}.npz"
            if ppath.exists():
                s = _load(ppath)
                u, w, history = s["U"], s["w"], s["history"]
                self.log(f"fit phase {k}: reuse {ppath} err2 {float(s['err2']):.4f}")
                continue
            ck = self.out / f"fit_{k}_ckpt.npz"
            state = None
            errs = None
            if ck.exists():  # resume an interrupted phase exactly
                s = _load(ck)
                state, history = s, s["history"]
                if "phase_errs" in s:
                    errs = [(int(d), float(ev)) for d, ev in s["phase_errs"].reshape(-1, 2)]
                elif len(history):  # checkpoint from before phase_errs: last sample only
                    errs = [(int(s["lm_step"]),
                             float(np.asarray(history).reshape(-1, 3)[-1][1]))]
                self.log(f"fit phase {k}: resume at step {int(s['lm_step'])}")
            elif history is not None and len(history):
                errs = [(0, float(np.asarray(history).reshape(-1, 3)[-1][1]))]
            t0 = time.time()

            def step(n, st, hist, _mu=mu):
                so: dict = {}
                uu, ww, e, hist = self.lm(st["u"], st["w"], n, mu=_mu, state=st["lm"],
                                          history=hist, state_out=so)
                st.update(u=uu, w=ww)
                return so, e, hist

            def on_chunk(so, e, hist, errs_, st, _k=k, _mu=mu, _ck=ck, _t0=t0):
                gpu.save_state(_ck, st["u"], st["w"], woff, e, hist,
                               extra={**so, "phase_errs": np.asarray(errs_, float).reshape(-1, 2)})
                self.log(f"fit phase {_k} (mu {_mu:g}): step {so['lm_step']} err2 {e:.4f} mHa "
                         f"lam_h2 {lam_h2(st['w']):.1f} lam {so['lm_lam']:.1e} "
                         f"({time.time() - _t0:.0f}s)")

            st = {"u": u, "w": w, "lm": state}
            done, reason, history = run_phase(step, on_chunk, st, history, errs,
                                              max_steps=max_steps, chunk=self.args.chunk,
                                              win=win, rel=rel,
                                              min_steps=self.args.min_phase_steps)
            u, w = st["u"], st["w"]
            e = self.model().err_mha(u, w)
            fr[f"phase{k}"] = {"mu": mu, "steps": done, "err2": e, "lam_h2": lam_h2(w),
                               "seconds": time.time() - t0, "end": reason,
                               "cg_dtype": self.args.cg_dtype}
            self.save_res()
            gpu.save_state(ppath, u, w, woff, e, history)
            self.log(f"fit phase {k} done ({reason}): err2 {e:.4f} lam_h2 {lam_h2(w):.1f}")
        mu_last = phases[-1][0] if phases else 0.0
        if self.args.polish_steps:
            t0 = time.time()
            u, w, e, history = self.lm(u, w, self.args.polish_steps, mu=mu_last,
                                       cg_dtype="float64", history=history,
                                       log=lambda s_: self.log("polish" + s_))
            fr["polish"] = {"mu": mu_last, "steps": self.args.polish_steps, "err2": e,
                            "lam_h2": lam_h2(w), "seconds": time.time() - t0,
                            "cg_dtype": "float64"}
            self.log(f"fit polish fp64 {self.args.polish_steps}: err2 {e:.4f} lam_h2 "
                     f"{lam_h2(w):.1f} ({time.time() - t0:.0f}s)")
        src = _load(Path(self.args.src).expanduser())
        woff = cm.offsets_from(src["U"], src["w"], src["Woff"], u, w)
        e = self.model().err_mha(u, w)
        gpu.save_state(final, u, w, woff, e, history)
        fr["final"] = {"err2": e, "lam_h2": lam_h2(w)}
        self.save_res()
        self.log(f"fit: final err2 {e:.4f} lam_h2 {lam_h2(w):.1f} -> {final}")

    def stage_lmq(self):
        from vqcc import dfthcsos_compact as cm

        a = self.args
        gpath = self.out / f"grid_b{a.brot}.npz"
        if gpath.exists():
            self.log(f"lmq: reuse {gpath}")
            return
        lm_quantize = research_api("dfthcsos_compact", "lm_quantize", stage="lmq")
        ck = self.out / f"lmq_b{a.brot}_ckpt.npz"
        state = None
        if ck.exists():  # resume; lm_quantize raises ValueError on another config or source
            import inspect

            if "state" not in inspect.signature(lm_quantize).parameters:
                raise SystemExit(f"{ck} exists but this tree's lm_quantize cannot resume it (no "
                                 f"state=): move the checkpoint aside to restart the stage")
            state = _load(ck)
            k = int(state["lmq_stage"]) if "lmq_stage" in state else "?"
            self.log(f"lmq: resume from {ck} stage {k}")
        st = _load(self.out / a.lmq_from)
        u, w, woff = st["U"], st["w"], st["Woff"]
        r, b, c = self.shape
        model = self.model()
        run = self

        class _Shim:  # what lm_quantize needs of a FitModel, evaluated on the GPU
            M2 = model.m2

            @staticmethod
            def err_mha(uu, ww):
                return model.err_mha(uu, ww)

            @staticmethod
            def _packed_target():
                return model.mp.cpu().numpy()

        def lm_fit_routed(m, uu, ww, iters, *, cg_iters=40, frozen=None, lambda_penalty=0.0,
                          log=None, model=None, **_):
            return run.lm(uu, ww, iters, mu=lambda_penalty, cg_dtype=a.lmq_cg_dtype,
                          cg=a.lmq_cg, frozen=frozen)

        cpu_lm = cm.lm_fit
        cm.lm_fit = lm_fit_routed
        tree = self.official_tree()  # as the table script (words_mod._build_inputs()[4])
        mu = a.lmq_mu if a.lmq_mu >= 0 else self._phases()[-1][0]
        t0 = time.time()
        e_in = model.err_mha(u, w)
        self.log(f"lmq b{a.brot}: from {a.lmq_from} err2 {e_in:.4f}, stages {a.lmq_stages} x "
                 f"{a.lmq_steps} LM ({a.lmq_cg_dtype} cg {a.lmq_cg}), aware {a.aware}, mu {mu:g}")
        try:
            gv, gw, words, e, rows = lm_quantize(
                None, u, w, tree, a.brot, stages=a.lmq_stages, steps=a.lmq_steps,
                cg_iters=a.lmq_cg, lambda_penalty=mu, polish_rounds=a.polish_rounds,
                polish_frac=a.polish_frac, gauge=False, aware=a.aware, model=_Shim(),
                log=self.log, ckpt=ck, **({} if state is None else {"state": state}))
        finally:
            cm.lm_fit = cpu_lm
        e_q = e
        if a.lmq_wfinal:  # weight-only float64 refit on the exact grid vectors
            uu, ww, _, _ = self.lm(gv, gw, a.lmq_wfinal, mu=mu, cg_dtype="float64",
                                   frozen=np.ones((r, b), bool))
            e2 = model.err_mha(gv, ww)
            self.log(f"lmq: weight-only fp64 {a.lmq_wfinal} steps {e_q:.4f} -> {e2:.4f}")
            if e2 < e_q:
                gw, e = ww, e2
        np.savez(gpath, U=gv, w=gw, Woff=woff, words=words)
        self.res[f"lmq_b{a.brot}"] = {"from": a.lmq_from, "err2_in": e_in, "err2_grid": e,
                                     "err2_stages": e_q, "lam_h2": lam_h2(gw),
                                     "stages": a.lmq_stages, "steps": a.lmq_steps,
                                     "aware": a.aware, "mu": mu, "rows": rows,
                                     "seconds": time.time() - t0}
        self.save_res()
        self.log(f"lmq b{a.brot}: grid err2 {e:.4f} lam_h2 {lam_h2(gw):.1f} "
                 f"({time.time() - t0:.0f}s) -> {gpath}")

    def stage_table(self):
        """Tables (official ``evaluate`` + cost prediction) of every grid ``grid_<tag>.npz``
        present for the tags ``b<brot>`` (LMQ) and ``b<brot>_pol`` (hard-grid polish).  Needs the
        official verifier (``kickmix``): run this stage where it imports."""

        a = self.args
        for tag in (f"b{a.brot}", f"b{a.brot}_pol"):
            gpath = self.out / f"grid_{tag}.npz"
            tpath, rpath = self.out / f"table_{tag}.npz", self.out / f"table_{tag}.json"
            if rpath.exists():
                self.log(f"table {tag}: reuse {rpath}")
            elif gpath.exists():
                # the grid factorization only (U, w, Woff: no 'W' key -> not read as a table)
                fac = _load(gpath)
                fpath = self.out / f"grid_{tag}_fac.npz"
                np.savez(fpath, U=fac["U"], w=fac["w"], Woff=fac["Woff"])
                self._run_table(fpath, tpath, rpath)
            else:
                self.log(f"table {tag}: no {gpath.name}, skipped")
                continue
            self._record_table(f"table_{tag}", tpath, rpath)

    def _table_cmd(self, fpath, tpath, rpath):
        """The ``dfthcsos_compact_table.py`` command line for one grid factorization."""
        a = self.args
        return [sys.executable, str(ROOT / "scripts" / "dfthcsos_compact_table.py"),
                str(fpath), "--brot", str(a.brot), "--out", str(tpath), "--report",
                str(rpath), "--data-dir", a.data_dir]

    def _run_table(self, fpath, tpath, rpath):
        t0 = time.time()
        cmd = self._table_cmd(fpath, tpath, rpath)
        self.log("table: " + " ".join(cmd))
        with open(Path(tpath).with_suffix(".log"), "a") as lf:
            subprocess.run(cmd, check=True, stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES=""))
        self.log(f"table done ({time.time() - t0:.0f}s)")

    def _record_table(self, key, tpath, rpath):
        rep = json.loads(Path(rpath).read_text())
        met = rep["metrics"]
        best = (rep.get("prediction") or [{}])[0]
        self.res[key] = {
            "error_1_mHa": 1e3 * met["error_1"], "error_2_mHa": 1e3 * met["error_2"],
            "Lambda": met["Lambda"], "E_gap": met["E_gap"], "lambda_eff": met["lambda_eff"],
            "feasible": rep["feasible"], "table": str(tpath),
            "pred": {k: best.get(k) for k in ("J", "anc", "K", "T", "Q", "score", "ratio")}}
        self.save_res()
        self.log(f"{key}: {json.dumps(self.res[key], default=float)}")

    def stage_polish(self):
        """Hard-grid word descent (``vqcc.dfthcsos_polish``, in main)
        of the LMQ grid ``grid_b<brot>.npz`` with the weight refits on the GPU
        -> ``grid_b<brot>_pol.npz`` (the table stage turns it into a table)."""

        from vqcc import dfthcsos_compact as cm

        a = self.args
        tag = f"b{a.brot}_pol"
        gout = self.out / f"grid_{tag}.npz"
        if gout.exists():
            self.log(f"polish: reuse {gout}")
            return
        hard_grid_descent = research_api("dfthcsos_polish", "hard_grid_descent", stage="polish")
        g = _load(self.out / f"grid_b{a.brot}.npz")
        two = np.asarray(g["words"], dtype=np.int64)
        tree = self.official_tree()
        model = self.model()
        run = self

        class _Shim:
            M2 = model.m2

            @staticmethod
            def _packed_target():
                return model.mp.cpu().numpy()

        def lm_fit_routed(m, uu, ww, iters, *, cg_iters=40, frozen=None, lambda_penalty=0.0,
                          **_):
            return run.lm(uu, ww, iters, mu=lambda_penalty, cg_dtype="float64", cg=cg_iters,
                          frozen=frozen)

        cpu_lm = cm.lm_fit
        cm.lm_fit = lm_fit_routed
        t0 = time.time()
        try:
            res = hard_grid_descent(
                None, two, g["w"], tree, a.brot, rounds=a.gp_rounds, radius=a.gp_radius,
                row_frac=1.0, refit_steps=a.gp_refit, cg_iters=a.gp_cg, lambda_penalty=a.gp_mu,
                min_gain=a.gp_min_gain, model=_Shim(),
                ckpt=str(self.out / f"polish_{tag}_ckpt.npz"), log=self.log)
        finally:
            cm.lm_fit = cpu_lm
        np.savez(gout, U=res["U"], w=res["w"], Woff=g["Woff"], words=res["words"])
        self.res[f"polish_{tag}"] = {"err2_in": model.err_mha(g["U"], g["w"]),
                                    "err2": res["err2"], "history": res["history"],
                                    "word_changes": int(np.sum(res["words"] != two)),
                                    "seconds": time.time() - t0}
        self.save_res()
        self.log(f"polish: grid err2 {res['err2']:.4f} lam_h2 {lam_h2(res['w']):.1f} "
                 f"({time.time() - t0:.0f}s) -> {gout}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    ap.add_argument("--shape", required=True, help="R,B,C")
    ap.add_argument("--src", required=True, help="merge source factorization (U, w, Woff)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="init,fit,lmq,table")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init-wsteps", type=int, default=30, help="weight-only LM after init")
    ap.add_argument("--max-size", type=int, default=0, help="merge cluster size cap (0: none)")
    ap.add_argument("--eig-per-dir", type=int, default=3, help="merge_init eigenvector atoms")
    ap.add_argument("--init-noise", type=float, default=0.0,
                    help="multistart: relative noise on the merged unit vectors (0: none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phases", default="0:1500,1e-7:1500,5e-7:8000", help="mu:max_steps,...")
    ap.add_argument("--plateau", default="400:0.002",
                    help="WINDOW:REL end a phase when err2 fell < REL (relative) in WINDOW steps")
    ap.add_argument("--min-phase-steps", type=int, default=400,
                    help="no plateau stop before this many steps (err2 rises when mu starts)")
    ap.add_argument("--chunk", type=int, default=50, help="LM steps between plateau checks")
    ap.add_argument("--cg-dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--cg32", type=int, default=66, help="CG iterations with float32 matvecs")
    ap.add_argument("--cg64", type=int, default=60, help="CG iterations with float64 matvecs")
    ap.add_argument("--polish-steps", type=int, default=60, help="final float64-CG LM steps")
    ap.add_argument("--ckpt-every", type=int, default=10**9)
    ap.add_argument("--brot", type=int, default=8)
    ap.add_argument("--lmq-from", default="fit.npz")
    ap.add_argument("--lmq-stages", type=int, default=40)
    ap.add_argument("--lmq-steps", type=int, default=20)
    ap.add_argument("--lmq-cg", type=int, default=44)
    ap.add_argument("--lmq-cg-dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--lmq-mu", type=float, default=-1.0, help="LMQ penalty (<0: last phase mu)")
    ap.add_argument("--lmq-wfinal", type=int, default=20)
    ap.add_argument("--aware", type=int, default=2)
    ap.add_argument("--polish-rounds", type=int, default=0)
    ap.add_argument("--polish-frac", type=float, default=0.05)
    ap.add_argument("--gp-rounds", type=int, default=8, help="hard-grid polish rounds")
    ap.add_argument("--gp-radius", type=int, default=1)
    ap.add_argument("--gp-refit", type=int, default=20, help="weight-only GPU LM per round")
    ap.add_argument("--gp-cg", type=int, default=40)
    ap.add_argument("--gp-mu", type=float, default=0.0)
    ap.add_argument("--gp-min-gain", type=float, default=1e-3, help="mHa per round to go on")
    args = ap.parse_args(argv)
    run = Run(args)
    stages = [s for s in args.stages.split(",") if s]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s}")
    # on an older tree without these APIs, the stages that need them fail now, not after a long fit
    if "lmq" in stages and not (run.out / f"grid_b{args.brot}.npz").exists():
        research_api("dfthcsos_compact", "lm_quantize", stage="lmq")
    if "polish" in stages and not (run.out / f"grid_b{args.brot}_pol.npz").exists():
        research_api("dfthcsos_polish", "hard_grid_descent", stage="polish")
    run.log(f"args {vars(args)}")
    for s in STAGES:
        if s in stages:
            getattr(run, f"stage_{s}")()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
