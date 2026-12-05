"""Versioned Levenberg-Marquardt checkpoint schema shared by the CPU and GPU dfthcsos fitters.

Pure numpy (no torch): :func:`vqcc.dfthcsos_compact.lm_fit`, :func:`vqcc.dfthcsos_gpu.lm_fit_gpu`
and the GPU CLI ``scripts/dfthcsos_gpu_fit.py`` all write and validate LM resume state through
this module, so a checkpoint from either fitter resumes on the other, and both refuse it the same
way when the objective changed.

LM resume keys (state version ``lm_version`` = :data:`LM_STATE_VERSION`):

* the optimizer: ``lm_lam`` (damping), ``lm_step`` (cumulative outer steps), ``lm_U``, ``lm_w``
  (the raw iterate);
* the objective/configuration the damping belongs to: ``lm_lambda_penalty``, ``lm_penalty_eps``,
  ``lm_cg_iters``, ``lm_frozen`` (``R x B`` booleans, all False when nothing is frozen) and
  ``lm_mask`` (``R x B x N`` booleans, all True without a mask).

The GPU fitter's ``cg_dtype`` is a precision knob of the CG matvecs, not part of the objective
(the CPU fitter has no such option), so it is not validated.

Version 1 (implicit: ``lm_lam``/``lm_step``/``lm_U``/``lm_w`` only, written by the CPU ``lm_fit``
before the objective was checkpointed and by every GPU ``lm_fit_gpu`` before this module) cannot
be validated: continuing its optimizer state raises.  Such a file is still usable through the
explicit restart path, which starts a new LM run (damping from the caller) from its ``U``/``w``:
``state=None`` in the Python API, ``--lm-restart`` in ``python -m vqcc.dfthcsos_compact`` and in
``scripts/dfthcsos_gpu_fit.py``.

The component mask of a checkpoint lives in two keys: the top-level ``mask`` (``R x B x N``
booleans, ``True`` = free; written by every CPU and GPU fitter checkpoint that has a mask and by
the CPU pruning rounds) and, in an LM state, the ``lm_mask`` of its objective.  Both CLIs read it
through :func:`state_mask` before they optimize, so a masked checkpoint of either fitter keeps
its components pinned on the other (and a continued LM state validates).
"""

from __future__ import annotations

import numpy as np

LM_STATE_VERSION = 2  # 1 (implicit): lm_lam/lm_step/lm_U/lm_w only; 2: + objective config

RESTART_HINT = "start a new LM run from its U/w instead (state=None, CLI --lm-restart)"


def lm_config(r, b, n, lambda_penalty, penalty_eps, cg_iters, frozen, mask) -> dict:
    """The LM objective/configuration a damping value belongs to (stored with the state)."""

    fz = np.zeros((int(r), int(b)), bool) if frozen is None else np.asarray(frozen, bool).copy()
    mk = (np.ones((int(r), int(b), int(n)), bool) if mask is None
          else np.asarray(mask) != 0)
    return {"lm_version": np.asarray(LM_STATE_VERSION),
            "lm_lambda_penalty": np.asarray(float(lambda_penalty)),
            "lm_penalty_eps": np.asarray(float(penalty_eps)),
            "lm_cg_iters": np.asarray(int(cg_iters)), "lm_frozen": fz, "lm_mask": mk}


def lm_resume_keys(lam, step, uh, w, cfg: dict) -> dict:
    """The LM resume keys of a checkpoint: optimizer state plus ``cfg`` (:func:`lm_config`).

    ``uh`` and ``w`` must already be numpy arrays (the GPU fitter converts its tensors)."""

    return {"lm_lam": lam, "lm_step": step, "lm_U": uh, "lm_w": w, **cfg}


def has_lm_state(state) -> bool:
    """Whether ``state`` (a checkpoint dict or ``None``) carries LM optimizer keys."""

    return state is not None and "lm_lam" in state


def check_lm_config(state, cfg: dict) -> None:
    """Refuse to continue an LM state on a different objective/configuration.

    Raises ``ValueError`` when ``state`` has no ``lm_version`` (version 1: cannot be validated),
    another version, or any config key of ``cfg`` that differs (value or shape) or is missing."""

    if "lm_version" not in state:
        raise ValueError(
            "LM state without lm_version (written before the objective was checkpointed, e.g. "
            "by an older CPU lm_fit or GPU lm_fit_gpu): its lambda_penalty/penalty_eps/cg_iters/"
            "frozen/mask cannot be validated; " + RESTART_HINT)
    ver = int(np.asarray(state["lm_version"]))
    if ver != LM_STATE_VERSION:
        raise ValueError(f"LM state version {ver}, this code reads {LM_STATE_VERSION}")
    missing = [k[3:] for k in cfg if k != "lm_version" and k not in state]
    if missing:
        raise ValueError(f"LM state version {ver} lacks {', '.join(missing)}; " + RESTART_HINT)
    bad = [k[3:] for k, v in cfg.items() if k != "lm_version"
           and (np.shape(state[k]) != np.shape(v) or not np.array_equal(np.asarray(state[k]), v))]
    if bad:
        raise ValueError(
            "LM state was written with a different objective/configuration (" + ", ".join(
                f"{k}: stored {_short(state['lm_' + k])} vs now {_short(cfg['lm_' + k])}"
                for k in bad)
            + "); resume with the same settings, or " + RESTART_HINT)


def select_lm_state(st, *, resume: bool, restart: bool, cfg: dict | None = None):
    """The CLI choice of LM resume state: ``st`` if it should continue, else ``None``.

    ``resume`` (CLI ``--resume``) asks to continue the file's optimizer state; ``restart``
    (``--lm-restart``) keeps its ``U``/``w``/history but starts a new LM run.  When ``st`` is
    selected and ``cfg`` is given it is validated here (:func:`check_lm_config`), so a CLI can
    fail before loading the target or a GPU."""

    if not resume or restart or not has_lm_state(st):
        return None
    if cfg is not None:
        check_lm_config(st, cfg)
    return st


def state_mask(st, shape=None):
    """The component mask of checkpoint ``st`` (``R x B x N`` booleans, ``True`` = free), or
    ``None`` when it has none.

    Recovered from the top-level ``mask`` key or the LM state's ``lm_mask`` (an all-``True``
    ``lm_mask`` means "no mask").  When both are present they must agree; ``shape`` (e.g. the
    shape of ``U``), if given, must match.  Raises ``ValueError`` otherwise."""

    top = None if "mask" not in st else np.asarray(st["mask"]) != 0
    lm = None if "lm_mask" not in st else np.asarray(st["lm_mask"]) != 0
    if top is not None and lm is not None and (
            top.shape != lm.shape or not np.array_equal(top, lm)):
        raise ValueError(f"checkpoint mask {_short(top)} and LM state lm_mask {_short(lm)} "
                         "disagree")
    mask = top if top is not None else (None if lm is None or lm.all() else lm)
    if mask is not None and shape is not None and mask.shape != tuple(shape):
        raise ValueError(f"mask {mask.shape} does not match U {tuple(shape)}")
    return mask


def _short(v) -> str:
    v = np.asarray(v)
    if v.ndim == 0:
        return repr(v.item())
    return f"{v.dtype}{list(v.shape)} ({int(np.count_nonzero(v))} set)"
