# 9. Open questions

This is the wiki copy of `docs/tutorial/09-open-questions.md`. Wording matches that page. Links on this copy use wiki page names.


[Deliverables](Tutorial-08-Deliverables) · [Index](Tutorial) · [Glossary](Tutorial-Glossary)

FR-006 and FR-007 are resolved, and FR-008 is resolved with a residual.
The spec's `[NEEDS CLARIFICATION]` markers were replaced on 2026-12-02 from
the official `verifiers/` source in the competition dataset (spec
Clarifications, session 2026-12-02). Paths below are relative to the dataset
root. Issue [#5](https://github.com/noetl/quantum/issues/5) tracks the cost
work; the pull request for this change addresses its formula part. The longer
list, including submission-layout and rules questions, is
[docs/open-questions.md](../open-questions.md).

The notebook logs carried evidence earlier; the verifier source now confirms
it. The stored task cost is still the verifier JSON `score` (FR-004). The
formulas are used to cross-check that score, with
`scripts/crosscheck_verifier_json.py`, not to replace it.

## FR-006 — dqi `R(ε)`, resolved

The default is the verifier's:

- `score = R(ε⁺) × Q² × T`, `R(ε) = ln 2 / −ln(1/2 + 2√ε)`, paper equation
  43 (`verifiers/dqi/verify_submission_dqi.py:13-16`, `:130-136`).
- `R` is defined for `0 ≤ ε < 1/16` and `R(0) = 1`. An `ε⁺ ≥ 1/16` is a FAIL
  (`:409-414`).
- `ε⁺` is the one-sided Clopper-Pearson upper bound on
  `(value_errors + phase_errors) / num_shots` at `log2_delta`, default
  `−128` (`:58`, `:139-170`, `:408`). The JSON prints it as
  `effective_error_rate`.
- `T` is the mean per-shot Toffoli count over the verified shots
  (`toffoli_count`), not `max_toffoli_count` (`:416-420`).
- The hub rendering `ln 2 − ln(1/2 + 2ε)` is not what the verifier computes.

The version 7 and 8 logs printed these fields, and the product matches:

| Field | Value |
| --- | --- |
| `effective_error_rate` | 0.0008660587301657926 |
| `repetition_factor` | 1.1912604648115832 |
| `toffoli_count` (shot mean) | 5725109.125927734 |
| `max_toffoli_count` | 5725461 |
| `num_qubits` | 1893 |
| `score` | 24439466758900.453 |

`vqcc.formulas.dqi_repetition(0.0008660587301657926)` returns
`1.1912604648115832`, and `dqi_cost` returns the score to relative `1e-12`
(`tests/test_formulas.py`). The hub form gives `1.38283611283892`.

## FR-007 — dfthcsos `lambda_eff`, resolved

The default is the verifier's:

- `score = lambda_eff × T_total × Q_total`, `lambda_eff = sqrt(E_gap × (2Λ −
  E_gap))`, paper equation 44 (`verifiers/dfthcsos/verify.py:50-70`,
  `verifiers/dfthcsos/scoreinfra/dfthc_math.py:355-373`,
  `verifiers/dfthcsos/SCORING_README.md`).
- The strict floors `Λ > 49.0` and `E_gap > 3.914898` Ha reject equality or a
  non-finite value (`verify.py:129-130`, `:363-381`). `lambda_eff` has no
  floor of its own (`verify.py:125-128`).
- The gap must lie in `(0, 2Λ]`. The verifier sets `lambda_eff` to NaN when a
  high-precision cross-check disagrees at relative `1e-6`
  (`dfthc_math.py:360-373`). The cross-check script cannot reproduce that
  from two scalars.
- Any angle circuit over 128 qubits scores infinity (`verify.py:546-555`).
- `T_total` and `Q_total` are the verifier's totals (`toffoli_count`,
  `num_qubits`). The hub product without the square root is not the verifier's.

The run's JSON matches: `lambda_eff` from `Λ = 308.4559397330944` and
`E_gap = 3.965477244291833` is `49.30136925057438`, and
`lambda_eff × 93237 × 730 = 3355599588.3155365`, which is the README's
printed score. The JSON field on the run, `3355599588.3155375`, differs in
the last printed digits, about `3e-16` relative. The stored cost is the JSON
field (FR-004).

## FR-008 — leaderboard aggregate, resolved with a residual

No file under `verifiers/` defines an aggregate or a geometric mean. Each
verifier prints a per-task `score` and nothing else
(`verifiers/invsqrt/verify_submission_invsqrt.py:326-327`,
`verifiers/dqi/verify_submission_dqi.py:419-420`,
`verifiers/dfthcsos/verify.py:660-663`). The paper states none either. The
leaderboard aggregate is computed by Kaggle's hosted metric kernel ("Google
Quantum AI Metric"), which is not in the dataset.

So the hub's `(Π refcost/cost)^(1/3)` stays unconfirmed. The behavior does
not change: the mean is opt-in, labeled unconfirmed, and never stored as LB
(FR-009). Residual: confirming the hosted metric needs a leaderboard return
or the metric kernel.

## Official verification, 2026-12-02 (PST)

The reviewer ran the three official verifiers on the official
`sample_submission` (the reference circuits). Machine: AMD box
`kadyapam-MS-A2`, 32 cores, Python 3.13.18, Kaggle `kickmix.so`, seed
`20261108`. Run once with no salt and once with `--salt noetl-fr006-salt1`:
all three PASS and the scores were identical in both runs.
`scripts/crosscheck_verifier_json.py` reproduced every score with
`rel_error` 0.0.

| Task | Score | Key fields | Wall clock |
| --- | --- | --- | --- |
| invsqrt | 2076774.233715282 | `num_qubits` 260, `toffoli_count` 7735.0, `t_count` (base) 1.0, `rotation_count` 37.0, `rotation_eps` 1.5289254939242122e-12, `toffoli_equivalent` 7987.593206597238 | 34 s |
| dqi | 24439466758900.453 | `effective_error_rate` 0.0008660587301657926, `repetition_factor` 1.1912604648115832, `num_qubits` 1893, `toffoli_count` 5725109.125927734, `verified_shots` 102400, `value_errors` 0, `phase_errors` 0, `log2_delta` -128 | 41 s (9.3 GB RSS) |
| dfthcsos | 3355599588.3155375 | `lambda_eff` 49.30136925057439, `toffoli_count` 93237.0, `num_qubits` 730, `Lambda` 308.45593973309445, `E_gap` 3.965477244291833, `verified_shots` 254464 | 21 s |

These are the reference circuits, which score 1.0 each by definition. They
are not a submission and not a leaderboard score. The invsqrt values are
pinned in `tests/fixtures/crosscheck/invsqrt_reference_pass.json` (scalars
only, no dataset content).

## Related, not one of the three markers

These came out of the same logs. They are not resolved either.

- Resolved (issue #7): sample angle files are `angle_k_0.kmb` through
  `angle_k_9.kmb`, the official verifier reads that form, and
  `vqcc/packaging.py` now requires it. Open question 4 in
  [docs/open-questions.md](../open-questions.md).
- The captured dfthcsos README says the verifier ignores extra files. The
  packager rejects them (FR-014's neighborhood, and the edge case in the
  spec). Both statements can be true: the verifier is looser than our zip
  check. Do not weaken the packager from this page.
- Version 9's `structure` report is in [Optimization history](Tutorial-06-History)
  and on [issue #19](https://github.com/noetl/quantum/issues/19#issuecomment-6844754721).
  It is not an open formula question.
