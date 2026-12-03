# Open questions

Scoring questions 1-3 were `[NEEDS CLARIFICATION]` markers in
`specs/001-noetl-pipeline/spec.md` (FR-006, FR-007, FR-008). They were
answered on 2026-12-02 from the official `verifiers/` source in the
competition dataset (Clarifications, session 2026-12-02). Paths below are
relative to the dataset root. FR-008 is resolved with a residual: the
leaderboard aggregate is Kaggle's hosted metric, which is not in the dataset.
A PASS JSON `score` from an official script is still stored as that task's
cost (FR-004); `scripts/crosscheck_verifier_json.py` recomputes it from the
JSON scalars with `vqcc.formulas` (`OFFICIAL` source).
Tracked as <https://github.com/noetl/quantum/issues/5>. The pull request for
the branch `feat/fr-006-008-official-verifiers` addresses the formula part
of that issue.

## Scoring

1. **Aggregate metric. Resolved with a residual.** No file under `verifiers/`
   defines an aggregate: each verifier prints only its own per-task `score`
   (`verifiers/invsqrt/verify_submission_invsqrt.py:326-327`,
   `verifiers/dqi/verify_submission_dqi.py:419-420`,
   `verifiers/dfthcsos/verify.py:660-663`). The leaderboard aggregate is
   computed by Kaggle's hosted metric kernel ("Google Quantum AI Metric"),
   which is not in the dataset. The paper states none. The rule stays: the
   hub geometric mean is computed only on an explicit request, labeled
   unconfirmed, and never stored as LB. Residual: confirming the metric needs
   a leaderboard return or that kernel.
2. **dqi `R(ε)`. Resolved.** The verifier uses paper equation 43,
   `R(ε) = ln 2 / −ln(1/2 + 2√ε)`, on `0 ≤ ε < 1/16`
   (`verifiers/dqi/verify_submission_dqi.py:13-16`, `:130-136`), and an
   `ε⁺ ≥ 1/16` is a FAIL (`:409-414`). `ε⁺` is the Clopper-Pearson upper
   bound (`:139-170`, `:408`) printed as `effective_error_rate`. `T` is the
   mean per-shot Toffoli count, not `max_toffoli_count` (`:416-420`). The hub
   rendering is not the verifier's.
3. **dfthcsos `λ_eff`. Resolved.** The verifier uses
   `sqrt(E_gap (2Λ − E_gap))` (`verifiers/dfthcsos/verify.py:50-70`,
   `verifiers/dfthcsos/scoreinfra/dfthc_math.py:355-373`), with strict floors
   `Λ > 49.0` Ha and `E_gap > 3.914898` Ha where equality is rejected
   (`verify.py:129-130`, `:363-381`). `λ_eff` has no floor of its own. The
   verifier returns NaN when its high-precision cross-check disagrees.
   The floors are checked on the metrics, not on `λ_eff`.
- **invsqrt rotation pricing. Resolved (FR-005).** `t_count = t_base + n_rot ×
   (0.56 log2(1/ε) + 5.3)` and `score = Q × (toffoli_count + t_count/4)`
   (`verifiers/invsqrt/verify_submission_invsqrt.py:65`, `:148-149`,
   `:316-328`). The printed `t_count` is the base count.

## Submission and rules

4. Does the official sample zip use any filenames beyond the hub's list
   (`invsqrt.kmb|.kmx`, `dqi.kmb|.kmx`, `dfthcsos/angle_k_*`,
   `dfthcsos/submission.npz`)? Do angle files have an extension?
5. Are the npz keys exactly `U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`, and
   `tree_edges`, or does the verifier require more?
6. The hub states 5 submissions per day, 2 final selections, team size at
   most 5, about 45 minutes of scoring, and Apache-2.0 for winners' code.
   The rules page was not readable here. The announcement confirms Apache-2.0
   for the reference circuits and verifiers only.
7. The hub's prize split and the UTC deadlines in [brief.md](brief.md) need
   a pass against the Kaggle overview once it loads. The $150,000 total is
   in the paper. The 2026-10-22 start is the hub's date; the blog is dated
   2026-10-21.

## Repository

8. kickmix's PyPI release was "pending" on the hub. Is the local binary only
   the `.so` from the Kaggle image?
9. The CUDA-Q fixture used as a precedent is at NoETL tag `v2.10.15` and is
   not on current `main`. Should new playbooks stay on the `v2` YAML used by
   current `main`, and should that fixture be revived upstream?
10. How should a local salt be recorded so a passing local run is not mistaken
    for a leaderboard run under the secret salt?
