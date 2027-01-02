# VQCC on NoETL

Home for the NoETL entry in
[Google Quantum AI — Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation).

> **Status, 2026-11-20:** our optimizer scores ≈ 1.0013 (invsqrt 1.0039×,
> Kaggle-measured; dqi and dfthcsos at reference). The portfolio pipeline
> wraps other authors' public circuits for ≈ 28× (ranking only, not
> prize-eligible). Submission status: account `kadyapam` has 21 submissions: 8 in October from public notebooks, made by Dimitri outside this repo (best 21.37712, Kaggle), and 13 in December of this repo's original-generator packages (refs 59333805, 59366385, 59381997, 59386615, 59396549, 59399693, 59403585, 59414237, 59417397, 59506528, 59534734, 59539864, 59641366; submission 13, ref 59641366, public score 8.96197, the new best public score of this repo's submissions; previous best: submission 12, public score 8.63976; submission 11, public score 8.57023; before that: submission 9, ref 59417397, public score 8.46819; submission 10, ref 59506528, public score 8.46512, below submission 9; submission 11, ref 59534734, public score 8.57023). The Track A and Track B packages have not been submitted. Dashboard: **[Status](Status)** ·
> [Current Problems](Current-Problems) · [Decisions Log](Decisions-Log).
> Canonical source: [`STATE.md`](https://github.com/noetl/quantum/blob/main/STATE.md).
>
> Submission status updated 2026-12-10 (UTC), as of submission 13 (ref 59641366, public score 8.96197, the new best public score of this repo's submissions; previous best: 8.63976, submission 12): see the Kaggle submissions table in [Status](Status#kaggle-submissions) and STATE.md. Current local headline, the one in submission 13: geomean 8.9434x with dqi 12.8986x (Gu-style decoder, PR #74).
>
> Later: the current dqi circuit is DQI-4 (PR #83), **13.005361x**, Q 1,819, T 468,172, sha256 `acadb164b07b4ed64a7d2d7abe0537461b29858dd90e07f3e9d7fefe65e53caf`. The 12.8986x figures record the circuit before it.

This wiki matches this tree: verifier JSON score parsing, the default local CLI run (`tests/test_playbook_cli.py`, eleven steps), and the per-task optimization loop (`playbooks/vqcc_optimize.yaml`).
The spec contract is `specs/001-noetl-pipeline/spec.md` at main
`0b3915b38fb2de7897b735995b7be33fde617c63`.
Issues: [2](https://github.com/noetl/quantum/issues/2) through
[9](https://github.com/noetl/quantum/issues/9), plus
[17](https://github.com/noetl/quantum/issues/17) and
[19](https://github.com/noetl/quantum/issues/19).
The team briefing for this tree is the [tutorial](Tutorial).

## What runs today

`noetl run playbooks/vqcc_pipeline.yaml --runtime local --json` on the PyPI CLI **noetl 5.3.2**, after the document passes `POST https://noetl.ai/api/dsl/validate`. Rechecked 2026-11-13 (`valid: true`, `execute_verdict: accept`, findings empty). `GET /api/dsl/version` reported server **3.161.2**. Schema digest `sha256:25071111774314cbf0c83ee9925b53701c2228232574bda3b13b1e27d58b372c`. The 2026-11-11 digest on server 3.156.2 was `sha256:29b2831fdd2444fab0bbc8915283a22ac86532393111f3a3cdad782bf6b1c4be`. The 2026-11-10 digest on server 3.156.1 was `sha256:de6519f1f025dcb0e4743e321cff30e8ac4800d38acaaecf8249c00a13ab9ad6`. The workflow's first step is named `start`.

With no competition data the playbook:

- checks `data/verifiers` and reports it absent
- writes no circuit bytes
- does not call a stand-in verifier
- computes no leaderboard score (`leaderboard_score` is null). A later run that has the dataset can store each task's official JSON `score` as an authoritative cost. That number is still not the LB column (spec FR-008, FR-009, FR-016).
- writes no submission zip
- writes `runs/<id>/provenance.json`

`noetl run ... --set mode=structural` also writes three real kickmix circuits
under `runs/` using **kickmix 1.0.0**. They are labeled `structural_fixture`.
`competition_verified` stays false. The invsqrt fixture is priced with
`Q * (Toffoli + T/4)` from `kickmix` operation statistics. That number is a
formula evaluation of that file, not a leaderboard score. dqi and dfthcsos
costs stay uncomputed because `ε⁺` and the chemistry inputs are not invented.

## Optimization loop

`playbooks/vqcc_optimize.yaml` is a second playbook. It verifies each baseline,
then rewrites that task only. A candidate replaces the retained artifact only
when the official verifier accepts it and the JSON `score` is strictly lower
(user story 2, FR-004, FR-011). The other tasks' files are not written. A
pass that does not lower the charged weight or the qubit count
writes no circuit (FR-003). Packaging stays disarmed. The Kaggle entrypoint
is `python3 kaggle/vqcc_optimize.py`. It does not submit.

The passes are semantics-preserving on the kickmix gate set. They are not a
new invsqrt, dqi, or dfthcsos algorithm. Cancellation uses a configurable
horizon (playbook default 4096) and only walks gates that share a qubit or a
bit, plus condition barriers. Z rotations on one qubit merge at any distance
until a gate they do not commute with. Arithmetic commutation lets a Toffoli
slide past an X on its target, a phase on its controls, and other Toffolis
that share those controls. A clean Toffoli uncompute whose target is used in
between is replaced by kickmix `HMR` plus a classically controlled `CZ`
(`del_and`); the compute Toffoli stays. A second `CCX` of that same AND,
onto a different target, is replaced by `CX`, including when the second
gate's condition is narrower than the AND's. A `del_and` whose controls are
still untouched at the next compute of that AND is delayed, and the
recompute becomes `CX`. Scratch ids are reused after
an unconditional reset, or folded into a real gap, and only when a named
register tells system ids from scratch. The optimize step logs a structure
profile (`structure` in the step JSON): opcodes, lifetimes, peak live
qubits, and repeated blocks. See [Circuit structure](Circuit-Structure).
invsqrt's static weight charges Toffolis, T gates, and fine rotations. dqi
and dfthcsos charge Toffolis only (the official factors in front of that
count are resolved in FR-006 and FR-007). A file is written when that weight drops
or when the qubit count drops. A shrink that only removes free Cliffords,
and does not free a qubit id, is not sent to the verifier. A rewrite that
adds Toffolis is not written.

## What is not done

- Only one measured improvement on the Kaggle reference circuits: invsqrt
  (v9). dqi and dfthcsos have no kept candidate. See [Status](Status).
- The original-generator packages were submitted twelve times (refs 59333805, 59366385, 59381997, 59386615, 59396549, 59399693, 59403585, 59414237, 59417397, 59506528, 59534734, 59539864, see [Status](Status#kaggle-submissions)); the Track A and Track B packages were not. The notebook is private.
- FR-006, FR-007, and FR-008 were clarified on 2026-12-02 from the official verifiers (FR-008 with a residual: the aggregate is Kaggle's hosted metric, not in the dataset).
- The committed experiments table has no LB numbers.

## Pages

- **[Status](Status)**: scores, run history, what is submittable
- [Current Problems](Current-Problems): open levers and questions
- [Decisions Log](Decisions-Log): decisions and retractions
- [Team tutorial](Tutorial)
- [Architecture](Architecture)
- [User Guide](User-Guide)
- [Developer Guide](Developer-Guide)
- [Spec and issue traceability](Spec-and-Issue-Traceability)
- [Experiments](Experiments)
- [Circuit structure](Circuit-Structure)
- [Roadmap](Roadmap)

A copy of these pages is versioned in the repository at `docs/wiki/`.
