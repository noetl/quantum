# 7. Current work and next steps

This is the wiki copy of `docs/tutorial/07-current-work.md`. Wording matches that page. Links on this copy use wiki page names.


[History](Tutorial-06-History) · [Index](Tutorial) · Next: [Deliverables](Tutorial-08-Deliverables)

> **Current state, 2026-11-18 (main `3e6626f`):** scores, what has been ruled
> out and the remaining headroom are in [STATE.md](https://github.com/noetl/quantum/blob/main/STATE.md) and on the wiki
> [Status](Status) page. Retractions are in the
> [Decisions Log](Decisions-Log). "What main does now" and "What version 9 measured"
> describe the version 9 tree and are kept as history.

At the time of version 9, main was `da8490eed953875d6e7bb3a2f306554f41620905`, the merge of
[PR #20](https://github.com/noetl/quantum/pull/20). That PR is the structural
pass for [issue #19](https://github.com/noetl/quantum/issues/19), and it
references [#17](https://github.com/noetl/quantum/issues/17) and
[#9](https://github.com/noetl/quantum/issues/9).

## What main does now

`playbooks/vqcc_optimize.yaml` still verifies each baseline, then rewrites
one task. A candidate is written only when the charged weight or the qubit
count drops. It is kept only on official `PASS` and a strictly lower JSON
`score` (US2, FR-001, FR-003, FR-004, FR-010, FR-011). FR-006, FR-007, and
FR-008 are unchanged by that work; they were clarified on 2026-12-02.

New on this commit, beyond PR #18:

- `vqcc/profile.py` records opcodes, repeated blocks, Toffoli shape, and
  qubit lifetimes. The optimize step logs that as `structure`, including
  when it writes no file. The write-up is
  [docs/wiki/Circuit-Structure.md](Circuit-Structure).
- Shared-control factoring replaces a second clean `CCX` with `CX` while the
  AND is still on its target.
- Scratch ids are reused after an unconditional `R` or `HMR`, or folded into
  a real id gap, and only when a named register is present.

No improvement on the reference circuits is claimed from the machine that
merged PR #20. The sample files were not in that environment.

## What version 9 measured

Version 9 finished. Notebook scriptVersionId `368976547`, run
`20261113T015716Z-fea5b448`, from main `da8490e`. The evidence comment is
on [issue 19](https://github.com/noetl/quantum/issues/19#issuecomment-6844754721).
invsqrt's retained official score is `2068786.6405086848` (259 qubits; the
Toffoli count did not change). dqi stayed at `24439466758900.453` and
dfthcsos stayed at `3355599588.3155375`. `shared_control_factors` and
`and_uncomputes` were 0 on every task. dqi's profile still counted 832
shared-control candidates and 222 matching uncompute pairs, with
`reuse_headroom_vs_header` 0. Those counts are not strict matches. The
split is written up in
[Circuit structure](Circuit-Structure). A candidate
count above 0 did not move the official score.

dqi would feel a real `Q` drop because `Q` is squared, and it has no
headroom. dfthcsos's official `Q` is 730 while each angle file is width
119, so a narrower file is not assumed to change that score. The verifier
still decides. No score from a later pass is claimed here.

## What to do next

1. Do not start a Kaggle run until a local candidate passes the official
   verifier with a strictly lower score. The last run was version 14. Its
   dqi candidate failed on phase errors, and the cause was fixed in
   [PR #30](https://github.com/noetl/quantum/pull/30).
2. Our rewrite pass is a tidy pass that gets about 1×. Real gains are
   per-task algorithm redesigns (new decoder, arithmetic or factorization),
   a larger separate effort. The portfolio pipeline wraps strong external
   circuits for ranking only; see `STATE.md`.
3. Read `structure.toffoli.match` labels for what they mean.
   `same_wire_reaccumulate` (formerly `control_mutated`) is a second product
   XORed onto the same wires. It is not a blocked uncompute and not headroom.
4. Any optimizer change ships with regression tests and differential
   fuzzing, as in PR #30.
5. FR-006, FR-007, and FR-008 were clarified on 2026-12-02 from the official
   `verifiers/` source (see [Open questions](Tutorial-09-Open-Questions)). The
   aggregate residual stays open until a leaderboard return or the hosted
   metric is available.
6. Submissions follow the owner's standing approval and its conditions (see
   `HANDOVER.md`). Submission status: account `kadyapam` has 21 submissions: 8 in October from public notebooks, made by Dimitri outside this repo (best 21.37712, Kaggle), and 13 in December of this repo's original-generator packages (refs 59333805, 59366385, 59381997, 59386615, 59396549, 59399693, 59403585, 59414237, 59417397, 59506528, 59534734, 59539864, 59641366; submission 13, ref 59641366, public score 8.96197, the new best public score of this repo's submissions; previous best: submission 12, public score 8.63976; submission 11, public score 8.57023; before that: submission 9, ref 59417397, public score 8.46819; submission 10, ref 59506528, public score 8.46512, below submission 9; submission 11, ref 59534734, public score 8.57023). The Track A and Track B packages have not been submitted. The current local headline, geomean 8.9434x with the dqi Gu-style decoder (12.8986x), is submission 13.

   Later: the current dqi circuit is DQI-4 (PR #83), **13.005361x**, Q 1,819, T 468,172, sha256 `acadb164b07b4ed64a7d2d7abe0537461b29858dd90e07f3e9d7fefe65e53caf`. The 12.8986x figures record the circuit before it.

## What is already settled, so it is not next

- The playbook runs on NoETL 5.3.2 with no data and blocks cleanly. Issue
  [#2](https://github.com/noetl/quantum/issues/2) is closed.
- Fetch-without-downloading works. Issue
  [#8](https://github.com/noetl/quantum/issues/8) is closed.
- A PASS JSON `score` is the task cost, and it is not the leaderboard
  column. Issue [#13](https://github.com/noetl/quantum/issues/13) is closed.
- Clifford cancellation is not a cost reduction. Versions 7 and 8 measured
  that. The optimize step no longer sends those files to the verifier.
