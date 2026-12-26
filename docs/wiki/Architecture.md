# Architecture

The baseline is one NoETL playbook. Quantum work is ordinary programs the
playbook starts. There is no second orchestrator.

## How it runs on NoETL, end to end

Everything is a NoETL playbook run. There is no second orchestrator, no
hand-run script and no notebook-only logic.

```
Kaggle notebook (private, Save & Run All, cell 5)
  └─ git clone noetl/quantum@main ; pip install noetl==5.3.2 kickmix==1.0.0
  └─ noetl run playbooks/vqcc_optimize.yaml --runtime local --json \
         --set data_dir=<competition input> --set runs_root=... --set seed=20261108
        start → check_data
          → adapt_{invsqrt,dqi,dfthcsos}       import each reference circuit
          → verify_{...}                       official kickmix verifier: PASS + JSON score
          → optimize_{...}                     python3 -m vqcc.pipeline optimize --task <t>
          │     child process, hard deadline (SIGTERM, SIGKILL +60 s)
          │     stream: normalize → phase merge → AND tracker → cancel window → qubit reuse
          │     candidate → official verifier → kept only on PASS and a strictly lower score
          → cost → package (fail-closed, PR #28 layout) → record (provenance.json)
  └─ vqcc_pipeline.yaml + reference verifiers (cross-check, about 28 min)
```

- **Validation:** every playbook edit is checked with
  `POST https://noetl.ai/api/dsl/validate`. The server version and schema
  digest are recorded in the playbook header.
- **Budget:** the optimize budget is 25200 s (invsqrt 3780 s, dqi 17640 s
  share with a 16200 s transform cap, dfthcsos 3780 s). Kaggle kills a run at
  12 h.
- **Progress:** `runs/optimize-progress.log` is tailed live into the Kaggle
  log, and `runs/<id>/optimize/<task>.log` and `.profile.json` are written
  atomically.
- **Submission:** not part of the playbook. It needs the owner's gate (see
  [Status](Status)).

Local development uses the same command with `--set data_dir=<local copy>`.
The official dqi verifier can also be run alone for fast checks: about 4 s at
256 shots, and about 85 s at the full 102,400 shots on 4 workers.

## Runtime

Tested command:

```bash
noetl run playbooks/vqcc_pipeline.yaml --runtime local --json
```

| Piece | Version | Role |
| --- | --- | --- |
| NoETL | 5.3.2: PyPI `noetl==5.3.2` (Rust CLI wheel; recipe at noetl/noetl tag `pypi-v5.3.2`, CLI source noetl/cli tag `v5.3.2`) | Local playbook runtime. `apiVersion: noetl.io/v2`. See [Tutorial-01-Environment](Tutorial-01-Environment). |
| Python | 3.12 | Adapters, formulas, packaging. |
| kickmix | 1.0.0 | Public Qualtran package. Builds and measures `.kmx` / `.kmb`. Not the Kaggle `kickmix.so`. |

NoETL 5.3.2 local execution runs `tool.kind: shell` with a `cmds` list and
routes with `next: [{step: name}]`. `kind: python` prints "not supported" and
is not used. Shell commands call `python3 -m vqcc.pipeline`.

`import noetl` then `noetl.run(path, variables=...)` calls that same local
engine. `tests/test_playbook_e2e.py` uses it with explicit variables.
`tests/test_playbook_cli.py` shells the operator command with no `--set`.

## Steps

`playbooks/vqcc_pipeline.yaml`:

1. `prepare` — create `runs/<id>/` and point `runs/active.json` at it.
2. `check_data` — report whether `data/verifiers` exists.
3. `adapt_invsqrt`, `adapt_dqi`, `adapt_dfthcsos` — import a baseline file if
   it is already on disk, or write a structural fixture when `mode=structural`.
4. `verify_invsqrt`, `verify_dqi`, `verify_dfthcsos` — official scripts when they exist. Absence blocks. Do not invent a pass.
5. `cost` — copy an authoritative verifier JSON `score` when the verify step stored one. Otherwise price a kickmix measurement when that formula's inputs exist. `leaderboard_score` stays null.
6. `package` — refuse a zip while any task has `competition_verified: false`.
7. `record` — write `provenance.json`. Do not append a guessed experiments row.

Workload keys: `mode`, `data_dir`, `runs_root`, `repo_root`. Override with
`noetl run ... --set key=value`.

## Modes

**competition** (default). A task with no file under `data/` gets
`role: absent` and `circuit_written: false`. A file that is present is hashed
and, when kickmix can read it, measured. It is not copied into git and it is
not marked verified.

**structural**. kickmix writes `fixture.kmx` and `fixture.kmb` under the run
directory from a fixed text circuit. The text says it is not a submission.
If kickmix is not installed, the adapt step exits 2 and writes nothing.

## Verification boundary

Official commands, official default (empty) salt, absolute paths, sequential:

```text
python3 ROOT/verifiers/invsqrt/verify_submission_invsqrt.py ROOT/sample_submission/invsqrt.kmb
python3 ROOT/verifiers/dqi/verify_submission_dqi.py ROOT/sample_submission/dqi.kmb
python3 ROOT/verifiers/dfthcsos/verify.py ROOT/sample_submission/dfthcsos
```

`ROOT` on Kaggle is `/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation`. A generic `verifiers/<task>/verify` hook is not these scripts. A tree marked `.vqcc-fixture` cannot set `competition_verified`. Append `--salt S` to each command for a non-empty salt. `--seed` is never passed: in the official scripts it overrides the circuit hash and the salt. Exit 0 alone is not a task pass. A pass needs exit 0, no timeout, and a stdout that is exactly one JSON object with `status` `PASS` and a positive `score`. A task pass is not an aggregate leaderboard score. No `--max-x` or other weakening flag is added.

## Score parsing

The official task scripts write one JSON object on stdout. The invsqrt script is the document redirected to `result.json`: `status` is `PASS` or `FAIL`, and `score` is that task's cost (lower is better). A full dqi run uses the same two fields. dfthcsos is read with the same rule. This repository does not have a dfthcsos stdout sample beyond that shared pair, so no extra chemistry keys are assumed.

`parse_verifier_stdout` reads that object when it is the whole stdout or when log lines precede it, but only the whole-stdout form can verify a task or give an authoritative cost. Nested maps (for example dqi `shot_operation_counts`) are dropped. Scalar fields are kept as the cost inputs. Two top-level objects that both contain `score` are `cost_parse: ambiguous` and are not a cost. A bare `cost:` or `score:` line is still stored as `one_line` and is not authoritative.

`cost_authoritative` is true only when all of these hold:

- the process is the official script, exit code 0, and not a timeout
- the dataset root is not marked `.vqcc-fixture`
- stdout has one JSON object with `status` `PASS` and a finite `score` greater than 0

A JSON `status` other than `PASS` sets the task to fail even if the process exited 0, so that candidate is not packageable. Spec FR-004: that JSON `score` overrides the hub and paper formulas for the task cost. The cost step copies it and names the source `official verifier JSON field score`.

The cost step stores the run salt with its report. The `record` summary reports `cost_authoritative` only when that salt is still the run salt (a report saved without one counts as the empty salt), and reports `cost_parse` and `parsed_cost` only for a verified task. Rerun `cost` after changing the salt.

`leaderboard_score` stays null. Spec FR-008 still marks the hub geometric mean of `refcost/cost` unconfirmed, and the paper states no aggregate. FR-009 allows that mean only on an explicit request (`vqcc.pipeline cost --aggregate` plus caller-supplied `--ref-*` values), labels it unconfirmed, and forbids the LB column. FR-016 keeps `leaderboard_score` null when no Kaggle leaderboard return was supplied. The spec defines no numeric refcosts, so they are not hardcoded from the private notebook.

cwd defaults to the dataset root. That was not recorded in the notebook evidence. `verifier_launch.json` in the dataset root can set `cwd` and `pythonpath` when the scripts' own notes require it. `PYTHONPATH` is prefixed with the dataset root, `verifiers/`, and the script directory.

This cloud workspace did not run those scripts on the competition data. The private notebook Version 3 did, with exit codes 0 and raw task costs 2076774.233715282, 24439466758900.453, and 3355599588.3155375. Those numbers are external evidence, not a result of this repository.

A structural circuit loading in kickmix is `measurement.status: measured`.
That is not competition verification.

## Optimization

`playbooks/vqcc_optimize.yaml` is separate from the eleven-step baseline so
`noetl run playbooks/vqcc_pipeline.yaml --runtime local --json` stays the
issue 2 command. The optimize playbook verifies each task, then calls
`python3 -m vqcc.pipeline optimize --task <name>`.

The rewriter in `vqcc/optimize.py` reads `.kmb` through a memory map and
writes column payloads to temporary files. It does not construct a
`kickmix.Circuit`, which is what keeps the ~886 MB dqi sample from being
loaded as a Python circuit. `.kmx` is streamed by line. A dfthcsos directory
is walked one file at a time; `submission.npz` is copied with a byte stream
and is not opened as an array.

Passes, all semantics-preserving on the kickmix instruction set. The same
passes run for every task. The task changes which static weight can veto a
write, because the published costs do not charge the same gates.

- Cancel a self-inverse gate with a later copy when every gate between them
  commutes. Self-inverse gates are X, CX, CCX, Z, CZ, CCZ, SWAP, CSWAP, NEG,
  and BIT_INVERT, including the conditional forms. CCX controls are unordered,
  CCZ and CZ and SWAP are symmetric, and CSWAP's swapped pair is unordered.
  Disjoint gates commute. Diagonal gates (Z, CZ, CCZ, Z_POW, NEG) commute.
  On top of that, for gates that share a condition bit, kickmix simulation
  (bits and shot phase) allows: X on the target of CX or CCX; Z or Z_POW on
  a control of CX, CCX, or CSWAP; CX gates that share only a control or only
  a target; CCX gates that share both controls; CZ on the two CCX controls;
  CCZ that covers both CCX controls and not the target; CX with CZ on its
  control and a third qubit. `PUSH_CONDITION` and `POP_CONDITION` are barriers.
  The search walks gates that share a qubit or a bit, so a 4096-gate horizon
  does not scan every instruction. Z-rotation merging does not use this horizon.
- Merge Z and Z_POW on the same qubit and the same condition by adding the
  exact 128-bit turn fraction, across any run of gates the phase commutes
  with. An exact identity is dropped. An exact half-turn is written as Z.
  Two level-4 rotations that sum to a T are merged: the invsqrt score prices
  a fine rotation far above one T, and the old lexicographic key refused that
  merge because `t_like` went up.
- A later `BIT_STORE0` or `BIT_STORE1` replaces an earlier store of the same
  bit under the same condition. An adjacent `PUSH_CONDITION` / `POP_CONDITION`
  with nothing between them is removed.
- Measurement uncompute of one clean Toffoli. A `CCX` whose target was `|0>`
  before the compute, and whose controls and target are not bit-flipped
  before the matching `CCX`, is an AND uncompute. If a gate between them does
  not commute with that `CCX` (the target was used), or the pair sits farther
  apart than the cancellation horizon, the second `CCX` is replaced by
  `BIT_STORE0`, `HMR`, and `CZ` on the two controls conditioned on the
  measurement bit. That is kickmix `del_and`. The compute `CCX` stays. A pair
  the horizon can still delete entirely is left for that deletion, which
  removes two Toffolis instead of one. A qubit is known `|0>` only when it
  is unnamed scratch in a file that has registers, or when `R` or `HMR` just
  reset it. Named register qubits are not assumed clean. `PUSH_CONDITION`
  is part of the match: the uncompute has to sit under the same condition
  stack, and the replacement stays inside that stack.
- Shared-control factoring. While that clean AND is still on its target, a
  later `CCX` of the same control values and a different target is replaced
  by `CX` from the qubit that holds the AND. The compute `CCX` stays. A
  phase on the AND target does not block the copy. Tracking accepts a
  control that is written and then restored to the same value (`X`·`X`,
  `CX`·`CX` while the `CX` control is unchanged, `CCX`·`CCX`,
  `CSWAP`·`CSWAP`, `SWAP`·`SWAP`) and an unconditional `SWAP` that moves
  the control onto the later `CCX`. A reset, a measurement, or any write
  the tracker cannot prove undone still leaves the second `CCX` alone.
  The later `CCX` may sit under a narrower condition than the one that
  computed the AND. The `CX` keeps that narrower condition. A same-target
  pair whose firing conditions differ is not an uncompute.
- Measurement replay. Kickmix `del_and` (`HMR` plus `CZ` on the two
  controls) can be delayed while the controls stay put. A later `CCX` of
  those controls onto a different target becomes `CX` from the qubit that
  still holds the AND. A recompute onto that same qubit emits the delayed
  pair first and keeps the `CCX`. A write of a control, a use of the
  measured bit, or a use of the AND qubit emits the delayed pair first.
  Version 9's `and_uncomputes: 0` is the case where the circuit already
  used `del_and`, so there was no second `CCX` to replace until this delay.
- Qubit lifetime reuse. Scratch wires are renamed onto an id that is known
  `|0>`: a real gap in the id space, or an id freed by an unconditional
  `R` or `HMR`. The physical id is fixed for one lifetime, so `SWAP` and
  `CSWAP` are renamed like any other gate. Named register ids are never
  renumbered and are never given to scratch. Without a named quantum
  register the pass is off. A conditional reset does not free an id. The
  profile's `reuse_headroom_vs_header` is the gap between the header and
  the peak live set; it is not itself a score.

What gets a verifier call (FR-003, FR-004):

- A lower static weight. invsqrt's weight is `4*Toffoli + T + 16*fine`
  (16 is kickmix's 4-Toffoli synthesis stand-in, not the shot-mean score).
  dqi and dfthcsos use `4*Toffoli` only. Conditional gates are still counted
  statically; the verifier's shot mean is the score.
- Or a smaller qubit count. `Q` is one past the highest id that is still
  named by a register or used by an emitted gate. A scratch id that the
  rewrite no longer touches is not padded with a pair of `Z` gates.
  Register ids stay, so the named input layout is not renumbered.
  For a dfthcsos directory, a drop in the sum of per-file widths is also
  sent. The official dfthcsos `Q` is not that per-file width.
- The step JSON includes `structure`, the profile from `vqcc/profile.py`.
  The profile is written even when no candidate is sent to the verifier.
- Not a higher static weight, and not a wider header.
- Not a shorter instruction stream whose charged weight and `Q` are
  unchanged. Kaggle version 7 sent those Clifford-only shrinks to the
  verifier; the JSON scores did not move.

`submission.npz` is still a byte copy.

Retention uses the official verifier JSON `score`. Lower is better: user
story 2 asks for a cheaper circuit, and the hub ratio is reference-cost over
cost. A candidate is kept only when `competition_verified` is true,
`cost_authoritative` is true, and the new score is strictly less than the
retained score (FR-004, FR-011). Otherwise the previous path stays. One
optimize step never writes another task's files (user story 2, scenario 1).

Defaults are one candidate, a 4096-gate cancellation horizon, a 2 GiB
per-file budget, and a 25200 s (7 hour) cap on the optimize phase.
That cap is split invsqrt 3780 s, dqi 17640 s, dfthcsos 3780 s. Each
streaming transform (`profile`, `restore`, `cancel`, `reuse`) is also
capped at 7200 s. The cap is one absolute deadline stored in
`state.json` as `optimize_clock.deadline_epoch` the first time an optimize
step runs. Later tasks only get the time still left. The heavy transform
runs in a child process. When the deadline passes, the parent sends
SIGTERM and, if the child is still alive after 60 s, SIGKILL. A killed
task keeps the previous artifact, records `optimization.status` `timeout`,
and the cost, package, and record steps still run. `VQCC_OPTIMIZE_BUDGET_S`,
`VQCC_TRANSFORM_BUDGET_S`, and `VQCC_TASK_BUDGET_S` override the playbook
numbers. `max_candidates` is limited to 3. `prepare` in this playbook
does not pass `--package-when-verified`.

Progress is appended, flushed on every line, to
`runs/<run_id>/optimize/<task>.log` and to `runs/optimize-progress.log`.
A line is written at each phase boundary (`parse`, `profile`, `restore`,
`cancel`, `reuse`, `materialize`, `timeout`) and at least every 60 s during
the stream. It names the phase, gates processed, elapsed time, remaining
budget, candidate count, and the eligible and same_wire_reaccumulate counts.
`runs/<run_id>/optimize/<task>.profile.json` and `state.json` are replaced
atomically on that same cadence. noetl 5.3.2 local runtime returns a shell
step's stdout and stderr only when the step exits, so a notebook that
needs a live log tails `runs/optimize-progress.log`.

## Costs

| Task | What the cost step computes |
| --- | --- |
| any task with `cost_authoritative` | The verifier JSON `score`. Hub and paper formulas are not re-derived (FR-004). FR-006 and FR-007 are resolved: `vqcc.formulas` `OFFICIAL` recomputes the score as a cross-check. |
| invsqrt, no authoritative score | `Q * (toffoli_like + t_like/4)` from kickmix counts. Paper Z_POW pricing beyond `num_t_like` is not applied. Hub and paper agree on this product. |
| dqi, no authoritative score | Counts only. `R(ε)` is not applied by the pipeline (FR-006 is resolved, the official `R` is in `vqcc.formulas`). |
| dfthcsos, no authoritative score | Qubit-cap note from the measured file. `λ_eff` is not applied by the pipeline (FR-007 is resolved, the official `λ_eff` is in `vqcc.formulas`). |
| aggregate | Hub geometric mean only with `--aggregate` and caller-supplied refcosts for all three tasks, and only from three authoritative scores. `unconfirmed: true`. `leaderboard_score` stays null (FR-008, FR-009, FR-016). |

## Packaging

`vqcc.packaging` checks the hub zip layout on files the caller already has.
The playbook does not call it until every task is `competition_verified`.
Unit tests cover gaps, extra files, and missing npz keys with labeled fixtures.
