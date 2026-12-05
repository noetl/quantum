# Status

**Last refreshed:** 2026-12-04 (UTC).
**Canonical source:** [`STATE.md`](https://github.com/noetl/quantum/blob/main/STATE.md) in the repo. This page is a copy of its headline numbers. If they disagree, `STATE.md` wins.
**Refresh cadence:** every Kaggle run, every merged pipeline PR, every submission and every retraction.

> **Kaggle** = measured on Kaggle (an official verifier run in a private
> notebook, or a leaderboard score). **local** = the same official verifiers
> run on a developer machine. The leaderboard score is the geometric mean of
> the three per-task ratios `reference cost / submitted cost`; the reference
> scores 1.0.

## Two tracks. Keep them apart.

| | Our optimizer (Track A) | Wrapped public circuits (Track B) |
| :-- | :-- | :-- |
| Playbook | `vqcc_optimize.yaml` | `vqcc_portfolio.yaml` ([PR #34](https://github.com/noetl/quantum/pull/34)) |
| Whose circuits | ours (rewrites of the reference) | **other authors'** ([credits](https://github.com/noetl/quantum/blob/main/portfolio/CREDITS.md)) |
| invsqrt / dqi / dfthcsos | 1.0039× (Kaggle) / 1.0× / 1.0× | 27.93× / 70.81× / 11.39× (local, all 5 salts PASS) |
| Score | **≈ 1.0013** | **≈ 28.24 (local; worst salt 28.20)** |
| Counts for | ranking and prizes | **ranking only. Not original, not prize-eligible.** |

## Original generators (own circuits, prize-eligible track)

Own circuits built by `tasks/*/generate.py`, each written only if the official verifier passes at
every salt. All ratios are **local** (official verifier on our AMD box, not Kaggle); nothing was
submitted. Detail: [`STATE.md`](https://github.com/noetl/quantum/blob/main/STATE.md).

| Task | Local ratio vs reference | Where |
| :-- | :-- | :-- |
| invsqrt | **11.0899x** (score 187,267.06; 11.075x / 187,519.10 after [PR #42](https://github.com/noetl/quantum/pull/42); 6.9384x after [PR #38](https://github.com/noetl/quantum/pull/38)) | [PR #48](https://github.com/noetl/quantum/pull/48), merged |
| dfthcsos | **1.8471x** (score 1,816,668,149.27, compact `(R,B,C)` = (16,129,44) factorization at brot 10, `--gauge global`, J 11 / 6 ancillas / K 7, 2,127 Toffolis per file; before: 1.4588x / 2,300,290,111.36, `--c-truncate 30`, 3,963 Toffolis per file, after [PR #47](https://github.com/noetl/quantum/pull/47); 1.4131x after [PR #46](https://github.com/noetl/quantum/pull/46), 1.2932x after [PR #43](https://github.com/noetl/quantum/pull/43), 1.1994x after [PR #40](https://github.com/noetl/quantum/pull/40)) | [PR #50](https://github.com/noetl/quantum/pull/50), merged |
| dqi | **10.6517x** (round 5, packed J-fraction with block-Moebius chunks, `decoder="pmjb"`: Q 1,084, T 1,631,621, worst-salt score 2,294,428,734,636.88, 0 value errors, phase errors 0 / 1 / 0 from a documented approximation (4.5e-6/shot decoder failures on 4 x 10^6 shots; expected verifier errors 0.32 per run = 0.18 value + 0.14 phase); main: round 4 slot-free BM, 9.5070x, Q 1,770, T 676,398, [PR #49](https://github.com/noetl/quantum/pull/49), merged; 4.4959x after [PR #45](https://github.com/noetl/quantum/pull/45)) | branch `feat/dqi-pmjb`, PR pending |
| **Geometric mean** | **6.0202x** with dqi round 5 (local calculation = cbrt(11.0899 x 10.6517 x 1.8471); main: 5.7963x) | |

The leaderboard score is the geometric mean of the three per-task ratios (per this page), so this
is the number comparable to the Track A and B rows above, not a Kaggle measurement.

## Submission status

- **Account `kadyapam`: 8 submissions, 2026-10-23 to 27, best public score 21.37712 (Kaggle).** Made by Dimitri with a separate approach, outside this repository. Their messages credit other teams' public circuits.
- **Nothing from this repository's pipelines has been submitted.** The Track A package (≈ 1.0013) is held, because it would not change the account's position. The Track B package is staged for the owner's decision.
- A public notebook is needed only for the Milestone and Longest Leader prizes, not to submit.

## Track A details (our optimizer)

| Task | Reference (Kaggle) | Best measured on Kaggle | v14 (Kaggle) | Latest local |
| :-- | :-- | :-- | :-- | :-- |
| invsqrt | 2076774.233715282 | **2068786.6405086848** (v9, PASS, Q 259) | PASS 2068786.6405086848 | PASS 2068786.6405086848 |
| dqi | 24439466758900.453 | reference | candidate **FAIL** (phase errors 50948/102400) | PASS 0/102400, 24439469791639.395 (worse, not kept) |
| dfthcsos | 3355599588.3155375 | reference | PASS on reference, no candidate | — |

## Track A Kaggle run history

| Version | main | Result (Kaggle) |
| :-- | :-- | :-- |
| 6–8 | PRs #15, #16, #18 | every task at reference |
| **9** | `da8490e` (PR #20) | **invsqrt PASS 2068786.64** (Q 260→259); others at reference |
| 10 | `5e22448` (PR #23) | no change |
| 11, 12 | PRs #24, #25 | killed at Kaggle's 12 h limit, no optimizer output |
| 13 | `38c11d2` (PR #26) | deadline held; invsqrt and dqi timed out (a throughput regression); all at reference |
| **14** | `9208fa2` (PR #27) | first full pass on every task; invsqrt tie; **dqi candidate FAIL**; dfthcsos at reference |

There has been no Kaggle run since v14. The next one starts only when a local candidate passes the official verifier with a strictly lower score. The full table is in [Tutorial 6: Optimization history](Tutorial-06-History).

## Pipeline PRs since v14

| PR | What | Effect on scores |
| :-- | :-- | :-- |
| [#29](https://github.com/noetl/quantum/pull/29) | Docs: names the exact NoETL 5.3.2 distribution (PyPI wheel `noetl==5.3.2`) | none |
| [#30](https://github.com/noetl/quantum/pull/30) | Fixes four AND-tracker soundness bugs behind the v14 dqi FAIL | dqi now PASSes locally, worse than reference |
| [#31](https://github.com/noetl/quantum/pull/31) | Renames the profiler label `control_mutated` to `same_wire_reaccumulate` | none (label only) |
| [#34](https://github.com/noetl/quantum/pull/34) | Portfolio pipeline: hash-pinned external circuits, multi-salt verification | Track B (ranking only) |

## Live threads

- [#19](https://github.com/noetl/quantum/issues/19): structural optimization, root causes and retractions
- [#9](https://github.com/noetl/quantum/issues/9): per-task loop, per-run evidence
- [#7](https://github.com/noetl/quantum/issues/7): submission packaging and the submit gate

See also [Current Problems](Current-Problems), [Decisions Log](Decisions-Log) and [Architecture](Architecture).
