# Status

**Last refreshed:** 2026-12-10 (UTC), as of submission 13 (ref 59641366, public score 8.96197, the new best public score of this repo's submissions; previous best: 8.63976, submission 12). Headline: 8.9434x local (dqi 12.8986x, Gu-style decoder, PR #74, main `817ad17`). Later: the current dqi circuit is DQI-4 (13.005361x); Kaggle submission 18 (ref 60794121), public score 9.89708, used it. The rest of this page has not been refreshed past submission 13.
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
every salt. All ratios are **local** (official verifier on our AMD box, not Kaggle); Kaggle submissions of
these circuits are listed under [Kaggle submissions](#kaggle-submissions). Detail: [`STATE.md`](https://github.com/noetl/quantum/blob/main/STATE.md).

| Task | Local ratio vs reference | Where |
| :-- | :-- | :-- |
| invsqrt | **11.0899x** (score 187,267.06; 11.075x / 187,519.10 after [PR #42](https://github.com/noetl/quantum/pull/42); 6.9384x after [PR #38](https://github.com/noetl/quantum/pull/38)) | [PR #48](https://github.com/noetl/quantum/pull/48), merged |
| dfthcsos | **5.5882x** (local, cpl8: G94 with the default linear ANGLE loader, J=4, T 30,030, Q 423, score 600,483,817.64, official 3-salt PASS, `submission_sha256` `c09ae29c...`; on a local branch, not merged; Kaggle submission: pending); merged: 5.0008x (local; merged in [PR #72](https://github.com/noetl/quantum/pull/72) (main `f186fd7`), submitted as Kaggle submission 12 (ref 59539864, public 8.63976) and again in submission 13 (ref 59641366, public 8.96197); score 671,010,597.56, frozen refit table G94 = the (13,129,36) table with refitted weights, offsets and one-body words, T 28,676, Q 495, lambda_eff 47.27, error_2 19.94 mHa (0.06 mHa margin), E_gap 3.9201, 3 salts PASS, `submission_sha256` `00515ed6...8f9b`); previous: 4.8810x (local; merged in [PR #70](https://github.com/noetl/quantum/pull/70) (main `de477b2`), submitted as Kaggle submission 11 (ref 59534734, public 8.57023); score 687,476,141.46, frozen compact (13,129,36) table at brot 8, J 13 / ancilla budget 13 / K 6, T 28,676, Q 495, lambda_eff 48.43, error_2 19.72 mHa (0.28 mHa margin), 3 salts PASS, `submission_sha256` `d48308fb...31d3`); previous: 4.7037x (score 713,403,073.52, GPU-fit compact (13,129,44) table "13_Lm5_pol" at brot 8 (LMQ grid + hard-grid polish), J 13 / ancilla budget 13 / K 6, T 29,693, Q 495, lambda_eff 48.54, error_2 18.93 mHa (1.07 mHa margin), merged in [PR #64](https://github.com/noetl/quantum/pull/64) (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819) and again in submission 10 (ref 59506528, public 8.46512); before: 4.4257x / 758,215,188.25 with the (14,129,44) table "14_Lm5" (0.89 mHa margin), merged in [PR #60](https://github.com/noetl/quantum/pull/60) (main `1153900`), submitted as Kaggle submission 7 (ref 59403585, public 8.06809) and again in submission 8 (ref 59414237); 4.4181x / 759,514,674.61 with the first R=14 table "b6" (0.54 mHa margin, not submitted); 3.9490x / 849,737,398.19 with the (16,129,44) table "Lm5", [PR #58](https://github.com/noetl/quantum/pull/58), merged, submitted as Kaggle submission 6 (ref 59399693, public 7.76736); before PR #58: 3.8312x / 875,851,148.57 with table "q2", [PR #56](https://github.com/noetl/quantum/pull/56), merged, submitted as Kaggle submission 5; CPU-reproducible path 3.4215x / 980,727,467.53 with the exact hard-grid word polish; 1.8471x / 1,816,668,149.27 at brot 10, PR #50; main before: 1.4588x / 2,300,290,111.36, `--c-truncate 30`, 3,963 Toffolis per file, after [PR #47](https://github.com/noetl/quantum/pull/47); 1.4131x after [PR #46](https://github.com/noetl/quantum/pull/46), 1.2932x after [PR #43](https://github.com/noetl/quantum/pull/43), 1.1994x after [PR #40](https://github.com/noetl/quantum/pull/40)) | G94: [PR #72](https://github.com/noetl/quantum/pull/72) merged (main `f186fd7`, Kaggle submission 12), refit on top of the PR #70 table; C36: [PR #70](https://github.com/noetl/quantum/pull/70) merged (main `de477b2`, Kaggle submission 11); [PR #64](https://github.com/noetl/quantum/pull/64) merged (main `78ac785`, R=13 13_Lm5_pol, docs only, Kaggle submission 9); [PR #60](https://github.com/noetl/quantum/pull/60) merged (R=14 14_Lm5, docs only); [PR #58](https://github.com/noetl/quantum/pull/58) merged (Lm5); [PR #56](https://github.com/noetl/quantum/pull/56) merged (brot 8 q2), [PR #55](https://github.com/noetl/quantum/pull/55) merged (GPU sweep driver), [PR #50](https://github.com/noetl/quantum/pull/50) merged (brot 10) |
| dqi | **13.005361x** (current: DQI-4, [PR #83](https://github.com/noetl/quantum/pull/83), main `8e22086`; Q 1,819, T 468,172, sha256 `acadb164...3caf`; official 3-salt PASS; used in Kaggle submission 18, ref 60794121, public 9.89708); previous: **12.8986x** (the Gu-style decoder, the default dqi circuit since gu7; merged in [PR #74](https://github.com/noetl/quantum/pull/74) (main `817ad17`), submitted as Kaggle submission 13 (ref 59641366, public 8.96197); local geomean 8.9434x = cbrt(11.0899 x 12.8986 x 5.0008); official verifier on MS-A2, 2026-12-10 UTC, 3 salts PASS, Q 1,819, T 472,048, worst-salt score 1,894,741,770,382.49, value errors 5 / 4 / 1, phase 0, sha256 `470d9519...d92a`; portfolio salts worst of 5: 12.8986x (salt `""`, 1,894,741,770,382.49; all 5 PASS, value errors 5 / 2 / 2 / 1 / 4, phase 0)); previous: 11.6289x (Chien skip, merged in [PR #66](https://github.com/noetl/quantum/pull/66) (main `a5edbc7`), submitted as Kaggle submission 10 (ref 59506528, public 8.46512); official verifier on MS-A2, 2026-12-07, 3 salts PASS, Q 1,048, T 1,598,949, worst-salt score 2,101,618,579,823.79, value errors 1 / 0 / 0, phase errors 0, sha256 `36ea019f...6719`); previous: 11.5883x (round 6, merged in [PR #62](https://github.com/noetl/quantum/pull/62) (main `c7660c9`), submitted as Kaggle submission 8 (ref 59414237, public 8.29796) and again in submission 9 (ref 59417397): pmjb peak shave, Q 1,048, T 1,604,549, worst-salt score 2,108,979,079,781.58, 0 value errors, phase errors 1 / 0 / 0 (same approximation as round 5: identical dirty / clean-wrong rows to round 5 on the 4 x 10^6 measured shots, 0.32 expected verifier errors per run; measured, not proven for every row), sha256 `371bc572...ec2f`); round 5: 10.6517x ( packed J-fraction with block-Moebius chunks, `decoder="pmjb"`: Q 1,084, T 1,631,621, worst-salt score 2,294,428,734,636.88, 0 value errors, phase errors 0 / 1 / 0 from a documented approximation (4.5e-6/shot decoder failures on 4 x 10^6 shots; expected verifier errors 0.32 per run = 0.18 value + 0.14 phase); before: round 4 slot-free BM, 9.5070x, Q 1,770, T 676,398, [PR #49](https://github.com/noetl/quantum/pull/49); 4.4959x after [PR #45](https://github.com/noetl/quantum/pull/45)) | Gu-style: [PR #74](https://github.com/noetl/quantum/pull/74), merged (main `817ad17`), Kaggle submission 13; Chien skip: [PR #66](https://github.com/noetl/quantum/pull/66), merged (main `a5edbc7`), Kaggle submissions 10, 11 and 12; round 6: [PR #62](https://github.com/noetl/quantum/pull/62), merged (main `c7660c9`), Kaggle submissions 8 and 9; round 5: [PR #53](https://github.com/noetl/quantum/pull/53), merged |
| **Geometric mean** | **9.2807x** (local, unmerged: cbrt(11.0899 x 12.8986 x 5.5882), previous 8.9434x); merged: 8.9434x (local calculation = cbrt(11.0899 x 12.8986 x 5.0008), dqi Gu-style decoder, main `817ad17`, [PR #74](https://github.com/noetl/quantum/pull/74), submitted as Kaggle submission 13 (ref 59641366, public 8.96197)); previous: 8.6398x (local calculation = cbrt(11.0899 x 11.6289 x 5.0008), refit table G94, main `f186fd7`, [PR #72](https://github.com/noetl/quantum/pull/72), submitted as Kaggle submission 12 (ref 59539864, public 8.63976)); previous: 8.5702x (local calculation = cbrt(11.0899 x 11.6289 x 4.8810), main `de477b2`, [PR #70](https://github.com/noetl/quantum/pull/70), submitted as Kaggle submission 11 (ref 59534734, public 8.57023)); previous: 8.4652x (local calculation = cbrt(11.0899 x 11.6289 x 4.7037), main `a5edbc7`, dqi Chien skip [PR #66](https://github.com/noetl/quantum/pull/66), submitted as Kaggle submission 10 (ref 59506528, public 8.46512)); previous: 8.4553x (local calculation = cbrt(11.0899 x 11.5883 x 4.7037), main `78ac785`: invsqrt 11.0899x, dqi round 6 11.5883x, dfthcsos GPU table 13_Lm5_pol 4.7037x at R=13, merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819)); before: 8.2853x on main `c7660c9` / Kaggle submission 8 (cbrt(11.0899 x 11.5883 x 4.4257), dqi round 6, PR #62, merged, with 14_Lm5, submitted as Kaggle submission 8 (ref 59414237, public 8.29796)); 8.0558x on main `1153900` (cbrt(11.0899 x 10.6517 x 4.4257), dfthcsos brot 8 GPU table 14_Lm5 at R=14, PR #60, merged (main `1153900`), submitted as Kaggle submission 7 (ref 59403585, public 8.06809); before: 8.0512x with b6 4.4181x (R=14, not submitted); 7.7555x with Lm5 3.9490x, PR #58, merged, submitted as Kaggle submission 6 (ref 59399693, public 7.76736); before PR #58: 7.6776x with q2 3.8312x, PR #56, merged (main headline from PR #56 until PR #58), submitted as Kaggle submission 5 (public 7.68938); 7.3936x with the CPU path 3.4215x; before PR #56: 6.0202x with 1.8471x) | |

The leaderboard score is the geometric mean of the three per-task ratios (per this page), so this
is the number comparable to the Track A and B rows above, not a Kaggle measurement.

## Submission status

- **Account `kadyapam` (team kadyapam): 20 submissions, 2026-10-23 to 2026-12-08 UTC, best public score 21.37712 (Kaggle, 2026-10-27, fused public notebook).** 8 in October 2026 from public notebooks, made by Dimitri with a separate approach, outside this repository (their messages credit other teams' public circuits). 12 in December 2026 from this repository's original generators, listed in [Kaggle submissions](#kaggle-submissions) below.
- **The Track A and Track B packages from this repository have not been submitted.** Original-generator submissions are in [Kaggle submissions](#kaggle-submissions) below. The Track A package (≈ 1.0013) is held, because it would not change the account's position. The Track B package is staged for the owner's decision.
- A public notebook is needed only for the Milestone and Longest Leader prizes, not to submit.

## Kaggle submissions

Original-generator packages (the three `tasks/*/generate.py` circuits), all submitted from the
team account `kadyapam` (team kadyapam). Local ratios are the
official verifiers run on our machines; the public score is Kaggle's.

| # | Kaggle ref (account `kadyapam`) | main | Local per-task ratios (invsqrt / dqi / dfthcsos) | Local geomean | Public score (Kaggle) |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | 59333805 | `9b4142f` | — | — | 2.92390 |
| 2 | 59366385 | `806d75f` | — | — | 4.12838 |
| 3 | 59381997 | `6710670` | 11.0899x / 9.5070x / 1.8471x | 5.7964x | 5.80839 |
| 4 | 59386615 | `4eb05c6` | 11.0899x / 10.6517x / 1.8471x | 6.0202x | 6.02943 |
| 5 | 59396549 | `fa23328` | 11.0899x / 10.6517x / 3.8312x | 7.6776x | 7.68938 |
| 6 | 59399693 | `c027669` | 11.0899x / 10.6517x / 3.9490x | 7.7555x | 7.76736 |
| 7 | 59403585 | `1153900` | 11.0899x / 10.6517x / 4.4257x | 8.0558x | 8.06809 |
| 8 | 59414237 | `c7660c9` | 11.0899x / 11.5883x / 4.4257x | 8.2853x | 8.29796 |
| 9 | 59417397 | `78ac785` | 11.0899x / 11.5883x / 4.7037x | 8.4553x | 8.46819 (public high-water mark until submission 11) |
| 10 | 59506528 | `a5edbc7` | 11.0899x / 11.6289x / 4.7037x | 8.4652x | 8.46512 (below submission 9) |
| 11 | 59534734 | `de477b2` | 11.0899x / 11.6289x / 4.8810x | 8.5702x | 8.57023 (public high-water mark before submission 12) |
| 12 | 59539864 | `f186fd7` | 11.0899x / 11.6289x / 5.0008x | 8.6398x | 8.63976 (public high-water mark before submission 13) |
| **13** | 59641366 | `817ad17` | 11.0899x / 12.8986x / 5.0008x | **8.9434x** | **8.96197** (the new best public score of this repo's submissions) |

**Submission 3** (main `6710670`, after PRs #48, #49, #50):

- Built on MS-A2 from main `6710670`; official verifier at salts `""`, `noetl-s1`, `noetl-s2`: all PASS, `official_full` for every task.
- invsqrt **11.0899x** (score 187,267.06, Q 103, 1,578 Toffolis), `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **9.5070x** (worst-salt score 2,570,675,845,609.32, Q 1,770, T 676,398), `dqi.kmb` sha256 `21c6b04dc314e3bff960ea7966e8b1db1aa2e00fa4ef597fa6a957205c592db1`.
- dfthcsos **1.8471x** (score 1,816,668,149.27), `submission_sha256` `fa19ec77a57b7899ec2425b76fac7a8b72d1330768b2835ea3b6d8c1c59d2d0f`. The input factorization table is kept outside the repo (sha256 `a08dad7dd7d7b19affb790d5b4ffaceb4a592e975a5db200d23ac283ffcf3c67`).
- `submission.zip` sha256 `bf6d1fc59451c2f92c27881c486ddabdd073395505d17fe5d4a23966151aa29e`, 18,199,190 bytes, 10 entries (not in the repo).
- Local geomean **5.7964x** (5.7963x elsewhere on this page is the same value rounded from the 4-decimal ratios). Kaggle ref 59381997, public score 5.80839.

**Submission 4** (main `4eb05c6`, after PR #53, dqi round 5):

- Built on MS-A2 from main `4eb05c6`; official verifier at salts `""`, `noetl-s1`, `noetl-s2`: all PASS, `official_full` for every task.
- invsqrt **11.0899x**, same circuit as submission 3, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **10.6517x** (round 5, block-Moebius PMJ; worst-salt score 2,294,428,734,636.88, Q 1,084, T 1,631,621), `dqi.kmb` sha256 `bb243cfa555cc85c7a02a25818656f6301a2b4d8b45da10b89e8023aa5c29c69`.
- dfthcsos **1.8471x**, same circuit as submission 3, `submission_sha256` `fa19ec77a57b7899ec2425b76fac7a8b72d1330768b2835ea3b6d8c1c59d2d0f`. The input factorization table is kept outside the repo (sha256 `a08dad7dd7d7b19affb790d5b4ffaceb4a592e975a5db200d23ac283ffcf3c67`).
- `submission.zip` sha256 `26ba72afffdf78b807dbea1e2b5c9658a9cee78792595534b68ad1943d2d00ee`, 30,309,312 bytes, 10 entries (not in the repo).
- Local geomean **6.0202x**. Submitted 2026-12-05 10:29 UTC, Kaggle ref 59386615, public score 6.02943.

**Submission 5** (main `fa23328`, after PR #56 dfthcsos brot 8 and PR #55 GPU sweep driver):

- Built on MS-A2 from main `fa23328`; official verifier at salts `""`, `noetl-s1`, `noetl-s2`: all PASS, `official_full` for every task.
- invsqrt **11.0899x**, same circuit as submissions 3 and 4, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **10.6517x** (round 5), same circuit as submission 4, `dqi.kmb` sha256 `bb243cfa555cc85c7a02a25818656f6301a2b4d8b45da10b89e8023aa5c29c69`.
- dfthcsos **3.8312x** (brot 8 compact table from the GPU sweep; score 875,851,148.57, J 13 / 12 ancillas / K 6, T 35,600, Q 495), `submission_sha256` `f182514aee450266714b0fb9788c712c9365fa00e367c86d2df2c1e461c30884`. The input factorization table is kept outside the repo (sha256 `42e932a7c43659359ed250702517bb2bfa2fe3c4223bd22fd09ba4485c2443bd`).
- `submission.zip` sha256 `ba4a78ff845afd5c4fae711dddcbd65868fe34b8e2efdd64c44eeb98d3c960b2`, 30,185,543 bytes, 9 entries (not in the repo).
- Local geomean **7.6776x**. Submitted 2026-12-05 15:05 UTC, Kaggle ref 59396549, public score 7.68938.

**Submission 6** (main `c027669`, after PR #58 dfthcsos Lm5 table):

- Built on MS-A2 from main `c027669`; official verifier at salts `""`, `noetl-s1`, `noetl-s2`: all PASS, `official_full` for every task.
- invsqrt **11.0899x**, same circuit as submissions 3, 4 and 5, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **10.6517x** (round 5), same circuit as submissions 4 and 5, `dqi.kmb` sha256 `bb243cfa555cc85c7a02a25818656f6301a2b4d8b45da10b89e8023aa5c29c69`.
- dfthcsos **3.9490x** (brot 8 GPU-fit table "Lm5", [PR #58](https://github.com/noetl/quantum/pull/58); score 849,737,398.19, J 13 / 12 ancillas / K 6, T 35,600, Q 495), `submission_sha256` `35dbea113b9396020ada3ed6faa3c123ffbd506e996f41a0a76307c0e971f113`. The input factorization table is kept outside the repo (sha256 `b6265cf2a755b9a386adf98e8b63407a993dfc10c07f612263e35977c930cb56`).
- `submission.zip` sha256 `8b4c5eff99259c5849def1ea03191661c72a40726554175ccc51f59936a9a925`, 30,175,110 bytes, 9 entries (not in the repo).
- Local geomean **7.7555x**. Submitted 2026-12-05 16:26 UTC, Kaggle ref 59399693, public score 7.76736 (previous best repository public score 7.68938, submission 5).

**Submission 7** (main `1153900`, after PR #60 dfthcsos R=14 table 14_Lm5):

- Built on MS-A2 from main `1153900`; official verifier at salts `""`, `noetl-s1`, `noetl-s2`: all PASS, `official_full` for every task.
- invsqrt **11.0899x**, same circuit as submissions 3 to 6, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **10.6517x** (round 5), same circuit as submissions 4 to 6, `dqi.kmb` sha256 `bb243cfa555cc85c7a02a25818656f6301a2b4d8b45da10b89e8023aa5c29c69`.
- dfthcsos **4.4257x** (R=14 GPU-fit table "14_Lm5" at brot 8, [PR #60](https://github.com/noetl/quantum/pull/60); score 758,215,188.25, J 13 / K 6, T 31,666, Q 495), `submission_sha256` `b0d32a20852c059a686bf86cdf436483ecb873f388a0d6be3f167f4fb06fead1`. The input factorization table is kept outside the repo (sha256 `1a9763d7c6ceb2758369dddf05b7bc8b70301ac9f1f2f4779ad264d122ff1970`).
- `submission.zip` sha256 `68dcf2034bd347e28fe10207ea26bc7281c3c45049ed60377aa464f3bf0cb045`, 30,012,159 bytes, 9 entries (not in the repo).
- Local geomean **8.0558x**. Submitted 2026-12-05 18:27 UTC, Kaggle ref 59403585, public score 8.06809 (previous best repository public score 7.76736, submission 6).

**Submission 8** (main `c7660c9`, after PR #62 dqi round 6 pmjb peak shave):

- Built on MS-A2 from main `c7660c9`; official verifier at salts `""`, `noetl-s1`, `noetl-s2`: all PASS, `official_full` for every task.
- invsqrt **11.0899x**, same circuit as submissions 3 to 7, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **11.5883x** (round 6, pmjb peak shave, [PR #62](https://github.com/noetl/quantum/pull/62); Q 1,048, T 1,604,549), `dqi.kmb` sha256 `371bc5725a716078b442552b0c8fecad200d0e9c48cfb90bd734e113b2c5ec2f` (submissions 4 to 7 used the round-5 `bb243cfa...`).
- dfthcsos **4.4257x** (R=14 GPU-fit table "14_Lm5" at brot 8), same circuit as submission 7, `submission_sha256` `b0d32a20852c059a686bf86cdf436483ecb873f388a0d6be3f167f4fb06fead1`. The input factorization table is kept outside the repo (sha256 `1a9763d7c6ceb2758369dddf05b7bc8b70301ac9f1f2f4779ad264d122ff1970`).
- `submission.zip` sha256 `d5e863f5a416338313fd9183421dd0468e772a5f5d6999fd217c64fddd818676`, 29,933,457 bytes, 9 entries (not in the repo).
- Local geomean **8.2853x**. Submitted 2026-12-06 00:12 UTC, Kaggle ref 59414237, public score 8.29796 (previous best repository public score 8.06809, submission 7).

**Submission 9** (main `78ac785`, after PR #64 dfthcsos R=13 table 13_Lm5_pol):

- Built on MS-A2 from main `78ac785`; official verifier at salts `""`, `noetl-s1`, `noetl-s2`: all PASS, `official_full` for every task.
- invsqrt **11.0899x**, same circuit as submissions 3 to 8, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **11.5883x** (round 6, Q 1,048), same circuit as submission 8, `dqi.kmb` sha256 `371bc5725a716078b442552b0c8fecad200d0e9c48cfb90bd734e113b2c5ec2f`.
- dfthcsos **4.7037x** (R=13 GPU-fit table "13_Lm5_pol" at brot 8, [PR #64](https://github.com/noetl/quantum/pull/64); score 713,403,073.52, J 13 / K 6, T 29,693, Q 495), `submission_sha256` `924f7705be895b3cb48721cacddc1a61518caa2f8cfb8155ea7b8cc9d1a3f8c8` (submissions 7 and 8 used the 14_Lm5 `b0d32a20...`). The input factorization table is kept outside the repo (sha256 `94b2443c318c869bac25d926cd97a78711ae14a0f0d5f72b74c33be914c06f18`).
- `submission.zip` sha256 `6cafc29e2889a9cb73efb182339a3abb2fababbb589eeaf54975d6db502953ee`, 29,840,502 bytes, 9 entries (not in the repo).
- Local geomean **8.4553x**. Submitted 2026-12-06 01:46 UTC, Kaggle ref 59417397, public score 8.46819 (previous best repository public score 8.29796, submission 8).

**Submission 10** (main `a5edbc7`, after PR #66 dqi Chien skip of 70 positions and PR #67 schema-digest pin):

- Local official verifier, 3 salts: all PASS, `official_full` true.
- invsqrt **11.0899x**, same circuit as submissions 3 to 9, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **11.6289x** (Chien skip, the default at the time, [PR #66](https://github.com/noetl/quantum/pull/66); Q 1,048, T 1,598,949, R 1.19673, worst salt `""` score 2,101,618,579,823.79; value / phase errors 1 / 0, 0 / 0, 0 / 0), `dqi.kmb` sha256 `36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719` (submissions 8 and 9 used the round-6 `371bc572...`).
- dfthcsos **4.7037x** (R=13 table "13_Lm5_pol"), same circuit as submission 9, `submission_sha256` `924f7705be895b3cb48721cacddc1a61518caa2f8cfb8155ea7b8cc9d1a3f8c8`.
- `submission.zip` sha256 `a71ac464cac2ae078d5ca08d3cc22bdafac1fe09ecae6829ec80512e8960c610`, 41,553,525 bytes, 9 entries (not in the repo).
- Local geomean **8.4652x**. Submitted 2026-12-07 ~19:10 UTC, Kaggle ref 59506528, public score 8.46512. This does not beat submission 9 (8.46819, ref 59417397), which remained the public high-water mark until submission 11, although the local geomean rose from 8.4553x to 8.4652x.
- Kaggle description: `noetl/quantum main a5edbc7 (PR #66 dqi Chien skip 70, #67 schema digest) local 8.4652 zip a71ac464`.

**Submission 11** (main `de477b2`, after [PR #70](https://github.com/noetl/quantum/pull/70) dfthcsos C=36 table; [PR #69](https://github.com/noetl/quantum/pull/69), the refit table at 4.8274x, was closed as superseded and its branch kept):

- Built on MS-A2 from a `git archive` of main `de477b2`; official verifier, 3 salts: all PASS, `official_full` true.
- invsqrt **11.0899x**, same circuit as submissions 3 to 10, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **11.6289x**, same circuit as submission 10, `dqi.kmb` sha256 `36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719`.
- dfthcsos **4.8810x** (frozen (13,129,36) table at brot 8, table sha256 `3a91182d76c19865e3a5c1a845cc828a71e45b4b87c672c5a3558d44fe3bfa22`; score 687,476,141.46, lambda_eff 48.4322, T 28,676, Q 495, error_2 19.720 mHa), `submission_sha256` `d48308fbd48b706431431f3afb7bdc8371703568b685cbdf7238a2d2316631d3`.
- The repository's error_2 `feasible` guard was changed explicitly from 19.5 to 19.75 mHa for this table (determinism gate: DETERMINISTIC-SAFE); the competition limit stays 20 mHa, margin 0.28 mHa. (The guard is 19.95 mHa since the later refit table G94, submission 12.)
- `submission.zip` sha256 `03a43715719e0d3ad6659a4a1816d4805135db0f2170e3167def213af6298370`, 41,503,628 bytes, 9 entries, `unzip -t` OK (not in the repo).
- Codex submission audit: SUBMIT (no HIGH or MED findings).
- Local geomean **8.5702x**. Submitted 2026-12-08 08:02:34 UTC, Kaggle ref 59534734, public score 8.57023, then the new best public score of this repo's submissions (previous: 8.46819, submission 9, ref 59417397). Local and public are essentially equal for this package with the new dfthcsos table: local geomean 8.5702x, public 8.57023.

**Submission 12** (main `f186fd7`, after [PR #72](https://github.com/noetl/quantum/pull/72) dfthcsos refit table G94):

- Built on MS-A2 from a `git archive` of main `f186fd7`; official verifier, 3 salts: all PASS, `official_full` true.
- invsqrt **11.0899x**, same circuit as submissions 3 to 11, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **11.6289x**, same circuit as submissions 10 and 11, `dqi.kmb` sha256 `36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719`.
- dfthcsos **5.0008x** (frozen refit table G94: the (13,129,36) table with refitted weights, offsets and one-body words, table sha256 `e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475`; score 671,010,597.5636046, lambda_eff 47.27, E_gap 3.920074, T 28,676, Q 495, error_2 19.9399 mHa), `submission_sha256` `00515ed686527c2c998caff46f7a48701ba10d30d7fb55e509993f29e12d8f9b`.
- The repository's error_2 `feasible` guard was changed explicitly from 19.75 to 19.95 mHa for this table (Codex determinism gate 2: DETERMINISTIC-SAFE); the competition limit stays 20 mHa, margin 0.06 mHa.
- `submission.zip` sha256 `e1a328d0dbecd2fdbf75e7f859186c3be157b99d29888ac03f8c44a8eeb53377`, 41,504,668 bytes (595,074,058 bytes uncompressed), 9 entries, `unzip -t` OK (not in the repo).
- Codex submission audit: SUBMIT (no HIGH or MED findings).
- Local geomean **8.6398x**. Submitted 2026-12-08 10:16:19 UTC, Kaggle ref 59539864, public score 8.63976, then the new best public score of this repo's submissions (previous: 8.57023, submission 11, ref 59534734).

**Submission 13** (main `817ad17`, after [PR #74](https://github.com/noetl/quantum/pull/74) dqi Gu-style decoder as the default):

- Built on MS-A2 from a `git archive` of main `817ad17`, same recipe as submission 12; official verifier, 3 salts: all PASS, `official_full` true.
- invsqrt **11.0899x**, same circuit as submissions 3 to 12, `invsqrt.kmb` sha256 `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
- dqi **12.8986x** (Gu-style decoder, the default dqi circuit since gu7; Q 1,819, T 472,048; worst salt `""`: 5 value / 0 phase failures, R 1.21311, score 1,894,741,770,382.49; salts `noetl-s1` / `noetl-s2`: 12.9374x / 13.0751x), `dqi.kmb` sha256 `470d95193701b7acffed8047a047bc58a89e38cd6437a25ed34466a2357ad92a`.
- dfthcsos **5.0008x**, same frozen refit table G94 as submission 12 (table sha256 `e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475`; score 671,010,597.5636046), `submission_sha256` `00515ed686527c2c998caff46f7a48701ba10d30d7fb55e509993f29e12d8f9b`.
- `submission.zip` sha256 `fd0c75f4f316c0623ffa76224d1853f6e6f1dc9475184d9a8ca395dbe0499db2`, 73,954,533 bytes (not in the repo).
- Claude review (standing in for Codex): gu7-claude-review APPROVE, P1 0, P2 0, on the gu default.
- Local geomean **8.9434x** (= cbrt(11.0899 x 12.8986 x 5.0008)). Submitted 2026-12-10 07:30:58 UTC (2026-12-09 11:30 PM PT), Kaggle ref 59641366, status COMPLETE, public score 8.96197, the new best public score of this repo's submissions (previous: 8.63976, submission 12, ref 59539864).

Follow-ups (open, non-blocking):

- P3-5 from the gu7 Claude review: the dqi `generate.py` report stores the resolved decoder (`params.variant()`), not the requested one or argv, so the report cannot tell default flags from `--decoder gu`. Non-blocking: the `dqi.kmb` sha256 is identical either way.

The first R=14 table b6 (4.4181x, local geomean 8.0512x) has not been submitted to Kaggle.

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
