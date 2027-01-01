# VQCC state: the single source of truth

**As of 2026-12-10 (UTC), submission 13 (ref 59641366, public score 8.96197, the new best public score of this repo's submissions; previous best: 8.63976, submission 12). Headline geomean: 8.9434x local (dqi 12.8986x, the Gu-style decoder, PR #74, main `817ad17`).** (Later: the dqi circuit is now DQI-4, 13.005361x, see below; Kaggle submission 18, ref 60794121, public 9.89708.) This file is the canonical snapshot. The wiki
[Status](https://github.com/noetl/quantum/wiki/Status) page, issues
[#19](https://github.com/noetl/quantum/issues/19),
[#9](https://github.com/noetl/quantum/issues/9) and
[#7](https://github.com/noetl/quantum/issues/7), and `HANDOVER.md` point here.
When they disagree with this file, this file wins. Update it in the same PR
as any change to scores, levers or submission state.

Every score below says where it came from:

- **Kaggle**: measured on Kaggle, either by the official verifier inside a
  private notebook run or as a leaderboard score.
- **local**: the same official verifiers run on a developer machine against
  the competition data. Not a Kaggle measurement.

## How the leaderboard scores

`score = (ratio_invsqrt × ratio_dqi × ratio_dfthcsos)^(1/3)`, where each
`ratio = reference cost / submitted cost` is the per-task improvement factor
from the official verifier's JSON `score`. The reference circuits score
exactly **1.0**. If any task fails the verifier on the hidden private-board
salt, the whole submission scores 0 there.

Task costs: invsqrt `Q × (Toffoli + T/4)` with rotations priced into `T`
(`0.56 log2(1/ε) + 5.3` each); dqi `R(ε⁺) × Q² × T` (per-shot mean Toffolis);
dfthcsos `λ_eff × T × Q` with `λ_eff = sqrt(E_gap (2Λ − E_gap))`. These three
are confirmed against the official `verifiers/` source (spec FR-005 to FR-007,
2026-12-02). The three-task geometric mean is not in `verifiers/`: Kaggle's
hosted metric computes it (FR-008), so treat it as unconfirmed.

## Two tracks. Keep them apart.

| | Track A: our optimizer | Track B: wrapped public circuits |
| --- | --- | --- |
| What it is | `playbooks/vqcc_optimize.yaml`: the NoETL rewrite pass over the reference circuits | `playbooks/vqcc_portfolio.yaml` (PR #34): hash-pinned public circuits by other authors, verified at several salts, packaged by NoETL |
| Whose circuits | ours (rewrites of the reference) | **other authors'**, credited in `portfolio/CREDITS.md` |
| Score | **≈ 1.0013** | **≈ 28.24** |
| Counts for | ranking and prizes (it is original) | **leaderboard ranking only. Not original work, not eligible for prizes.** |

### Track A: our optimizer gets about 1×

| Task | Reference (Kaggle) | Our best (Kaggle) | Ratio |
| --- | --- | --- | --- |
| invsqrt | 2076774.233715282 | 2068786.6405086848 (v9, tied by v14, PASS, Q 259) | **1.0039** |
| dqi | 24439466758900.453 | reference (the correct candidate, local 24439469791639.395, is worse) | **1.0** |
| dfthcsos | 3355599588.3155375 | reference (no candidate) | **1.0** |
| **Geometric mean** | | | **≈ 1.0013** (calculated from the Kaggle-measured task scores; this package was never submitted) |

The rewrite pass makes provably exact local rewrites: phase merging,
inverse-pair cancellation, measurement-based Toffoli uncompute, shared-control
factoring and scratch-qubit reuse. It keeps the reference algorithm. The
reference circuits are already well compiled, so it finds almost nothing.

### Track B: wrapped public circuits get about 28× (ranking only)

Run `portfolio-20261120T060028Z-1e4f688f` on the NoETL 5.3.2 local runtime,
main `bc4c10a` (PR #34). The official verifiers ran on this machine (**local**)
at 5 salts: the default plus `noetl-salt-1..4`. The verifier's `--salt` was
used, never `--seed`.

| Task | Kept circuit (author) | Default-salt score (local) | Ratio | Worst of 5 salts | All 5 salts |
| --- | --- | --- | --- | --- | --- |
| invsqrt | `acc7b9c8` (maoxin123) | 74,361.67, Q 44 | **27.93×** | 27.93× | PASS |
| dqi | `f6b555a6` (manwithacat, on goodpjw2008 / Koushik Rudra) | 345,118,737,157.6, Q 890, 0 errors | **70.81×** | 70.49× (1 phase error in 102,400 at 2 of 5 salts, still PASS) | PASS |
| dfthcsos | `e6233e86` (weights 6ef06081 on maoxin123's loaders) | 294,642,169.5, Q 427 | **11.39×** | 11.39× | PASS |
| **Geometric mean** | | | **28.2410** (local calculation) | 28.1978 | |

- The 28.2410 matches the public score Kaggle measured for alex chilton's
  identical zip (28.24094). This repository has not submitted it, so there is
  no Kaggle measurement of our own.
- The rewrite pass, run as a polish, found nothing on any of the three
  circuits.
- **Ranking only. Not original work, not prize-eligible.** Credits:
  `portfolio/CREDITS.md`.

## Original dqi generator (merged to main in PR #39; in-place Omega improvement merged in PR #41)

`tasks/dqi/generate.py` builds our own Berlekamp-Massey + Forney/Chien decoder (see
`tasks/dqi/README.md`; classical model `vqcc/dqi_decoder_model.py`) and writes it only if the
official verifier passes at every salt. PR #39 measured Q 3,150, T 873,098, score 1.0320e13, 2.368x (local). The in-place Omega
improvement (PR #41, merged into main) measures, local official runs on the AMD box
(not Kaggle scores; `official_full: true`, 3 salts `""`, `noetl-s1`, `noetl-s2`,
102,400 shots each, 0 value / 0 phase errors): Q 2,730, T 916,412, eps+ 8.66e-4, R 1.19126,
score 8,136,222,006,454.628, **3.0038x** the reference (24,439,466,758,900.453). Circuit sha256
`c8d75a8da7e5e7d3f13ef44a3ae94c35dace4b3aeceda3a5fcc88d2eb5227ce0` (Omega in place in S, last swap flag f_69 dropped).

Round 3 ([PR #45](https://github.com/noetl/quantum/pull/45), merged): own 42-AND GF(2^12) multiplier
(`vqcc/gf4096_mul.py`) for every product and the Chien tower inverse in place on u, masked by
the zero flag.  Local official run on MS-A2 (`official_full: true`, 3 salts, 102,400 shots each,
0 value / 0 phase errors): Q 2,720, T 728,147, eps+ 8.66e-4, R 1.19126, score
6,417,466,368,792.71, **3.8083x** the reference. Circuit sha256
`ab675bb715c0780312735c9e60fa008feff6180e36f6363fe4e23a5727fa5cc4`. Local run, not a Kaggle score.

Round 3b (same PR #45, merged): BM update range `i <= ceil(r/2)` (promise-specific,
asserted per step in the classical model), a 66-AND inverse (rank-15 GF(64) products) and a
streamed inverse (30 semantic qubits + one rolling AND ancilla).  Local official run on MS-A2
(`official_full: true`, 3 salts, 102,400 shots each, 0 value / 0 phase errors): Q 2,676,
T 637,226, eps+ 8.66e-4, R 1.19126, score 5,435,912,212,891.75, **4.4959x** the reference.
Circuit sha256 `7a359348a6963839fade2fe70ca380bab8b675b183205876a96970cda2fbca0a`. Submitted in
Kaggle submission 2 (ref 59366385, main 806d75f, public score 4.12838).

Round 4 (branch `feat/dqi-round4`, PR #49, merged): slot-free Berlekamp-Massey (signed length
counter `D = r - 2L`, tie -> replace, `Lam_0 * delta = 1` so no `b`, reverse-recoverable replace
flag, one-word push stack, adaptive windows; `vqcc/dqi_slotfree_model.py`), so the 910 slot/flag
garbage qubits are gone.  Local official run on MS-A2 (`official_full: true`, 3 salts, 102,400
shots each): Q 1,770, T 676,398, value errors 2 / 5 / 2 (salts `""` / `noetl-s1` /
`noetl-s2`), 0 phase errors, worst-salt score 2,570,675,845,609.32, **9.5070x** the reference.
The value errors are a documented approximation (push-stack depth 1; 3.2e-5 per shot measured on
10^6 verifier-distributed shots).  "0 phase errors" is the verifier's classification: a phase
error is counted only on value-clean shots, and a value-dirty shot can also carry a phase fault.
The exact slot-free decoder needs stack depth t - 1 = 34 (proven and tight; depth 2 is NOT exact,
Codex counterexample): `DqiParams(**SLOTFREE_EXACT)`, Q 2,167, T 790,214; one official run at
the default salt: 0 / 0 errors, 5.53x (not a candidate; exact circuit sha256 `d2a92e3d...448a1`).
Default (approximate) circuit sha256
`21c6b04dc314e3bff960ea7966e8b1db1aa2e00fa4ef597fa6a957205c592db1`. This `dqi.kmb` was submitted in Kaggle
submission 3 (ref 59381997, public score 5.80839; see "Submission status" below).
`DqiParams(**ROUND3B)` rebuilds round 3b.  Round 4 is merged (PR #49).

**Current dqi circuit: DQI-4 (PR #83, main `8e22086`), 13.005361x** (local, worst of salts `""` /
`noetl-s1` / `noetl-s2`, official 3-salt PASS): the Gu-style decoder reusing `1/Lam_0` across reverse
BM rounds, Q 1,819, T 468,172, `dqi.kmb` sha256 `acadb164b07b4ed64a7d2d7abe0537461b29858dd90e07f3e9d7fefe65e53caf`.  Used in Kaggle submission 18 (ref 60794121,
public score 9.89708).  Details: `tasks/dqi/README.md` "DQI-4".  The paragraph below is the record of
the circuit before it.

dqi Gu-style decoder, **12.8986x** (gu6 + gu7; the default dqi circuit, `DqiParams()` / `generate.py`,
since gu7; merged in PR #74 (main `817ad17`), submitted as Kaggle submission 13 (ref 59641366, public 8.96197); `DqiParams(**CHIEN_SKIP)` = `generate.py --decoder pmjb`
rebuilds the previous circuit below): BM, normalize, pad, evaluator,
35-round Euclid, finalize, Psi scan and the reverses in one circuit (`vqcc/dqi_gu_circuit.py`).
Official verifier, MS-A2, `official_full: true`, `generate.py` with default flags, circuit sha256
`470d95193701b7acffed8047a047bc58a89e38cd6437a25ed34466a2357ad92a`, Q 1,819, T 472,048, value errors
5 / 4 / 1, phase 0, worst salt `""` 1,894,741,770,382.49; portfolio salts (`""`, `noetl-salt-1..4`)
worst of 5: 12.8986x (salt `""`, 1,894,741,770,382.49; all 5 PASS, value errors 5 / 2 / 2 / 1 / 4, phase 0).  Geomean with invsqrt 11.0899x and dfthcsos 5.0008x: **8.9434x**
(local calculation = cbrt(11.0899 x 12.8986 x 5.0008); Kaggle submission 13 (ref 59641366, public 8.96197)).
Follow-up (open, non-blocking; P3-5 of the gu7 Claude review): the `generate.py` report stores the resolved
decoder (`params.variant()`), not the requested one or argv, so it cannot tell default flags from `--decoder gu`;
the `dqi.kmb` sha256 is identical either way.  Details: `tasks/dqi/README.md` "Gu-style decoder".

dqi Chien skip, **dqi headline on main 11.6289x** (2026-12-07, merged in PR #66 (main `a5edbc7`), the default until gu7; submitted
as Kaggle submission 10 (ref 59506528, public 8.46512)): `chien_skip=70` folds 70 fixed positions into a syndrome phase and omits
their Chien bodies.  Official verifier, MS-A2, `official_full: true`, `generate.py` with default flags, circuit
sha256 `36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719`, Q 1,048, T 1,598,949:

| salt | status | value / phase errors | R | score | ratio |
| --- | --- | --- | --- | --- | --- |
| `""` | PASS | 1 / 0 | 1.19673 | 2,101,618,579,823.79 | **11.6289x** |
| `noetl-s1` | PASS | 0 / 0 | 1.19126 | 2,092,010,720,864.72 | 11.6823x |
| `noetl-s2` | PASS | 0 / 0 | 1.19126 | 2,092,010,720,864.72 | 11.6823x |

Values equal round 6 on every input, phase equal on every correctly decoded one, expected failure probability not
higher (Codex-confirmed); the official 3-salt failure counts are measured (not proven) equal in total, 1/0/0.
Previous: round 6 11.5883x, `DqiParams(**ROUND6)` byte-identical.  Geomean with invsqrt 11.0899x and dfthcsos
4.7037x: **8.4652x** (local = cbrt(11.0899 x 11.6289 x 4.7037); main `78ac785` was 8.4553x, Kaggle submission 9 public
8.46819).  With the dfthcsos (13,129,36) table 4.8810x: **8.5702x** (local; PR #70, main `de477b2`, Kaggle submission 11 (ref 59534734, public 8.57023)).  With the dfthcsos refit table G94 5.0008x: **8.6398x** (local; PR #72, main `f186fd7`, Kaggle submission 12 (ref 59539864, public 8.63976)).  Details: `tasks/dqi/README.md`.

Round 6 (merged in PR #62 (main `c7660c9`), submitted as Kaggle submission 8 (ref 59414237, public 8.29796) and again in submission 9 (ref 59417397, public 8.46819)): peak-qubit shave of pmjb (`DqiParams(pmjb_rev=6, pmjb_qcap=1048)`, the default on main until PR #66, now `DqiParams(**ROUND6)`; same decoding outcome as round 5 on every measured shot: on the 4 x 10^6 round-5 rate shots exactly the same 7 dirty and 11 clean-wrong rows and equal values on every clean row (`dqi_pmjb_decoder_rates.py --compare`); the two value assumptions (c-in-B, leftover word) are probed in the model, derived only partly, and a violating row is a value error (tested on constructed inputs), see tasks/dqi/README.md "Round 6: equivalence with round 5"): fused / lean streamed inverses, c held in the constant-1 word of the cv transform, early merge of 1/Gamma, decision bits live only where used, the leftover cv word released during dn/inv/div, MBU in-place scaling in the continuants, and low-qubit controlled products / inverses above the water level 1,048. Local official run on MS-A2 (`official_full: true`, 3 salts): Q 1,048, T 1,604,549, 0 value errors, phase errors 1 / 0 / 0 (the round-5 approximation), worst-salt score 2,108,979,079,781.58, **11.5883x** (round 5: 10.6517x). Circuit sha256 `371bc5725a716078b442552b0c8fecad200d0e9c48cfb90bd734e113b2c5ec2f`; `DqiParams(**ROUND5)` rebuilds round 5 byte-identically. Geometric mean with invsqrt 11.0899x and dfthcsos 14_Lm5 4.4257x: **8.2853x** (local calculation = cbrt(11.0899 x 11.5883 x 4.4257); merged in PR #62 (main `c7660c9`), submitted as Kaggle submission 8 (ref 59414237, public 8.29796)); with dfthcsos 13_Lm5_pol 4.7037x: **8.4553x** on main `78ac785` (merged in PR #64, submitted as Kaggle submission 9 (ref 59417397, public 8.46819)). Main `a5edbc7` (Chien skip 11.6289x): **8.4652x** local, Kaggle submission 10 (ref 59506528, public 8.46512).

Round 5 ([PR #53](https://github.com/noetl/quantum/pull/53), merged; main `4eb05c6`): packed J-fraction decoder with block-Moebius
chunks (`DqiParams(decoder="pmjb")`, the full-instance default until gu7; `vqcc/dqi_pmjb_model.py`,
`vqcc/dqi_pmjb_circuit.py`): the syndrome tape is turned into its J-fraction in place (m = 5
levels per series inversion, cap-1 lookahead for zero pivots, one chunk growth per shot), then
in-place continuants give Lambda / Omega in the tape registers, Chien is unchanged, and both
stages are mirrored.  No Lam/Bt registers: Q 1,084.  Local official run on MS-A2
(`official_full: true`, 3 salts, 102,400 shots each, default `DqiParams()`, commit 7625f99):
Q 1,084, T 1,631,621, 0 value errors, phase errors 0 / 1 / 0, worst-salt score
2,294,428,734,636.88, **10.6517x** the reference (round 4: 9.5070x).  The phase error is a
documented approximation (cap-1 J, one chunk growth per shot), measured on 4 x 10^6
verifier-distributed shots (4 seeds): decoder failures 4.5e-6/shot (95% CI 2.7e-6..7.1e-6, a
conservative mask-free rate) = 1.75e-6 value (dirty) + 2.75e-6 clean wrong decodes, each a
verifier phase error with probability 1/2; expected verifier errors 0.32 per 102,400-shot run
(0.18 value + 0.14 phase).  Reversibility and zero-release hold on model-clean shots; a dirty
shot is a value error.  Circuit sha256
`bb243cfa555cc85c7a02a25818656f6301a2b4d8b45da10b89e8023aa5c29c69`. This round-5 `dqi.kmb` was submitted in Kaggle submissions 4, 5, 6 and 7 (refs 59386615, 59396549, 59399693, 59403585, see "Submission status" below); submissions 8 and 9 (refs 59414237, 59417397) carry the round-6 circuit (`371bc572...`); submission 10 (ref 59506528) carries the Chien-skip circuit (`36ea019f...`), the current dqi headline, and so do submissions 11 and 12 (refs 59534734, 59539864); submission 13 (ref 59641366) carries the Gu-style circuit (`470d9519...`).
`DqiParams(**ROUND4)` rebuilds round 4.  Geometric mean with invsqrt 11.0899x (PR #48) and dfthcsos
1.8471x (PR #50): **6.0202x** (local calculation; main from PR #53 to PR #56, was 5.7963x with
round 4; 7.6776x with dfthcsos brot 8 GPU table q2 3.8312x, PR #56, the main headline from
PR #56 until PR #58, submitted as Kaggle submission 5; 7.7555x with the GPU table Lm5
3.9490x, PR #58, merged (main `c027669`), submitted as Kaggle submission 6 (ref 59399693, public 7.76736); 8.0558x with the R=14 GPU table 14_Lm5 4.4257x, PR #60,
merged (main `1153900`), submitted as Kaggle submission 7 (ref 59403585, public 8.06809) (8.0512x with the first R=14 table b6 4.4181x); 8.2853x with 14_Lm5 and dqi round 6
11.5883x, PR #62, merged (main `c7660c9`), submitted as Kaggle submission 8 (ref 59414237, public 8.29796); 8.4553x with the R=13 table 13_Lm5_pol 4.7037x and
dqi round 6, merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819); 8.4652x with the Chien-skip dqi 11.6289x, merged in PR #66 (main `a5edbc7`), Kaggle submission 10 (ref 59506528, public 8.46512); 8.5702x with dfthcsos 4.8810x, PR #70 (main `de477b2`), Kaggle submission 11 (ref 59534734, public 8.57023); 8.6398x with dfthcsos 5.0008x (G94), PR #72 (main `f186fd7`), Kaggle submission 12 (ref 59539864, public 8.63976); 8.9434x with the Gu-style dqi 12.8986x, PR #74 (main `817ad17`), Kaggle submission 13 (ref 59641366, public 8.96197); 7.3936x with the
CPU-reproducible path 3.4215x).

## Original dfthcsos generator (merged to main in PR #40)

`tasks/dfthcsos/generate.py` builds our own `ANGLE_k` loaders (`vqcc/dfthcsos_qrom.py`: unary
iteration with a tunable ancilla budget) on the organisers' baseline words and writes the family
only if the official verifier passes at every salt (see `tasks/dfthcsos/README.md`). Official
local runs on MS-A2 (not Kaggle scores), `official_full: true`: J 8 reproduces the
reference (score 3,355,599,588.3); **J 9** (8 ancillas, 128 qubits, 9 circuits x 4,083.5
Toffolis) T 87,260, Q 742, score 3,192,113,376.0, **1.051x** the reference
(3,355,599,588.3155375); brot 13 `nearest` J 8 is 0.987x on the baseline words. With Codex's
error-aware quantizer (`vqcc/dfthcsos_words.py`, `--words codex --profile balanced --brot 10
--batch-size auto --ancillas auto`): J 10, 11 ancillas, K 8, T 76,741, Q 734, error_2 19.37 mHa
(limit 20), lambda_eff 49.6689, score 2,797,746,585.77, **1.1994x**, 3 salts PASS.

**dfthcsos round 2 ([PR #43](https://github.com/noetl/quantum/pull/43), merged):** `--words codex --brot 10
--c-truncate 30 --batch-size auto --ancillas auto` decodes that table, SVD-truncates the weights
per group from C=60 to 30 (column-gauge freedom), refits only `w` (600 L-BFGS its, err2 22.80 ->
19.54 mHa, packed p<=q loss), re-quantizes with `build_table(..., "thorough", factorization=...)`:
error_1 5.00, error_2 19.53 mHa, Lambda 298.6164, E_gap 4.0551, lambda_eff 49.0449, T 72,378, Q 731,
score 2,594,884,811.17, **1.2932x**, 3 salts PASS (details: `tasks/dfthcsos/README.md`). The refit's
last bits depend on the BLAS thread count, so `generate.py` pins it to 1 for this path (deterministic on the same machine and BLAS build; thread count pinned to 1).

**dfthcsos round 3 ([PR #46](https://github.com/noetl/quantum/pull/46), merged):** same command and words as round 2;
a cheaper low-ancilla ANGLE loader (`vqcc/dfthcsos_qrom.py`: holder-free leaf level, Gray-code
holder transitions, XOR-difference splits, planner search over the difference levels; measured
Toffolis per file at 6 ancillas 4,704 -> 4,039, at 11 ancillas 3,974 -> 3,963) makes the auto
planner pick J 11 / 6 ancillas / K 7 (128 angle qubits) instead of J 10 / 11 / K 8. Official
verifier on MS-A2, 3 salts PASS: error_1 5.00, error_2 19.53 mHa, lambda_eff 49.0449 (unchanged),
T 65,340.009 (worst salt), Q 741, score 2,374,605,821.22, **1.4131x** (local). Geometric mean
with invsqrt 11.0899x and dqi 4.4959x (PR #45): **4.1302x** (local calculation).

**dfthcsos round 4 ([PR #47](https://github.com/noetl/quantum/pull/47), merged):** same command and words as
round 3; loader round 4 (one shared ladder for leaf pairs at any budget, extend / shrink holder
transitions into idle ancillas, planner prices kept sets with both diff starts: 6 ancillas
4,039 -> 3,963 Toffolis per file) plus a global per-group orthogonal column gauge of `W`/`H2_I`
(`vqcc/dfthcsos_gauge.py`, `--gauge global`, 20 starts, accepted: Lambda_h2 285.63 -> 276.65;
words, error_1, error_2, E_gap unchanged). Official verifier on MS-A2, salts `""`, `noetl-s1`,
`noetl-s2` all PASS: J 11 / 6 ancillas / K 7, Lambda 289.6334, lambda_eff 48.2965, T 64,276
(= 2 * 7 * 3,963 + 8,794), Q 741, score 2,300,290,111.36, **1.4588x** (local; was 1.4131x).
`submission_sha256` 5fa348c7b71aa84c2df1c7dd612ac8abdf9ec995e85374aab086cb8cd6bbcc48. Geometric
mean with invsqrt 11.075x and dqi 4.4959x: **4.1724x** (local calculation; was 4.1284x). With invsqrt
11.0899x (round 3, PR #48): **4.1743x** (local calculation).

**dfthcsos compact ([PR #50](https://github.com/noetl/quantum/pull/50), branch `feat/dfthcsos-compact-e2e`):** a compact `(R,B,C)` =
(16,129,44) factorization instead of the baseline shape. `generate.py --factorization T.npz`
takes any shape (exact planner over every J, verifier-legal address order, gauge at any shape;
`vqcc/dfthcsos_assign.py` maps the verifier's freedoms). The fit: 65-group C-truncated seed ->
merge into 16 groups (B 129) -> 350 Levenberg-Marquardt steps (continuous err2 12.83 mHa) ->
quantized at brot 10 on the official tree (thorough). One command regenerates it:
`scripts/dfthcsos_compact_pipeline.sh WORK_DIR` (about 2 h at 6 BLAS threads; recipe, expected
values and the reproducibility caveats in `tasks/dfthcsos/README.md`: the table + generate
steps are bit-exact from the verified checkpoint, the seed is not, and two fresh end-to-end runs
both passed officially at 1.9491x and 1.7658x). Official verifier on
MS-A2, salts `""`, `noetl-s1`, `noetl-s2` all PASS: L 2140 addresses, J 11 / 6 ancillas / K 7,
2,127 Toffolis per (dense) file, error_1 5.13, error_2 19.68 mHa, E_gap 4.1156, gauge accepted
(Lambda 432.92), lambda_eff 59.552, T 37,942 (= 2 * 7 * 2,127 + 8,164), Q 804, score
1,816,668,149.27, **1.8471x** (local; was 1.4588x). `submission_sha256`
fa19ec77a57b7899ec2425b76fac7a8b72d1330768b2835ea3b6d8c1c59d2d0f. lambda_eff is higher than the
baseline shape's (59.6 vs 48.3), but T drops from 64,276 to 37,942. Geometric mean with invsqrt
11.075x and dqi 4.4959x: **4.5139x** (local calculation; was 4.1724x). With invsqrt
11.0899x (PR #48, merged) and dqi 9.5070x (PR #49, merged): **5.7963x** (local calculation = cbrt(11.0899 x
9.5070 x 1.8471); before PR #50: 5.3578x).

**dfthcsos G94 with the default linear ANGLE loader (cpl8, local branch `feat/dfthcsos-cploader`, not merged; Kaggle submission: pending): headline 5.5882x** (J=4 linear loader, T 30,030, Q 423, score 600,483,817.6411, official 3-salt PASS, `submission_sha256` `c09ae29c010d7d874e510b2ba6a0c9cdddfeb8907a5f8c9ce58ad2b2349cfb33`; local geomean 9.2807 = cbrt(11.0899 x 12.8986 x 5.5882); previous 5.0008x / 8.9434). Later note: these geomeans are computed with the pre-DQI-4 dqi 12.8986x; the dqi circuit is now DQI-4, 13.005361x. `generate.py --loader unary` reproduces the previous build byte for byte. The numbers below are the merged 5.0008x state.

**dfthcsos C=36 + lambda_eff refit "G94": merged headline 5.0008x (local; merged in PR #72, main `f186fd7`;
submitted as Kaggle submission 12 (ref 59539864, public 8.63976) and again in submission 13 (ref 59641366, public 8.96197)).** The C36 table below with refitted weights, offsets and one-body words (two-body words
unchanged); official verifier on MS-A2, 2026-12-07, salts `""`, `noetl-s1`, `noetl-s2` all PASS,
`official_full: true`: score 671,010,597.5636046, lambda_eff 47.2722 (after the gauge), Lambda
286.99, error_1 12.935, error_2 19.940 mHa (0.060 mHa margin), E_gap 3.920074 (5.18 mHa above the
floor), T 28,676, Q 495, `submission_sha256`
00515ed686527c2c998caff46f7a48701ba10d30d7fb55e509993f29e12d8f9b. The table is frozen
(sha256 e42d35ac...): submit only these bytes, never refit,
regenerate or re-gauge it; check it with `scripts/dfthcsos_c36_verify.sh`. The `feasible` flag's
error_2 guard moved from 19.75 to 19.95 mHa. Geometric mean with invsqrt 11.0899x and dqi
11.6289x: **8.6398x** (local; was 8.5702x). Details: `tasks/dfthcsos/README.md`, "Headline
result".

**dfthcsos compact brot 8 at R=13, C=36: previous headline 4.8810x (local; merged in PR #70, main `de477b2`;
submitted as Kaggle submission 11 (ref 59534734, public 8.57023)).** Shape (13,129,36), a truncation of the (13,129,44) fit below to 36 columns, refit,
quantized and polished for 40 rounds; official verifier on MS-A2, 2026-12-07, salts `""`,
`noetl-s1`, `noetl-s2` all PASS, `official_full: true`: score 687,476,141.4637724, lambda_eff
48.4322, Lambda 289.40, error_1 12.201, error_2 19.720 mHa (0.280 mHa margin), E_gap 4.0814, T
28,676, Q 495, J 13 / ancilla budget 13 / K 6, `submission_sha256`
d48308fbd48b706431431f3afb7bdc8371703568b685cbdf7238a2d2316631d3. The table is frozen (sha256
3a91182d...) and never regenerated; check it with `scripts/dfthcsos_c36_verify.sh` (pass that
sha256 as the second argument). The table
`feasible` flag's error_2 guard moved from 19.5 to 19.75 mHa. Geometric mean with invsqrt
11.0899x and dqi 11.6289x: **8.5702x** (local; was 8.4652x). PR #69 (the refit table,
geomean with dfthcsos 4.8274x) was closed as superseded by PR #70; its branch is kept. Details:
`tasks/dfthcsos/README.md`, "Previous headline: 4.8810x".

**Previous dfthcsos headline: compact brot 8 at R=13, C=44 (merged in PR #64 (main `78ac785`), docs only; submitted
as Kaggle submission 9 (ref 59417397, public 8.46819)).** GPU-fit table **13_Lm5_pol**, **4.7037x** (local). Shape
(13,129,44) (13 groups), same brot 8 and loader; the 14_Lm5 recipe (PR #60) at R=13, run
sequentially, plus the hard-grid polish: GPU LM fits on the DGX Spark with the sweep driver
(`scripts/dfthcsos_gpu_sweep.py`, PR #55): run "13_129_44" from the C30 65-group seed (init
err2 977.6 mHa), fp32 CG, phases `0:5000,1e-7:3000,5e-7:4000`, each run to max_steps (phase
ends: err2 10.284 / lam_h2 484.0, 9.627 / 282.6, 9.050 / 168.4; the 100 fp64 polish steps then
give 9.035 / 167.7 in `fit.npz`, not used); the phase-2 end state `fit_2.npz` (9.050 / 168.4)
is copied as the `init.npz` of branch run "13_Lm5": one phase `6e-6:1500` (all 1500 steps,
phase end err2 9.696, lam_h2 135.3) + 60 fp64 polish steps (err2 9.683, lam_h2 135.1); LM row quantization at brot 8
on the GPU (40 x 20, aware 2, mu 6e-6, fp32 CG 44: grid err2 20.339 mHa, lam_h2 135.1,
infeasible alone); then the `polish` stage (hard-grid word descent with GPU weight refits,
driver defaults: 8 rounds, radius 1, refit 20, CG 40, mu 0, min gain 1e-3; ~48 min on the
Spark CPU; moves words on the LMQ grid's 1,677 rows; 19.781, 19.525, 19.356, 19.233, ... ->
grid err2 18.931 mHa, lam_h2 138.2); table (x86, `table_b8_pol.npz` sha256 94b2443c..., predicted 4.6976x) + generate (`--gauge global
--kickmix official`) + official verifier on MS-A2, salts `""`, `noetl-s1`, `noetl-s2` all
PASS, `official_full: true`: J 13 / ancilla budget 13 / K 6, L = 1,753 addresses (table
words), error_1 11.396, error_2 18.931 mHa (1.07 mHa of margin, against 0.89 for 14_Lm5), E_gap 4.0829, Lambda 291.29
-> 290.54 (gauge), lambda_eff 48.5373, T 29,693 (angles 20,892 + heuristic 8,801), Q 495,
score 713,403,073.516115. `submission_sha256`
924f7705be895b3cb48721cacddc1a61518caa2f8cfb8155ea7b8cc9d1a3f8c8 (generated and verified with
code = main `c7660c9`, the same dfthcsos code as `1153900`; fp32 GPU fits are not bit-exact,
generate is deterministic from the table). R=13 wins on T (31,666 -> 29,693: addresses 1,882 ->
1,753, heuristic 9,226 -> 8,801) at a similar lambda_eff (48.54 vs 48.37); unpolished its b8
grid is 0.34 mHa over the limit, the hard-grid polish recovers 1.4 mHa for +2.3% Lambda_h2.
R=12 stays infeasible (penalised noise 22.3 mHa); (14,129,36) was also tested (grid err2 20.889
mHa, infeasible), not a candidate. Geometric mean with invsqrt 11.0899x (PR #48) and dqi
11.5883x (round 6, PR #62): **8.4553x** (local calculation = cbrt(11.0899 x 11.5883 x 4.7037);
main `78ac785`, merged in PR #64, submitted as Kaggle submission 9 (ref 59417397, public 8.46819);
main `a5edbc7` with the Chien-skip dqi 11.6289x: 8.4652x local, Kaggle submission 10 (ref 59506528, public 8.46512);
before: 8.2853x on main `c7660c9` with 14_Lm5 (Kaggle submission 8, ref 59414237, public 8.29796); 8.0558x with 14_Lm5 and dqi round 5, submitted
as Kaggle submission 7, ref 59403585, public 8.06809).
Details: `tasks/dfthcsos/README.md`, "Previous headline: 4.7037x".

**Before the R=13 table: dfthcsos compact brot 8 at R=14 (PR #60, merged, main `1153900`, docs only; submitted as
Kaggle submission 7, ref 59403585, public 8.06809; also in submission 8, ref 59414237).** GPU-fit table **14_Lm5**, **4.4257x** (local). Shape
(14,129,44) (14 groups instead of 16), same brot 8 and loader; GPU LM fits on the DGX Spark with
the sweep driver (`scripts/dfthcsos_gpu_sweep.py`, PR #55): run "14_129_44" from the C30
65-group seed, fp32 CG, phases `0:5000,1e-7:3000,5e-7:6000` (phase 0: err2 8.825 mHa, lam_h2
471.8; phase 1: 8.229, 262.8); the branch point is the phase-2 (mu 5e-7) checkpoint at step
4000 (`fit_2_ckpt.npz`: err2 7.725, lam_h2 ~161), copied as the `init.npz` of branch run
"14_Lm5": one phase `6e-6:1500` (all 1500 steps: err2 8.549, lam_h2 135.5) + 60 fp64 polish
steps (8.530, 135.3); then LM row quantization at brot 8 on the GPU (40 x 20, aware 2, mu
6e-6, fp32 CG 44: grid err2 19.107 mHa, lam_h2 135.4); table (x86, sha256 1a9763d7...,
predicted 4.4245x) + generate + official verifier on MS-A2, salts `""`, `noetl-s1`, `noetl-s2`
all PASS, `official_full: true`: J 13 / ancilla budget 13 / K 6 (124 qubits), error_1 11.592,
error_2 19.107 mHa (0.89 mHa of margin, against 0.54 for b6 and 3.9 for Lm5 at R=16), E_gap
4.0889, Lambda 288.31 -> 288.17 (gauge), lambda_eff 48.3720, T 31,666 (angles 22,440 +
heuristic 9,226), Q 495, score 758,215,188.25. `submission_sha256`
b0d32a20852c059a686bf86cdf436483ecb873f388a0d6be3f167f4fb06fead1 (generated and verified
directly at main `cc8df6b` code, which is the PR #60 code (main `1153900`); fp32 GPU fits are not bit-exact,
generate is deterministic from the table). The first verified R=14 table, b6 4.4181x (branch
from the phase-1 end, error_2 19.463, margin 0.54 mHa), is superseded. R=14 wins on T (35,600
-> 31,666) at a similar lambda_eff; the strong penalty cuts the b8 quantization noise from
about 19.9 mHa (unpenalised R=14) to about 17.1 mHa in quadrature, just under the 20 mHa
limit. Historical round-5 combination (main `1153900`): geometric mean with invsqrt 11.0899x (PR #48) and dqi round 5 10.6517x (PR #53): **8.0558x**
(local calculation = cbrt(11.0899 x 10.6517 x 4.4257); submitted as Kaggle submission 7, ref 59403585, public 8.06809; before: 8.0512x with b6, not submitted;
7.7555x with Lm5, PR #58, submitted as Kaggle submission 6 (ref 59399693, public 7.76736); 7.6776x with q2, submitted as Kaggle submission 5, public 7.68938). Main `c7660c9` / Kaggle submission 8 (PR #62): invsqrt 11.0899x, dqi round 6 11.5883x, dfthcsos 14_Lm5 4.4257x = 8.2853x local (ref 59414237, public 8.29796). Main `78ac785` / Kaggle submission 9 (PR #64): invsqrt 11.0899x, dqi round 6 11.5883x, dfthcsos 13_Lm5_pol 4.7037x = 8.4553x local (ref 59417397, public 8.46819). Main `a5edbc7` (PR #66): dqi 11.6289x = 8.4652x local (Kaggle submission 10 (ref 59506528, public 8.46512)). Main `de477b2` (PR #70): dfthcsos 4.8810x = 8.5702x local (Kaggle submission 11 (ref 59534734, public 8.57023)). Main `f186fd7` (PR #72): dfthcsos 5.0008x = 8.6398x local (Kaggle submission 12 (ref 59539864, public 8.63976)). Main at PR #74 (`817ad17`): dqi Gu-style 12.8986x = **8.9434x** local (Kaggle submission 13 (ref 59641366, public 8.96197)).
Superseded by 13_Lm5_pol above (the README keeps its recipe in the lineage).

**Before the R=14 table: dfthcsos compact brot 8 Lm5 (PR #58, merged; submitted as Kaggle submission 6 (ref 59399693, public 7.76736)).** GPU-fit table **Lm5**, **3.9490x** (local). Same (16,129,44) shape and
loader; one GPU LM fit on the DGX Spark (PR #52 engine, GPU sweep driver
`scripts/dfthcsos_gpu_sweep.py` merged in PR #55; fp32 CG, LCU-norm penalty phases
`0:5000,1e-7:3000,5e-7:10000` run to the end + 100 fp64 polish steps: err2 5.933 mHa, lam_h2
143.9; then one more phase `6e-6:1500`, stopped on plateau: err2 6.730, + 60 fp64 polish
steps: 6.713), then LM row
quantization at brot 8 on the GPU (40 x 20, aware 2, mu 6e-6, fp32 CG 44: err2 16.107 mHa),
table + generate + official verifier on MS-A2, salts `""`, `noetl-s1`, `noetl-s2` all PASS:
J 13 / 12 ancillas / K 6 (125 qubits), error_1 11.199, error_2 16.105 mHa (3.9 mHa margin),
E_gap 4.0871, Lambda 286.94 -> 286.50 (gauge), lambda_eff 48.2203, T 35,600, Q 495, score
849,737,398.19. `submission_sha256`
35dbea113b9396020ada3ed6faa3c123ffbd506e996f41a0a76307c0e971f113 (table sha256 b6265cf2...;
generate is deterministic from the table, re-verified at main fa23328; fp32 GPU fits are not
bit-exact). Geometric mean with invsqrt 11.0899x (PR #48) and dqi 10.6517x (PR #53):
**7.7555x** (local calculation = cbrt(11.0899 x 10.6517 x 3.9490)). Previous: q2 **3.8312x**
(the same run's phase-2 checkpoint at step 2550, LMQ at mu 5e-7; `submission_sha256`
f182514a..., table 42e932a7...), merged in PR #56, main geomean **7.6776x** before PR #58;
q2 is the table submitted in Kaggle submission 5 (ref 59396549, main fa23328, public 7.68938).
The Lm5 table (3.9490x, 7.7555x) was submitted as Kaggle submission 6 (ref 59399693, public 7.76736), main c027669. Penalty ladder on
the same R=16 fit family (all official PASS at 3 salts): q1 3.6843x (mu 1e-7), q2 3.8312x
(5e-7), m2 3.9009x (2e-6), m5 3.9424x (6e-6 on the m2 fit), Lm5 3.9490x; it levels off near
3.95x at R=16. R=12 is not viable at b8 (penalised quantization noise 22.3 mHa); R=14 is
viable only with the strong mu 6e-6 penalty (b6, then 14_Lm5 above); R=13 only with the
penalty plus the hard-grid polish (13_Lm5_pol above).

**Before PR #58: dfthcsos compact brot 8 q2 (PR #56, merged; submitted in Kaggle submission 5, ref
59396549, public 7.68938).** GPU-fit table **q2**, **3.8312x** (local). Same (16,129,44) shape and loader; one GPU LM fit on the DGX Spark
(PR #52 engine, fp32 CG, LCU-norm penalty phases `0:5000,1e-7:3000,5e-7:10000`, checkpoint at
phase-2 step 2550: err2 6.708 mHa), then LM row quantization at brot 8 on the GPU (40 x 20, aware
2, mu 5e-7: err2 16.782 mHa), table + generate + official verifier on MS-A2, salts `""`,
`noetl-s1`, `noetl-s2` all PASS: J 13 / 12 ancillas / K 6 (125 qubits), error_1 11.620, error_2
16.782 mHa, E_gap 4.0907, Lambda 310.19 -> 303.99 (gauge), lambda_eff 49.7021, T 35,600, Q 495,
score 875,851,148.57. `submission_sha256`
f182514aee450266714b0fb9788c712c9365fa00e367c86d2df2c1e461c30884 (table sha256 42e932a7...;
generate is deterministic from the table, re-verified at d0eafad; the GPU sweep driver version
used was merged in PR #55; fp32 GPU fits are not bit-exact). q1 (mu 1e-7
checkpoint, 3.6843x) is superseded. Geometric mean with invsqrt 11.0899x (PR #48) and dqi
10.6517x (PR #53): **7.6776x** (local calculation = cbrt(11.0899 x 10.6517 x 3.8312)), the
main geomean before PR #58 and the one submitted in Kaggle submission 5.

CPU-reproducible path, **3.4215x**: LM continued with an LCU-norm penalty, LM progressive row
quantization at brot 8 (error_2 20.96 mHa, infeasible), then an exact hard-grid polish of the
words (`vqcc/dfthcsos_polish.py`, `scripts/dfthcsos_grid_polish.py`: exact +-1 LSB word moves +
weight refits, 20.96 -> 19.31 mHa). Recipe `scripts/dfthcsos_b8_pipeline.sh` (provenance and
bit-exactness in `tasks/dfthcsos/README.md`). Official verifier on MS-A2, salts `""`, `noetl-s1`,
`noetl-s2` all PASS: J 13 / 12 ancillas / K 6 (125 qubits), error_1 11.46, error_2 19.31 mHa,
E_gap 4.0865, gauge accepted (Lambda 381.01), lambda_eff 55.654, T 35,600, Q 495, score
980,727,467.53, **3.4215x** (local; was 1.8471x). `submission_sha256`
cf686021a932a032a7eef1fe017ad898c4581dc35b0c2210c9defb26f8b16612 (polished table sha256
836cda94...; steps D-F bit-exact from the recorded step-C state, A-C a recipe). Geometric mean
with invsqrt 11.0899x (PR #48) and dqi round 5 10.6517x (PR #53), historical round-5 combination: 7.3936x (local
calculation = cbrt(11.0899 x 10.6517 x 3.4215)). Main at PR #74 (`817ad17`): 8.9434x local (dqi Gu-style 12.8986x, Kaggle submission 13 (ref 59641366, public 8.96197)); main `f186fd7` (PR #72): 8.6398x local (Kaggle submission 12 (ref 59539864, public 8.63976)); main `de477b2` (PR #70): 8.5702x local (Kaggle submission 11 (ref 59534734, public 8.57023)); main `a5edbc7` (PR #66): 8.4652x local (dqi Chien skip 11.6289x, Kaggle submission 10 (ref 59506528, public 8.46512)); main `78ac785` (PR #64): 8.4553x local (invsqrt 11.0899x, dqi round 6 11.5883x, dfthcsos 13_Lm5_pol 4.7037x,
merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819)); main `c7660c9` / Kaggle submission 8 (PR #62): 8.2853x local (dfthcsos 14_Lm5 4.4257x, ref 59414237, public 8.29796); main `1153900` (PR #60, historical round-5 dqi): 8.0558x local (invsqrt
11.0899x, dqi round 5 10.6517x, dfthcsos 14_Lm5 4.4257x, Kaggle submission 7, public 8.06809; b6 4.4181x gave 8.0512x); main `c027669` (PR #58): 7.7555x with Lm5 3.9490x, Kaggle submission 6, public 7.76736;
from PR #56 until PR #58 (main `fa23328`): 7.6776x with q2 3.8312x; before PR #56: 6.0202x
with 1.8471x.

## Original invsqrt generator (merged to main in PR #38)

`tasks/invsqrt/generate.py` builds our own piecewise-minimax design (see
`tasks/invsqrt/README.md`) and writes it only if the official verifier passes at every
salt. The coefficient table is frozen in `vqcc/data/invsqrt_coeffs_k9_d2.json`, so the
coefficients no longer depend on float rounding. The canonical fingerprint (sha256 of the
kmx text rewritten SSA-style, every classical-bit write gets a fresh id; `canonical_fingerprint`)
is identical on every machine: `993c925a2f1891efef7757cc902fe4d7cd8623c005593bb2eecdef3ba3527880`. The raw `.kmb` bytes are NOT: the pip kickmix build
numbers classical bits differently per platform (Mac `908a66d8...3f8980`, Linux
`7711afb1...80f0e`; only the bit labels in the measurement-based uncomputation differ, e.g.
`HMR q85 b0` vs `HMR q85 b511`; operations, gate counts and the score are identical). The
artifact to use is the one `generate.py` writes on the AMD box (Linux `7711afb1`,
`official_full: true`, PASS on `""`, `noetl-s1`, `noetl-s2`, 200,540,928 shots each).

**Official local runs** (not Kaggle leaderboard scores): AMD box
`kadyapam-MS-A2`, Python 3.13.18, the competition's `kickmix.so`, full default shots
(200,540,928 per salt). Circuit `908a66d8` (Mac build): PASS on salts `""`, `noetl-s1`,
`noetl-s2`, `alexey-check-a`, `alexey-check-b`. Linux build `7711afb1` via `generate.py`
(`official_full: true`): PASS on `""`, `noetl-s1`, `noetl-s2` (the two builds differed in
float64 fit rounding, fixed by freezing the table, and then only in classical bit numbering). Every run: Q 127,
Toffoli 2114, `t_base` 1, 34 rotations, `rotation_eps` 3.2301199649000896e-13,
`toffoli_equivalent` 2356.8089528367477, score **299314.737010267**, worst error /
tolerance 0.9013, **6.938x** better than the reference 2076774.233715282. That was the
design of PR #38.

**invsqrt2 ([PR #42](https://github.com/noetl/quantum/pull/42), merged; 6.9384x after PR #38).** New row scheme
(balanced +-1 digits, rounding to nearest, own Gidney adder, no `tmp` register), frozen
table, `f = (28, 27, 24)`. Official local run via `generate.py` on the AMD box
(`official_full: true`), PASS on `""`, `noetl-s1`, `noetl-s2` (200,540,928 shots each):
Q 103, Toffoli 1578, 34 rotations, `rotation_eps` 4.773528974151527e-13 (round 3),
`toffoli_equivalent` 1818.1268429227503, score **187267.06482104328**, worst error /
tolerance 0.9027 (0.9026934), reaction depth 799, **11.0899x** better than the reference. Circuit sha256 (Linux)
`096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`, canonical fingerprint
`b5299c773ac65e02ff7dc65e0b2f0e7af3eab6071f684fa9376b86943218683c`. (History, PR #42 run: `rotation_eps`
3.342660075237009e-13, `toffoli_equivalent` 1820.5737664548376, score 187519.09794484827, 11.075x.) The variants table is in
`tasks/invsqrt/README.md`. The generators now publish atomically (`publish_pair`), and the
canonical fingerprint parser handles conditional bit writers. The ratios above are local
official-verifier runs. The round 3 circuit (`096b9725...`) was submitted as `invsqrt.kmb` in
Kaggle submissions 3, 4, 5, 6, 7, 8, 9, 10, 11 and 12 (refs 59381997, 59386615, 59396549, 59399693, 59403585, 59414237, 59417397, 59506528, 59534734, 59539864, see "Submission status" below). It is original-generator
work, not the Track A package.

## Submission status

- **Account `kadyapam` (team kadyapam) has 21 submissions (2026-10-23 to
  2026-12-10 UTC), best public leaderboard score 21.37712 (Kaggle, 2026-10-27,
  fused public notebook).**
  - 8 in October 2026, from public notebooks. They were made by Dimitri
    with a separate approach, outside this repository. Their messages credit
    other teams' public circuits (mrmeows, SomeJoint, heliosli and others).
    Nothing in this repo produced them, and the repo cannot reproduce them.
  - 13 in December 2026, the original-generator packages (`tasks/*/generate.py`)
    from this repository: 59333805 (2026-12-04 05:28 UTC, main `9b4142f`,
    public 2.92390), 59366385 (2026-12-04 23:59 UTC, main `806d75f`, public
    4.12838), 59381997 (2026-12-05 08:13 UTC, main `6710670`, public 5.80839),
    59386615 (2026-12-05 10:29 UTC, main `4eb05c6`, public 6.02943),
    59396549 (2026-12-05 15:05 UTC, main `fa23328`, local 7.6776x, public
    7.68938), 59399693 (2026-12-05 16:26 UTC, main `c027669`, local 7.7555x,
    public 7.76736), 59403585 (2026-12-05 18:27 UTC, main `1153900`, local
    8.0558x, public 8.06809), 59414237 (2026-12-06 00:12 UTC, main
    `c7660c9`, local 8.2853x, public 8.29796), 59417397 (2026-12-06
    01:46 UTC, main `78ac785`, local 8.4553x, public
    8.46819; best scored repository submission until submission 11), 59506528 (2026-12-07
    ~19:10 UTC, main `a5edbc7`, local 8.4652x, public 8.46512;
    below submission 9), 59534734 (2026-12-08 08:02:34 UTC, main `de477b2`,
    local 8.5702x, public 8.57023;
    best public score of this repo's
    submissions until submission 12), 59539864 (2026-12-08
    10:16:19 UTC, main `f186fd7`, local 8.6398x, public 8.63976;
    best public score of this repo's submissions until submission 13),
    59641366 (2026-12-10 07:30:58 UTC, main `817ad17`, local 8.9434x,
    public 8.96197; the new best public score of this repo's submissions).
    Detail: [Status, Kaggle submissions](docs/wiki/Status.md#kaggle-submissions).
- **The Track A and Track B packages have not been submitted.**
  - The Track A invsqrt-only package (≈ 1.0013) was staged and held. It
    would not change the account's leaderboard position.
  - The Track B package is staged for the owner's decision. It ranks only
    and is not prize-eligible.
- A public notebook is not needed to submit. It is only a condition of the
  Milestone (Nov 20) and Longest Leader prizes. The Milestone leader is at
  31.74, so it is out of reach.

## Kaggle run history

| Version | main | Outcome (Kaggle-measured) |
| --- | --- | --- |
| 6–8 | PRs #15, #16, #18 | Every score at reference. |
| 9 | `da8490e` (PR #20) | **invsqrt PASS 2068786.6405086848** (Q 260→259). dqi and dfthcsos at reference. |
| 10 | `5e22448` (PR #23) | No change. invsqrt tie. |
| 11, 12 | PRs #24, #25 | Killed at Kaggle's 12 h limit. No optimizer output. |
| 13 | `38c11d2` (PR #26), scriptVersionId 370491848 | The deadline held. invsqrt (3780 s) and dqi (7200 s cap) timed out from a throughput regression; every score at reference. |
| 14 | `9208fa2` (PR #27), run `20261117T153014Z-33b3a27c` | First full pass on every task (dqi 6271 s for 86M gates). invsqrt PASS tie. **dqi candidate FAIL** (phase errors). dfthcsos at reference. |

There has been no Kaggle run since v14. Rule: start one only when a local
candidate passes the official verifier with a strictly lower score.

## Tried and ruled out

Full write-ups: [Decisions log](https://github.com/noetl/quantum/wiki/Decisions-Log)
and [#19](https://github.com/noetl/quantum/issues/19).

1. **Slowdown, fixed (PR #27).** Value-tracking tokens nested the full frozen
   value of both controls, which doubled along AND chains (one invsqrt value
   reached 4,149,057 characters). This caused the v13 timeouts. Tokens are
   now interned ids, and v14 completed every task.
2. **The dqi "−762 Toffoli" gain, retracted.** It came from optimizer bugs,
   and the official verifier failed it on Kaggle (v14). The cause: dqi
   uncomputes AND chains in reverse on one measurement bit, and the AND
   tracker held or deferred an `HMR`/`CZ` pair past the next pair without a
   conflict check. Three more soundness bugs were found by differential
   fuzzing: a conditional reset taken as a `|0>` proof, a `SWAP` with a
   named qubit taken as a `|0>` proof, and a delayed pair crossing
   `PUSH/POP_CONDITION`.
3. **Correctness fix (PR #30).** All four bugs are fixed, each with a
   regression test that fails on the old code. 10,800 fuzzed circuits show 0
   mismatches. dqi now passes locally at full shots, and its score is worse
   than reference (only 1 sound uncompute rewrite remains).
4. **The CX-blocked uncompute lever, retracted.** The profiler's 36,849
   `control_mutated` pairs (now `same_wire_reaccumulate`, PR #31) are
   GF(2^b) multiply-accumulate steps (`t ^= ab`, then `t ^= a'b'`), not
   uncomputes. The only exact Toffoli-saving identity needs exactly one
   control changed, which applies to **1 pair** in all of dqi's ~5.7M
   Toffolis. 523,899 pairs have both controls changed by CX, and 6,312 have
   both changed by a mix of gates. These have bilinear rank 2, so both
   Toffolis are needed. Not built.

## Where real gains come from

The earlier claim here, that a GF(2^12) multiplier redesign was "the real
remaining headroom", is withdrawn. It was true only relative to the
reference decoder. The public field has already replaced the whole design.

- **Our rewrite pass is a tidy pass.** It gets about 1×, and at most about
  +0.01–0.1% as a polish on top of strong circuits.
- **Real gains are per-task algorithm redesigns.**
  - invsqrt: new fixed-point arithmetic, 260 → 44 qubits.
  - dqi: a different decoder family, 5.7M → 366k Toffolis and 1,893 → 890
    qubits. dqi has the largest leverage, because Q is squared in its cost.
  - dfthcsos: a refitted factorization and new lookup loaders.

  This is weeks to months of specialist work per task, with uncertain
  results. It is not an extension of the rewrite pass.
- **The wrapper path (Track B) imports strong external circuits.** It
  reaches the public plateau (≈ 28.24, shared by about 100 teams) for
  ranking only. Multi-salt verification protects the private board. Beating
  the 31.74 leader needs about 1.42× better combined than the public best,
  which only original redesigns can deliver.

## Deadline

The owner's target for 2026-11-20 is a submission done and scored by about
1:00 PM PT (21:00 UTC), ahead of the 3:59 PM PT cutoff. Any submission needs
the owner's explicit go.

## How to reproduce

- Track A (NoETL only): `noetl run playbooks/vqcc_optimize.yaml --runtime local`,
  using the PyPI wheel `noetl==5.3.2` and `kickmix==1.0.0`.
- Track B: `scripts/fetch_portfolio.sh`, then
  `noetl run playbooks/vqcc_portfolio.yaml --runtime local --json --set data_dir=<competition data> --set candidates_dir=candidates`.
- Validate playbook edits with `POST https://noetl.ai/api/dsl/validate`.
- Local verifier times on this machine: invsqrt (44 qubits) about 100 s,
  dqi (890 qubits) about 95 s, dfthcsos about 17 s. Kaggle runs are private
  Save & Run All from `main` (see `HANDOVER.md`).

invsqrt provenance (job 6): official mode now pins the exact kickmix.so path, drops inherited
`PYTHONPATH`, and a `verifier_launch.json` makes the run non-official; `canonical_kmx_text` raises
on conditional bit writers. Follow-ups (not done): atomic two-file publish; a general semantic fingerprint.
