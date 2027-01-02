# dfthcsos

Block encoding of a double-factorized / tensor-hypercontraction chemistry
Hamiltonian (FeMoCo). The kickmix piece is the angle lookup; the rest of the
block encoding is priced with the published cost formula.

**Deliverable:** `dfthcsos/angle_k_0` through `dfthcsos/angle_k_N` with no gaps,
plus `dfthcsos/submission.npz` holding `U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`,
and `tree_edges`. `python tasks/dfthcsos/generate.py` builds the family (our own loaders,
`vqcc/dfthcsos_qrom.py`) and writes it to `submissions/dfthcsos/` only if the OFFICIAL
verifier (`<data>/verifiers/dfthcsos/verify.py`) passes at every salt.

**Cost.** `score = lambda_eff * T_total * Q_total` (official verifier, lower is better), with
`lambda_eff = sqrt(E_gap (2 Lambda - E_gap))`; `T_total = 2 * sum_k Toffoli(ANGLE_k) +
heuristic(R, B, C, brot)` and `Q_total = 90 + J * brot + max(544, angles_temp)` for the baseline
shape (`R, B, C = 65, 60, 60`). Constraints: every ANGLE_k has at most 128 qubits, `error_1,
error_2 <= 20 mHa`, `Lambda > 49.0`, `E_gap > 3.914898`.

> **Loader note (cpl8/cpl9).** `generate.py` now builds the linear loader by default. Every recipe below
> that records a unary result (up to the 5.0008x headline) is written with `--loader unary` (or
> `LOADER=unary` for `dfthcsos_c36_verify.sh`); without it the same flags give a different circuit,
> T, Q and score than the numbers next to them.

## Headline result: 5.5882x: G94 with the default linear ANGLE loader (cpl8)

**Local result (official verifier on MS-A2, 2026-12-11), local branch, not merged or submitted
(Kaggle submission: pending).** The frozen G94 table with the linear shared-pool ANGLE loader,
which `generate.py` now uses by default (`--loader unary` opts out): J=4, T 30,030, Q 423,
`official_full: true`, salts `""`, `noetl-s1`, `noetl-s2` all PASS with identical numbers,
score 600,483,817.6411, **5.5882x**, `submission_sha256`
`c09ae29c010d7d874e510b2ba6a0c9cdddfeb8907a5f8c9ce58ad2b2349cfb33`. Local geomean 9.2807x =
cbrt(11.0899 x 12.8986 x 5.5882); previous 5.0008x / 8.9434x (below, and the loader section at
the end). `scripts/dfthcsos_c36_verify.sh` reproduces it from the frozen table.
Later: these geomeans are computed with the pre-DQI-4 dqi 12.8986x; the dqi circuit is now DQI-4, 13.005361x.

## Previous headline: 5.0008x: C36 + lambda_eff refit (G94, unary loader)

**Local result (official verifier on MS-A2, 2026-12-07); merged in PR #72 (main `f186fd7`) and submitted
as Kaggle submission 12 (ref 59539864, public 8.63976) and again in submission 13 (ref 59641366, public 8.96197).** The C=36 table of the previous
headline with its weights `W`, identity offsets `H2_I` and one-body words refitted to lower
lambda_eff; the two-body angle words, the shape (13,129,36), brot 8 and so the circuits' cost are
unchanged. `official_full: true`, salts `""`, `noetl-s1`, `noetl-s2` all PASS with identical
numbers. Geometric mean with invsqrt 11.0899x and dqi 11.6289x: **8.6398x** (local calculation =
cbrt(11.0899 x 11.6289 x 5.0008); before: 8.5702x).

| | previous: C36 | now: G94 |
| --- | --- | --- |
| ratio vs reference | 4.8810x | **5.0008x** |
| score | 687,476,141.4637724 | 671,010,597.5636046 |
| lambda_eff, after the gauge (**the scored value**) | 48.4321624 | **47.2721776** |
| lambda_eff, before the gauge (the table file; not scored) | 48.4745816 | 47.2959260 |
| Lambda (submitted) | 289.4007 | 286.9877 |
| error_1 (mHa), margin to 20 | 12.201, 7.80 | 12.935, 7.07 |
| error_2 (mHa), margin to 20 | 19.71997, 0.280 | 19.93994, **0.060** |
| E_gap (Ha), margin to 3.914898 | 4.081421, 166.5 mHa | 3.920074, **5.18 mHa** |
| T_total (angles + heuristic) | 28,676 (20,892 + 7,784) | 28,676 (20,892 + 7,784) |
| Q_total | 495 | 495 |
| J / ancilla budget / K | 13 / 13 / 6 | 13 / 13 / 6 |
| geometric mean (invsqrt 11.0899x, dqi 11.6289x) | 8.5702x | 8.6398x |

The whole gain is lambda_eff. The price is margin: error_2 now sits 0.060 mHa under the
competition limit, and E_gap 5.18 mHa above its floor (0.07 mHa above the repository's 3.9200).

### The table is frozen

The headline is one file, `table_c36g94_b8.npz`, sha256
`e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475` (kept outside the repository: it is
derived from the licensed data; on MS-A2 at `~/scratch/s19/`, and as
`~/scratch/c36/table_G94.npz`). **Submit only these bytes. Never regenerate, refit or re-gauge
it.** The refit is a staged L-BFGS-B run with eigensystem-dependent gradients and is not
bit-reproducible across hardware, BLAS, SciPy or thread settings; a run under other conditions
can give another table, which can break the 0.060 mHa margin and is a new candidate that needs its
own official verification. (A rerun of this branch's script on 2026-12-08, same MS-A2 host,
libraries and threads, gave the same table sha256; that says nothing about any other setup.) (`generate.py --gauge global` is part of the recorded build: its output must give the
`submission_sha256` below.)

Check that the frozen file still gives the recorded 5.0008x result (x86-64 Linux, official kickmix).
**This needs `LOADER=unary`**: without it the script runs the default linear loader and expects the
5.5882x numbers (score 600,483,817.6411362, `submission_sha256` `c09ae29c...`), not the ones below.

```
LOADER=unary DATA=/path/to/competition/data scripts/dfthcsos_c36_verify.sh /path/outside/repo/table_c36g94_b8.npz
```

It checks the table's sha256, runs `tasks/dfthcsos/generate.py --loader unary --factorization <table> --brot 8
--batch-size auto --ancillas auto --gauge global --kickmix official --salts
",noetl-s1,noetl-s2"` into a directory outside the repository, and exits non-zero unless the
report is `official_full`, all three scores and the top-level `score` equal 671,010,597.5636046
exactly and `submission_sha256` matches. The previous C36 table is checked by the same script:
pass its sha256 as the second argument (see below). `EXPECTED_SCORE` and
`EXPECTED_SUBMISSION_SHA256` override the recorded values.

| item | sha256 |
| --- | --- |
| input: frozen C36 table `table_c36_b8_pol.npz` | `3a91182d76c19865e3a5c1a845cc828a71e45b4b87c672c5a3558d44fe3bfa22` |
| frozen G94 table `table_c36g94_b8.npz` | `e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475` |
| `words_sha256` | `698ead8a37a7b623779db39b90556eb4d51f1f6e4e82699c531570e1c871057f` |
| `factorization_sha256` (`W`/`H2_I` before the gauge) | `9afa8be2bb49532147112a7a8c4c0f3673e5410b46d749630ae9e9bd495e3abc` |
| `submitted_factorization_sha256` | `b7dad9c0c047f9eefb820d4f8fa27b198dd50dbfab7f3f686e142ce33455a5c1` |
| `submitted_weights_sha256` | `11f3f169880970eacf38b43242f44d5170cf83839019b02db5bcb26d226ed3e6` |
| `submission_sha256` | `00515ed686527c2c998caff46f7a48701ba10d30d7fb55e509993f29e12d8f9b` |
| refit report `table_G94.json` (MS-A2 `~/scratch/c36/`) | `687d23462a6fd271eb4cc59d99c01052ed0b6c0fc760aa74e90f04afcca48c63` |
| `official_full` report `gen_G94.report.json` (original run; MS-A2 `~/scratch/c36/`) | `9ba7eb85a71d8ff74e4b5fa73b7c96aeec4226f5c3b71ddca78c9443ba813192` |

The official kickmix and verifier files are the ones pinned by `generate.py`, as for the previous
headline.

### How it was made (a record, not a bit-exact replay)

On MS-A2 (x86-64; Python 3.13.18, numpy 2.5.5, scipy 1.18.1, 6 BLAS threads), from the frozen C36
table `$C36` (outputs outside the repository):

```
python scripts/dfthcsos_lambda_refit.py --factorization $C36 --data-dir "$DATA" --out $G94 \
    --err2-target 19.94 --egap-floor 3.9200 --threads 6
```

**G94 used `--err2-target 19.94`**, not the script's default (the repository guard, now 19.95 mHa).
The refit (`vqcc/dfthcsos_refit.py`) keeps the two-body words, minimises lambda_eff over the
weights and offsets subject to error_2 and E_gap penalties in 10 fixed-budget L-BFGS-B stages,
rounds to float32 and re-encodes the 76 one-body rows. Then `generate.py` with the flags above
(its gauge takes lambda_eff from 47.2959 to 47.2722).

### Why G94 and not the sibling refit "A"

A (`--err2-target 19.93 --egap-floor 3.9150`) scores 5.0032x, 0.05% better, but leaves only
0.17 mHa of E_gap margin and needs the repository's E_gap guard lowered from 3.9200 as well. No
Kaggle submission of this repository has been near that floor. G94 needs only the error_2 guard
change. A is not shipped.

### The error_2 guard (changed with this headline)

**`ERROR2_FEASIBLE_LIMIT` is now 0.01995 (19.95 mHa)** (`vqcc/dfthcsos_words.py`, `is_feasible`;
before: 19.75 mHa for the C36 headline, 19.5 mHa before that). Unchanged: error_1 <= 19.5 mHa,
E_gap >= 3.9200, Lambda > 49, the competition limits that `generate.py` and the verifier enforce
(20 mHa), and the quantizer's internal error_2 targets (19.35 mHa line polish, 19.45 mHa gauge
check). The flag is a report, so the change does not alter any table.
`scripts/dfthcsos_lambda_refit.py` takes its default limits from these constants, so its default
error_2 target moved with the guard (19.5 mHa on the unmerged refit branch, 19.95 mHa here).

Why this is safe: error_2 is a float64 Frobenius norm of fixed arithmetic on the submitted words,
W, H2_I and tree and the sha256-checked FCIDUMP and fixed shifts. It has no eigh, SVD or runtime
float32; the salt only affects the sampled simulation that recovers the words from the kickmix
circuits. The true limit is 20 mHa, and the 0.05 mHa guard band is 500x the numerical envelope of
about 1e-4 mHa. Two Codex determinism gates (read-only reviews of the verifier code, 2026-12-07):

- gate 1 (C36 table, guard 19.75 mHa): **DETERMINISTIC-SAFE**.
- gate 2 (refits A and G94): both **DETERMINISTIC-SAFE** for their frozen bytes, ship G94. G94's
  error_2 headroom is 601x the envelope; its E_gap (float64 `eigvalsh`) has 5.18 mHa of margin
  against an envelope estimated at 1e-10 Ha; raising the guard to 0.01995 is justified. Its
  conditional P1: submit only the frozen bytes.

Not covered: a hidden salt can still hit an unsampled measurement branch (three salts are
evidence, not proof), and neither gate says anything about any other table's bytes.

## Previous headline: 4.8810x (R=13, C=36)

**Local result (official verifier on MS-A2, 2026-12-07); merged in PR #70 (main `de477b2`) and submitted as
Kaggle submission 11 (ref 59534734, public 8.57023).** The
compact shape (13,129,36) at brot 8: the R=13 headline before it with 36 columns per group
instead of 44. `official_full: true`, salts `""`, `noetl-s1`, `noetl-s2` all PASS with identical
numbers; a separate direct run of the official verifier on the written submission gave the same
numbers and `submission_sha256`. Geometric mean with invsqrt 11.0899x and dqi 11.6289x:
**8.5702x** (local calculation = cbrt(11.0899 x 11.6289 x 4.8810); before: 8.4652x).

| | previous: (13,129,44) "13_Lm5_pol" | now: (13,129,36) |
| --- | --- | --- |
| ratio vs reference | 4.7037x | **4.8810x** |
| score | 713,403,073.516115 | 687,476,141.4637724 |
| lambda_eff (submitted, after the gauge; in parentheses: before it) | 48.5373 | 48.43216243 (48.4746) |
| Lambda (submitted) | 290.54 | 289.4007 |
| error_1 (mHa) | 11.396 | 12.2012 |
| error_2 (mHa), margin to 20 | 18.931, 1.07 | 19.71997, **0.280** |
| E_gap (Ha), margin to 3.914898 | 4.0829, 0.168 | 4.081421, 0.1665 |
| T_total (angles + heuristic) | 29,693 (20,892 + 8,801) | 28,676 (20,892 + 7,784) |
| Q_total | 495 | 495 |
| J / ancilla budget / K | 13 / 13 / 6 | 13 / 13 / 6 |
| geometric mean (invsqrt 11.0899x, dqi 11.6289x) | 8.4652x | 8.5702x |

What changed: only C. The address count (13 groups x 129) and so the angle loaders cost the same;
the heuristic part of T drops by 1,017 (outer 365, inner 5,169, Givens 2,250) at a slightly lower
lambda_eff. The price is error_2: 0.28 mHa of margin instead of 1.07.

### The C36 table is frozen

This result is one file, not a recipe: `table_c36_b8_pol.npz`, sha256
`3a91182d76c19865e3a5c1a845cc828a71e45b4b87c672c5a3558d44fe3bfa22` (kept outside the repository:
it is derived from the licensed data; on MS-A2 at `~/scratch/s19/` and `~/scratch/c36/`). **Do
not regenerate, refit or re-cast it.** The fp32 GPU fits behind it are not bit-exact across
hardware and drivers, and a new table can move error_2 by more than the 0.28 mHa margin. Any
other table is a new candidate that needs its own official verification.

Check that the frozen file still gives the recorded result (x86-64 Linux, official kickmix):

```
DATA=/path/to/competition/data scripts/dfthcsos_c36_verify.sh /path/outside/repo/table_c36_b8_pol.npz \
    3a91182d76c19865e3a5c1a845cc828a71e45b4b87c672c5a3558d44fe3bfa22
```

It checks the table's sha256, runs `tasks/dfthcsos/generate.py --loader unary --factorization <table> --brot 8
--batch-size auto --ancillas auto --gauge global --kickmix official --salts
",noetl-s1,noetl-s2"` into a directory outside the repository (this table is unary only; the script
defaults to `LOADER=unary` for it), and exits non-zero unless the
report is `official_full`, all three scores and the top-level `score` equal 687,476,141.4637724
exactly and `submission_sha256` matches. `generate.py` has no built-in table: a submission build passes this one with
`--factorization`.

| item | sha256 |
| --- | --- |
| polished grid `grid_b8_pol.npz` (input of the table step) | `6be1e38f9063ab3aa716f155e8efb98b0a03847f929cac7998f71aeb3eb2c493` |
| frozen table `table_c36_b8_pol.npz` | `3a91182d76c19865e3a5c1a845cc828a71e45b4b87c672c5a3558d44fe3bfa22` |
| `words_sha256` | `876bdd267271740904ee11d9b5ca5019c74049798f0e1602684fd687f840b7c0` |
| `factorization_sha256` | `369520ece85031ae4c9601623924d53b0b944fe45bdfd9e4c871f3756a7103cc` |
| `submitted_factorization_sha256` | `91db48648e34d2b30aed7359dd47fc3894ed8fe1ff2057d563bbab03deea7948` |
| `submitted_weights_sha256` | `99c5fb6570b328ab25af8b7013d9beb543f2cb1f43d55cac23a88e21096c1b66` |
| `submission_sha256` | `d48308fbd48b706431431f3afb7bdc8371703568b685cbdf7238a2d2316631d3` |
| `official_full` report `gen_pol.report.json` (original run, main `1daa087`; MS-A2 `~/scratch/c36/keep/`) | `23be6a8b03f72baf0920c1f408dd785186b2183325ff09709a8fad3e112d2465` |
| official kickmix.so (pinned by `generate.py`, as are the verifier files) | `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e` |

### How the C36 table was made (a record, not a bit-exact replay)

GPU stages on the DGX Spark (NVIDIA GB10, driver 580.196.07, torch 2.14.1+cu130, numpy 2.5.5),
from a source snapshot copied there without git history on 2026-12-04/05 (its sweep driver,
sha256 `542cde7b...`, matches no commit; the commands below are the logged ones). Table, generate
and verify on MS-A2 with main `1daa087`. `$SEED` is the C30 65-group seed `comp_R65_C30.npz`
(`65327498...`), `$RUNS` a directory outside the repository.

| step | what | result |
| --- | --- | --- |
| 1 truncate (GPU) | from the continuous fit `fit.npz` (`b0df6673...`) of the (13,129,44) branch run of the previous headline: per group r, with atoms K_r, keep the 36 columns c of w_r with the largest squared norm of `(w_r^T K_r)_c` (drop the weakest 8), then 30 weight-only LM steps (all U rows frozen, mu 6e-6, fp64 CG 60); offsets from `dfthcsos_compact.offsets_from`. A one-off script outside the repository. A per-group SVD truncation was also tried (err2 19.32 but lam_h2 230.4) and rejected | err2 22.57 mHa, lam_h2 144.7 -> `init.npz` (`b1039f82...`) |
| 2 fit (GPU) | one phase `6e-6:1500`, then 60 fp64 polish steps | err2 11.316, lam_h2 132.8 (`fit.npz`, `e8e9b3ce...`) |
| 3 quantize (GPU) | LM row quantisation at brot 8: 40 stages x 20 LM steps, aware 2, mu 6e-6, fp32 CG 44 | grid err2 21.393, lam_h2 133.3 (`grid_b8.npz`, `ac386faa...`): infeasible alone |
| 4 polish | hard-grid word descent with weight refits, 40 rounds (radius 1, refit 20, CG 40, mu 0, min gain 2e-3 mHa; ~32 min) | err2 20.204 (round 8), 19.984 (round 15), 19.720 (round 40), lam_h2 136.5 -> `grid_b8_pol.npz` |
| 5 table (x86) | `U`, `w`, `Woff` of the grid, then `scripts/dfthcsos_compact_table.py` (defaults: profile thorough, official tree, one-body 4,6) | the frozen table; error_1 12.201, error_2 19.720, Lambda 289.9042, E_gap 4.0814, predicted 4.8768x |
| 6 generate (x86) | the flags above | 4.8810x |

```
S="--shape 13,129,36 --src $SEED --out $RUNS/c36_13_129_36_Lm5"   # init.npz: step 1
python scripts/dfthcsos_gpu_sweep.py $S --stages fit --phases 6e-6:1500 --plateau 400:0.002 \
    --min-phase-steps 600 --polish-steps 60
python scripts/dfthcsos_gpu_sweep.py $S --stages lmq --brot 8 --lmq-stages 40 --lmq-steps 20 \
    --aware 2 --lmq-cg 44 --lmq-cg-dtype float32 --lmq-mu 6e-6
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python scripts/dfthcsos_gpu_sweep.py $S --stages polish \
    --brot 8 --gp-rounds 40 --gp-min-gain 2e-3
# x86: G is grid_b8_pol.npz (same sha256 on both hosts), F its U/w/Woff only, T the table
python -c "import numpy as np; z=np.load('$G'); np.savez('$F', U=z['U'], w=z['w'], Woff=z['Woff'])"
python scripts/dfthcsos_compact_table.py $F --brot 8 --out $T --data-dir "$DATA"
```

### The error_2 guard at the time

With this headline the `feasible` flag's error_2 limit went from 19.5 to 19.75 mHa (Codex gate 1,
**DETERMINISTIC-SAFE**, 0.28 mHa margin); it is 19.95 mHa now, see the headline above. The
original table-step report of this table says `feasible False` because it ran under the 19.5 mHa
guard. `scripts/dfthcsos_words_sweep.py` has written both limits since then and calls its column
`feasible` (was `feasible_19p5mHa`).

## Previous headline: 4.7037x the reference (GPU-fit compact table "13_Lm5_pol" at R=13, C=44, brot 8)

A smaller compact (13, 129, 44) shape (13 groups; B, C, brot 8 and the loader as on the
CPU-reproducible path below), from an LCU-norm-penalised LM fit made on a GPU (the engine merged
in PR #52, driven by the sweep driver merged in PR #55) with a strong final penalty (mu 6e-6),
quantized to the 8-bit grid with the progressive LM row quantization and then polished on the
hard grid (exact word moves with weight refits). Official verifier on MS-A2 (`official_full:
true`, salts `""`, `noetl-s1`, `noetl-s2` all PASS): brot 8, J 13, ancilla budget 13, K 6 (6
circuits), L = 1,753 addresses (table words); error_1 11.396 mHa, error_2 18.931 mHa, E_gap 4.0829, Lambda 291.29
in the table -> 290.54 after `--gauge global` (gauge log: Lambda_h2 278.34 -> 277.60),
lambda_eff 48.5373; T_total 29,693 (angles 20,892 + heuristic 8,801 = outer 394 + inner 6,157 +
Givens 2,250), Q_total 495 (persistent 191, temporary 304, as on the CPU path); **score
713,403,073.516115 = 4.7037x** the reference (ratio 4.703652; before: 4.4257x with the R=14 table
14_Lm5, PR #60, main `1153900`, Kaggle submission 7 (ref 59403585, public 8.06809) and again in submission 8 (ref 59414237);
4.4181x with the first R=14 table b6; 3.9490x with the R=16 table Lm5, PR #58; 3.8312x with q2, PR #56; CPU
path 3.4215x). Merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819, `submission_sha256` `924f7705...a3f8c8`) and again in submission 10 (ref 59506528, main `a5edbc7`, public 8.46512, same `submission_sha256`); Kaggle submission 7 (ref 59403585, main `1153900`,
public 8.06809) used the 14_Lm5 table, 4.4257x, and so did submission 8 (ref 59414237, main `c7660c9`,
public 8.29796, unchanged `submission_sha256` `b0d32a20...6fead1`, with dqi round 6: local geomean
8.2853x); submission 6 (ref 59399693, main c027669, public
7.76736) the Lm5 table, 3.9490x; submission 5 (ref 59396549, main fa23328, public 7.68938) the
q2 table, 3.8312x. Floors: Lambda > 49, E_gap > 3.914898, error_2 < 20 mHa. **error_2 has 1.07
mHa of margin** (18.931 against 20), against 0.89 mHa for 14_Lm5, 0.54 for b6, 3.9 for Lm5 (R=16)
and 0.69 on the CPU path.
Geometric mean with invsqrt 11.0899x (PR #48) and dqi 11.5883x (round 6, PR
#62, merged, main `c7660c9`): **8.4553x** on main `78ac785` (local calculation = cbrt(11.0899 x 11.5883 x 4.7037);
merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819); main `a5edbc7` with dqi Chien skip 11.6289x (PR #66): 8.4652x local, Kaggle submission 10 (ref 59506528, public 8.46512); before: 8.2853x on main `c7660c9` with 14_Lm5 4.4257x and dqi round
6, Kaggle submission 8 (ref 59414237, public 8.29796); 8.0558x with 14_Lm5 and dqi round 5 10.6517x, PR #60, main `1153900`, submitted as Kaggle
submission 7, public 8.06809; 8.0512x with b6 4.4181x, not submitted; 7.7555x with Lm5 3.9490x,
PR #58, main `c027669`, submitted as Kaggle submission 6 (public 7.76736); 7.6776x with q2
3.8312x, the main headline from PR #56 until PR #58, submitted as Kaggle submission 5; 7.3936x
with the CPU path 3.4215x).

Why R=13 wins: one group fewer cuts T_total from 31,666 (14_Lm5) to 29,693 (addresses 1,882 -> 1,753,
heuristic 9,226 -> 8,801) at a similar lambda_eff (48.54 against 48.37). The price is
quantization noise: unpolished, the b8 LMQ grid is 0.34 mHa over the limit (error_2 20.339 mHa);
the hard-grid polish recovers 1.4 mHa (to 18.931) for +2.3% Lambda_h2 (lam_h2 135.1 -> 138.2).
R=12 stays infeasible (penalised noise 22.3 mHa). Also tested this round: (14,129,36), grid err2
20.889 mHa (infeasible; its polish was stopped), not a candidate.

Hashes of the verified artifact (the table cannot be committed: it is derived from the licensed
data):

| item | sha256 |
| --- | --- |
| input table `table_b8_pol.npz` | `94b2443c318c869bac25d926cd97a78711ae14a0f0d5f72b74c33be914c06f18` |
| `factorization_sha256` | `c65263a850605b9111b6b5e28d63a3a34f0f67bbfdcbe42f2a650a17ad69c805` |
| `submitted_factorization_sha256` | `49373b5445340c5c74c5662ed1702767e72d07e5501c7e6ef89bed595758b8c7` |
| `submitted_weights_sha256` | `8cb54c254893e847199f5231261b0a5530b3241b9545749dbcce065bbdbd5d64` |
| `submission_sha256` | `924f7705be895b3cb48721cacddc1a61518caa2f8cfb8155ea7b8cc9d1a3f8c8` |

Recipe (GPU fits on the DGX Spark with the sweep driver, then MS-A2 for the table, generate and
verify); steps 1-4 are the 14_Lm5 recipe of PR #60 at shape (13,129,44), step 5 is new:

| step | what | result |
| --- | --- | --- |
| 1 init | merge init of shape (13,129,44) from the C30 65-group seed `comp_R65_C30.npz` (the CPU path's seed; `--init-wsteps 30`, `--eig-per-dir 3`, the driver defaults) | err2 977.6 mHa |
| 2 fit (GPU) | run "13_129_44": LM, fp32 CG matvecs, LCU-norm penalty phases `0:5000,1e-7:3000,5e-7:4000` (mu:max_steps; plateau `400:0.002`, min 600 steps per phase; all three phases ran to max_steps), `--polish-steps 100`; the phase-2 end state `fit_2.npz` is the branch point | phase ends (err2 mHa / lam_h2): 10.284 / 484.0, 9.627 / 282.6, 9.050 / 168.4 (`fit_2.npz`, the branch point); after the 100-step fp64 polish (`fit.npz`, not used): 9.035 / 167.7 |
| 3 fit (GPU) | branch run "13_Lm5": `init.npz` = step 2's `fit_2.npz` (written at the phase end, before the fp64 polish; the driver reads only its `U`/`w`/`Woff`); one phase `6e-6:1500` (plateau `400:0.002`, min 600 steps), then 60 fp64-CG polish steps | phase end (all 1500 steps): err2 9.696 mHa, lam_h2 135.3; after the 60-step polish: err2 9.683 mHa, lam_h2 135.1 |
| 4 quantize (GPU) | LM quantization (`lmq` stage) at brot 8: 40 stages x 20 LM steps, error-aware snapping `aware 2`, mu 6e-6, fp32 CG 44 iterations | grid err2 20.339 mHa, lam_h2 135.1: infeasible alone |
| 5 polish | hard-grid word descent of the LMQ grid with GPU weight refits (`polish` stage, `--brot 8`, driver defaults: `--gp-rounds 8`, radius 1, refit 20, CG 40, mu 0, min gain 1e-3 mHa); moves words on the LMQ grid's 1,677 rows; ran on the Spark CPU, ~48 min | per round 19.781, 19.525, 19.356, 19.233, ... -> `grid_b8_pol.npz`: err2 18.931 mHa, lam_h2 138.2 |
| 6 table | copy the run's grids (`grid_b8_pol.npz`, `grid_b8.npz`) from the GPU host to the x86 host (or share the filesystem; the sha256 must match on both hosts), then the compact table (`table` stage: `scripts/dfthcsos_compact_table.py`, official `evaluate`) on x86 (MS-A2), from `grid_b8_pol.npz` | `table_b8_pol.npz` (94b2443c...): error_1 11.396, error_2 18.931 mHa, Lambda 291.29, predicted 4.6976x |
| 7 generate | `python tasks/dfthcsos/generate.py --loader unary --factorization table_b8_pol.npz --brot 8 --batch-size auto --ancillas auto --gauge global --kickmix official --salts ",noetl-s1,noetl-s2" --data-dir <data>` | J 13 / ancilla budget 13 / K 6, T 29,693, Q 495, score 713,403,073.516115 = 4.7037x (3 salts) |

With the GPU sweep driver in main (`scripts/dfthcsos_gpu_sweep.py`, PR #55; `$SEED` is the C30
65-group seed, `$RUNS` a directory outside the repository; set `DATA` (or `VQCC_DATA_DIR`) to the
competition data directory, or add `--data-dir <data>` to every command, since the fit, `lmq`,
`polish` and `table` stages load their target from it; `generate.py` reads `VQCC_DATA_DIR` (not
`DATA`), so step 7 passes `--data-dir "$DATA"`; the `lmq` and `polish` stages use
`vqcc.dfthcsos_compact.lm_quantize` and `vqcc/dfthcsos_polish.py`, both in main). The commands
run one after another:

```
export DATA=/path/to/competition/data   # or VQCC_DATA_DIR, or --data-dir on each command
# steps 1-2: init + phases; phase 2 (mu 5e-7) stops at max_steps 4000 and writes its end
# state $RUNS/13_129_44/fit_2.npz (before the fp64 polish, which only goes into fit.npz)
python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_129_44 \
    --stages init,fit --phases 0:5000,1e-7:3000,5e-7:4000 --plateau 400:0.002 \
    --min-phase-steps 600 --cg-dtype float32 --polish-steps 100
# step 3: branch from the phase-2 end state.  The fit stage starts from <out>/init.npz and
# reads only its U, w and Woff; fit_2.npz holds them, so it is copied as it is (no extraction).
mkdir -p $RUNS/13_Lm5 && cp $RUNS/13_129_44/fit_2.npz $RUNS/13_Lm5/init.npz
python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \
    --stages fit --phases 6e-6:1500 --plateau 400:0.002 --min-phase-steps 600 --polish-steps 60
# step 4: b8 LM quantization at mu 6e-6 (40 x 20, aware 2, fp32 CG 44) -> grid_b8.npz
python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \
    --stages lmq --brot 8 --lmq-stages 40 --lmq-steps 20 \
    --aware 2 --lmq-cg 44 --lmq-cg-dtype float32 --lmq-mu 6e-6
# step 5: hard-grid polish of grid_b8.npz (driver defaults) -> grid_b8_pol.npz
python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \
    --stages polish --brot 8
# step 6, on an x86 host (official kickmix).  First bring the run's grids over from the GPU
# host ("spark" here; or use a shared filesystem); the sha256 of grid_b8_pol.npz must match
# on both hosts
mkdir -p $RUNS/13_Lm5 && rsync -a spark:$RUNS/13_Lm5/grid_b8_pol.npz \
    spark:$RUNS/13_Lm5/grid_b8.npz $RUNS/13_Lm5/
sha256sum $RUNS/13_Lm5/grid_b8_pol.npz   # compare with the same command on the GPU host
# then a table per grid present; the headline is
# $RUNS/13_Lm5/table_b8_pol.npz (table_b8.npz, from the unpolished grid, is infeasible)
python scripts/dfthcsos_gpu_sweep.py --shape 13,129,44 --src $SEED --out $RUNS/13_Lm5 \
    --stages table --brot 8
# step 7, on the x86 host (generate.py reads VQCC_DATA_DIR, not DATA: pass --data-dir)
python tasks/dfthcsos/generate.py --loader unary --factorization $RUNS/13_Lm5/table_b8_pol.npz --brot 8 \
    --batch-size auto --ancillas auto --gauge global --kickmix official \
    --salts ",noetl-s1,noetl-s2" --data-dir "$DATA"
```

Reproducibility, honestly:

* Steps 1-5 ran on the Spark (GPU fits, quantization and polish refits) with the GPU LM engine
  (PR #52) and the GPU sweep driver `scripts/dfthcsos_gpu_sweep.py` (phase checkpoints,
  `--min-phase-steps`, multistart, the `polish`/`table` stages and `lmq` resume), in main since
  PR #55, run as the commands above (phase 2 capped at 4000 steps, `fit_2.npz` copied as the
  branch's `init.npz`). fp32 GPU CG is not bit-exact across hardware and drivers, so a rerun
  gives a statistically similar, not a byte-identical, table; with 1.07 mHa of error_2 margin
  (and an LMQ grid 0.34 mHa over the limit before the polish), a rerun can also land above
  20 mHa.
* The same stages exist on the CPU: `python -m vqcc.dfthcsos_compact --shape 13,129,44 --init
  merge` then `--init resume --lm-steps N --lm-cg 66 --lambda-penalty MU --lm-restart` per
  phase, then `scripts/dfthcsos_compact_table.py STATE --brot 8 --lm-quantize 40 --lm-steps 20
  --aware 2 --lambda-penalty 6e-6 --one-body 4,6`, and the hard-grid polish
  (`scripts/dfthcsos_grid_polish.py`, as on the CPU path). These are equivalent stages (same
  loss, penalty, quantizer and polish), not a byte replay of the GPU run, and at CPU speed the
  13,500-step fit takes days.
* The verified artifact is the table identified by its sha256 above (not committable: the
  competition license). It was generated and verified with code = main `c7660c9` (the same
  dfthcsos code as the PR #60 merge `1153900`) on MS-A2: official verifier PASS at the 3 salts,
  `official_full: true`. Step 7 is deterministic from the table: the R=14 b6 table re-generated
  at main `c027669` code reproduced every hash of its first run.
* Lineage: the LCU-norm penalty ladder on the R=16 fit family, all official PASS at 3 salts:
  q1 3.6843x (mu 1e-7), q2 3.8312x (mu 5e-7; PR #56, `submission_sha256` f182514a..., table
  42e932a7...), m2 3.9009x (mu 2e-6), m5 3.9424x (mu 6e-6 on the m2 fit), Lm5 3.9490x (PR #58,
  `submission_sha256` 35dbea11..., table b6265cf2...). The gains level off near 3.95x at R=16
  (mu 1.5e-5 gives only lam_h2 132.4 at grid err2 16.80 mHa). Smaller R is where the T saving
  is: R=12 is not viable at b8 (penalised quantization noise 22.3 mHa); R=14 is viable only with
  the strong mu 6e-6 penalty: b6 4.4181x (the first verified R=14 table, branched from the
  phase-1 end, 0.54 mHa of error_2 margin), then 14_Lm5 4.4257x (PR #60, main `1153900`,
  Kaggle submissions 7 and 8: steps 1-4 above at shape (14,129,44), branched from the phase-2 state at
  step 4000, LMQ grid err2 19.107 mHa, no polish, 0.89 mHa of margin, T 31,666, lambda_eff
  48.3720, score 758,215,188.25, `submission_sha256` b0d32a20..., table 1a9763d7...). R=13
  (13_Lm5_pol, above) needs the hard-grid polish on top: its LMQ grid alone is 0.34 mHa over.

## CPU-reproducible path: 3.4215x the reference (compact factorization at brot 8)

```
DATA=/path/to/competition-data scripts/dfthcsos_compact_pipeline.sh WORK_DIR   # steps 1-3
DATA=/path/to/competition-data scripts/dfthcsos_b8_pipeline.sh WORK_DIR
```

The same compact (16, 129, 44) shape with 8-bit angle words. Official verifier on MS-A2
(`official_full: true`, salts `""`, `noetl-s1`, `noetl-s2` all PASS): brot 8, J 13, 12
ancillas, K 6, 125 angle qubits; error_1 11.464 mHa, error_2 19.310 mHa, E_gap 4.08654, gauge
Lambda_h2 385.28 -> 368.05 (accepted), Lambda 381.0095, lambda_eff 55.6536; T_total 35,600
(angles 25,524 + heuristic 10,076), Q_total 495 (persistent 191, temporary 304); **score
980,727,467.53 = 3.4215x** the reference (was 1,816,668,149.27 = 1.8471x at brot 10).
`submission_sha256` cf686021a932a032a7eef1fe017ad898c4581dc35b0c2210c9defb26f8b16612,
`submitted_weights_sha256` 37a3c989aae6a547d215a1e714fe5bef30c696008db16474f078e70866e0c654.
Historical (round-5 dqi era): geometric mean with invsqrt 11.0899x (PR #48) and dqi round 5 10.6517x (PR #53): **7.3936x** (local
calculation = cbrt(11.0899 x 10.6517 x 3.4215); before PR #56: 6.0202x with 1.8471x). Main `c7660c9` / Kaggle submission 8 (PR #62) used dfthcsos 14_Lm5 4.4257x and dqi round 6 11.5883x (geomean 8.2853x, public 8.29796); main `78ac785` uses invsqrt 11.0899x, dqi round 6 11.5883x and the R=13 table 13_Lm5_pol 4.7037x = 8.4553x (merged in PR #64 (main `78ac785`), submitted as Kaggle submission 9 (ref 59417397, public 8.46819)); main `a5edbc7` has dqi 11.6289x, 8.4652x local (Kaggle submission 10 (ref 59506528, public 8.46512)); main `de477b2` has dfthcsos 4.8810x, 8.5702x local (Kaggle submission 11 (ref 59534734, public 8.57023)); main `f186fd7` has the frozen G94 table, 5.0008x, 8.6398x local (Kaggle submission 12 (ref 59539864, public 8.63976)); see "Headline result".

What changed against brot 10: (1) the LM fit continues with an LCU-norm penalty (lower Lambda
and lower quantization sensitivity); (2) the rows are snapped to the 8-bit grid progressively
with LM refits of the rest (`vqcc.dfthcsos_compact.lm_quantize`, error-aware snapping) instead
of `build_table`'s quantizer (brot 8: 58.2 -> 20.96 mHa); (3) a final **exact hard-grid
polish** (`vqcc/dfthcsos_polish.py`): every +-1 LSB move of every angle word is priced exactly
on the packed loss (= error_2^2; a word move changes the C rows of its group by a rank-one term,
so the change needs only cached `Xp Xp^T` and `Xp Mp`), rows are visited in Gauss-Newton
sensitivity order, the best improving move per row is kept, and the weights are refitted
(weight-only LM) after each sweep. 8 rounds took error_2 from 20.96 to 19.31 mHa (12,140 word
changes); `build_table` then refits W, the identity offsets and the one-body words, and
`generate.py --gauge global` applies the column gauge. The planner, loader and gauge needed no
change at brot 8.

| step (`scripts/dfthcsos_b8_pipeline.sh`) | expected | wall |
| --- | --- | --- |
| A-C LM from the step-350 state: to step 450 (no penalty), 1020 (mu 1e-7), 1090 (mu 5e-7) | continuous err2 10.166 mHa, lam_h2 322 | ~3.5 h |
| D `dfthcsos_compact_table.py --brot 8 --lm-quantize 20 --lm-steps 20 --aware 2 --lambda-penalty 5e-7 --one-body 4,6` | error_1 11.53, error_2 20.96 mHa (infeasible), Lambda 405.3 | ~50 min |
| E `dfthcsos_grid_polish.py --rounds 8 --radius 1 --refit-steps 20` | error_1 11.46, error_2 **19.31** mHa, Lambda 398.25, E_gap 4.0865 | ~40 min |
| F `generate.py --loader unary --factorization T --brot 8 --batch-size auto --ancillas auto --gauge global` | J 13 / anc 12 / K 6, T 35,600, Q 495, score 980,727,467.53 | ~5 min |

Provenance, honestly: steps A-C were research runs (dfth5 job) that were stopped and restarted
by hand from copied checkpoints, with code before the coherent LM checkpoints, so the LM
damping restarted at 1e-2 at steps 450 and 1020. The script starts each of A-C as a new LM run
from the previous phase's U/w (`--lm-restart`, damping 1e-2), like the research runs, but the
hand-made phase boundaries are not replayed exactly: A-C are the recipe, not a bit-exact
replay (the seed is not bit-exact either, see below). A continued LM state (`--init resume`
without `--lm-restart`) is versioned and validated: it stores `lambda_penalty`, `penalty_eps`,
the CG budget and the frozen/mask arrays, and a resume with a different objective is refused. The GPU fitter (`lm_fit_gpu`, `scripts/dfthcsos_gpu_fit.py --resume`) writes and validates the same schema (`vqcc/dfthcsos_lmstate.py`), so LM checkpoints continue across CPU and GPU; GPU LM checkpoints from before it carry no `lm_version` and are reused only through `--lm-restart`. The verified step-C state (`m16p5_s1090.npz`, sha256 2dad9c58...),
table D (f65b7537...) and table E (836cda94...) are kept on MS-A2 under `~/scratch/dfth8/`.
**Steps D-F are bit-exact from the step-C state** (MS-A2, 6 threads, this branch): re-running
D on `m16p5_s1090.npz` gives a byte-identical table (f65b7537..., grid file 1663442d...), E on
it gives a byte-identical polished table (836cda94...), and `generate.py` on that reproduces
`submission_sha256` cf686021... (3 salts PASS).

Fingerprint and safeguards of the brot-8 path: input state `m16p5_s1090.npz` 2dad9c58..., LM
quantized table f65b7537..., polished table **836cda94...**, `submission_sha256` cf686021...
Step D checkpoints `lm_quantize` after every stage and polish round (versioned configuration,
source fingerprint, stage/polish cursor; `--lmq-ckpt` / `--lmq-resume`, resumed = uninterrupted).
Intended zero words (the explicit-tree contract of `build_table`) are frozen through
`lm_quantize` (pinned vector components, zero words at every snap) and the polish (excluded
moves); both assert them at the end. On the official tree the contract does not apply (as in
`build_table`), so nothing is frozen in this recipe. After every polish sweep the incremental
caches are rebuilt from the words and weights and the drift is logged (8 rounds on this table:
|f drift| <= 6.1e-14 on f ~ 4e-4, cache entries <= 6.7e-16). A saved table keeps its stored tree in `dfthcsos_compact_table.py` (`--tree auto` =
`input`); moving it to another tree needs an explicit `--tree`.

## Previous headline: 1.8471x the reference (compact factorization, brot 10)

```
DATA=/path/to/competition-data scripts/dfthcsos_compact_pipeline.sh ~/scratch/dfthcsos-compact
```

A compact `(R, B, C)` = (16, 129, 44) factorization replaces the baseline shape (65, 60, 30):
L = 2140 addresses instead of 3976, so each dense angle file costs 2,127 Toffolis instead of
3,963. Official verifier on MS-A2 (`official_full: true`, salts `""`, `noetl-s1`, `noetl-s2` all
PASS): brot 10, J 11, 6 ancillas, K 7, 128 angle qubits (12 + 110 + 6); error_1 5.129 mHa,
error_2 19.677 mHa, E_gap 4.11556, gauge Lambda_h2 458.29 -> 419.85 (accepted), Lambda 432.9208,
lambda_eff 59.5524; T_total 37,942 = 2 * 7 * 2,127 + 8,164, Q_total 804 = 197 + 607; **score
1,816,668,149.27 = 1.8471x** the reference 3,355,599,588.3155 (was 2,300,290,111.36 = 1.4588x,
PR #47). `submission_sha256` fa19ec77a57b7899ec2425b76fac7a8b72d1330768b2835ea3b6d8c1c59d2d0f,
`submitted_weights_sha256` 8e8a10453fcd94f59e6d0bbdf68b69bbed79f99774311c7caa3d22bb32aaec06.
lambda_eff is worse than at the baseline shape (59.55 vs 48.30), but T_total drops by 41%.

### Recipe (`scripts/dfthcsos_compact_pipeline.sh`)

Every step is code in this repository. Outputs go to `WORK_DIR`, which must be outside the
repository (they are derived from the licensed data). BLAS/OpenMP threads are pinned by
`THREADS` (default 6), and finished steps are skipped on a restart. Steps are recognised by
file name only (no manifest), so use a fresh `WORK_DIR` for a clean reproduction. Expected values come from
the verified run. Wall times are from MS-A2 at 6 threads, with the machine shared.

| step | command (inside the script) | expected | wall |
| --- | --- | --- | --- |
| 1 seed | `scripts/dfthcsos_compress.py --C 30 --targets "" --save-iters 1500 --maxcor 30`: organisers' baseline (65,60,60), per-group SVD truncation to C 30, joint L-BFGS | err2 16.133 -> 20.112 (truncated) -> **16.165** mHa, `comp_R65_C30.npz` | ~17 min |
| 2 merge | `python -m vqcc.dfthcsos_compact --shape 16,129,44 --init merge --src comp_R65_C30.npz --lbfgs-iters 0`, then `state.npz = init.npz` | pursuit 1351.185, rank-44 core 2929.427, w-only 300 it **758.402** mHa | ~10 min |
| 3 LM | `... --init resume --lm-steps 350 --lm-cg 60 --lbfgs-iters 0 --keep-woff` | step 10 33.18, 100 17.149, 200 14.543, 300 13.286, **350 12.829** mHa (continuous) | ~76 min |
| 4 table | `scripts/dfthcsos_compact_table.py state_s350.npz --brot 10 --tree official --profile thorough` | error_1 5.129, error_2 **19.677** mHa, Lambda 471.354, E_gap 4.1156 | ~7.5 min |
| 5 generate | `tasks/dfthcsos/generate.py --loader unary --factorization table.npz --brot 10 --batch-size auto --ancillas auto --gauge global` | J 11 / anc 6 / K 7, T 37,942, Q 804, score 1,816,668,149.27 (3 salts) | ~5 min |

How the verified run was actually made: step 1 by a research prototype of
`vqcc.dfthcsos_fit.compress` (same algorithm, loss and truncation, bit for bit; its L-BFGS
memory was most likely 30, since the prototype file was edited to 50 after the seed was written,
and memory 30 reproduces err2 to 0.001 mHa); steps 2 and 3 by
`vqcc.dfthcsos_compact` at the dfth5 research code, whose fit path is the one in this branch (the
only later changes are in pruning and address ordering, which this run does not use). Step 2 was
started with `--lbfgs-iters 20000` and stopped after the init; `init.npz` was copied to
`state.npz`, which the script does with `--lbfgs-iters 0`. Step 3 ran as a 4000-step job, and
its step-350 checkpoint (written every 10 steps, Woff carried over from the init) was quantized.
`--keep-woff` makes a 350-step run save exactly that checkpoint. Steps 4 and 5 ran with this
branch's code.

### Reproducing: what is and is not bit-exact

* **Steps 4 and 5 are bit-exact from the checkpoint.** Re-quantizing the verified run's
  step-350 checkpoint at this branch's head gives a byte-identical table (`words`, `tree_edges`,
  `W`, `H2_I`), and `generate.py` on it reproduces `submission_sha256` fa19ec77... (3 salts PASS,
  MS-A2, 6 threads). The BLAS threads are pinned by the pipeline script (`THREADS`); `generate.py`
  pins them itself only on the `--c-truncate` path.
* **Steps 2 and 3 are bit-exact from the seed.** Starting from the verified run's own seed file,
  the merge init at this head is identical (`U`, `w`, `Woff` equal, w-only 758.4019 mHa), and LM
  step 10 gives 33.1818 mHa, as in the original log.
* **Step 1 is not bit-exact.** The loss, gradient and C truncation equal the prototype's
  bit for bit, but 1500 L-BFGS iterations magnify last-bit differences (BLAS threads and build,
  machine). A re-run gives seed err2 16.166 mHa instead of 16.165. The merge clusters then change,
  and the fit follows a different trajectory. So a reviewer will not get hash fa19ec77...
  from scratch: that hash belongs to the specific verified run. The run is reproducible from its
  checkpoint (above), not from the data alone.
* **But a fresh run lands feasible**, and two fresh end-to-end runs of the script both passed the
  official verifier (MS-A2, 6 threads, `official_full: true`, 3 salts):

| seed (step 1) | LM 350 err2 | table error_1 / error_2 | lambda_eff | score | ratio | `submission_sha256` |
| --- | --- | --- | --- | --- | --- | --- |
| verified run, 16.165 | 12.829 | 5.129 / 19.677 | 59.552 | 1,816,668,149.27 | **1.8471x** | fa19ec77... |
| script as committed (memory 30), 16.166 | 13.233 | 5.438 / 19.042 | 56.437 | 1,721,619,193.64 | 1.9491x | b1328c81... |
| memory 50, 16.138 | 12.944 | 5.037 / 19.625 | 62.295 | 1,900,343,898.32 | 1.7658x | 21247801... |

  Every run has J 11 / 6 ancillas / K 7, T 37,942, Q 804, so only lambda_eff (Lambda after the
  gauge) moves. The score varies by about +-6% with the seed's last bits, and error_2 stayed
  0.3-1.0 mHa under the limit. The headline stays at the verified 1.8471x run. The 1.9491x
  from the committed script is an equally official local result that a later round can adopt.
  Measured wall times of the fresh runs (machine shared, load ~35 on 32 cores): seed 17-25 min,
  merge 7 min, LM 85-90 min, table 8-9 min, generate 4-8 min; about 2 h in total.

### Previous headline: 1.4588x (PR #47, round 4)

```
python tasks/dfthcsos/generate.py --loader unary --words codex --brot 10 --c-truncate 30 \
    --batch-size auto --ancillas auto        # --gauge global --gauge-starts 20 are the defaults
```

Round 4: same command, words and factorization as PR #46, two changes. (1) The loader
(`vqcc/dfthcsos_qrom.py`): one shared ladder for leaf pairs at any budget, extend / shrink holder
transitions into idle ancillas, and a planner that prices every kept set with both
XOR-difference starts; at 6 ancillas the per-file model drops from 4,039 to **3,963 Toffolis**
(the 11-ancilla floor), plan kept [3, 5, 7, 9, 10, 11], diff 1..11. (2) A global per-group
orthogonal `C x C` column gauge of `W`/`H2_I` (`vqcc/dfthcsos_gauge.py`, `--gauge {global,off}`,
`--gauge-starts 20`; technique credit below): 20 starts per group, accepted, Lambda_h2
285.63 -> 276.65. The gauge leaves the angle words, error_1, error_2 and E_gap unchanged and only
lowers Lambda.

Official verifier on MS-A2 (`official_full: true`, salts `""`, `noetl-s1`, `noetl-s2` all PASS):
shape (R,B,C) 65 x 60 x 30, J 11, 6 ancillas, K 7, brot 10, 128 angle qubits (12 + 110 + 6);
error_1 5.00 mHa, error_2 19.53 mHa, E_gap 4.0551 (unchanged), Lambda 289.6334 (was 298.6164),
lambda_eff 48.2965 (was 49.0449); T_total 64,276 = 2 * 7 * 3,963 + 8,794 at every salt (was
65,340.009), Q_total 741; **score 2,300,290,111.36 = 1.4588x** the reference 3,355,599,588.3155
(was 2,374,605,821.22 = 1.4131x, PR #46). `submission_sha256`
5fa348c7b71aa84c2df1c7dd612ac8abdf9ec995e85374aab086cb8cd6bbcc48. Test suite (MS-A2, at
`2db020e`): 370 OK (1 skipped).

Which hash is which: `submission_sha256` covers the submitted files (circuits and
`submission.npz`, so the post-gauge `W`/`H2_I`). The report's `factorization_sha256` and
`words_table.weights_sha256` hash the **input** table, before the gauge; with the gauge accepted
they do not describe the submitted arrays. The report keys `submitted_factorization_sha256`
(`W`, `H2_I` float32) and `submitted_weights_sha256` (`W`, `H2_I` float32 + `tree_edges` int64)
hash the arrays actually submitted (equal to the input hashes when the gauge is off or not
accepted); `hash_scope` in the report spells this out. Their values for this headline are to be
recorded from the next official run (the run above predates these keys).

The gauge is accepted only if lambda_eff drops, error_1/error_2 move by at most 1e-6 Ha and
E_gap stays within 1e-5 relative of the pre-gauge value (this run: 4.055117010 -> 4.055116862),
besides all limits; otherwise the table is submitted unchanged and the report says why.

### Previous headline: 1.4131x (PR #46)

```
python tasks/dfthcsos/generate.py --loader unary --words codex --brot 10 --c-truncate 30 \
    --batch-size auto --ancillas auto
```

Same command, same words and factorization as the round-2 headline (PR #43, below); only the
ANGLE loader changed (`vqcc/dfthcsos_qrom.py`, see Design: holder-free leaf level, Gray-code
holder transitions, XOR-difference splits, planner search over the XOR-difference levels). The
cheaper low-ancilla loader makes `--batch-size auto --ancillas auto` pick **J 11 with an ancilla
budget of 6** at brot 10 (`12 + 11*10 + 6 = 128` angle qubits), so K drops from 8 to 7 circuits.

Official verifier on MS-A2 (`official_full: true`, 3 salts PASS): shape (R,B,C) 65 x 60 x 30,
J 11, ancilla budget 6, K 7, 128 angle qubits (12 + 110 + 6), kept levels [5, 7, 8, 9, 10, 11],
XOR-difference levels 1..11, model 4,039 Toffolis per circuit (was J 10 / 11 ancillas / K 8 /
3,974); error_1 5.00 mHa, error_2 19.53 mHa (19.5332), Lambda 298.6164, E_gap 4.0551,
lambda_eff 49.0449 (unchanged); T_total 65,340.009 (worst salt; per salt 65,339.983 /
65,340.009 / 65,339.998) and Q_total 741 (were 72,378 and 731); **score 2,374,605,821.22 = 1.4131x**
the reference 3,355,599,588.3155 (was 2,594,884,811.17 = 1.2932x). `submission_sha256`
c1166b8161189b4e8a80f509c2f631f16bbaca9425ced1c6b41a1e7678f6eecc. Test suite (MS-A2): 298 OK
(1 skipped).

Determinism: the words are those of PR #43 (same pipeline, same BLAS thread pinning, see below);
the loader and planner are deterministic, so the notes of the previous headline apply unchanged.

### Previous headline: 1.2932x (PR #43)

The same command, run with the PR #43 loader (its auto planner then picked J 10 / 11 ancillas /
K 8):

```
python tasks/dfthcsos/generate.py --loader unary --words codex --brot 10 --c-truncate 30 \
    --batch-size auto --ancillas auto
```

Pipeline (`--c-truncate C`, `vqcc/dfthcsos_fit.py:c_truncate_table`): the #40 table
(`build_table(data_dir, 10, "balanced")`, 1.1994x below) is decoded to its two-body vectors (fixed,
already on the 10-bit grid); the per-group weights `w[r]` (`B x C`) are SVD-truncated from C=60 to
C=30 (`truncate_c`, offsets rotated with the same orthogonal matrix); only the weights are refitted
with the vectors fixed (L-BFGS, `--c-refit-iters 600`, continuous err2 22.80 -> 19.54 mHa); the
result goes through `build_table(data_dir, 10, "thorough", factorization={U, w, Woff})`; the
circuits are then built as before. Fails closed (bad C, a refit that does not decrease the loss, an
infeasible table). `--save-table PATH` (under `submissions/` or outside the repo) saves the final
table in the `--words-npz` layout after all salts pass. The report records `c_truncate`
(C, refit iterations, continuous err2 before/after, shapes), the shape and the table metrics.

Official verifier on MS-A2 (`official_full: true`, 3 salts PASS): shape (R,B,C) 65 x 60 x 30, J 10,
ancilla 11, K 8; error_1 5.00 mHa, error_2 19.53 mHa (continuous refit 19.536); Lambda 298.6164,
E_gap 4.0551, lambda_eff 49.0449; T 72,378, Q 731; **score 2,594,884,811.17 = 1.2932x** the
reference (was 1.1994x). `submission_sha256`
57f743d2cd3287c70178c8f7b39f436351a26039c3e26ea27961f546453c55cf, `words_sha256`
096779276c70c40b889bac7864804cc6171f11d28a5e56ec2e1e43bf9d405982, `weights_sha256`
d9c7d33583a9d8af93c634fc9d1516d9ccd31c37331dc8401840ddbb7316c3d7.

Determinism: the w-only refit is bitwise reproducible at a fixed BLAS thread count but its last
bits (and so the words) change with the count: 12 threads gave 2,595,300,068.36 (1.2930x, Lambda
298.690 in the reviewer's run), 1 thread the 1.2932x above. `generate.py` therefore pins
`OMP/OPENBLAS/MKL/VECLIB_MAXIMUM/BLIS_NUM_THREADS=1` before numpy is imported (argparse has
`allow_abbrev=False`, so a prefix of `--c-truncate` is rejected, not run unpinned). The result is
deterministic on the same machine and BLAS build with the thread count pinned to 1; other CPUs or
BLAS builds are not covered. The caller's values are restored afterwards, which only affects child
processes such as the verifier. The table is built in about 20 minutes. Two full runs (a standalone pipeline run with
`OMP_NUM_THREADS=1` and `generate.py` launched with `OMP_NUM_THREADS=12`) gave identical words,
weights and err2 (19.53601509 mHa).

Why C helps: for each group `r` the `[w_r ; w_B,r]` columns have an orthogonal `C x C` gauge
freedom that leaves error_1, error_2 and E_gap unchanged; an SVD puts the energy in the leading
directions so the weakest 30 can be cut. The official heuristic T falls 13,157 -> 8,794 and
Q 734 -> 731.

### Previous headline: 1.1994x (PR #40)

```
python tasks/dfthcsos/generate.py --loader unary --words codex --profile balanced --brot 10 \
    --batch-size auto --ancillas auto
```

Design: our own unary-iteration QROM loader with phase-polynomial fixes (`vqcc/dfthcsos_qrom.py`)
plus the error-aware angle-word quantizer and weight refit (`vqcc/dfthcsos_words.py`,
`build_table(data_dir, brot, profile)`), **written by Codex**. Official verifier on MS-A2
(`official_full: true`, salts `""`, `noetl-s1`, `noetl-s2`, 254,464 shots each, all PASS): J 10,
ancilla budget 11, K 8 circuits, 123 angle qubits; T_total 76,741, Q_total 734; error_1 7.11 mHa,
error_2 19.37 mHa (limit 20); Lambda 308.5176, E_gap 4.0244, lambda_eff 49.6689; **score
2,797,746,585.77 = 1.19939x** the reference 3,355,599,588.3155. Build plus 3 verifies take about
3.5 minutes.

Measured hashes of the headline run (MS-A2, official, 3 salts, run twice, identical):
`submission_sha256` 033611ddab7d2cb7eccec20b4f71c45741e51966e83e3779f194688c41249423,
`words_sha256` 13495fe39d64b957201b969ac38bb27c3cd1495be2a7528ef4feef71bdaa38ea,
`weights_sha256` 49e8f59e8f3fe58e7dbb8e5e202b51377488fe3655b700e74f22b53d724ebb80.
Test suite at the final head (MS-A2): 251 tests OK (1 skipped).

Margin note: the round-2 headline above (`--c-truncate 30`) has error_2 19.53 mHa, 0.47 mHa under
the 20 mHa limit. For the earlier PR #40 result (this section, brot 10) error_2 was 0.63 mHa under
the limit. The quantizer is
deterministic and the number above was verified by the official verifier; it is not a
tolerance-sensitive result, but any change to the quantizer or its profile must be re-verified.

Quantizer sweep (`--profile balanced`, `scripts/dfthcsos_words_sweep.py`):

| brot | error_2 (mHa) | lambda_eff | status |
| --- | --- | --- | --- |
| 8 | 51.1 | 50.049 | infeasible (> 20) |
| 9 | 27.3 | 49.924 | infeasible (> 20) |
| **10** | **19.37** | 49.669 | feasible, the headline |
| 11 | 17.47 | 49.234 | feasible |
| 12 | 16.65 | 49.216 | feasible |

Earlier steps: brot 10 J 10 via a pre-polish npz 1.1951x; baseline12 J 9 / 8 ancillas 1.0512x;
baseline12 J 8 1.0000x (the tables below).

## Compact factorizations: the end-to-end circuit path (any shape)

```
python scripts/dfthcsos_compact_table.py STATE.npz --brot 10 --out T.npz      # quantize + price
python scripts/dfthcsos_compact_table.py T.npz --price-only --brot 10 --gauge-starts 20 --out /dev/null
python scripts/dfthcsos_circuit_check.py T.npz --brot 10     # official simulator, any err2
python tasks/dfthcsos/generate.py --loader unary --factorization T.npz --brot 10 \
    --batch-size auto --ancillas auto --gauge global          # official verifier, 3 salts
```

`--factorization PATH` takes any `(R, B, C)`: `W`/`H2_I` (or research `w`/`Woff`), `tree_edges`,
and `words`/`angle_words`, or `U` to quantize with `build_table`. The selection width and the
address count follow the shape, the heuristic is the official `SpinFreeData_V1` at that shape,
and the planner is exact by default (`vqcc/dfthcsos_plan.table_exact`: every `J` from 1 to 75,
so small `J` / many files are included; the ancilla budget is `min(cap room, heuristic
temporary)` because those ancillas cost no qubits; every feasible `J` is priced by the exact
counting model, each in its best verifier-legal row order, before one is chosen; `--exact-top N`
turns this into a screened search that exact-prices only the best `N` estimates).
`--address-order optimize` (the default here) keeps the optimized row order below when the exact
model says it is cheaper. `--gauge global` gauges
any shape. The `--words` paths keep their old defaults (calibrated planner, given row order, gauge
only for codex), so the headline command is unchanged.

What the official verifier leaves free (`vqcc/dfthcsos_assign.py`, from `scoreinfra/circuits.py`
and `dfthc_math.py`): file `k` must load `batch[k-1] ^ batch[k]`, where a batch is `J` consecutive
angle columns. So the grouping and the `word_j` slots are set only by the column order, which is
the `tree_edges` order. Permuting the edges changes the decode (Givens rotations that share a
vertex do not commute), so it is not free after quantization. On a star tree, though, every order
is legal and the zero pattern is order-invariant, so `--tree star-assign` picks the order
(`order_slots`: greedy plus swaps on `sum_k |S_{k-1} u S_k|`) before quantizing. Bit order is
fixed (little endian). The address order is partly free and exactly invariant: one-body rows in
any order; atoms within a group (with `W[rho, b, :]`) and groups (with `W[rho]`, `H2_I[rho]`).

First compact result (official verifier on MS-A2, `official_full: true`, salts `""`,
`noetl-s1`, `noetl-s2` all PASS): a `(16, 129, 44)` LM fit (continuous err2 12.83 mHa) quantized
at brot 10 by `scripts/dfthcsos_compact_table.py` (official tree, thorough), then
`generate.py --factorization T.npz --brot 10 --batch-size auto --ancillas auto --gauge global`.
L = 2140 addresses (12 selection bits), J 11, 6 ancillas, K 7, 128 angle qubits, dense loaders
of 2,127 Toffolis each. error_1 5.13 mHa, error_2 19.68 mHa, E_gap 4.1156, gauge Lambda_h2
458.29 -> 419.85 (accepted), Lambda 432.92, lambda_eff 59.552. T_total 37,942 = 2 * 7 * 2,127 +
8,164, Q_total 804 = 197 + 607. **Score 1,816,668,149.27 = 1.8471x** the reference
(`submission_sha256` fa19ec77a57b7899ec2425b76fac7a8b72d1330768b2835ea3b6d8c1c59d2d0f). The same
fit at brot 8 would give about 3.2x (Q 495: the heuristic temporary workspace halves at brot 8
for B >= 129), but `build_table`'s quantizer alone takes it to error_2 of about 58 mHa; the
brot-8 headline above gets 19.31 mHa with the penalized LM fit, LM progressive quantization and
the exact hard-grid polish.

## Baseline-word results (official verifier, MS-A2, `official_full: true`, salts `""`, `noetl-s1`, `noetl-s2`)

Local runs, not Kaggle scores. Words from the organisers' baseline factorization
(`--words baseline12`, their 12-bit table) or its plain nearest rounding (`--words nearest`);
only the circuits are ours.

| | reference (10 QROMs, J 8) | ours, J 8 | **ours, J 9** | ours, brot 13 J 8 (`nearest`) |
| --- | --- | --- | --- | --- |
| brot / J / K | 12 / 8 / 10 | 12 / 8 / 10 | **12 / 9 / 9** | 13 / 8 / 10 |
| angle qubits (12 selection + J*brot + ancillas) | 119 (11) | 119 (11) | **128 (8)** | 127 (11) |
| Toffolis per circuit (one pass) | 3,974 | 3,974 | **4,083.5** (mean, see below) | 3,974 |
| ANGLES T (both passes) | 79,480 | 79,480 | **73,503** | 79,480 |
| heuristic T (846 + 9,461 + Givens) | 13,757 | 13,757 | 13,757 | 14,057 |
| **T_total** | 93,237 | 93,237 | **87,260** | 93,537 |
| **Q_total** (90 + J*brot + 544) | 730 | 730 | **742** | 738 |
| Lambda / E_gap | 308.456 / 3.9655 | same | same | 308.447 / 3.9566 |
| error_1 / error_2 (mHa) | 3.19 / 18.64 | same | same | 1.59 / 16.80 |
| lambda_eff | 49.301369 | 49.301369 | 49.301369 | 49.246058 |
| **score** (worst of 3 salts) | 3,355,599,588.3 | 3,355,599,588.3 | **3,192,113,376.0** | 3,399,470,431.1 |
| **ratio** | 1.0 | 1.0000 | **1.0512** | 0.9871 |

* J 8 reproduces the reference exactly (same `lambda_eff`, T 93,237, Q 730, 3,974 Toffolis per
  circuit): our unary iteration is as cheap as the reference QROM when the ancillas are free, so
  that run isolates the circuits.
* **J 9 is the best J at brot 12.** `12 + 9*12 = 120` leaves 8 qubits under the 128 cap, and 8
  ancillas are what the budgeted loader needs (J 10 would need 132 qubits for the registers alone).
  K drops from 10 to 9. The per-circuit Toffoli count is a mean over shots (the conditioned
  `CCZ` of the dropped levels fires on half of them), so the verifier's T differs slightly per
  salt (87,259.99 / 87,260.04 / 87,260.04); the score above is the worst salt.
* brot 13 (`nearest`) is worse than brot 12: `lambda_eff` is 0.11 % lower but brot 13 forces
  J 8 (`12 + 9*13 = 129 > 128`) and raises the heuristic term (+300 Toffolis).
* The ancilla column is `angles_temporary_qubits` in the verifier JSON; `Q_total` only charges
  `max(544, angles_temp)`, so the ancillas matter through the 128 cap alone.

## Linear shared-pool ANGLE loader (`--loader linear`, the default since cpl8)

**The default and the headline (5.5882x).** `--loader unary` (opt-out) is the loader of the
5.0008x headline above and its output is unchanged byte for byte (below). `--loader linear`
swaps only the ANGLE_k circuits for the linear shared-pool AND loader of
`vqcc/dfthcsos_linloader.py` (design and de-risk: `docs/dfthcsos_cploader_spike.md`, cpl3/cpl5/cpl6).

* File `k` loads `delta_k = batch_k XOR batch_(k-1)` (`qrom.delta_tables`, as the unary loader).
  A pool of `K = 128 - n - J*brot` AND gates over random affine forms of the address bits and earlier pool gates is built
  once, each output bit is a XOR of products over the constant, address bits and pool (solved
  over GF(2)) plus a linear form; the pool is cleared with `HMR` + a conditioned `CZ`.
  Width is exactly `n + J*brot + K` (128 here); Toffolis per pass = non-degenerate ANDs.
* Built on the **final** words: after the global column gauge (which does not touch the words)
  and after the address order decision, on exactly the rows written to `submission.npz`.
* `--batch-size auto` builds every candidate `J in {4, 5}` x address order (given, and the
  `vqcc/dfthcsos_assign.py` order under `--address-order optimize`; skipped when it gives the same
  rows) and keeps the lowest **measured** `T*Q` (`T = heuristic + 2 x pass`, `Q = persistent +
  J*brot + max(temporary, pool)`); an explicit `--batch-size J` builds only that `J`.
  `--ancillas` other than `auto` is refused (the pool takes every free qubit). The linear path
  needs the official heuristic (`costs_prepare.py` for a non-baseline shape) even with an
  explicit `--batch-size J`, to price the candidates; `--linloader-tries/-seed/-jobs` given
  with `--loader unary` are refused (even with their default values).
* Fail closed (both loaders): after the first salt passes the generator runs the official
  `recover_words_from_circuits` (1 shot per address) on the written circuits, compares the words with
  the final words it intends to write, logs `loaded words == final words`, and refuses (exit 1, nothing
  written) on any difference; the verifier alone only scores whatever clean words are loaded.
* Deterministic: file `k` is the best of `--linloader-tries` (16) constructions seeded
  `--linloader-seed + 1000*k` (0), each verified exactly on all rows; `--linloader-jobs` (default
  `min(cpu count, 12)`) only sets the worker processes and does not change the result. The report records the seeds, every
  candidate's `T`, `Q`, `T*Q`, the per-file Toffolis/ANDs and the chosen `J`/order
  (`linear_loader`, `loaders`, `address_order`).

Official verifier, MS-A2, frozen G94 table (`table_c36g94_b8.npz`, sha256 `e42d35ac...`, read
only), the headline flags (the default loader is linear; the control adds `--loader unary`), `official_full: true`:

| loader | J | files | pass | T | Q | lambda_eff | score | x ref | salts |
|---|---|---|---|---|---|---|---|---|---|
| unary (`--loader unary`, control) | 13 | 6 | 10,446 | 28,676 | 495 | 47.2721776 | 671,010,597.56 | 5.0008 | 3/3 PASS |
| **linear (default)** | **4** | 19 | **11,123** | **30,030** | **423** | 47.2721776 | **600,483,817.64** | **5.5882** | 3/3 PASS |

Same `submission.npz` file (sha256 `2055847...`) in both; the whole-submission hash `submission_sha256` (all files) differs, see below. Both runs give: error_1 12.935 mHa, error_2 19.940 mHa,
Lambda 286.988, E_gap 3.92007 at every salt (`""`, `noetl-s1`, `noetl-s2`). The linear family
scores +11.7 % over the default (geomean with invsqrt 11.0899 / dqi 12.8986: 9.2807 vs 8.9434; both computed with the pre-DQI-4 dqi 12.8986x; the dqi circuit is now DQI-4, 13.005361x).
Measured candidates: J=4 T*Q 12,702,690 (picked), J=5 12,761,048 (pass 10,912, Q 431); the
optimized order gives the given rows at both J. Per-file Toffolis at J=4:
524 538 539 553 566 580 566 580 607 607 607 607 607 606 608 607 607 607 607. Build time ~4 min
(12 jobs) on top of the gauge. The control (the same flags plus `--loader unary`, or `LOADER=unary` for `dfthcsos_c36_verify.sh`) reproduces the 817ad17 main build
file for file (same seven file sha256s; whole-submission `submission_sha256` `00515ed6...`; the linear run's is `c09ae29c...`). "Byte-identical" covers the seven submission files; the report json gains `params.loader` and `linear_loader`.

```
python tasks/dfthcsos/generate.py --factorization TABLE.npz --brot 8 --batch-size auto \
    --ancillas auto --gauge global            # linear loader, jobs auto
# the 5.0008x build: add --loader unary
```

## Design (`vqcc/dfthcsos_qrom.py`, written from scratch)

`ANGLE_k : |a>|z> -> |a>|z XOR delta[k, a]>` is a table lookup XOR-ed into `J` registers. The
loader walks the binary tree of the 12 selection bits (most significant first):

* a node's control is the AND of its prefix literals; **materialised** nodes (kept levels) hold it
  in one ancilla. A child whose parent is a single qubit is built with the sibling trick: one
  Toffoli computes `parent AND NOT bit`, `CNOT(parent, x)` turns it into `parent AND bit`, and
  `HMR` plus a `CZ` conditioned on the outcome uncomputes it. This is `L - 2 = 3,974` Toffolis for
  the 3,976 addresses.
* the data bits are written into the word registers by `X` / `CNOT` / `CCX` (a CNOT fan-out from
  a node's control, or one `CCX` on one target bit CNOT-conjugated onto the other set bits);
  the selection register is only used as controls (X-conjugated around single gates) and is
  never measured.
* **Ancilla budget.** Dropping a level (not holding its AND) saves one ancilla; its nodes are then
  built by an AND ladder from the nearest kept ancestor (intermediates cleared at once by `HMR` +
  `CZ`), and cleared by `HMR` plus a *conditioned* multi-controlled `Z` (`c - 2` Toffoli-like gates
  on the half of the shots whose outcome is 1). Dropping is cheap near the root (few nodes) and
  expensive near the leaves; `plan_loader` picks the kept set within a budget (greedy, equal to
  the exhaustive optimum on the real tables at 8 and 7 ancillas).
* **Deferred phase fixes.** The fix for a node built from selection bits only is a function of the
  (unchanged) selection register, so all of them are merged into one GF(2) polynomial applied at
  the end: the classical XOR of the contributing `HMR` outcomes is free, each monomial of degree
  `d` costs `d - 2` Toffoli-like gates on half the shots. With 8 ancillas this took 4,120 to
  4,083.5 Toffolis per circuit.
* **Holder-free leaf level** (round 3). Two constant halves `a`, `b` under a control are loaded
  as `a` under the control and `a XOR b` under `control AND b`; a fan-out under two or more
  conjuncts is one `CCX` on one target bit, CNOT-conjugated onto every set bit. With a
  single-qubit parent that is one Toffoli per pair, like the sibling trick, but needs no ancilla,
  so only levels `2 .. n-1` are holder candidates.
* **Gray-code holder transitions** (round 3). A holder is not cleared when its subtree is done:
  the next node at the same level is reached by `x ^= AND(old) XOR AND(new)` when that is a single
  AND (one literal flipped, added or removed), via one `CCX`, instead of a clear plus a fresh
  ladder. Children are walked in reflected Gray-code order so consecutive nodes differ in one
  literal; the holder is cleared once at the end of its run.
* **XOR-difference splits** (round 3). At the split levels in `diff` the left half is loaded under
  the parent's control unchanged and `left XOR right` under `control AND b`: one literal fewer on
  the left, so the dropped region's nodes carry fewer conjuncts (cheaper ladders and transitions).
  The deferred phase polynomial also picks each selection bit's polarity greedily.
* **Planner search** (round 3). `plan_loader` runs a fit-constrained local search over the kept
  set (add / drop / swap from several seeds), then starts from the better of the default `diff`
  set (the non-kept levels) and "every level" and toggles one level at a time. The PR #46
  headline's plan: kept [5, 7, 8, 9, 10, 11], diff 1..11, 4,039 Toffolis per circuit at 6 ancillas.
* **Pruning.** Addresses `>= L` are don't-cares (a node whose right half is out of range ignores
  its split bit); an all-zero subtree emits nothing; a subtree with equal rows fans out from its
  own control; two equal halves ignore the split bit. Random 12-bit angle deltas hit none of
  these, so they are for correctness at the edges (and for tiny tables), not a saving here.

Measured model (Toffolis per ANGLE file, 3,976 random 10-bit rows, 12 selection bits, J 10 and
J 11 identical; `TOFFOLI_BY_ANCILLA` in `vqcc/dfthcsos_plan.py`), before -> after the round-3
loader: ancillas 11: 3,974 -> 3,963; 10: 3,984.5 -> 3,963; 9: 4,011 -> 3,964.5; 8: 4,083.5 ->
3,971.5; 7: 4,270 -> 3,994; **6: 4,704 -> 4,039**; 5: 5,820 -> 4,193.5; fewer than 5 is
infeasible with this scheme. (The 1.0512x / 1.1994x / 1.2932x runs used the "before" loader.)

Round 4 (extend / shrink holder transitions: a lingering holder moves to a node with one
literal more by `AND(holder, l)` into an idle ancilla, one Toffoli, and to a node with one
literal fewer by a fresh AND plus a free `CZ` clear of the old holder; the planner prices every
kept set with both XOR-difference starts and seeds holders at every second / third level):
ancillas 6 .. 11: 3,963 (6: **4,039 -> 3,963**, plan kept [3, 5, 7, 9, 10, 11]); 5: 4,193.5 ->
3,965.5; 4 (new): 4,017; fewer than 4 is infeasible. The official run of the 1.4588x headline
confirms 3,963 Toffolis per file at 6 ancillas.

`vqcc/dfthcsos_baseline_words.py` provides the words (`get_words(data_dir, brot, method)`),
`vqcc/dfthcsos_submission.py` writes the directory and computes the verifier's
`submission_sha256` (cross-checked against the verifier's JSON before anything is written).

## Credits (C reduction)

The per-group orthogonal column gauge of `[w_r ; w_B,r]` was published by manwithacat / James
Barlow, who credits Alex Chilton and haideptry; group dropping with a refit after each drop is
Ahmed Berat Ozer's technique; the arbitrary-shape quantizer (`build_table(factorization=...)`) is
Codex's. The SVD truncation, the w-only refit, the packed loss and the pipeline are our own code.
The compact headline also uses two published ideas, in our own implementation: merging groups
so that B >= 129, which is Michael Rustad's observation (it halves the inner-QROAM temporary
register at brot 8; at brot 10 it only sets the shape), and progressive quantization with a refit
of the remaining continuous variables after each freeze stage (Ahmed Berat Ozer). The merge
init, the Levenberg-Marquardt fit (`vqcc/dfthcsos_compact.py`) and the pipeline script are ours.

## Originality and data provenance

The loader, planner, deferred-phase scheme and generator are our own code. The reference
`example_submission/angle_k_reference_circuit.py` was skimmed for kickmix API idioms only (its
structure is the textbook Qualtran QROM; ours differs: kept-level budget, ladder materialisation,
deferred phase polynomial, don't-care pruning) and `portfolio/` and public competitor circuits
were not read. The organisers' baseline factorization
(`<data>/sample_submission/dfthcsos/submission.npz`: `U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`,
`tree_edges`, and its 12-bit `angle_words` for `baseline12`) is the starting point the organisers
provide and is read at run time from `--data-dir`. The competition data is license-restricted:
nothing from it (angle words, weights, tables derived from them) is stored in the repository, and
the generated `.kmb`/`.npz` go to the git-ignored `submissions/`. `--words nearest` rounds the
baseline's exact vectors (plain nearest, no error-aware rounding or weight refit); the
error-aware quantizer is the separate `vqcc/dfthcsos_words.py` (`--words codex`, credit: Codex).
Its tables are derived at run time from the data in `--data-dir` and never stored in the repo.

## Physical validity

Measurements are only measurement-based uncomputation: `HMR` of ancillas that hold an AND, whose
outcomes feed `CZ`/`CCZ`/`Z`/`NEG` conditioned phase fix-ups (and classical XORs of those bits).
The selection register, which holds the address, is never measured; the word registers are touched
only by the `X` / `CNOT` / `CCX` gates that XOR the data into them (computational-basis
permutations) and are never measured. No `Z_POW`. Every ancilla is returned to `|0>` by `HMR` (which resets). The
verifier checks every address at 64 shots for phase, selection, workspace and padding.

## Reproduce

```
# on a Linux x86-64 CPython 3.13 host with <data>/kickmix first on PYTHONPATH (MS-A2 / AMD box)
python tasks/dfthcsos/generate.py --loader unary --words baseline12 --brot 12 --batch-size 9
python tasks/dfthcsos/generate.py --loader unary --words baseline12 --brot 12 --batch-size 8
python tasks/dfthcsos/generate.py --loader unary --words nearest --brot 13 --batch-size 8
```

Word tables and auto parameters:

```
# recommended (headline): error-aware table from vqcc/dfthcsos_words.py, fails closed;
# --profile is fast | balanced | thorough (default balanced, anything else is refused)
python tasks/dfthcsos/generate.py --loader unary --words codex --profile balanced --brot 10 \
    --batch-size auto --ancillas auto
# 1.4588x (PR #47 headline, round 4; 1.4131x in PR #46, 1.2932x with the PR #43 loader): C-truncated
# factorization; --save-table keeps the final table; --gauge global (default, --gauge-starts 20)
# rotates W/H2_I per group to lower Lambda (words and errors unchanged), --gauge off skips it
python tasks/dfthcsos/generate.py --loader unary --words codex --brot 10 --c-truncate 30 \
    --batch-size auto --ancillas auto
# a prebuilt table npz kept outside the repo (keys words, tree_edges, W, H2_I, brot; brot must match;
# Codex's save_candidate layout works too: `angle_words` is an alias of `words`, extra keys U,
# H1_I, Hsym_lower are ignored, and both present but different is refused)
python tasks/dfthcsos/generate.py --loader unary --words-npz ~/scratch/vqcc-runs/dfthcsos/words/b11.npz \
    --brot 11 --batch-size auto --ancillas auto
```

`--batch-size auto` / `--ancillas auto` minimise the predicted `T_total * Q_total` over `(J, ancilla
budget)` with the measured Toffoli-vs-ancilla table above (`vqcc/dfthcsos_plan.py`; respects
`12 + J*brot + anc <= 128`) and print the predicted table; explicit integers still work. It picks
J 9 / 6 ancillas at brot 12, J 10 / 6 at brot 11, **J 11 / 6 at brot 10**, J 11 / 6 at brot 9
(round 4 loader, `tests/test_dfthcsos_plan.py`; the round-3 loader gave J 9 / 8, J 10 / 6,
J 11 / 6, J 11 / 10; before it: J 9 / 11, J 10 / 11 and J 11 / 11 at brot 11, 10, 9). The
words come back as decoded `U` (`(R, B, 76)` float32), with `W`, `H2_I`, `tree_edges` from the table
and `H1_I`, `Hsym_lower` from the baseline; the JSON report records `words_table` (`words_sha256`,
input-table `weights_sha256`, metrics), `submitted_factorization_sha256` /
`submitted_weights_sha256` (post-gauge) and `auto_prediction`; `params.words` is `baseline12`, `nearest`,
`codex` or `words-npz` (the actual source).

`--salts` defaults to `"",noetl-s1,noetl-s2`; a reduced run (`--shots-per-address`), installed
kickmix, fixture data or unpinned verifier files make the output a `*.dev` directory with
`official_full: false`. The pinned sha256s are the dfthcsos `verify.py`, `dfthcsos/__init__.py`,
`scoreinfra/*.py` and `kickmix.so` of the competition data of 2026-10-22.

## GPU fitting (optional)

`vqcc/dfthcsos_gpu.py` is a PyTorch port of the continuous fit (the compact fitter's
Levenberg-Marquardt, Adam and L-BFGS loops; the loss of `FitModel.fg`). It is optional: torch is
not in `requirements-baseline.txt` and nothing else imports the module. Install it from
`requirements-gpu.txt` (CUDA 13.0 wheel index, see the file). `tests/test_dfthcsos_gpu.py` skips
without torch, and its CUDA parity tests skip without a GPU. With torch it checks `lm_fit_gpu`
(fp64 CG, torch CPU and CUDA), `adam_fit_gpu` and `lbfgs_fit_gpu` against the numpy `lm_fit`,
`adam_fit` and `lbfgs_fit` of `vqcc.dfthcsos_compact` on a small synthetic problem, with and
without a `mask`.

* Loss, gradient and every LM accept/reject test run in float64, using the Gram trick
  (`f = |G|^2 - 2 <Xp Mp, Xp> + |M|^2`, `G = Xp Xp^T`). Never compute the loss in float32,
  because the two large terms cancel. `GPUModel.fg(x)` takes and returns numpy in the
  `FitModel.fg` layout, so it can be dropped into SciPy L-BFGS-B.
* `lm_fit_gpu` uses the same damping schedule, Jacobi preconditioner, tangent steps and
  checkpoint keys as the CPU `lm_fit` (`U, w, Woff, err2, history, lm_lam, lm_step, lm_U,
  lm_w`), so a CPU checkpoint resumes on the GPU and vice versa. A component mask (`True` =
  free: the `mask` key that `python -m vqcc.dfthcsos_compact --prune-rounds` and every masked
  CPU/GPU checkpoint save, or the `lm_mask` of an LM state; `vqcc.dfthcsos_lmstate.state_mask`,
  the two must agree) is read from `--init` with or without `--resume`, keeps those components
  at zero in all three methods and is written back into every checkpoint (`mask`; LM
  checkpoints also as `lm_mask`; `--drop-mask` discards it). The CPU `python -m
  vqcc.dfthcsos_compact --init resume` reads it the same way before its Adam/LM/L-BFGS phases
  and pruning rounds, so masked checkpoints round-trip through both CLIs.
  `--cg-dtype fp32` runs only the Gauss-Newton product inside CG in float32; the CG vectors
  stay float64.
  `--lambda-penalty mu` adds the smooth Lambda proxy `mu/4 sum_rc (sum_b sqrt(w^2+eps))^2`.

```
# Spark / any CUDA host; the target is read from --data-dir, keep --out outside the repo
python scripts/dfthcsos_gpu_fit.py --init <run>/init.npz --shape 16,129,44 --method lm \
    --steps 350 --lm-cg 66 --cg-dtype fp32 --out <runs>/m16_gpu
python scripts/dfthcsos_gpu_fit.py --init <runs>/m16_gpu/state.npz --resume --method lm \
    --steps 100 --lm-cg 66 --cg-dtype fp32 --out <runs>/m16_gpu   # exact LM continuation
    # (lm_* keys; repeat --lm-cg and --cg-dtype: the CG budget is validated, the dtype changes
    # the trajectory)
python scripts/dfthcsos_gpu_bench.py --init <run>/init.npz --steps 20 --out bench.json
```

Measured on the NVIDIA GB10 (DGX Spark, torch 2.14.1+cu130) at shape (16,129,44), starting
from the merge init (err2 758.40 mHa), with 60 CG iterations per LM step:

| | fg (loss + gradient) | LM step | err2 at step 10 (CPU 33.1818) | err2 at step 20 (CPU 26.5064) |
|---|---|---|---|---|
| CPU numpy (MS-A2, 6 threads) | 0.57 s | ~11.6 s | 33.1818 | 26.5064 |
| CPU numpy (the Spark's own Arm CPU) | 0.41 s | ~5 s | | |
| GPU, fp64 CG | 0.055 s (parity 1e-13) | 2.24 s | 33.1699 (-0.04%) | 26.4948 (-0.04%) |
| GPU, fp32 CG | | 0.36 s | 34.30 (+3.4%) | 27.32 (+3.1%) |
| GPU, fp32 CG, 66 iterations | | 0.38 s | 32.8260 (-1.07%) | 26.2044 (-1.14%) |

The fp32 CG is about 6x faster per step than fp64, but each step gains a little less. The
cause is the float32 matmul accumulation error (about 3e-7 relative in `H p`), which blurs the
small-eigenvalue directions that the nearly undamped late steps rely on. The gap is about 3% in
err2 at any CG count (55, 60, 65 and 80 were measured), so it is not a different random path.
Running the residual in float64, the jvp/vjp in float64 or hi/lo-split fp32 operands did not
close it. Use about 10% more CG iterations in fp32 instead: that matches the fp64 trajectory
and is still about 5x faster than fp64. Two CPU runs of the same LM also differ by up to 0.8% in
the early steps (MS-A2 vs the Spark's CPU), so bitwise identity is not expected. A CPU `lm_fit`
checkpoint resumes on the GPU and a GPU checkpoint resumes on the CPU (checked both ways).

## Next ideas

* **Group dropping hurts** at the current shape: dropping 1 group raises the no-refit err2 from
  16.17 to 28.6 mHa; dropping 2 groups plus a 1000-iteration refit reaches 18.6 mHa, which is not
  enough room to pay for the lost quality elsewhere.
* **Smaller R*B is the big lever** but needs a much better continuous factorization first.
* **brot 8 with B >= 129** (merging groups) halves the inner-QROAM temporary register (Michael
  Rustad's observation). Done: the headline 4.7037x (GPU fit "13_Lm5_pol" at R=13: a penalised
  LM fit, a branch phase at mu 6e-6 from its mu 5e-7 phase end, LM row quantization (grid
  error_2 20.34 mHa, infeasible alone), then the hard-grid polish with GPU weight refits, error_2
  18.93 mHa; the R=14 14_Lm5 4.4257x, PR #60, R=14 b6 4.4181x, the R=16 Lm5 3.9490x, PR #58,
  and q2 3.8312x, PR #56, are its predecessors) and the
  CPU-reproducible 3.4215x (quantization-aware LM quantization plus the exact hard-grid polish;
  `build_table`'s quantizer alone gave about 58 mHa). Left: 13_Lm5_pol keeps 1.07 mHa of error_2
  margin (14_Lm5 0.89), so R=13 has little room for a stronger penalty; R=12 needs a lower b8
  quantization noise (22.3 mHa penalised); (14,129,36) is infeasible (grid err2 20.89 mHa); the
  polish with a Lambda penalty in its refits (the R=13 polish ran at mu 0, +2.3% Lambda_h2) is
  untried on the GPU tables.
* Cheaper loaders for the same table (round 3 brought 6 ancillas from 4,704 to 4,039; the floor
  at 11 ancillas moved from 3,974 to 3,963).

* **brot 9** (J 11 or 12) needs error_2 < 20 mHa from the current 27.3 mHa: a stronger quantizer
  or refit (the `thorough` profile, a better search) is the lever.
* Done in round 4: the 6-ancilla loader at the 11-ancilla floor (4,039 -> 3,963), a
  4-ancilla loader (4,017) and the global column gauge (Lambda 298.62 -> 289.63): the 1.4588x
  headline.
* Done in round 3: **J 11 with 6 ancillas at brot 10** (`12 + 11*10 + 6 = 128`, K 7), the
  1.4131x headline.
* Lower `lambda_eff` with a better factorization / weight refit (the other factor).
