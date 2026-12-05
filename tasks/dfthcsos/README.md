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

## Headline result: 1.8471x the reference (compact factorization)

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
| 5 generate | `tasks/dfthcsos/generate.py --factorization table.npz --brot 10 --batch-size auto --ancillas auto --gauge global` | J 11 / anc 6 / K 7, T 37,942, Q 804, score 1,816,668,149.27 (3 salts) | ~5 min |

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
python tasks/dfthcsos/generate.py --words codex --brot 10 --c-truncate 30 \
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
python tasks/dfthcsos/generate.py --words codex --brot 10 --c-truncate 30 \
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
python tasks/dfthcsos/generate.py --words codex --brot 10 --c-truncate 30 \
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
python tasks/dfthcsos/generate.py --words codex --profile balanced --brot 10 \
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
python tasks/dfthcsos/generate.py --factorization T.npz --brot 10 \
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
for B >= 129), but it quantizes to error_2 of about 58 mHa.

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
python tasks/dfthcsos/generate.py --words baseline12 --brot 12 --batch-size 9
python tasks/dfthcsos/generate.py --words baseline12 --brot 12 --batch-size 8
python tasks/dfthcsos/generate.py --words nearest --brot 13 --batch-size 8
```

Word tables and auto parameters:

```
# recommended (headline): error-aware table from vqcc/dfthcsos_words.py, fails closed;
# --profile is fast | balanced | thorough (default balanced, anything else is refused)
python tasks/dfthcsos/generate.py --words codex --profile balanced --brot 10 \
    --batch-size auto --ancillas auto
# 1.4588x (PR #47 headline, round 4; 1.4131x in PR #46, 1.2932x with the PR #43 loader): C-truncated
# factorization; --save-table keeps the final table; --gauge global (default, --gauge-starts 20)
# rotates W/H2_I per group to lower Lambda (words and errors unchanged), --gauge off skips it
python tasks/dfthcsos/generate.py --words codex --brot 10 --c-truncate 30 \
    --batch-size auto --ancillas auto
# a prebuilt table npz kept outside the repo (keys words, tree_edges, W, H2_I, brot; brot must match;
# Codex's save_candidate layout works too: `angle_words` is an alias of `words`, extra keys U,
# H1_I, Hsym_lower are ignored, and both present but different is refused)
python tasks/dfthcsos/generate.py --words-npz ~/scratch/vqcc-runs/dfthcsos/words/b11.npz \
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
  lm_w`), so a CPU checkpoint resumes on the GPU and vice versa. A `mask` key (the pruned zero
  pattern that `python -m vqcc.dfthcsos_compact --prune-rounds` saves; `True` = free) is read
  from `--init` with or without `--resume`, keeps those components at zero in all three
  methods and is written back into every checkpoint (`--drop-mask` discards it).
  `--cg-dtype fp32` runs only the Gauss-Newton product inside CG in float32; the CG vectors
  stay float64.
  `--lambda-penalty mu` adds the smooth Lambda proxy `mu/4 sum_rc (sum_b sqrt(w^2+eps))^2`.

```
# Spark / any CUDA host; the target is read from --data-dir, keep --out outside the repo
python scripts/dfthcsos_gpu_fit.py --init <run>/init.npz --shape 16,129,44 --method lm \
    --steps 350 --lm-cg 66 --cg-dtype fp32 --out <runs>/m16_gpu
python scripts/dfthcsos_gpu_fit.py --init <runs>/m16_gpu/state.npz --resume --method lm \
    --steps 100 --out <runs>/m16_gpu          # exact LM continuation (lm_* keys)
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

### Shape sweep driver (`scripts/dfthcsos_gpu_sweep.py`)

One compact shape end to end, every LM call on the GPU, each stage resumable from the files in
`--out` (outside the repository: everything there is derived from competition data):

* `init`: merge-before-drop init of `--shape` from `--src` (`--max-size`, `--eig-per-dir`;
  `--init-noise`/`--seed` perturb the merged unit vectors for multistart), rank-C core weights,
  weight-only GPU LM.
* `fit`: GPU LM phases `--phases mu:max_steps,...` in chunks; a phase ends at `max_steps`, on an
  LM stall, or on a plateau (`--plateau WINDOW:REL`), but not before `--min-phase-steps` (err2
  rises for a while when a penalty `mu` starts). The plateau samples are checkpointed, so a
  resumed phase ends exactly where an uninterrupted one does. Then `--polish-steps` fp64-CG
  steps at the last `mu`.
* `lmq`: the LM progressive row quantizer at `--brot` with its LM routed to the GPU (frozen
  rows), then weight-only fp64 steps on the grid -> `grid_b<brot>.npz`.
* `polish`: hard-grid word descent of the LMQ grid with GPU weight refits ->
  `grid_b<brot>_pol.npz`.
* `table`: `scripts/dfthcsos_compact_table.py` (official `evaluate` + cost prediction) on each
  grid present. It needs the official verifier (`kickmix`, x86 only), so on the aarch64 Spark
  run this stage on MS-A2.

`lmq` and `polish` need research APIs that are not on main (`dfthcsos_compact.lm_quantize` and
`vqcc/dfthcsos_polish.py` from the b8 research branch). Run them in a research tree that has
them; on main the driver stops before doing any work and names the missing API.

### b8 recipe found by the GPU sweep

Run q1 (verified):

1. Shape (16,129,44), merge init from the C30 65-group seed.
2. GPU LM, fp32 CG, 5000 steps at mu 0: err2 7.58 mHa.
3. 3000 steps at mu 1e-7: err2 6.976 mHa, lam_h2 235.4.
4. LMQ at b8, aware 2, 40 x 20 GPU LM steps, mu 1e-7: grid err2 17.849 mHa.
5. Compact table, official `evaluate`: e1 11.214, e2 17.849 mHa, Lambda 353.06.
6. `generate.py --factorization ... --brot 8 --batch-size auto --ancillas auto --gauge global`:
   **official PASS** at 3 salts, `official_full`, score 910,784,205.32 = **3.6843x**,
   lambda_eff 51.6845, T 35,600, Q 495, gauged Lambda 328.42, E_gap 4.0924, J13 anc12 K6.

Run q2 (verified): q1 plus a third GPU LM phase at mu 5e-7.

1. Steps 1-3 of q1, then the mu 5e-7 phase; its checkpoint at step 2550 of that phase
   (err2 6.708 mHa, lam_h2 ~165) goes to LMQ.
2. LMQ at b8, aware 2, 40 x 20 GPU LM steps, mu 5e-7: grid err2 16.782 mHa, lam_h2 163.8.
3. Compact table, official `evaluate`: e1 11.620, e2 16.782 mHa, Lambda 310.19,
   lambda_eff 50.21 (predicted 3.7925x).
4. `generate.py --factorization ... --brot 8 --batch-size auto --ancillas auto --gauge global`:
   **official PASS** at 3 salts, `official_full`, score 875,851,148.57 = **3.8312x**,
   lambda_eff 49.7021, T 35,600, Q 495, gauged Lambda 303.99, E_gap 4.0907, J13 anc12 K6.

Each penalty step (mu 0 -> 1e-7 -> 5e-7) traded continuous headroom for Lambda: q0 (no
penalty) 3.29x, q1 3.68x, q2 3.83x.

Findings:

* **Small R is infeasible at b8.** Quantization noise adds in quadrature to the continuous fit
  error: about 18.6 mHa at R16, 22.5 at R12, 32 at R8. Rank floors:
  (8,*,40) 11.74, (8,*,44) 7.36, (6,*,60) 6.68, (10,*,44) 2.58,
  (16,*,44) 0.34 mHa.
* **Spend headroom on Lambda, not on hard-grid polish.** A better continuous fit is best used
  to raise the LCU penalty `mu` (lower Lambda). The hard-grid polish lowers err2 but not
  Lambda.
* Wall time: the GPU phases take about 0.55-0.9 s per step with 2-3 jobs sharing the GB10.

## Next ideas

* **Group dropping hurts** at the current shape: dropping 1 group raises the no-refit err2 from
  16.17 to 28.6 mHa; dropping 2 groups plus a 1000-iteration refit reaches 18.6 mHa, which is not
  enough room to pay for the lost quality elsewhere.
* **Smaller R*B is the big lever** but needs a much better continuous factorization first.
* **brot 8 with B >= 129** (merging groups) halves the inner-QROAM temporary register (Michael
  Rustad's observation). The (16,129,44) fit would score about 3.2x at brot 8 (Q 495), but it
  quantizes to error_2 of about 58 mHa: it needs quantization-aware fitting, not a longer
  continuous fit. brot 9 on the same fit gives error_2 32.2 mHa (1.89x if it were feasible).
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
