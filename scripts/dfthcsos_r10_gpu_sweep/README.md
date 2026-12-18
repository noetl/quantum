# dfthcsos R10 B129 C48-C52 GPU sweep

Original quantization-aware GPU sweep for sub-12-row THC tables (R 10, B 129, C 48-52).
Research scripts, not part of the default pipeline. No competition data is stored here.

- sub12.py: derives and fits arbitrary sub-12-row (R, B, C) tables: rank-group drop screen,
  column drop/pad, row pad, continuous LM refit, progressive word-mode b8 snapping, then the
  repo hard-grid polish (scripts/dfthcsos_grid_polish.py) and lambda refit
  (scripts/dfthcsos_lambda_refit.py) on CPU in a background queue. Reuses
  ../dfthcsos_r12_gpu_probe/r12fit.py (or any r12fit on PYTHONPATH). Imports without DATA, CUDA
  or competition files; paths are read lazily (SUB12_SRC defaults to this repo, SUB12_OUT to
  ~/scratch/dfth-r10-sweep). Failed or timed-out polish/refit children are logged and recorded
  as errors, never as passes.
- sweep_driver.py: bounded sweep. C48 from a column drop (C52 start) and from a column pad (C44
  start) compared by continuous floor; the better one is snapped with word240x6 and, if that
  lands <= 20.2 mHa, word320x6. C50 drop runs only if no C48 snap reaches <= 19.7 mHa. A longer
  C52 refit with word320x6 closes the sweep. Wall-time guards skip optional arms; every stage
  appends a row to OUT/results.jsonl. `--smoke` shrinks the schedule.

Layout expected under ~/scratch/dfth-r10-sweep/ (SUB12_OUT, which defaults to that path; pass
`--out` or export SUB12_OUT to use another directory, and keep the `cd` target and inputs path in
line): src/ (repo checkout), inputs/g94_copy.npz (R13 G94 table, sha256 checked against the frozen
value), inputs/R10C52s_cont.npz and inputs/R10C44_cont.npz (arrays U, w). DATA must point at the
task data directory. Child CLIs (polish, lambda refit) receive PYTHONPATH with SUB12_SRC / `--src`
(default: this repo checkout) prepended. Run with DATA exported:

    cd ~/scratch/dfth-r10-sweep && PYTHONPATH=$PWD/src nice -n 10 timeout 2h \
        python src/scripts/dfthcsos_r10_gpu_sweep/sweep_driver.py --smoke   # plumbing check
    # full run: same command without --smoke

`--smoke` writes to OUT/smoke (unless `--out` is given), reads the real OUT/inputs (or
SUB12_INPUTS), and tags every results row with `"smoke": true`; never treat those rows as results.
Skipped optional arms (C48 word320x6, C50 fallback, C52 strong) are recorded as `stage: "skipped"`.

Tests (CPU, synthetic, no data): `pytest tests/test_dfthcsos_r10_gpu_sweep.py`.

## Results

Verified 2026-12-18 on DGX Spark (fits) and MS-A2 (official_full, 3 salts). Errors are err2 in mHa.

| Arm | Continuous | Snapped | Polished | Refit err2 | E_gap | lambda_eff | sha256 |
|---|---|---|---|---|---|---|---|
| R10C48_drop (word240x6) | 13.6259 | 19.3000 | 19.2217 | 19.9382 | 3.92007 | 47.0462 | 889861f91388493d20f3fdf8e94f0866cdd63cd02bf80fb98a46d40326d7e8cc |
| R10C48_drop_s2 (word320x6, **winner**) | 13.6259 | 19.1583 | 19.0904 | 19.9384 | 3.92007 | 47.0271 | 8bc7c4bdede85a951451d08f6208b5a7911d50bc786ee97f70875c4198518f35 |
| R10C52_strong (word320x6) | 13.1384 | 18.6278 | 18.5378 | 19.9381 | 3.92007 | 47.0252 | bc3fbee30bfad61bd2412d096c958eb9a6e9030ee2758ab537d984807fe03e3d |

- R10C48_drop, official_full 3-salt MS-A2 PASS: J=5, T 25,012, Q 431, lambda_eff 47.0436,
  score 507,138,301.5, **6.6167x** vs reference.
- R10C48_drop_s2 (winner), official_full 3-salt MS-A2 PASS: J=5, T 24,990, Q 431, lambda_eff
  47.0249, score 506,491,139.8, **6.6252x** vs reference.
- R10C48_pad: continuous 14.0651 mHa, dropped in favor of R10C48_drop.
- R10C52_strong: MS-A2 verification skipped. C52 carries about 1.9% higher T*Q than C48, so it
  would need lambda_eff below about 46.15 to beat C48; its refit lambda_eff is 47.0252.
