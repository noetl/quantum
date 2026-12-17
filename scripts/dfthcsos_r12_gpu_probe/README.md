# dfthcsos R12 C36 b8 GPU probe (step 34)

Original quantization-aware GPU fitter and driver for the R 13 -> 12 THC table probe.
Research scripts, not part of the default pipeline. No competition data is stored here.

- r12fit.py: Levenberg-Marquardt fitter (torch, CUDA if available) with word-unit Givens
  parameterisation, progressive freezing onto the b8 grid, LCU-norm penalty mu,
  rounding-sensitivity penalty nu and annealed grid pull tau.
- driver.py: screen of the 13 rank-group deletions -> continuous refit -> quantization-aware
  sweep -> repo hard-grid polish (scripts/dfthcsos_grid_polish.py) -> repo lambda refit
  (scripts/dfthcsos_lambda_refit.py) -> J4/J5 linear-loader pricing (price.py) ->
  tasks/dfthcsos/generate.py with salts '', noetl-s1, noetl-s2. Built-in kill gates
  (3 h snapped/pre-round gate; lambda_eff > 49.42 and final err2 > 20.0, both judged only
  after all candidates have been tried) and an 8 h wall cap applied by timeout.
- check.py: parity checks against the repo code.

Layout expected under ~/scratch/dfth-r12-gpu/: src/ (repo checkout), inputs/g94_copy.npz
(copy of the R13 G94 table, sha256 checked against the frozen value), inputs/a12_p0.npz
(R12 continuous start), code/ (these files). DATA must point at the task data directory.
Run with DATA exported (R12_SMOKE=1 shrinks the schedule):

    cd ~/scratch/dfth-r12-gpu && PYTHONPATH=$PWD/src nice -n 10 timeout 8h python code/driver.py

Result on the DGX Spark (smoke schedule, Dec 15 2026): R12 table after polish and lambda refit
err2 19.9398 mHa, E_gap 3.92007, lambda_eff 47.3351; official_full generate on MS-A2 (x86
kickmix) PASS on all 3 salts, T 28,029, Q 420, 6.0230x.
