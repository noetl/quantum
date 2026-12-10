# invsqrt

Reversible inverse square root, fixed-point arithmetic, used to phase by
`1/√x` for Coulomb interactions (fusion / warm dense matter).

**Deliverable:** `invsqrt.kmb` or `invsqrt.kmx`.

**Cost.** Hub and paper agree:

$$
Q \times \left(\#\mathrm{Toffoli} + \frac{\#T}{4}\right)
$$

The paper (section III.1.3) defines the benchmark score as `S = Q × C` with
`C = Toffolis + T/4`, the mean Toffoli-equivalent cost per shot. Clifford
`Z_POW` angles are free, a T angle costs one T, and each finer `Z_POW` is
priced analytically. `scripts/score.py invsqrt` evaluates the shared product
only. It does not price rotations.

The paper's reference circuit, which is Google's baseline and not a result
from this repository, is described in section III.1.2: `n_p = 10` (22-bit
`x`), `Q = 260`, 7,735 Toffolis, 1 T, 37 non-Clifford `Z_POW` rotations,
`C = 7,988`, space-time score `Q × C = 2.08 × 10^6`.

**Verification sketch from the paper.** One named register `x` of 22 qubits.
Scratch returns to `|0⟩`. Every `x` in range is simulated with the PRNG seeded
from the circuit hash plus the competition salt. Every shot must pass inside
the relative-error tolerance. The exact shot count and tolerance belong to
the verifier; do not re-implement them here.

## The original generator (`generate.py`, `vqcc/invsqrt_circuit.py`)

```
python tasks/invsqrt/generate.py [--data-dir DIR] [--out submissions/invsqrt.kmb]
                                 [--salts ",noetl-s1,noetl-s2"] [--shots-per-x N --max-x M --batch-size B]
                                 [--kickmix official|installed]
```

Usage:

- **Mac dev run** (the official `kickmix.so` is a Linux x86-64 CPython 3.13 build and does
  not load on macOS): `python tasks/invsqrt/generate.py --kickmix installed --shots-per-x 1 --batch-size 4`.
  Uses the interpreter's pip kickmix, is recorded `official_full: false` and only writes
  `*.dev.kmb`.
- **Official run**: on the AMD box with Python 3.13, `python tasks/invsqrt/generate.py`
  (`--kickmix official` is the default). It prepends `<data>/kickmix` to the verifier's
  `PYTHONPATH`, first probes that `import kickmix` resolves under `<data>/kickmix`, and
  refuses (exit 2, nothing written) otherwise. The report records `kickmix_source`,
  `kickmix_file`, `python_version` and the verifier script's sha256.

It builds the circuit into a temporary file, runs the **official** verifier for every
salt (default: the empty salt, `noetl-s1`, `noetl-s2`) and writes `--out` plus
`<name>.report.json` (each salt's verifier JSON, the sha256, and the cost ratio
against the reference 2,076,774.2337) only if **every** run prints `PASS`. Without data,
or on any failure, it exits non-zero and writes nothing. A reduced run
(`--shots-per-x`, `--max-x`) is recorded as `"official_full": false` and can only be
written to a `*.dev.kmb` name; its score is not comparable to an official one. (The
verifier needs `max_x * shots_per_x` to be a multiple of `--batch-size`: use
`--batch-size 4` with `--shots-per-x 1`, or `--max-x 70016 --shots-per-x 8`.)
Generated circuits go to the git-ignored `submissions/`; never commit a `.kmb`/`.kmx`.

### Originality and what was (not) read

The design below is this team's own. It does not use the reference's Newton-Raphson
pipeline or polynomial, it does not rewrite `sample_submission/invsqrt.kmb`, and nothing
under `portfolio/` or any public competitor circuit was opened. Only the verifier's
docstring (the spec and cost model) was read, and `nr_reference_circuit.py` was skimmed
for kickmix `CircuitBuilder` call idioms only; no code, coefficient or algorithm
step was taken from it. The fitter
(`vqcc/invsqrt_fit.py`, a Remez exchange in float64) and every coefficient are produced
by this repository.

### Physical validity

No qubit is ever measured in the Z basis to branch on `x` or on any data-dependent
value; the circuit is one fixed sequence of unitary gates. The only measurements are
the measurement-based uncomputations of the library (`del_and`, `del_lookup`,
`multi_controlled_x`): an X-basis measurement of a qubit that holds a known function of
other qubits, followed by the phase fix-up that function dictates. The classical
model in `vqcc/invsqrt_circuit.py` only describes computational-basis behaviour (which
is all the basis-state verifier can see); it is a bit-exact description of what the
unitary circuit does to each `|x>`.

### Design

`1/sqrt(x) = 2^(s-10) / sqrt(M)` with `x * 4^s = X in [2^20, 2^22)` and `M = X / 2^20 in [1, 4)`.

1. **Normalise** in place by bit pairs: four stages (16, 8, 4, 2 bits). Stage = zero test
   of the top bits (an AND ladder with measurement-based clean-up) into a flag qubit, then
   a controlled shift written as a chain of `22 - sh` CSWAPs (the vacated top is zero).
   The four flags are the binary digits of `s` and stay until the end.
2. **Select**: the top `k = 9` bits of `X` pick one of 384 occupied intervals (`A` in
   `[128, 512)`); the remaining `w = 13` bits are `V`, the position inside the interval.
3. **Coefficients**: per interval a degree-2 relative-minimax polynomial in the balanced
   variable `u = 2V/2^w - tmax` (`vqcc/invsqrt_fit.py`, Remez on `[-tmax, tmax]`),
   `b_0..b_2` rounded to fixed point, `b_0` trimmed per interval against the exact model.
   All come out of **one** QROM pass over the 384 occurring addresses (own
   `unary_iteration`, 383 Toffolis; the library's measurement-based `del_lookup` removes it
   for about 41).
4. **Horner by balanced +-1 add-rows**: `r_j = b_j + sum_i s_i * round(r_{j+1} / 2^sh_ij)`
   with `s_i = +1` if bit `V_i` is set and `-1` otherwise (so `u` is the signed sum of
   `s_i 2^(i-w)`; every `V_i` is used as a *sign*, there is no AND and no addend register).
   A row is **one** Gidney adder (own `_gidney_add`: one AND per bit, carries cleared by
   `del_and` measurement-based uncomputation). For `s_i = -1` the addend is the ones'
   complement of the shifted source, taken **in place** on the source register by CX gates
   from `neg = ~V_i` (restored right after the add). The +1 of the two's complement is the
   adder's carry-in, which is the qubit `neg` itself, or, with rounding to nearest
   (`R / 2^sh = (R >> sh) + R[sh-1]`, which halves the worst truncation error), the
   in-place complemented source bit `R[sh-1]`. The sign-extension positions of the addend
   all use the single qubit `neg` (toggled by the carry and restored). Each level adds into
   a window of `win + 2` bits (two's complement: bit `win`, sign); afterwards
   `H += (bit_win & ~sign) - sign` by two controlled increments (`init_and` / `del_and`).
   The window junk stays until the undo. Per-level widths `f = (28, 27, 24)`, level 1
   drops rows 0..5 (rows `i < 6` are not used).
5. **Denormalise**: `Theta = y << s` by four controlled-swap-chain stages (shifts 1, 2, 4, 8)
   driven by the stored flags, applied smallest-first so the chains are the shortest that
   cover `s <= 10` (118 swaps instead of 128), in a register with 10 spare top qubits.
6. **Phase**: one `z_pow` per bit of `Theta` (`F = 37` bits, the lowest bit of `y` is a
   guard bit that is never rotated), the top three being Clifford/T. Then everything is
   undone in reverse order.

The cost model is exactly the verifier's: with the model's minimum tolerance margin
(`5.17e-12` turns, round 3; `3.6e-12` in PR #42) the 34 rotations get `eps = 4.77e-13` and cost 28.2 T each.

### Cost (official verifier, AMD box, full default shots)

| | Q | Toffoli | T (1 + 34 rot x 28.2) | C = Toffoli + T/4 | Q x C | vs reference |
| --- | --- | --- | --- | --- | --- | --- |
| reference | 260 | 7735 | 1 + 37 rot | 7988 | 2,076,774 | 1.00x |
| this generator | 103 | 1578 | 1 + 34 rot x 28.22 = 960.5 | 1818.1 | **187,267.06** | **11.0899x** |

**Official local run** (the competition's own `kickmix.so`, Python 3.13.18, AMD box
`kadyapam-MS-A2`, written by `generate.py`, `official_full: true`, verifier sha256 `ddef520d...`,
200,540,928 shots per salt): `PASS` on `""`, `noetl-s1` and `noetl-s2`, each reporting
Q 103, Toffoli 1578, `t_base` 1, 34 rotations, `rotation_eps` 4.773528974151527e-13,
`toffoli_equivalent` 1818.1268429227503, score **187267.06482104328**, worst error /
tolerance 0.9027, reaction depth 799, i.e. **11.0899x** better than the reference
2076774.233715282. The model's prediction (`predicted_cost`) is 187,267.06, equal to the
verifier's to the digits shown. (History, PR #42 run: `rotation_eps` 3.342660075237009e-13,
`toffoli_equivalent` 1820.5737664548376, score 187519.09794484827, 11.075x, prediction 187,519.) These are local official-verifier runs, **not** Kaggle
leaderboard scores. This round 3 circuit was submitted as `invsqrt.kmb` in Kaggle submissions 3,
4, 5, 6, 7, 8, 9, 10, 11, 12 and 13 (refs 59381997, 59386615, 59396549, 59399693, 59403585, 59414237, 59417397, 59506528, 59534734, 59539864, 59641366, account `kadyapam`); see `docs/wiki/Status.md` (Kaggle submissions).

Circuit sha256 (Linux build, round 3) `096b972509146552b6a843c070838cc4fa6af6dd76595651ab00b71c48f96d7b`.
The raw `.kmb` bytes depend on the platform (the pip kickmix numbers classical bits of
the measurement-based uncomputation differently per platform), so the platform-independent
identity is `canonical_fingerprint` (kmx text rewritten SSA-style: every classical-bit write
gets a fresh id, reads use the current one):
`b5299c773ac65e02ff7dc65e0b2f0e7af3eab6071f684fa9376b86943218683c`, pinned in
`tests/test_invsqrt.py` and recorded in the report. The fingerprint parser is structural
(opcode signatures; an `if bN` clause is always a read; PUSH/POP scopes are tracked): a
conditional `HMR` / `BIT_STORE` is a fresh definition that keeps its old value on the other
branch (`; keep <old> cond <ids>`), and anything it does not understand raises instead of
guessing. The previous design's fingerprint `993c925a...880` is unchanged by the rewrite of
that function by reasoning (the old circuit has no conditional HMR/BIT_STORE; not re-tested, the old circuit is no longer built).

Breakdown of the 1578 Toffolis (static; the verifier counts the mean executed per shot):

| stage | forward | undo |
| --- | --- | --- |
| normalise (flags + shifts) | 84 | 84 |
| QROM (384 addresses) | 383 | 41 (`del_lookup`) |
| Horner rows (both levels, with window folds) | 375 | 375 |
| denormalise | 118 | 118 |
| total | 960 | 618 |

### Accuracy

`make_design()` evaluates the bit-exact fixed-point model over **all** 3,133,452 inputs
(about a second). Worst `|error| / tol = 0.9027` (at x = 1,055,806); the minimum
`tol - |error|` is `5.1662e-12` turns (round 3: exact phase objective + joint rounding; `3.62e-12` before), which fixes the rotation precision above. The
tests check that the circuit reproduces the model's phase exactly (as a rational) in the
kickmix `Simulator` on edge cases, inputs that make each level's window borrow or carry,
the extreme row sums, and random inputs, that scratch is clean and `x` restored.

### Reproducibility (frozen coefficients)

`build_invsqrt_circuit` and `make_design` use the committed integer table
`vqcc/data/invsqrt_coeffs_k9_d2.json` whenever the parameters match the ones recorded in it
(the file carries a sha256 of its canonical content and is checked on load). Everything
after the table is integer or `Fraction` arithmetic (fixed-point rows, register widths,
`z_pow` exponents), so the circuit's operations do not depend on libm or BLAS (the raw bytes still depend on the
kickmix build's classical-bit numbering; compare `canonical_fingerprint` instead). The float64 fitter
and the `b_0` trim only run when refitting: `make_design(params, refit=True)`,
`build_invsqrt_circuit(params, refit=True)`, the tuner (any parameters that do not match the
file), or `python scripts/freeze_invsqrt_coeffs.py`, which rewrites the file and therefore
changes the circuit hash.

The float64 fit is bit-reproducible only in the environment recorded in the file's `frozen_env`
(python, numpy, host/libc; `freeze_env()`). The tests therefore compare a refit with the frozen
table exactly only when `VQCC_FREEZE_CHECK=1` is set (done on the MS-A2 box, whose environment
is the recorded one; a different environment fails loudly); ordinary CI skips that test and the
slow exhaustive refit check.

### Tuning

`python scripts/tune_invsqrt.py [--pairs]` is a steepest-descent search over `k`, the level
widths `f`, the dropped rows and the phase width (`--pairs`: two moves at once), scoring each
point by building the circuit (static Toffoli/qubit count) and evaluating the model
exhaustively (margin -> rotation price). From the shipped defaults it reports "local
optimum" for both the single-move and the two-move neighbourhood. Also tried without
improvement for the balanced design: `k = 10` and degree 3 starts (worse or accuracy fail),
`k = 8` (accuracy fail).

### Variants tried (invsqrt2 pass)

Predicted score = static Toffoli/Q of the built circuit plus the exhaustive model (the
final row is the official verifier's number). "Phase-exact" = the circuit's phase equals the
model's in the kickmix `Simulator` on the check inputs. An idea was kept only if the
predicted score improved.

| variant | Q | Toffoli | rot | eps | score | ratio | kept |
| --- | --- | --- | --- | --- | --- | --- | --- |
| previous main (plain add-rows, `tmp` register) | 127 | 2114 | 34 | 3.23e-13 | 299,315 | 6.938x | - |
| radix-4 Booth rows, f(28,28,26) | 130 | 1878 | 34 | 6.43e-13 | 275,091 | 7.549x | step |
| Booth, retuned f(28,28,24), drop(0,4) | 128 | 1864 | 34 | 2.62e-13 | 269,856 | 7.696x | step |
| Booth + denormaliser stages smallest-first | 128 | 1844 | 34 | 2.62e-13 | 267,296 | 7.770x | denorm kept |
| Booth + truncating low target bits of the terms | 126-133 | 1766-1920 | - | - | worse or accuracy fail | - | rejected |
| balanced +-1 rows, library adder + tmp, f(29,29,26) | 125 | 1740 | 34 | 6.38e-13 | 247,267 | 8.399x | step |
| balanced, own Gidney adder (no tmp, no aux), f(29,29,26) | 109 | 1692 | 34 | 6.38e-13 | 210,385 | 9.871x | step |
| same, retuned f(29,28,25), drop(0,5) | 107 | 1650 | 34 | 2.06e-13 | 202,860 | 10.24x | step |
| + rounding to nearest, f(29,28,25) | 107 | 1650 | 34 | 1.35e-12 | 201,480 | 10.31x | step |
| + rounding, f(28,28,25) | 105 | 1616 | 34 | 8.07e-13 | 194,515 | 10.68x | step |
| + rounding, f(28,27,24), drop(0,5) | 103 | 1600 | 34 | 3.34e-13 | 189,785 | 10.94x | step |
| + rounding, f(28,27,24), drop(0,6) (PR #42, merged) | 103 | 1578 | 34 | 3.34e-13 | 187,519 | 11.075x | official run: PASS x3; superseded by round 3 below |

Booth was a stepping stone; the shipped design has only the balanced rows (the Booth and
plain rows were deleted from the code, they are in the git history). Idea by idea against
the brief:

- (a) recompute `r_2`: costs a second 384-address lookup (+383 Toffoli) to save 7 qubits:
  loses. Not built.
- (b) coefficients before carry/row workspace: subsumed: with no `tmp`/aux register the row
  phase peaks at x + flags + registers + the adder's carries; coefficient loading
  (the 92-qubit lookup phase) is not the peak.
- (c) rows without the separate `tmp` register: **done**, the main win
  (125 -> 109 -> 103 qubits and -400 Toffoli with the cheaper balanced rows).
- (d) MBU of the Horner levels: not built; the undo has to rebuild `r_1` from `r_2` and
  `V`, and no measurement-based shortcut was found that is cheaper than the 375 Toffoli
  inverse rows. Chunked-carry adders (shorter carry chains) need a boundary-carry erase of
  about +11 Toffoli per row, which loses.
- (e) denormaliser: smallest-first chains, 128 -> 118 swaps (kept). A 1-bit normaliser with
  parity folded into the table nets about zero; thermometer flags save about 5 Toffoli per
  direction (not worth the complexity); dropping the constant top bit of `y` needs about
  105 Toffoli-equivalents of flag rotations: no.
- (f) retune / freeze / joint rounding: tuned and frozen (above). Joint `b_1, b_2` rounding
  was not needed once rounding-to-nearest in the rows halved the truncation error; it was added in round 3 (below).

### Round 3 (invsqrt3-poly): exact trim objective + joint rounding

The `b_0` trim now minimises the exact phase error (including the truncation of `y << s` to F bits) instead of the
`y` error, and `refit_tables` tries `b_1, b_2` within +-`joint` (default 1) ulp of the independently rounded values per
interval (b_0 re-trimmed for each). Worst error / tolerance is unchanged (0.9027, set by a few intervals near M = 1) but
the minimum margin rises 3.62e-12 -> 5.17e-12 turns, so `eps` 3.34e-13 -> 4.77e-13 and the score falls to
**187,267.06** (official local run: PASS on `""`, `noetl-s1`, `noetl-s2`, `official_full: true`; Q 103, Toffoli 1578).
A retune with joint rounding (single moves) stays at the same parameters. Submitted in Kaggle
submissions 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 and 13 (refs 59381997, 59386615, 59396549, 59399693, 59403585, 59414237, 59417397, 59506528, 59534734, 59539864, 59641366).

| variant | Q | Toffoli | score | kept |
| --- | --- | --- | --- | --- |
| shipped before round 3 | 103 | 1578 | 187,519 | - |
| octave-proportional table (pair normaliser + 1-bit rotation of the top 9 bits under a flag `q`; 256 entries, V has 14 digits), tuned (k=8, f(28,27,24), drop(0,5), F=38) | 108 | 1589 | 198,405 | no |
| joint b_1/b_2 rounding with the old (y-error) objective | 103 | 1578 | 187,925 | no |
| **exact phase objective + joint rounding (joint 1: the 3 x 3 candidates b_1, b_2 +-1 ulp)** | **103** | **1578** | **187,267** | **yes** |
| absolute-margin objective (per-interval max of min(tol - abs err), ratio < 1 guard, ties to (0,0)), joint 1/2, offsets 4/6 | 103 | 1578 | 187,267 | no (global margin stays 5.1662e-12, no gain) |

Why the octave table loses: the QROM drops 383 -> 255 Toffoli, but the constant top digit of V for M < 2 is a wasted row
in each level, and because `u` then spans only half the interval for M < 2 the coefficients are 4x larger, so `r_1` and
`r_2` grow by 1 and 2 qubits, the window by 1 and the flag adds 1: Q 108. Per-source error check: poly error alone is 0.077
of the tolerance at M = 1 (k = 9), so the 0.90 is almost all quantisation, spread evenly (any single f / drop / F change moves
it < 0.04): the design is balanced. Other ideas weighed and not built: a select-swap QROM needs a second 53-bit word register
(Q 139); cheaper rotations are worth < 0.3% (2x margin = 4.8 Toffoli-eq); blocked/short-window level-0 rows need `b_0`
out of the accumulator (a second lookup, +383).

### Atomic publish (all three generators)

`generate.py` of invsqrt, dqi and dfthcsos publish through `vqcc.generate_common.publish_pair`
(`publish_dir_pair` for the dfthcsos directory). Both files are written to fsync'd `.part` files
(the report first, then the circuit), then the circuit is `os.replace`d, then the report,
with the directory fsync'd after each rename. Guarantee: no partial or truncated file is ever
visible under a final name, and a failure before the first rename leaves the previous pair
untouched (the `.part` files are removed). A crash *between* the two renames leaves the new
circuit beside the old report: that state is not prevented but is **detected**, because the
report records the sha256 of the circuit it describes and `published_pair_problem` returns a
reason whenever the two disagree; only (new, new) or (old, old) pass. The tests inject
failures at every step (`PublishPairTests`).

### Next ideas (not done; gains are rough guesses, not measurements)

Current: Q 103, C 1818.127 (Toffoli 1578 + T/4 240.127), Q x C = 187,267.06. A 1% cut of Q or of C
is worth about 1.9k of score.

- **QROM restricted to reachable addresses: checked, no gain.** With the exhaustive model,
  the normalised `X` of `x` in `1..MAX_X` reaches all 384 addresses `A` in `[128, 512)`
  (`np.unique(X >> 13)` has 384 entries, min 128, max 511; the large `A` come from `x` in
  `[2**18, 2**20)` shifted by one bit-pair), so there is nothing to drop and the circuit is
  unchanged.
- **Rotation cost**: the 34 rotations are 959.5 T + 1 base T = 240.13 Toffoli-eq. (13% of C). Each 2x of
  margin is only 0.56 T x 34; a lower-rotation-count phase (fewer than F = 37 bits) needs a
  different accuracy budget: unexplored.
- **Two-group table with unequal intervals** (about -44 Toffoli net by a rough estimate, but
  complex).
- **Uncompute the 21-qubit adder carries in blocks** to lower the row-phase peak (needs
  boundary-carry fix-ups; each costs about 5 Toffoli per row: break-even is close).
- **MBU on the denormaliser** (118 swaps each way): a phase-only denormaliser would avoid
  the swap chains but needs a controlled `z_pow` select; no count yet.

### Review

Codex reviewed the committed range `ef8d67c..63c0f8c` read-only. Its fail-closed findings
1-3 are fixed in the follow-up commit: `official_full` now also requires the pinned sha256 of
the official verifier (`ddef520d...f06733a`) and `kickmix.so` (`c66b3216...005e`; the
competition dataset files of 2026-10-22), the empty salt in the salt list, and no
`--batch-size` (it changes the seeded chunks; `--max-workers` does not); a failing condition
is listed in the report's `not_official_reasons`. The output directory is created only after
every run passed, and both files are written to fsync'd `.part` files and renamed circuit-then-report; a report
next to a circuit means that circuit was verified only if the report's sha256 matches
(see "Atomic publish").

Codex also found that simple retuning is exhausted: k=10 gives about 312k, k=8 and F=36 fail
accuracy, and even zero rotation cost would only reach about 268k. (Historical: that
review was of the previous design; its cost ideas were superseded by the variants above.)
