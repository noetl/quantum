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
2. **Select**: the top `k = 9` bits of `X` pick one of `3 * 2^7 = 384` intervals; the
   remaining `w = 13` bits are complemented (Clifford `X`) into `V`, the position counted
   down from the interval's upper end, so every polynomial coefficient is non-negative
   and all arithmetic is unsigned.
3. **Coefficients**: per interval a degree-2 relative-minimax polynomial in `t = V/2^w`
   (`vqcc/invsqrt_fit.py`), `b_1`, `b_2` rounded to fixed point, `b_0` then trimmed per
   interval against the exact model. All `b_j` come out of **one** QROM pass over the 384
   occurring addresses (own `unary_iteration`, 383 Toffolis; the library's cheap
   measurement-based `del_lookup` removes it).
4. **Horner by add-rows**: `r_j = b_j + sum_i V_i * (r_{j+1} >> sh_ij)` with per-level
   fractional widths `f = (28, 28, 26)`, level 1 dropping its lowest 4 rows. A row is
   `init_and(V_i, source)` then one adder whose zero upper part is explicit (a plain
   `iadd` of a short offset costs ~1.8 Toffoli per padded bit, an equal-length one 1.0).
   Each level adds into a window just wide enough for its rows' sum plus one carry qubit;
   the carry is added once into the bits above the window (a controlled increment) and
   the carry qubit is kept as junk until the undo.
5. **Denormalise**: `Theta = y << s` by four controlled-swap-chain stages (8, 4, 2, 1)
   driven by the stored flags, in a register with 10 spare top qubits.
6. **Phase**: one `z_pow` per bit of `Theta` (`F = 37` bits, the lowest bit of `y` is a
   guard bit that is never rotated), the top three being Clifford/T. Then everything is
   undone in reverse order.

The cost model is exactly the verifier's: with the model's minimum tolerance margin
(`3.5e-12` turns) the 34 rotations get `eps = 3.2e-13` and cost 28.6 T each.

### Cost (measured with the official verifier, Mac, 1 shot per x over the full range, three salts)

| | Q | Toffoli | T (1 + 34 rot x 28.6) | C = Toffoli + T/4 | Q x C | vs reference |
| --- | --- | --- | --- | --- | --- | --- |
| reference | 260 | 7735 | 1 + 37 rot | 7988 | 2,076,774 | 1.00x |
| this generator | 127 | 2114 | 971 | 2356.8 | **299,314.7** | **6.94x** |

The verifier JSON for all three salts (`""`, `noetl-s1`, `noetl-s2`) is
`status PASS`, `worst_error_over_tolerance 0.9013`, score `299314.737010267`,
`rotation_eps 3.2301e-13`, `circuit_sha256 908a66d8...3f8980`. The same circuit scored
`299314.737` in every run because the number of Toffolis and the tolerance margin are
data-independent. A full 200M-shot run with several salts is the reviewer's job.
The model's prediction (`predicted_cost`, from the static gate count and the exhaustive
model margin) was 299,314.738, i.e. it agrees with the verifier to 7 digits.

Breakdown of the 2114 Toffolis (static):

| stage | forward | undo |
| --- | --- | --- |
| normalise (flags + shifts) | 84 | 84 |
| QROM (384 addresses) | 383 | 41 (`del_lookup`) |
| Horner rows (both levels, with carries) | 633 | 633 |
| denormalise | 128 | 128 |
| total | 1228 | 886 |

### Accuracy

`make_design()` evaluates the bit-exact fixed-point model over **all** 3,133,452 inputs
(about a second). Worst `|error| / tol = 0.9013` (at x = 2,834,434); the minimum
`tol - |error|` is `3.50e-12` turns, which fixes the rotation precision above. The
tests check that the circuit reproduces the model's phase exactly (as a rational) in the
kickmix `Simulator` on edge cases and random inputs.

### Tuning

`python scripts/tune_invsqrt.py` is a steepest-descent search over `k`, the level
widths `f`, the dropped rows and the phase width, scoring each point by building the
circuit (static Toffoli/qubit count) and evaluating the model exhaustively (margin ->
rotation price). From the shipped defaults it reports "local optimum" in about 30 s.
Other starting points tried by hand (all worse): `k = 8..10, d = 2`; `k = 6..8, d = 3`;
`k = 6, d = 4` (e.g. `k = 7, d = 3, f = 31` scored 867k before windowing).
History of the full-range, 1-shot official runs on this Mac: v1 491,314 (plain `iadd`
rows, `init_lookup`); v2 304,950 (own 3/4-range QROM, explicit-zero adder padding,
windowed carries, swap-chain shifters, retuned); v3 299,314.7 (final defaults).
Measured and rejected: `iadd(..., control=V_i)` for the rows (Q 109 but 2778
Toffolis, predicted 329k).

### Next ideas (not done)

- Radix-4 rows (digit select among `0, r, 2r, 3r`) to halve the number of adders,
  at the price of a stored `3r` register.
- An adder that computes the row ANDs on the fly (no `tmp` register; about -20 qubits)
  if the extra AND recomputation can be hidden.
- A joint search of `b_1`, `b_2` rounding per interval (lower worst error would allow
  fewer fractional bits).
- A different interval split (single-bit normalisation, table over half the range, the
  `1/sqrt 2` parity folded into the table address) to shrink the 384-entry QROM.
- Cheaper uncomputation of the normaliser than re-running its shifts.
