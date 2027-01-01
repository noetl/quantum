# dqi

Decoded Quantum Interferometry step: a coherent Reed-Solomon decoder over `GF(2^12)`.

**Deliverable:** `dqi.kmb` or `dqi.kmx`.  `python tasks/dqi/generate.py` builds it and writes it
only if the OFFICIAL verifier passes at every salt (same fail-closed rules as
`tasks/invsqrt/generate.py`; shared helpers in `vqcc/generate_common.py`).

**Cost.** `R(eps+) x Q^2 x T` with `Q` the qubit count and `T` the mean Toffoli-like gates per
shot.  The verifier's `R(eps) = ln 2 / -ln(1/2 + 2 sqrt(eps))`; with 0 failures in 102,400 shots
`eps+ = 8.66e-4` and `R = 1.1913`, the floor.

## Result (official verifier, MS-A2, `official_full: true`, salts `""`, `noetl-s1`, `noetl-s2`)

| | reference | round 2 | round 3a | round 3b (main 806d75f) | round 4 (main, PR #49) | round 5 (main, PR #53) | round 6 (main `c7660c9`, PR #62; previous) | Chien skip (main `a5edbc7`, PR #66; Kaggle submissions 10-12) | **Gu-style (the default dqi circuit since gu7; main `817ad17`, PR #74; Kaggle submission 13)** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q | 1,893 | 2,730 | 2,720 | 2,676 | 1,770 | 1,084 | 1,048 | 1,048 | **1,819** |
| T (mean Toffoli per shot) | 5,725,109.13 | 916,412 | 728,147 | 637,226 | 676,398 | 1,631,621 | 1,604,549 (static: no data-dependent gate) | 1,598,949 (static) | **472,048** (static) |
| value / phase failures per 102,400 shots, salts `""` / `noetl-s1` / `noetl-s2` | | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 5 / 2 value, 0 phase | 0 value; 0 / 1 / 0 phase | 0 value; 1 / 0 / 0 phase (classified) | 1 / 0 / 0 value; 0 phase (model-dirty rows) | **5 / 4 / 1 value; 0 phase** (classified decoder approximations) |
| score, worst salt | 24,439,466,758,900 | 8,136,222,006,454.6 | 6,417,466,368,792.71 | 5,435,912,212,891.75 | 2,570,675,845,609.32 | 2,294,428,734,636.88 | 2,108,979,079,781.58 (`""`; `noetl-s1` and `noetl-s2`: 2,099,337,571,212.57) | 2,101,618,579,823.79 (`""`; `noetl-s1` and `noetl-s2`: 2,092,010,720,864.72) | **1,894,741,770,382.49** (`""`; `noetl-s1` 1,889,054,657,775.42, `noetl-s2` 1,869,167,763,155.34) |
| ratio | 1.0 | 3.0038x | 3.8083x | 4.4959x | 9.5070x | 10.6517x | 11.5883x | 11.6289x | **12.8986x** |

**Current default (DQI-4, PR #83, main `8e22086`):** the Gu-style decoder reusing `1/Lam_0` across
reverse BM rounds: Q 1,819, T 468,172, sha256 `acadb164b07b4ed64a7d2d7abe0537461b29858dd90e07f3e9d7fefe65e53caf`, worst of salts `""` / `noetl-s1` / `noetl-s2`
**13.005361x** (local).  Used in Kaggle submission 18 (ref 60794121, public score 9.89708).  See
"DQI-4" below.  The table above and the next paragraph record the gu6 circuit before DQI-4.

**Default of submission 13** (since gu7; merged in PR #74 (main `817ad17`), submitted as Kaggle submission 13 (ref 59641366, public 8.96197)): the Gu-style decoder, the default
dqi circuit.  `python tasks/dqi/generate.py` with no decoder flag (= `DqiParams()`, whose
`decoder="auto"` resolves to `"gu"` on the full instance; `DqiParams(**GU)`) builds `dqi.kmb`
sha256 `470d95193701b7acffed8047a047bc58a89e38cd6437a25ed34466a2357ad92a` (63,142,798
operations), Q 1,819, T 472,048.  The official verifier at 3 salts (MS-A2, `official_full: true`)
gives 5 / 4 / 1 value and 0 phase errors, worst salt 1,894,741,770,382.49 = **12.8986x** (local
geomean 8.9434x with invsqrt 11.0899x and dfthcsos 5.0008x); at the portfolio salts (`""`,
`noetl-salt-1..4`, `vqcc/portfolio.py`) the worst of 5 is 12.8986x (salt `""`, 1,894,741,770,382.49; all 5 PASS, value errors 5 / 2 / 2 / 1 / 4, phase 0).  See "Gu-style decoder"
below.  Under `decoder="auto"`, a BM option still selects the BM decoder and a pmjb option
(`--pmjb-m / --pmjb-rev / --pmjb-qcap`), `chien_skip` other than None / 70 or a non-auto
arithmetic option selects pmjb.

**Previous default** `dqi.kmb` sha256 `36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719`
(62,091,389 operations), **11.6289x**: round 6 with `chien_skip=70`, see "Chien skip" below for
the per-salt record.  Now `DqiParams(**CHIEN_SKIP)` (`generate.py --decoder pmjb`; the preset pins
`decoder="pmjb"` since gu7, as do `ROUND5` and `ROUND6`).  Merged in PR #66 (main `a5edbc7`), submitted as Kaggle submission 10 (ref 59506528, public 8.46512) and again in submission 11 (ref 59534734, main `de477b2`, public 8.57023) and submission 12 (ref 59539864, main `f186fd7`, public 8.63976).  Before: round 6, `DqiParams(**ROUND6)` (`generate.py --chien-skip 0`).

Round 6 `dqi.kmb` sha256 `371bc5725a716078b442552b0c8fecad200d0e9c48cfb90bd734e113b2c5ec2f`
(57,068,264 operations; `official_full: true`, MS-A2, 2026-12-05, then the default `DqiParams()` =
`decoder="pmjb"`, `pmjb_m=5`, `pmjb_rev=6`, `pmjb_qcap=1048`; now `DqiParams(**ROUND6)`).  Same decoding outcome as round 5
on every measured shot: on the round-5 rate shots (4 x 10^6, same seeds and rows) round 6 has
exactly round 5's 7 dirty and 11 clean-wrong rows and equal values on every clean row (see
"Round 6: equivalence with round 5"; measured, not proven for every row), so the measured failure
estimate is round 5's (expected ~0.32 verifier errors per run); the one phase error is that approximation.
Round 5 is rebuilt byte-identically by `DqiParams(**ROUND5)` (`generate.py --pmjb-rev 5`).
Round 6 was merged in PR #62 (main `c7660c9`), submitted as Kaggle submissions 8 and 9 (refs 59414237, public 8.29796, and 59417397, public 8.46819); the round-5 `dqi.kmb` (`bb243cfa...`) was the one in submissions 4 to 7.

Round 5 `dqi.kmb` sha256 `bb243cfa555cc85c7a02a25818656f6301a2b4d8b45da10b89e8023aa5c29c69`
(57,809,842 operations; `official_full: true`, MS-A2, 2026-12-04, default `DqiParams()` =
`decoder="pmjb"`, `pmjb_m=5`, commit 7625f99).  The phase failure is the documented approximate
decoding (see "Round 5: approximations", 4 x 10^6 shots: decoder failures 4.5e-6/shot, expected
verifier errors 0.32 per 102,400-shot run = 0.18 value + 0.14 phase; a second chunk growth decodes
cleanly to a wrong error, which the verifier counts as a phase error for half of the masks).  An intermediate round-5 circuit (no gap block on the last two levels, T 1,631,309, sha
`52721bc8...6c02`) scored 1 / 1 / 0 value errors, worst salt 2,293,989,991,959.99 (10.6537x).
Round 4 is rebuilt by `DqiParams(**ROUND4)`.

Round 4 `dqi.kmb` sha256 `21c6b04dc314e3bff960ea7966e8b1db1aa2e00fa4ef597fa6a957205c592db1`
(43,124,640 operations; `official_full: true`, MS-A2, 2026-12-04, built with
`DqiParams(**ROUND4)`, the default before round 5).  The
value failures are the documented approximate decoding (see "Round 4: approximations"); the
verifier draws different shots for every circuit (its seed hashes the `.kmb`), so the counts are
Poisson samples of the measured 3.2e-5/shot (expected 3.3 per run).  An intermediate round-4
circuit (8-bit D, separate M register: Q 1,781, T 675,278) scored 2 / 2 / 0 failures and
2,573,319,739,512.17 (9.497x).

Round 3b `dqi.kmb` sha256 `7a359348a6963839fade2fe70ca380bab8b675b183205876a96970cda2fbca0a`
(41,954,738 operations; `official_full: true`, MS-A2, 2026-12-04).  Round 3a sha256
`ab675bb715c0780312735c9e60fa008feff6180e36f6363fe4e23a5727fa5cc4` (43,223,643 operations).
Round 2 sha256 `a3cef505fdbf2f02a1315b2f3e80c2010fb39f5adfd9a8edc9d36ef4d753d5fa` (42,537,069
operations).
Never committed: `submissions/` and `out-dqi/` are git-ignored.  Local official runs, not
Kaggle scores.  Kaggle submissions of the original-generator packages are listed in
`docs/wiki/Status.md` (Kaggle submissions).

Round 3a (`feat/dqi-chien-round3`): own 42-AND multiplier for every GF product and a masked,
in-place Chien inverse; T 916,412 -> 728,147, Q 2,730 -> 2,720 (see "Round 3" below).
Round 3b: BM update degree bound, 66-AND inverse, streamed inverse; T 728,147 -> 637,226,
Q 2,720 -> 2,676 (see "Round 3b" below).  `DqiParams(**ROUND2)`, `DqiParams(**ROUND3A)` and
`DqiParams(**ROUND3B_B2)` (`vqcc/dqi_circuit.py`) rebuild the earlier circuits exactly; round 4
made the slot-free BM the default, and `DqiParams(**ROUND3B)` (= `bm="bennett"`) rebuilds round 3b
(main at commit 806d75f) exactly (Q 2,676, T 637,226).

## Originality

Round 5 (`decoder="pmjb"`) is an own design as well: an in-place J-fraction of the syndrome
series with block-Moebius chunks and in-place continuants (no competitor circuit, sample
submission or reference circuit code was read or rewritten).  Rounds 2-4:
this is an independent implementation and architecture using standard Berlekamp-Massey (BM),
Forney and Chien, run as a reversible compute / use / uncompute ("Bennett") sandwich.  It is not
derived from the reference circuit (which uses a Proos-Zalka synchronized extended Euclid), the
sample submission or any public competitor circuit (`portfolio/` was not read).  The only inputs
were the verifier's docstring/cost model and the kickmix API.  This is a statement of how it was
built, not a proof of absolute provenance.

## Parameter and provenance notes

Decoder options (`DqiParams`, `tasks/dqi/generate.py`): `decoder="auto"` (`decoder_impl`) builds
the BM decoder off the full instance or when a BM-only option (`BM_ONLY`: `bm`, `bm_bound`,
`omega_inverse`, `bm_depth`, `bm_dslack`, `bm_sslack`, `bm_dbits`) has a non-default value; on the
full instance it builds pmjb when a pmjb-only option (`PMJB_ONLY`) has a non-default value,
`chien_skip` is not None / 70 or an arithmetic option (`inverse`, `multiplier`, `chien`,
`inverse_gf64`, `inverse_streamed`) is not "auto", and gu (the default since gu7) otherwise;
`decoder="pmjb"` with a BM-only option, a non-default `pmjb_m` with a decoder that resolves to BM
(the default 5 cannot be told apart from "not given"), a non-default slot-free-only option
(`bm_depth`, `bm_dslack`, `bm_sslack`, `bm_dbits`) with `bm="bennett"`, and an unsupported `pmjb_m`
raise `ValueError` at construction; the generator also refuses `--bm bennett` with any
`--bm-depth` / `--bm-dbits` / `--bm-exact`.  The generator maps any BM flag
(`--bm`, `--bm-depth`, `--bm-dbits`, `--bm-exact`) to `decoder="bm"` and refuses `--decoder
pmjb` / `--pmjb-m` with them before building anything; the report's `params` (`variant()`) lists
only the options of the decoder that was built.  `pmjb_m` must be at least 2 and leave the last
chunk `n - b_last >= 3m + 2` words (`vqcc.dqi_pmjb_model.check_block_size`; n = 70: 2..7, 9,
11..13, 17..22).  The bound is empirical (an m sweep at n = 70 and small-field exhaustive checks
at the boundary); `m <= 0` used to hang `chunk_bases`.

`build_dqi_circuit` raises `ValueError` unless `m == 2^degree - 1`: Chien scales the locator and
evaluator by one position step per E_j, which restores their start values (assumed by the in-place Omega
undo and reverse BM) only after a full field order.  `official_full` also requires that the
kickmix imported in the *building* process is the pinned `kickmix.so` (realpath and sha256).
`tests/test_dqi_circuit.py` scans the whole small circuit's op stream (measurements are only
`HMR`, never on syndrome qubits; conditions read only E_j bits or earlier HMR/BIT_* outcomes;
`R` only on fresh or HMR/R-cleaned qubits) and runs an integrated degree-12 circuit through the
Codex/tower inverse.

## Physical validity

No syndrome-dependent qubit is ever measured in the Z basis to branch on it.  The only
measurements are measurement-based uncomputations: `HMR` (X basis), `del_and`, `del_gf2_mul`,
`del_gf2_inverse*`, whose outcomes only feed Clifford / phase fix-ups
(`gf2_phase_by_product`, CZ).  The round-3 multiplier `ixor_mul42` uses only CNOTs, `init_and`
and `del_and` (`HMR` on its own AND ancilla + a `CZ` conditioned on that outcome); the BM `c`
register is cleared by `HMR` + `gf2_phase_by_product(slot, 1/b)`; the masked Chien inverse adds
three `init_and(flag, ., .)` cleared by `del_and`.  The round-3b streamed inverse computes each
rank-one term into one rolling AND ancilla that is cleared by `del_and` at once, and deletes its
semantic node registers by `HMR` followed by CZs between live operand qubits, each classically
conditioned on a parity of those HMR outcomes; the Omega copy of `1/Lam_0` is recomputed away to
exactly |0> and then `HMR`-ed (outcome-independent, no fix-up).  No data qubit is measured by any
of them.  The in-place Omega stages (B, D) measure only inside measurement-based uncomputation:
the default products (`ixor_mul42`) clear each AND ancilla by `del_and` (`HMR` + conditioned
`CZ`), and `1/Lam_0` is computed twice per pass by the streamed inverse (copy, then recompute to
erase the copy; its deletion is the `HMR` + CZ scheme above); otherwise only CNOTs and SWAPs.  Classical control uses only the `E_j` input bits (the `mask=` of
the final phase) and those uncomputation outcomes.  Every other gate that depends on data is
quantum-controlled (`cswap`, controlled `iadd`, `flip_if_less_than(control=)`).  The `R` gates
only reset freshly allocated ancillas that are exactly |0> by construction (all uncomputation
is exact).  The circuit has no `Z_POW`.

With `chien_skip > 0` (the default, 70; below) there are additionally Z gates on syndrome qubits and
Chien phase masks conditioned on parities of the `E_j` input bits; no new measurement.

Round 4 (slot-free BM) adds no new kind of measurement.  The replace flag `f` and the push flag
`s` are computed by a zero test / comparator into fresh qubits and uncomputed by the same
comparator (they are then exactly |0>; an `HMR` before `free` only satisfies the provenance scan,
its outcome is unused).  `A = alpha` is erased by `HMR` + `gf2_phase_by_product(Bt_0, G)` with
`G = f ? 1/Lam_0 : 0` (a masked inverse computed and deleted by MBU), and on the reverse pass by
`HMR` + `gf2_phase_by_product(Delta, Lam_0)`.  `M` needs no register (a CSWAP of `A` and `1/A`
controlled by `f`).  No measurement outcome is ever used to choose a gate other than a Clifford /
phase fix-up; `tests/test_dqi_slotfree_circuit.py` runs the op-stream provenance scan on the
slot-free circuit.  A value failure (an approximation miss) leaves an ancilla dirty in the
simulation; it is counted by the verifier, never "fixed" by a measurement.

## Algorithm (`vqcc/dqi_circuit.py`; exact classical model: `vqcc/dqi_decoder_model.py`)

`t = 35`, `n = 2t = 70`, all registers are `GF(2^12)` elements (12 qubits, little endian).

A. **Forward BM, unnormalised, fixed 70-step schedule.**  Registers `Lam[0..35]` (starts 1),
   `Bt[0..35]` (`Bt = x^m B`, starts `x`), `b` (discrepancy of `Bt`, starts 1), `L` (6 bit).
   Step `r`:
   1. `slot_r := d = sum_{i<=min(r,t)} Lam_i S_{r-i}` (fresh register, kept as garbage);
   2. `f_r := (d != 0) and (2L <= r)` (fresh qubit, kept; zero test = 11 `init_and`, freed by MBU);
   3. `if f_r: swap(Lam, Bt); swap(b, slot_r)` (CSWAPs, static index bound `min(r+1, t)`);
   4. `c := slot_r / b` (one inverse + one multiplier, both freed for free by MBU), `Lam_i += c Bt_i`;
      uniform for both cases (no swap: `d/b`; swap: `b_old/d`), so `Lam` is a nonzero scalar
      multiple of the textbook locator (harmless: roots and Forney are scale-free);
   5. `if f_r: L := r+1-L` (`cx` + controlled constant add, an involution);
   6. `Bt := x Bt`, a pure relabel of a cyclic list of 36 registers.
   The cyclic wrap is safe: the true `deg Bt <= r+1-L`; a step that uses `Bt` (`d != 0`) has
   `deg Bt <= 35` for every decodable shot (no-swap: `2L > r`; swap: `deg Bt_old = L_new <= 35`),
   and after an overflow the true degree never comes back down except through a swap overwrite.
   The classical model checks the decode on 30,000 verifier-distributed shots plus every weight.
B. `Omega_k := sum_{i<=k} Lam_i S_{k-i}`, `k = 0..34`, stored **in place in the syndrome registers**
   `S_0..S_34` (no fresh 420-qubit register; Chien never reads `S`).  `Lam_0` is *not* 1 (a swap
   step makes `Lam = Bt_old + (b_old/d) Lam_old`), but it is nonzero.  **Invariant `Lam_0 != 0`**: `Lam_0 = 1`, `Bt_0 = 0` at the start, and
   `Bt := x Bt` closes every step so `Bt_0 = 0` whenever the update runs.  No swap: `Lam_0 += c Bt_0`
   leaves it unchanged.  Swap (needs `d != 0`): `Lam_new = Bt_old + (b_old/d) Lam_old`, so
   `Lam_0 = (b_old/d) Lam_0_old != 0` (`b_old` is 1 or an earlier nonzero discrepancy).  `nu = 0`
   never swaps, `Lam_0 = 1`.  This holds for the verifier's promised inputs (syndromes of <= t = 35
   errors); for an arbitrary non-codeword syndrome it could fail (`Lam_0 = 0` leaves the rescale
   scratch dirty) but those are outside the official distribution.  The model also checks it on 36
   weights x many shots, and `RescaleScratch` checks directly that `tmp` is exactly 0 after every
   rescale.  `g = 1/Lam_0` is computed out of place (`init_gf_inverse(in_place=False)`, 75
   Toffoli) so `Lam_0` stays readable and is held for the whole pass.  For `k = 34..0`
   (descending, so `S_{k-i}`, `i >= 1`, are still the original syndromes): rescale `S_k := Lam_0 S_k`
   (`tmp = Lam_0 S_k`; `S_k ^= g tmp` zeroes it; SWAP `tmp` into the `S_k` qubits, the verifier
   needs the `S{i}` qubits themselves; `tmp` is one 12-qubit scratch register reused for all k, so
   no `R` on a recycled qubit), then `S_k ^= sum_{i=1..k} Lam_i S_{k-i}` (595 products).  Note the
   rescale must be interleaved with the accumulation: scaling all `S` first would make the lower
   `S_{k-i}` carry a factor `Lam_0`.  Cost 595 x 63 + 35 x 126 + 75 = 41,970 Toffoli.
C. **Chien** (round 2 form; round 3 drops `mu`, see below) over `j = 0..4094` at `x_j = alpha^-j`: `Lam_i` and `Omega_k` stay in place and are
   multiplied each position by the constants `alpha^-i` and `alpha^-(k+1)` (`gf2_imul`, CNOT/SWAP
   only; after 4095 positions they return to their start).  Per position, with the sums done in
   place by CNOTs (no copies): `v = sum Lam_i`, `u = sum_odd Lam_i` (`= x Lam'(x)`),
   `w = sum Omega_k x^(k+1)`; `flag = (v == 0)` (11 ANDs); `mu = flag AND u` (12 ANDs);
   `y = 1/mu` (75 Toffoli `init_gf_inverse`, Codex tower-field inverse); then
   `gf2_phase_by_product(w, y, mask=E_j)` = `(-1)^popcount(e_j & M_j)` for 0 Toffoli, since at a
   root `e_j = w/u` (Forney, narrow sense, char 2).  Everything is then undone for free.
   The inverse sits behind `_Inverse` (`inverse="codex"` for GF(2^12), `"kickmix"` for others).
D. The in-place `Omega` is undone by the exact reverse (no MBU: the register is not fresh):
   `k = 0..34` ascending, `S_k ^= sum_{i>=1} Lam_i S_{k-i}` (lower `S` already restored), then
   divide by `Lam_0` (`tmp = g S_k`; `S_k ^= Lam_0 tmp`; swap), `g` recomputed and deleted around
   the pass.  41,970 Toffoli (the previous free uncompute is gone).  Reproduced exactly by
   `omega_inplace_forward/reverse` in the classical model.
E. **Reverse BM**: steps `69..0` run the exact inverse of A (the update is XOR, so it is its own
   inverse; `f_r` is cleared by re-running the same `xor_flag`; `slot_r` by the same HMR
   fix-up as `Omega`).  `Lam` returns to 1; every ancilla is 0.

## Round 3: own 42-AND multiplier, masked in-place Chien inverse

**Multiplier** (`vqcc/gf4096_mul.py`, `ixor_mul42(b, x, y, target)`: `target ^= x*y`, 42 Toffoli
instead of kickmix's 63).  A bilinear algorithm of rank 42: kickmix's `GF(2)[X]/(X^12+X^6+X^4+X+1)`
is mapped GF(2)-linearly onto `GF(8)[z]/(z^4+z^3+1)` (`GF(8) = GF(2)[r]/(r^3+r+1)`); the degree-6
product of two cubics over GF(8) is fixed by its values at `0, 1, r, r+1, r^2, r^2+1, inf`; each
pointwise GF(8) product is the 6-AND Karatsuba formula on the forms `a0, a1, a2, a0+a1, a0+a2,
a1+a2`; interpolation, reduction and the map back are linear.  So `x*y = XOR_k <f_k,x><f_k,y> out_k`
for 42 constant triples (`MUL42_TRIPLES`; the identity is checked on all 144 basis pairs, which by
bilinearity proves all 2^24 pairs, and the table is re-derived from the construction in the
tests).  Circuit per product: a few in-place CNOTs make one qubit of `x` (and of `y`) hold
`<f_k, .>` (precomputed greedy schedule), `init_and` into one clean ancilla, CNOT the ancilla into
the bits `out_k` of `target`, `del_and` with the same two qubits; one CNOT network at the end
restores `x` and `y`.  Registers stay in kickmix's polynomial basis (so `gf2_phase_by_product`,
`gf2_imul`, MBU sums keep working).  534 CNOTs + 42 `init_and` + 42 `del_and` per product (kickmix:
579 instructions).  Used for the BM d-sums and updates, `c = slot/b` (fresh register; deleted
for free by `HMR` + `gf2_phase_by_product(slot, 1/b)` like `mbu_sum`), the Omega products and both
rescale products.  `DqiParams(multiplier="mul42"|"kickmix")`; for other degrees "mul42" runs the
same engine with a schoolbook table (small-field tests only).

**Q in B/D.** The multiplier needs one AND ancilla, and B/D were at 2,730 already (inverse 87 +
`tmp` 12).  `1/Lam_0` is now computed **in place on `Lam_0`, then `Lam_0` is moved back to the
polynomial basis** while `g` lives (`init_gf_inverse(..., in_place=True, readable=True)`: the
poly->tower CNOT network is undone after the last AND and re-applied before deletion; the AND
inputs are the tower coordinates, which are intact).  75 instead of 87 qubits, same 75 Toffoli,
so B/D peak 2,631 + 75 + 12 + 1 = 2,719.

**Chien.** Round 2 per position: zero test 11 + `mu = flag AND u` 12 + inverse 75 = 98.  Now the
tower inverse runs **in place on `u`** (idle while `y` lives, restored on deletion) and only the
3-bit GF(8) inverse at the bottom of the tower (`x -> x^6`) is ANDed with the flag
(`init_gf_inverse(..., mask=flag)`, 3 `init_and`, deletion free).  Every later tower stage is a
product with that value, so `y = 1/u` at a root and `y = 0` elsewhere (tested on all 4096 inputs
x flag).  11 + 75 + 3 = **89** per position (-36,855 T), Chien peak 2,631 + 11 + 78 = 2,720.

| section | round 2 T | round 3 predicted | round 3 measured | peak Q (cumulative) |
| --- | --- | --- | --- | --- |
| alloc | 0 | 0 | 0 | 2,631 |
| A forward BM (3,885 products, 70 inverses, flags) | 275,116 | 275,116 - 3,885 x 21 = 193,531 | **193,531** | 2,719 |
| B Omega in place (665 products + inverse) | 41,970 | 665 x 42 + 75 = 28,005 | **28,005** | 2,719 |
| C Chien (4095 x 89) | 401,310 | 364,455 | **364,455** | **2,720** |
| D Omega undo | 41,970 | 28,005 | **28,005** | 2,720 |
| E reverse BM (1,995 products, 70 inverses, flags) | 156,046 | 156,046 - 1,995 x 21 = 114,151 | **114,151** | 2,720 |
| **total** | 916,412 | 728,147 | **728,147** | **2,720** |

(A: d-sums 1,890 + updates `sum_r (min(r+1,35)+1)` = 1,925 + 70 `c`; E: 1,925 + 70, the slots are
cleared by MBU.)  43.2M instructions (round 2: 42.5M).

## Round 3b: BM update bound, 66-AND inverse, streamed inverse

Design inputs: the Codex design memo (round 3; rank-15 GF(64) triples, the BM bound and the
streamed-inverse schedule, all prototyped classically).  Implemented, tested and measured here.

**B1 BM update degree bound** (`DqiParams(bm_bound="half")`, `vqcc.dqi_decoder_model.update_top`).
The update `Lam_i += c Bt_i` runs over `i = 0..ceil(r/2)` instead of `0..min(r+1, t)`, forward and
reverse identically.  Proof (L = length before step r): if `c = 0` every omitted product is 0,
even where the cyclic `Bt` wrapped; if `c != 0` with no swap then `d != 0`, so `2L > r`, and the
`Bt` used is `x^(r-r') B` with `deg <= r + 1 - L <= ceil(r/2)`; with a swap the `Bt` used is the
old `Lam`, `deg <= L <= floor(r/2)`.  The degree bounds are those of the textbook BM, which the
cyclic window equals whenever `c != 0` (`test_bound_windows`).  **Promise-specific** (syndromes
of <= 35 errors): `bm_forward` asserts on every step that each omitted `c*Bt_i` is 0; run on all
weights 0..35 (random and targeted: consecutive, wrap-around, spread positions, equal values),
four instance sizes, and 20,000 verifier-distributed shots (`VQCC_DQI_MODEL_SHOTS=20000`, MS-A2).
Products per pass 1,925 -> 1,295: -1,260 x 42 = **-52,920 T**, Q unchanged.  The CSWAP range is
NOT shrunk: in 37,777 of 37,791 sampled swaps there is a nonzero coefficient at `ceil(r/2)+1`,
and after an initial zero run `deg Bt = r + 1 - L` can reach `r + 1`.  The discrepancy range
cannot use the bound either (a zero run makes `L` jump to `r + 1`).

**B2 66-AND inverse** (`init_gf_inverse(..., gf64="rank15")`, `DqiParams(inverse_gf64=)`).  The
three 18-AND Karatsuba GF(64) products of the tower inverse are replaced by a symmetric rank-15
bilinear formula (`_F64_RANK15`, wire order `p0,p1,p2,q0,q1,q2`): `p + q v` regrouped as a
quadratic over GF(4), evaluated at the five projective GF(4) points, three ANDs per point,
interpolation and reduction mod `r^3+r+1` folded into the output masks.  Per product: expose
`<fx,left>` and `<fy,right>` on one wire each (CNOTs), `init_and` into a retained target; the 15
targets are then CNOT-transformed in place so the first six hold the product.  15 + 6 + 3 + 6 + 6
+ 15 + 15 = **66** ANDs (75 before), 9 fewer retained qubits.  4,237 inverses (140 BM, 2 Omega,
4,095 Chien): **-38,133 T**.  Tests: the formula on all 64^2 pairs; the circuit inverse on all
4,096 inputs (in place, out of place, readable, masked x flag) for both variants, clean workspace,
no surviving phase; op-stream scan.

**B4 streamed inverse** (`init_gf_inverse(..., streamed=True)`, `DqiParams(inverse_streamed=)`).
Only the semantic tower nodes are kept: norm `n` (6), GF(8) norm `s` (3), `t = s^6` (3; masked
`flag*t` +3 in Chien), `n^-1` (6), output (12) = **30** qubits (+1 rolling AND ancilla at the
peak) instead of 66.  Each node is `z_o = XOR_k [o in out_k] <l_k,L><r_k,R>` + linear terms over
live registers (write `z = N + Lin`: `N` the AND terms, `Lin` the linear ones); every term goes through ONE ancilla: expose the forms, `init_and`, CNOT into the
node bits, `del_and` at once (the ancilla still equals the AND: the usual CZ fix-up), restore.
Deletion in reverse topological order (L, R still live): undo the linear terms (the register then
holds `N = z + Lin`), `HMR` every node bit (outcomes `m_o`), then for each term one CZ between the
two exposed form wires, classically conditioned on `c_k = XOR_{o in out_k} m_o` (a classical-bit
parity), which cancels the phase `(-1)^(sum_o m_o N_o)` (the measured value is `N`, not `z`).  Same 66 Toffoli.  Omega no longer holds the inverse: `1/Lam_0` is computed
in place, CNOT-copied to a 12-qubit `g`, the inverse deleted; at the end it is recomputed once to
CNOT `g` back to |0> (then `HMR`, outcome-independent): +66 T per Omega pass, **+132 T** total.
Tests: all 4,096 inputs (x flag) in every mode, no phase survives deletion, workspace clean, the
rolling ancilla the only transient qubit; small integrated degree-12 circuits (n = 4, 6); scan.

| section | round 3a T | B1 | B2 | B4 predicted | B4 measured | B4 peak Q (cumulative) |
| --- | --- | --- | --- | --- | --- | --- |
| A forward BM | 193,531 | 167,071 | 166,441 | 166,441 | **166,441** | 2,674 (2,631 + 30 + `c` 12 + 1) |
| B Omega in place | 28,005 | 28,005 | 27,996 | 665 x 42 + 2 x 66 = 28,062 | **28,062** | 2,674 (2,631 + `g` 12 + 30 + 1) |
| C Chien (4095 x) | 364,455 (89) | 364,455 | 327,600 (80) | 327,600 | **327,600** | **2,676** (2,631 + 11 + 33 + 1) |
| D Omega undo | 28,005 | 28,005 | 27,996 | 28,062 | **28,062** | 2,676 |
| E reverse BM | 114,151 | 87,691 | 87,061 | 87,061 | **87,061** | 2,676 |
| **total T** | 728,147 | 675,227 | 637,094 | 637,226 | **637,226** | |
| **Q** | 2,720 | 2,720 | 2,711 | 2,676 | **2,676** | |

Official per milestone (MS-A2, `official_full: true`, 3 salts, 0 value / 0 phase errors,
eps+ 8.66e-4, R 1.19126):

| milestone | commit | Q | T | score | ratio | sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | b570b18 | 2,720 | 675,227 | 5,951,060,107,094.85 | 4.1067x | `e576fb05...4203d7` |
| B2 | 8a8bd05 | 2,711 | 637,094 | 5,577,881,440,475.23 | 4.3815x | `c31d46b2...b07f` |
| B4 | 3bc3408 | 2,676 | 637,226 | 5,435,912,212,891.75 | **4.4959x** | `7a359348...ca0a` |

B3: `tasks/dqi/generate.py` now records `DqiParams.variant()` (every resolved option) as the
report `params`.

### Round 3: considered, not done

* Normalising `Lam` by `1/Lam_0` (so Omega needs no rescale, `v` gets `+1` by an X) costs 35
  in-place scalings = 70 products, exactly the 70 rescale products it saves.  Computing
  `Omega/Lam_0` with an MBU-cleared `tmp` saves one product per k but Forney then needs an extra
  product per Chien position.  Neither helps.
* Chien Q (round 3a numbers): 89 qubits live per position (11 tree + 75 + 3 + 3 masked).  In
  round 3b (streamed inverse) this is 11 + 33 + 1 = 45 per position (peak Q 2,676), and the
  argument below is unchanged.  Masking the GF(8) input
  instead of the output, or folding the flag into the last tree AND, needs the same 3 extra
  qubits or more ANDs; 1 Q is worth ~0.07%.
* Step 0 has `Lam_0 = 1` known, so its d-product could be CNOTs (-42 T, 0.006%): not worth a
  special case.

## Chien skip: `chien_skip=70` (the default)

Merged in PR #66 (main `a5edbc7`), submitted as Kaggle submission 10 (ref 59506528, public 8.46512).  Round 6 with the Chien body omitted at
positions `J = {0..69}`; the position advances (constant multiplications) stay.
`vqcc/dqi_chien_skip.py`.  `DqiParams.chien_skip=None` (auto) is 70 on the pmjb rev-6 circuit and
0 elsewhere (small instances, BM decoders, `ROUND5`); `DqiParams(**ROUND6)` /
`generate.py --chien-skip 0` writes the round-6 `.kmb` (`371bc572...`) byte for byte.

**Identity.**  `S = H e`, and the 70 x 70 block of `H` on `J` is a scaled Vandermonde matrix, so a
unique `a` has `(H^T a)_j = M_j` for `j` in `J`.  With `M' = M + H^T a`:
`<e, M> = <S, a> + <e, M'>` and `M'_J = 0`, for every error `e`, with or without errors on `J`.
The circuit first applies `(-1)^<S,a>` (Z gates on the syndrome qubits), then scans with `M'_j`.
`a` and `M'_j` are parities of the `E_0..E_69` bits, computed from 105 8-bit parity tables with
CNOTs on classical bits; the `E` registers are not modified.  No Toffoli, no qubit.

**What is and is not equal to round 6, and why it is the default.**
* Qubit values: equal on every input (the body is compute / phase / uncompute).
* Phase: equal on every input the decoder decodes correctly.
* In general (model-clean rows) the two phases differ by exactly `<S + H ee, a>`, `ee` being the
  error the scan finds.  So **on inputs the decoder already gets wrong, and on tapes that are not
  syndromes of <= 35 errors, the phase is not round 6's**: the circuits are not shot-for-shot
  identical.
* Expected failure probability cannot increase: a wrong decode of `e` fails with probability 1/2
  over uniform `M` (0 if `e + ee` lies inside `J`), in round 6 with 1/2; value failures are the
  same rows.  (Confirmed in the Codex review.)
* This bound is about expectations.  The failure counts at the three official salts are
  **measured, not proven**: the verifier seeds its shots from the circuit hash, so round 6 and
  this circuit are scored on different draws.  Total failures per salt are 1 / 0 / 0 for both
  (at `""`: a value error here, a phase error in round 6).

**Measured** (official verifier, MS-A2, `official_full: true`, 2026-12-07,
`tasks/dqi/generate.py` with the default flags at the time (= `--decoder pmjb` since gu7); 102,400
shots per salt):

| salt | status | value / phase errors | Q | T | R | score | ratio | circuit sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `""` | PASS | 1 / 0 | 1,048 | 1,598,949 | 1.19673 | 2,101,618,579,823.79 | **11.6289x** | `36ea019f1174e0db0be016a11a33d52a6edf8c19d3702bddfa338bd9a5456719` |
| `noetl-s1` | PASS | 0 / 0 | 1,048 | 1,598,949 | 1.19126 | 2,092,010,720,864.72 | 11.6823x | same |
| `noetl-s2` | PASS | 0 / 0 | 1,048 | 1,598,949 | 1.19126 | 2,092,010,720,864.72 | 11.6823x | same |

62,091,389 operations, 75,941 classical bits (round 6: 57,068,264 operations).  The same sha256
and numbers came out of the earlier explicit `--chien-skip 70` run.  Redrawing the verifier's
shots and running the op-program model gives 1 / 0 / 0 model-dirty rows: the one value error is
the known approximate decoding.  Against round 6 (11.5883x): T -5,600 (70 x 80), +0.35%.
Geometric mean with invsqrt 11.0899x and dfthcsos 4.7037x: **8.4652x** (local calculation =
cbrt(11.0899 x 11.6289 x 4.7037); with round 6, main `78ac785`: 8.4553x, Kaggle submission 9,
public 8.46819).

Tests: `tests/test_dqi_chien_skip.py` (includes both `.kmb` hashes).

## Round 6: peak-qubit shave of pmjb (`pmjb_rev=6`, `pmjb_qcap=1048`)

Round 5's peak (1,084) sat in the chunk cv transform: S 840 + X window 144 + three words (c,
1/Gamma, 1/gamma) + ~30 decision bits + the 34-qubit masked streamed inverse.  Round 6 changes
how values are held and when: `build_j_stage(rev=6)` / `build_continuants2(rev=6)` produce the
same J tape, growth bits, Lambda, Omega, dirty flags and round trip as round 5 on every row
where two value assumptions hold (below); what is derived and what is measured is in "Round 6:
equivalence with round 5".

* **Fused inverse** (`gf4096_inverse.xor_gf_inverse`): `t ^= 1/x` streams the 30 rank-one
  terms of the output node straight into the target (tower output masks mapped to the
  polynomial basis), so the 12-qubit `y` node is never held: 19 extra qubits (22 masked)
  instead of 31 (34), same 66 (69) Toffoli.  **Lean** variant (above the water level only):
  `s` (and, masked, `t`) is deleted once its successor exists and recomputed for the deletion:
  16 extra qubits for +6 (+9 masked) Toffoli.
* **c in the constant-1 word** (`_cv_step6`): on active rows B[0] (B[1] after a gap, swapped in
  under PG) holds the constant 1 (an assumption, probe `cB`); it is zeroed and receives `c = gamma/Gamma` itself, so `c` has
  no register.  `1/c` is masked; B is scaled by a controlled product, a controlled swap and a
  free MBU of the old word (which is `1/c * new` on every row).  `1/gamma` erases `1/Gamma` and
  the two are merged at once (the old register is 0 on every row), its later uses are
  controlled by the slot bit instead.
* **Bits live only where used**: nf1/nf2 and `normal` only for dn/inv/div, `rm` only around its
  permutation, `tb`/`z0m`/`z1m` deleted after `nterm` and recomputed for its deletion.
* **Leftover word released**: after cv one word of X is 0 or 1 (an assumption, probe `left`;
  never violated on a measured verifier shot); its bit 0 is kept in one qubit (op `wb`, a
  CNOT) and the word is freed for dn/rot/inv/div.  Where it is >= 2 the free fails the model's
  release check (the row is dirty) and the circuit HMR-releases a nonzero word: a value error.
* **MBU scaling in the continuants** (`_scale_mbu`): `c' = c` on active rows and 1 elsewhere
  (one CNOT), so the in-place scaling is unconditional: `t = c r`, swap, and the old word, now
  in `t`, is deleted by HMR + phase fix-up (the measured qubits are scratch, never a tape
  word): 42 Toffoli per word instead of 96 forward / 54 mirrored (continuants 164,265 ->
  130,665, reverse 134,872 -> 127,732).
* **Water level** `pmjb_qcap` (`lower_peaks`): every op whose live qubits + transient exceed
  it uses the low-qubit variant: controlled products become `ixor_cmul63` (the control ANDed
  into the three base forms per evaluation point of the 42-AND multiplier: 63 Toffoli, 4 extra
  qubits instead of 54 and 13), inverses the lean schedule.

Model sweep (exact `cost()`, Q^2 T vs round 5, same R):

| `pmjb_qcap` | Q | T | projected ratio |
| --- | --- | --- | --- |
| None | 1,057 | 1,589,897 | 11.497x |
| 1052 | 1,052 | 1,598,519 | 11.544x |
| 1050 | 1,050 | 1,603,181 | 11.554x |
| **1048** | **1,048** | **1,604,549** | **11.588x** |
| 1046 | 1,048 | 1,605,341 | 11.583x |
| 1040 | 1,048 | 1,610,219 | 11.548x |

Below 1,048 the floor is the live set itself: chunk-inv (X 11 words, D0, D1, 1/Gamma, the row
word, 24 bits = 1,044 live + the 4-qubit controlled product) and chunk-cv (1,043 live + 4; the
lean inverse at 1,031 + 16).  Stage counts (circuit = model): J 509,276 per direction,
continuants 130,665 / 127,732, Chien 327,600: **T 1,604,549**, **Q 1,048** (both asserted).

Checks: `tests/test_dqi_pmjb.py::PmjbModel.test_rev6_equals_rev5_row_by_row` (3,000 verifier
shots, 500 random tapes, the measured failures, every GF(4) n = 10 tape incl. ~240k dirty
rows), a one-off scan of 20,000 verifier shots, m = 2..7, 2^17 GF(4)/GF(8) tapes and every GF(8)
promise error (all equal); the small-field op-program tests now run rev 6;
`scripts/dqi_pmjb_full_check.py --shots 4096 --random 1024` (the circuit in kickmix vs the
model: 5,125 shots, 0 value / 0 phase mismatches); exhaustive `xor_gf_inverse` (fused, lean,
masked) and `ixor_cmul63` tests; `DqiParams(**ROUND5)` writes the round-5 `.kmb` (sha
`bb243cfa...`) byte for byte.  Physical validity is unchanged: the new measurements are
`del_and` / node deletions (HMR + conditioned CZ) and MBU of scratch registers; the forward
op-stream scan (no HMR on a syndrome qubit, every `R` after HMR/R) passes on the round-6 circuit.

### Round 6: equivalence with round 5 (what is derived, what is measured)

The rescheduling parts (fused / lean inverses, bit lifetimes, the early 1/Gamma merge, MBU
scaling, the `qcap` rewrite) hold the same values by construction.  Two parts rely on values of
the row, and the model checks them with probes (`Prog.probe`, `Exec(probe=True)`; not ops, so
the circuit is unchanged):

* `cB`: the constant word of B is 1 on the active rows of each cv step (c is written into it).
  **Derived where c != 0**: round 5 releases its `c` register after `c ^= c * b` (b = that word,
  scaled), which is clean iff b == 1, so a `cB` failure with c != 0 is already a round-5 dirty
  row at that op; where b == 1 both hold c from then on.  The premise c != 0 (probe `iG`:
  1/Gamma != 0 on active rows) holds on every verifier shot checked but fails on some random
  non-promise tapes, so the c = 0 case is not derived.
* `left`: the leftover cv word is 0 or 1.  **Not derived**.

Measured (`scripts/dqi_pmjb_decoder_rates.py --compare`, which runs `DqiParams(decoder="pmjb")`'s programs (`DqiParams()`'s before gu7) and
`DqiParams(**ROUND5)`'s on the same shots and compares each row; MS-A2, nice, 366 s):

| seed (10^6 verifier-distributed shots each) | round 5: dirty / clean-wrong | round 6: dirty / clean-wrong | rows dirty or wrong in only one | clean rows with different values | probe `cB` / `left` failures |
| --- | --- | --- | --- | --- | --- |
| 20261204 | 2 / 5 | 2 / 5 | 0 | 0 | 0 / 0 |
| 20261205 | 2 / 3 | 2 / 3 | 0 | 0 | 0 / 0 |
| 20261206 | 0 / 1 | 0 / 1 | 0 | 0 | 0 / 0 |
| 20261207 | 3 / 2 | 3 / 2 | 0 | 0 | 0 / 0 |
| **pooled, 4 x 10^6** | **7 / 11** | **7 / 11** | **0** | **0** | **0 / 0** |

So on these 4 x 10^6 shots round 6's failure rates are round 5's to the row (decoder failures
18 = 4.5e-6, value 7, clean wrong 11, classified phase 2, expected 0.32 verifier errors per
run; the table in "Round 5: approximations").  Off the promise distribution the assumptions do
fail: on sparse random GF(4096) tapes, and on random GF(8) / GF(16) tapes (thousands of `cB`
rows), every violating row is dirty in round 5 already and dirty in round 6 (equal dirty sets,
equal values on clean rows): `PmjbModel.test_rev6_assumption_violations_are_round5_dirty`.  A
violating row is a VALUE error in the circuit, never a phase-only error:
`PmjbCircuit.test_rev6_assumption_violations_are_value_errors` runs 13 constructed tapes on which
`cB` or `left` fails while the row is still clean through the kickmix circuit under 3 HMR seeds
(value error on every one).  Not shown: that no GF(4096), n = 70 promise row outside the
measured shots violates an assumption without round 5 failing too; if one did, it would be a
value error (dirty release), not a silent phase error, as far as the constructed inputs show.

## Round 5: packed J-fraction, block-Moebius chunks (`decoder="pmjb"`)

Own design (no competitor circuit was read; `portfolio/` untouched).  Model:
`vqcc/dqi_pmjb_model.py` (a static reversible op program on named 12-bit registers, a numpy
executor that checks every erasure and every release, and a gate-level cost counter).  Circuit:
`vqcc/dqi_pmjb_circuit.py` (one op = one `_Builder` primitive: `ixor_mul42`, MBU `mbu_sum`, the
streamed masked inverse, zero-test trees, `init_and`/`del_and`, CSWAP).  The circuit is the
model's op list emitted 1:1, so the model's Toffoli count per stage equals the circuit's, and its
peak-qubit counter (per-op emitted transients) equals the emitted peak (1,084; asserted).

**Idea.**  Instead of Berlekamp-Massey on separate `Lam`/`Bt` registers (round 4: S 840 + 864 +
stack), the syndrome tape itself is transformed in place into the J-fraction (continued fraction
with `x`-linear partial quotients) of `S(z)`: level `k` stores its pivot `gamma_k` and
`beta_k` in tape words `2k, 2k+1`.  Then the tail-first continuants turn the tape into `Lambda`
(t words + one constant-1 word) and `Omega` (t words) in place, Chien runs unchanged on those
registers, and both stages are mirrored.  No register of size t is ever held besides the tape.

* **J stage (cap 1).**  Level `k` = series inversion of the remaining tape (`c^2 / T` in place).
  A zero pivot (`gamma_k = 0`) is a *gap block*: lookahead of one level (`off_k`: word `2k` zero,
  word `2k+1` not), the next level is skipped (`inside`).  Exactly the per-level J of
  `vqcc/dqi_pmj_model.j_forward(cap=1)`.
* **Block-Moebius chunks (m = 5).**  Per-level inversion costs `O(N^2)` per level.  Five levels
  are done as one Moebius map on the right part: the 2m+2 = 12 left words are copied (X), J'd
  in place (window J), converted by an in-place head-first continuant transform ("cv") into the
  block's `C` (monic, m words) and `V = Gamma * p^_last` (`Gamma = gamma` of the last level, held as
  `1/Gamma`), the right part gets `Dn = C * T - ...` (dn pass), one series inversion and
  `(V + R) / C` (division).  The cv is then mirrored (X back to its J'd words) and its bits are
  deleted; X is swapped with the tape's left words (the tape now holds the J'd words), the raw
  words in X get the window J and X is cleared against the tape.  A gap block at a
  chunk edge (types a/b, edge `oa`/`ob`, or termination when the series ends) rotates the right
  part by one or two; a chunk that needs one more level grows (`G`, cap one growth per shot: the
  extra two words are parked at the tape end, frozen by `nf1/nf2`).
* **Continuants (tail first, merged slots).**  Monic `M <- (x + v) M + c M_prev`
  (`v = beta/gamma`, `c = Gamma/gamma`, B scaled in place by `c`), a gap block
  `M <- (x^2 + v1 x + v2) M + c M_prev`.  Regular and gap rows share one slot step: two
  controlled word swaps align the gap words, a controlled rotation of A by one position aligns
  the indices, so both share the c-scaling and the v-row and gap rows add one v2-row
  (164,265 T instead of 246,687 for separate steps).  A gap block may sit on the last two
  levels (slot t-1 with D = 0).  Omega = `Gamma * B` in place; `Lambda_0` is a
  constant-1 word.  The same merge in the head-first cv: chunk-cv 122,826 -> 90,690 T.
* **Decision bits.**  Zero tests (11 T each, deletion 11) and AND chains; the cv bits are kept
  lean (only `off`, `al`, level-m tests live) and recomputed for the mirror.

Stage counts (circuit = model): J stage 502,442, continuants 164,265, Chien 327,600 (unchanged,
80 per position), continuants reverse 134,872 (forward fresh products deleted by MBU become
MBU in the mirror), J reverse 502,442: **T 1,631,621**.  **Q 1,084** = S 840 + the J-stage peak at
the cv inverse (X 144 + iG/ig 24 + c 12 + growth/edge bits + the 35-qubit inverse transient).
Net vs round 4: Q^2 0.375x, T 2.41x, R 1.19673 (1 failure) vs 1.2131 (5): **1.120x** better on
the worst salt.

### Round 5: approximations (measured on 4 x 10^6 verifier-distributed shots)

`scripts/dqi_pmjb_decoder_rates.py --round5 --shots 1000000 --procs 8 --seeds
20261204,20261205,20261206,20261207` (MS-A2, nice, 353 s; without `--round5` the script measures
the default round-6 programs, which give the same table row for row, see "Round 6: equivalence
with round 5"): the complete op-program model (J stage +
continuants, exactly the emitted programs; the circuit equals the model shot by shot) on shots
drawn as the verifier draws them.  Every model-clean row is checked in full (Lambda: Lambda_0 = 1,
roots at the error positions, degree = weight; Omega = Lambda * S mod z^t; the Forney value at
every error position): 3,999,993 clean rows, 0 Omega and 0 value mismatches.

Two different rates matter, and the old "7e-6 per shot = phase errors" framing mixed them:

* **Decoder failure rate** (conservative, mask-free): dirty rows + clean rows that decode a wrong
  error.  This is an upper bound on what the verifier can count.
* **Verifier errors**: a dirty row is a VALUE error; a clean wrong decode is a PHASE error only
  when parity(dec & M) != parity(e & M) for the shot's mask M, i.e. with probability exactly 1/2
  (uniform 12-bit mask words, dec != e).  The script draws a mask per wrong row and counts the
  classified phase errors; the expectation below uses the exact 1/2.

| seed (10^6 shots each) | decoder failures | value (dirty) | clean wrong | classified phase (sampled masks) | expected verifier errors / 102,400-shot run |
| --- | --- | --- | --- | --- | --- |
| 20261204 | 7 | 2 | 5 | 1 | 0.461 |
| 20261205 | 5 | 2 | 3 | 1 | 0.358 |
| 20261206 | 1 | 0 | 1 | 0 | 0.051 |
| 20261207 | 5 | 3 | 2 | 0 | 0.410 |
| **pooled, 4 x 10^6** | **18 = 4.5e-6** (95% CI 2.7e-6 .. 7.1e-6) | **7 = 1.75e-6** (0.70e-6 .. 3.6e-6) | **11 = 2.75e-6** (1.4e-6 .. 4.9e-6) | 2 = 0.5e-6 (0.06e-6 .. 1.8e-6) | **0.32** = 0.18 value + 0.14 phase (conservative 95%: 0.14 .. 0.62) |

Intervals are exact (Clopper-Pearson) binomial intervals; the per-run interval combines the
value and wrong-decode intervals end to end (conservative).  The first seed reproduces the
earlier single-seed run (7 / 10^6; same seeds and rows).  The official 3-salt run saw 0 value
errors and 0 / 1 / 0 phase errors, consistent with an expectation of ~0.32 per run (an 18 / 4e6
decoder failure rate would be 0.46 per run if every clean wrong decode were a phase error).

| cause (pooled 4 x 10^6) | count | outcome |
| --- | --- | --- |
| a second chunk growth in one shot (growth is capped at one) | 11 | clean, wrong error (phase error w.p. 1/2) |
| cap-1 J itself fails (zero pivots closer than the lookahead) | 4 | dirty (value error) |
| other J-stage mismatch (two zero pivots two levels apart) | 3 | dirty (value error) |
| continuants | 0 | |

10,879 / 4 x 10^6 shots grow once (handled exactly).  The failures are deterministic in the
error: a replayed failing error fails every time (an adversary choosing these errors fails with
certainty; `tests/test_dqi_pmjb.py` replays the seven seed-20261204 failures).  The failing shots
(seed, row, cause, zero-pivot levels) are in the script output.  Before the continuants supported
a gap block on the last two levels the same seed had 5 more failures.

Checks: `scripts/dqi_pmjb_cv_check.py` (cv vs the exact polynomial algebra, 36k chunk rows, exact
mirror), `scripts/dqi_pmjb_cont_check.py` (continuants vs `sigma_omega_from_tape` and `omega` on
100k shots incl. ~0.7% zero-pivot rows, exact mirror), `scripts/dqi_pmjb_rates.py` (J stage vs
`j_forward`, round trip), `scripts/dqi_pmjb_full_check.py` (the full circuit in kickmix vs the
model, shot by shot: value error == model dirty, phase == the phase of the error Chien/Forney
decode from the model's `(Lambda, Omega)`, raw and verifier-classified; 3,077 shots incl. 1,024
random non-promise tapes: 0 mismatches), `tests/test_dqi_pmjb.py` (model vs references, a
last-two-levels gap shot, the circuit shot by shot incl. a dirty and a double-growth failure
shot, the op-stream scan of the forward half; the two dirty shots under several HMR seeds; model
peak == emitted peak; exhaustive / dense GF(4) and GF(8) op-program checks: every GF(4) tape of
length 10, every GF(8) error of weight <= 5 (450,066), 2^17-row GF(4) / GF(8) tapes with two
growths and at the smallest supported last chunk; the BM / pmjb option validation).

**Physical validity (round 5).**  The only measurements are X-basis `HMR`s: of
measurement-based uncomputation (fresh products `t = x*y` deleted by `HMR` +
`gf2_phase_by_product(x, y)`, `del_and`, the streamed inverse's deletion, zero-test trees) and of
every released scratch register.  A released register is exactly |0> on every MODEL-CLEAN
shot (the model executor checks each release on every shot; on |0> the outcome has no effect
and is unused), so the release HMR has no phase fix-up.  On a model-dirty shot (an
approximation failure: cap-1 J failure, an unsupported gap pattern) a register reaches its
release nonzero: the fix-up-free HMR then randomises the shot's phase, and the mirrored half
no longer restores the syndrome / ancilla registers, so the shot is a verifier VALUE error
(never classified as a phase error).  `tests/test_dqi_pmjb.py` runs the two measured dirty
shots under several HMR seeds: value error every time, classified phase 0, raw phase random
(both outcomes occur).  The reversibility and zero-release statements therefore hold on
model-clean shots only; making every release zero or phase-corrected on the failure branches
too would need reversible failure detection / routing, which round 5 does not do (the
failure branch is a counted value error).  Every `R` follows an `HMR` or is a first use
(op-stream scan in `tests/test_dqi_pmjb.py`).
No syndrome-dependent qubit is measured in the Z basis or branched on: every data-dependent
choice (gap blocks, chunk edges, growth, nulls, termination) is a quantum control bit from zero
tests and AND chains, recomputed and uncomputed reversibly.  Classical control reads only the
`E_j` input bits (the final phase mask) and HMR outcomes (phase fix-ups).  No `Z_POW`.

### Round 5: considered, not done

* **Word-level K-transducer cell** (`scripts/dqi_kcell_cost.py`, in git history at 18902f7): the
  generic block of the right-to-left prepend transducer as an exact word-level reversible cell
  ("Bd1c": 582 T + 22 zero tests, verified on 10^5 random GF(4096) inputs).  Projected over the
  ~1,173 block visits per shot it does not beat the block-Moebius J stage; not built.
* The abandoned probes of rounds 4-5 (Clifford scan, SolveO, prepend transducer, K-cell) were
  removed from this branch to keep the PR to the shipped decoder; their code and findings stay in
  git history (c7edc82: Clifford scan / SolveO / prepend transducer README findings, 18902f7:
  K-cell).

## Round 4: slot-free Berlekamp-Massey (`bm="slotfree"`; the default until round 5)

Model: `vqcc/dqi_slotfree_model.py` (register-level, scalar; full design and the erasure proofs
in its docstring) and `vqcc/dqi_slotfree_batch.py` (numpy, for the rates).  Circuit:
`_Builder.build_slotfree` / `sf_round` in `vqcc/dqi_circuit.py`.  Round 3b kept a per-step
discrepancy "slot" and a swap flag for the Bennett uncompute: 70 x (12 + 1) = 910 garbage qubits.
Round 4 keeps none.  It is an own design; four ideas were taken from Gu et al., arXiv:2610.22367
(signed length counter, tie -> replace, a small history stack, adaptive per-round windows), not
code.

* **Signed counter.**  `D = r - 2L` replaces `L`, stored as `Dreg = D + 2^(b-1)` in `b` bits
  (`bm_dbits`, default 7).  A replace is `D -> -D - 1`, i.e. a bitwise NOT; otherwise `D + 1` (a
  controlled 7-bit increment).
* **Tie -> replace, no b register.**  A round with `Delta != 0` replaces when `D >= -1` (the
  textbook rule is `D >= 0`).  With the invariant `Lam_0 * delta_B = 1` the old discrepancy `b` is
  never stored: `alpha = Delta * Lam_0` and the update multiplier is `M = alpha` (retain) or
  `1/alpha` (replace, after `cswap(Lam, Bt)` over the swap window), using
  `Lam += M * Bt` over `i <= ceil(r/2)` (the round-3b bound, exact).
* **Reversible without history.**  After the update `alpha = Bt_0 * G` with
  `G = f ? 1/Lam_0 : 0` (a masked inverse), so `A` is erased by MBU; the replace flag is
  recomputed as `f = (Bt_0 != 0) and (D_new <= 0)`; the reverse pass recomputes both and runs the
  round backwards.  The only lossy case is a retain when `D <= -2`, which happens only after a zero
  discrepancy ("push round", 0.73% of shots).  There `alpha` is pushed onto a `bm_depth`-entry
  stack (default 1 word), and the stack top is pushed out on a second such round.
* **Adaptive windows.**  Discrepancy sum over `i <= min(r, t, ceil(r/2) + bm_dslack)`, swap over
  `i <= min(r + 1, t, ceil(r/2) + 1 + bm_sslack)` (defaults 1 and 0).
* Omega (in place), the masked Chien inverse and the final phase are unchanged from round 3b.

Live registers: S 840 + Lam 432 + Bt 432 + Dreg 7 + stack 12 = 1,723, plus a 47-qubit round
peak = **Q 1,770** (round 3b: 2,676).  T per stage: forward BM 146,372, Omega 2 x 28,062, Chien
327,600, reverse BM 146,302 = **676,398** (round 3b: 637,226 with BM 166,441 + 87,061; the
reverse pass no longer just erases stored slots but recomputes `alpha`, `1/alpha` and the masked
`1/Lam_0` each round: BM +39k T in total).  Net 2.115x on the worst salt: Q^2 0.4375x,
T 1.0615x, R(5 failures) / R(0) = 1.0183x.  `scripts/dqi_stage_costs.py`
prints the per-stage counts.

### Round 4: approximations (approximate decoding; measured on 10^6 verifier-distributed shots)

Shots drawn as in the verifier (error weight from `optimal_dqi_weights(4095, 35, 12, 2016)^2`,
uniform positions and nonzero values), `scripts/dqi_slotfree_rates.py` (8 processes, MS-A2,
seed 20261204), in the batch model, which `tests/test_dqi_slotfree_model.py` checks against the
scalar model and the circuit tests check shot by shot against the simulator.

| approximation | default | measured failure rate | exact setting |
| --- | --- | --- | --- |
| push-stack depth (a 2nd push round in one shot overflows depth 1) | `bm_depth=1` | **32 / 10^6 = 3.2e-5** (push rounds per shot: 0 on 99.2652%, 1 on 0.7316%, 2 on 3.2e-5, 3+ never; depth 2: 0 / 10^6, but NOT exact) | `bm_depth=None` = t - 1 = **34** (proven, tight) |
| discrepancy window `ceil(r/2) + 1` | `bm_dslack=1` | 0 / 10^6 (slack 0 fails 0.71%) | `bm_dslack=None` |
| swap window `ceil(r/2) + 1` | `bm_sslack=0` | +4 / 10^6 at depth 2; inside the 32 at depth 1 | `bm_sslack=None` |
| 7-bit D register (wraps only for <= 3 errors, probability 7e-21) | `bm_dbits=7` | 0 on the distribution; 5 / 30,000 random 2-error inputs, 0 for 0, 1, 3, 4, 5 errors (`scripts/dqi_dreg_wrap.py 30000`) | `bm_dbits=None` (8 bits) |

Total default rate 3.2e-5 per shot: about 3.3 value failures per official run; R rises from
1.19126 (0 failures) to about 1.2056 (3 failures), 1.2%.  The measured rates are for the
verifier's distribution; adversarial promised inputs can fail with certainty (below).

**The exact decoder needs depth t - 1 = 34** (an earlier version of this README claimed depth 2;
the Codex review found the counterexample `{0: 1, 585: 1198, 1170: 1, 1755: 937}`: three push
rounds 4, 5, 6 with nonzero alpha, `round 6: A erasure` at depth 2 with full windows and exact
D).  Proof (`vqcc.dqi_slotfree_model.exact_depth`): with exact windows every round is a valid BM
step, so `L` is the linear complexity of the syndrome prefix, nondecreasing, ending at
`nu <= t`.  A replace with `D_old = r - 2L` jumps the length by `dL = D_old + 1` and leaves
`D = -dL`; push rounds never replace and add 1 to `D`, so each positive jump is followed by at
most `dL - 1` push rounds and a tie replace (dL = 0) by none: push rounds <= sum (dL - 1) <=
`nu - 1 <= t - 1`.  The forward pass never pops, so push k evicts push k - depth, and depth
t - 1 never evicts a nonzero entry.  Tight: `max_jump_error` (S_0..S_{t-2} = 0, the Vandermonde
kernel) jumps 0 -> t at round t - 1 and pushes in all rounds t..2t-2 with a nonzero first alpha,
so depth t - 2 fails.  Tests (`tests/test_dqi_slotfree_model.py`): the counterexample (depth 2
fails, 3 decodes), max-jump inputs on the full instance (33 fails, 34 decodes and reverses),
EVERY input with <= t errors for GF(8) (1,079) and GF(16) (1,559,476: t - 1 = 2 never fails,
depth 1 fails on 6,300), adversarial GF(32)/GF(64).  `scripts/dqi_stack_bound.py` prints it.

`DqiParams(**SLOTFREE_EXACT)` (`bm_depth=None`, full windows, 8-bit D; `generate.py --bm-exact`)
is exact for every promised input: **Q 2,167, T 790,214** (static counts; full windows and 8-bit
D alone give Q 1,771 / T 734,774, and the 33 extra stack words add 396 qubits and 33 x 12 CSWAPs
per push in each direction, +55,440 T).  Against the default worst salt that is
(2,167/1,770)^2 x 790,214/676,398 / R(5)/R(0) = 1.72x worse.  One official run (MS-A2,
`generate.py --bm-exact --salts ""`, `official_full: true`, default salt only, 102,400 shots):
Q 2,167, T 790,214, 0 value / 0 phase errors, score 4,420,478,382,905.79, **5.53x** the
reference (circuit sha256 `d2a92e3d...448a1`; not a candidate).  `bm="bennett"` (round 3b, 4.4959x) is the other exact decoder.
Neither is taken: the default's approximations cost 1-2% on R.

**How failures show up.**  With the default windows (`bm_dslack=1`, `bm_sslack=0`), every
approximation failure we know of is a failed erasure identity (stack overflow, the 7-bit D wrap)
and leaves an ancilla dirty, so the verifier counts a VALUE error (too-narrow windows can instead
give a clean wrong locator, see the end of this paragraph).  Such a shot usually carries a phase fault too: the MBU correction of the failed erasure
is omitted, so its HMR adds a measurement-dependent phase (the targeted circuit tests in
`tests/test_dqi_slotfree_circuit.py` see a raw phase fault on 42/64 overflow and 7/16 D-wrap
shots).  The verifier counts a phase error only on value-clean shots, so **"0 phase errors"
means zero separately classified phase errors**, not that the value-dirty shots had a correct
phase.  The 7-bit wrap fails by eviction: a wrapped `D` looks like `D <= -2`, so the wrapped
rounds are false push rounds (alpha = 0); `{1574: 3071, 179: 3193}` pushes a real alpha at
round 2 and its false push at round 68 evicts it into `A` (a wrapped round meeting
`Bt_0 != 0` would also fail, at the replace-flag erasure; not seen in 30,000 inputs).  A clean
WRONG locator (only with too-narrow windows, e.g. `bm_dslack=0`) is not a value error: the
circuit applies the phase of the error that Omega + Chien/Forney decode from it (tested per
shot); the batch model counts it as a failure although it is wrong only with probability ~1/2.

### Round 4: considered, not done

* **Psi-Chien** (a phase-only Chien scan with `Psi = B^2 + z A^2` from a half-degree EEA on the
  even/odd parts of Lam, ~23 T per position instead of 80): the EEA and zeroing `S_35..S_69` to
  make room cost ~50k T per direction; the estimated net is only 7-12%, for a large new circuit.
* **Stage 2** (Lam / B inside the syndrome registers, Q ~1,000): see the design memo summary below.
  The probes in `vqcc/dqi_stage2_probe.py` confirm the two facts it rests on (an evaluator `Omega'`
  from the last `L` syndromes only, and backward-recurrence erasure of dead syndromes); the
  practical static layout reaches about 108 words (Q ~1,360), not ~75; not built in this round.
  Probe (300 shots, weights 20-35): Omega' decode 300/300, recurrence 300/300; before convergence
  the erasure alignment is static (`L = ceil((r+1)/2)`) on 16,342 of 16,350 steps, so the
  estimated net is ~1.3-1.45x (+~100k T for Q ~1,360).
* **Clifford scan** (probe `scripts/dqi_clifford_scan_probe.py`, 100,000 verifier shots; removed
  from the branch, in git history at c7edc82).
  - The claim holds: with R = Omega / Lam' mod Lam held next to Lam, R(x_j) = e_j at every root
    (100,000 / 100,000 shots).
  - The phase is then CZ(flag, R(x_j) bit k), classically conditioned on M_j bit k. It matches the
    verifier phase at all 4095 positions on 1,000 / 1,000 shots.
  - The scan would cost 11 T/position: 45,045 T instead of 327,600.
  - Getting R is the obstacle. It needs a modular inversion mod Lam (EEA class), plus workspace
    the slot-free base does not have.
    - Freeing S_35..69 by an extended in-place Omega costs 1,295 products per run.
    - The half-size Bezout of (E, O), with Lam = E^2 + x O^2, costs about 1,350 products and 74 words.
    - Omega * Psi mod Lam costs about 2,590 products.
  - Best route even with free workspace: 8.1x (R) or 9.6x (Psi-scan, 23 T/position, still needs
    about 39-74 more words).
  - Only Codex's SolveO claim (1,020 products) would give a win (13.3x).
* **SolveO** (probe `scripts/dqi_solveo_probe.py`, in git history at c7edc82), the Codex in-place
  division A O == B mod Lam.
  - Correct on every square-free locator over GF(8) and GF(16) (11,210 cases), and on 2,000 full shots.
  - Two applications cost 4,930 products (4,173 with the shared inverse), even with
    data-dependent alignment counted as free and with workspace. An in-place version adds about 1,955.
  - That is 3.6-5.3x over the 1,150 the Clifford scan needs.
* **Right-to-left prepend transducer** (probe `scripts/dqi_kprepend_probe.py`, in git history at
  c7edc82), the narrow ~950-qubit family.
  - Prepending a symbol to the continued-fraction tape is a bounded-state transducer. It pushes a
    determinant-x Moebius map through the partial denominators. Its states are the two families
    z -> (lam z + a)/x and z -> kap x z/(1 + rho z), with 10 transition cases, merges included.
  - The output/input word offset is 0 or +2.
  - It equals re-encoding from scratch on every tape over GF(4) (n <= 8), GF(8) (n <= 5) and GF(16)
    (n <= 4): 1.57M prepends. On 300 full shots: 20,700 rounds.
  - The tape end uses an exact-series flush that is not reduced to word operations.
  - The generic block (93% of the 1,173 block visits per shot) needs a fresh field inversion
    (rho' = 1/c) and about 11 products. Codex's "2 products, no inversion per junction" is not
    reproduced. Stage A costs roughly 0.65-1.2M T per direction instead of 122k.
  - Family projection at Q ~950: about 7.9-12.5x. That is no better than the block-Moebius PMJ
    estimate (13.4-13.9x at Q ~1,005-1,053); both are unbuilt.

## Cost (round 2): predicted vs measured (`build_dqi_circuit(stop_after=...)`, static counts = verifier T)

| section | Toffoli predicted | Toffoli measured | peak Q after it |
| --- | --- | --- | --- |
| alloc (S 840, slots 840, flags 69, Lam 432, Bt 432, b 12, L 6) | 0 | 0 | 2,631 |
| A forward BM (d-sums 1890 x 63, updates 1890 x 63, 70 inverses, CSWAP, flags) | ~280k | 275,116 | 2,718 |
| B Omega in place (595 products + 35 rescales + inverse) | 41,970 | 41,970 | 2,730 |
| C Chien (4095 x (11 + 12 + 75)) | 401,310 | 401,310 | 2,730 |
| D Omega undo (exact reverse) | 41,970 | 41,970 | |
| E reverse BM (no d recomputation) | ~160k | 156,046 | |
| **total** | ~0.92M | **916,412** | **2,730** |

Peak is now in stage B/D (2,631 + 87 inverse + 12 `tmp` = 2,730; Chien alone is 2,631 + 11 + 12 + 75 = 2,729).  Before the in-place Omega the Chien peak was 3,052 + 11 + 12 + 75 = 3,150 (the inverse works in place on
`mu` / `bq` and restores it on deletion, `init_gf_inverse(..., in_place=True)`; it was 87 with a
12-qubit input copy, Q 3,162).

### Q reductions tried

* **Omega in place in S: done, -419 Q net (3,150 -> 2,731), +44,250 T**, score 1.032e13 -> 8.15e12
  (2.37x -> 3.00x).  Peak moved to the inverse + scratch during B/D, 1 qubit above Chien.
* **Last swap flag `f_69` dropped: -1 Q, -936 T** (2,731 -> 2,730, 917,348 -> 916,412; 3.00x -> 3.004x).  For <= t errors a swap at `r = n-1` needs `2L <= n-1` and would give `L' = n - L > t`, but BM ends with `L = nu <= t`; so `f_{n-1} = 0` always (asserted in `bm_forward`, tested on all weights incl. targeted).  Step n-1 does only the discrepancy and the Lam update (no `xor_flag`, CSWAPs or L update), forward and reverse.  Valid for the verifier's promised inputs only.

* **Destructive-input inverse: done, -12 Q**, same 75 Toffoli.  `mu` (Chien) and `bq` (BM update)
  are idle while the inverse lives, so the in-place variant is safe at both call sites.
* **Transient swap flag `f`: does not hold, left out.**  The claim `f_r = (2 L_after > r+1)` is false:
  an unswapped step with `d != 0` and `2 L_old >= r+2` also has `2 L_after > r+1`.  Checked on
  300 random syndrome sets: 3 mismatches, and the triples `(r, L_after, d != 0)` are genuinely
  ambiguous (3 keys map to both `f=0` and `f=1`), so the reverse pass cannot recover `f` from `L`
  and the slot.  Equivalent exact form: `f_r = (L_r != L_{r-1})`, which needs the L history
  (more than the 70 bits it would replace).

## Gu-style decoder (the default since gu7; `--decoder gu`)

The decoder of `docs/dqi-gu-design.md` (gu1..gu6) chained into one circuit,
`vqcc/dqi_gu_circuit.py`:
- BM (round-4 slot-free), normalize, pad, evaluator, Euclid seed, 35 Euclid rounds, finalize and
  the 4,095-position Psi scan;
- then the reverses, ending with the BM reverse with the gu3 reverse trick.

It is the default since gu7 (`DqiParams()` / `generate.py` with no decoder flag; gu6 made it
opt-in).  Every preset builds byte-identically (`ROUND4`, `ROUND5`, `ROUND6`, `CHIEN_SKIP`; the
pmjb presets pin `decoder="pmjb"`; `tests/test_dqi_gu6.py`, `tests/test_dqi_chien_skip.py`).
`--decoder gu` is refused together with BM, pmjb or arithmetic flags.

**Measured:** Q 1,819 (the Euclid peak), T 468,172 static (T 472,048 before DQI-4).  Every block
equals the cost model (`vqcc/dqi_gu_model.py`), and the build asserts the register lifetimes at each block boundary.

### DQI-4: reuse 1/Lam_0 across reverse BM rounds (PR #83; current)

Lam_0 does not change between reverse rounds r and r-1, so the readable `1/Lam_0` of round r is
carried into round r-1, which builds `f ? 1/Lam_0 : 0` with 12 ANDs instead of a 69-Toffoli masked
inverse: 68 carries x 57 = 3,876, T 472,048 -> 468,172, Q unchanged.  BM reverse 96,568 -> 92,692.
Circuit sha256 `acadb164b07b4ed64a7d2d7abe0537461b29858dd90e07f3e9d7fefe65e53caf` (62,995,714 operations, reaction depth 3,628).  Official verifier, 3 salts,
`official_full: true`:

| salt | value / phase | score | ratio |
|---|---|---|---|
| `""` | 4 / 0 | 1,873,543,574,467.07 | 13.044515x |
| `noetl-s1` | 3 / 0 | 1,867,533,610,240.08 | 13.086494x |
| `noetl-s2` | 5 / 0 | 1,879,183,990,025.40 | **13.005361x** |

The portfolio salts and the e2e run below were measured on the gu6 circuit, not repeated for this one.

### gu6 / gu7 record (before DQI-4: T 472,048, sha 470d9519...)

**End to end on all shots** (`scripts/dqi_gu6_check.py e2e`, 512,000 verifier-weighted shots):
- 15 value / 0 phase failures, i.e. 3.00 per 102,400 (model 3.71);
- every failure is a classified decoder approximation (slot-free BM dirty, Euclid push-stack
  overflow).

**Official, 3 salts** (`DATA=... scripts/dqi_gu_verify.sh WORK_DIR`; MS-A2, 112 s wall):

| salt | value / phase | score | ratio |
|---|---|---|---|
| `""` | 5 / 0 | 1,894,741,770,382.49 | **12.8986x** |
| `noetl-s1` | 4 / 0 | 1,889,054,657,775.42 | 12.9374x |
| `noetl-s2` | 1 / 0 | 1,869,167,763,155.34 | 13.0751x |

The circuit sha256 is `470d95193701b7acffed8047a047bc58a89e38cd6437a25ed34466a2357ad92a`
(63,142,798 operations).  It is not committed (`submissions/` is git-ignored) and not submitted.
gu7 rebuilt it with the default flags (`generate.py`, no `--decoder`; `scripts/dqi_gu_verify.sh`
without `DECODER`) and reproduced these numbers and this sha exactly.  Portfolio salts (`""`,
`noetl-salt-1..4`): all 5 PASS, worst of 5 **12.8986x**
(MS-A2, 2026-12-10 UTC, `official_full: true`, same sha):

| salt | value / phase | score | ratio |
|---|---|---|---|
| `""` | 5 / 0 | 1,894,741,770,382.49 | **12.8986x** |
| `noetl-salt-1` | 2 / 0 | 1,876,440,818,073.26 | 13.0244x |
| `noetl-salt-2` | 2 / 0 | 1,876,440,818,073.26 | 13.0244x |
| `noetl-salt-3` | 1 / 0 | 1,869,167,763,155.34 | 13.0751x |
| `noetl-salt-4` | 4 / 0 | 1,889,054,657,775.42 | 12.9374x |

The e2e check also has a value-side negative control since gu7 (`e2e --s-corrupt`: one flipped
syndrome bit per shot; 4,096 shots, seed 6: 551 value and 1,812 phase failures, so both sides of
the check fire).

The gu test modules (`tests/test_dqi_gu*.py`) are pytest-style; under plain `unittest` (the CI
job installs `requirements-baseline.txt`, no pytest) they skip as a whole, so CI does not run
them.  Run them with `pytest -k dqi` where the kickmix build is (MS-A2).

## Next ideas (not done)

* **Lossless Bezout-bank Euclid: studied, not built.** Keep `U, V` and a six-bit division count with
  `A = P x^70 + U S`, `B = Q x^70 + V S`; `deg U < deg V` makes each quotient recoverable, and a
  Horiguchi-style `e_j = x^70 / (U(x_j) V'(x_j))` removes Omega. This removes the 910 garbage qubits
  (Q about 1,850-1,900) and was prototyped classically with 0/32,304 decode or reversal failures. But
  the exact worst-case quotient erasure costs about 3.05-3.25M T (0.58-0.65x of the current design:
  worse), and a partial-quotient-degree-2 cap costs about 1.67-1.87M T (estimated only 1.01-1.20x
  better) with a measured 8.3e-7/shot tail (1 degree-3 quotient in 1.2M shots, about 8% chance of
  at least one failure per official run). Neither was built. The remaining open lever is a cheaper
  quotient erasure / routing.
* **Horiguchi-Koetter instead of Omega** on the current BM design: `e_j ~ x^k / (Lam'(x) B(x))` re-uses
  `Bt` (already held); its Omega-qubit saving is already taken by the in-place Omega, it drops 40k
  Toffoli but needs one 63-Toffoli product per position (+258k); estimated net only ~6% better.
* A cheaper per-position inverse / zero test (round 3b: 80 per position, 51% of T).
* Bennett pebbling of the BM garbage (trade ~1.3x BM Toffoli for fewer slots): roughly neutral.
* Static bounds for the CSWAP range (the update range is done in round 3b B1; the swap range
  needs `r + 1 - L`, which is data dependent).
