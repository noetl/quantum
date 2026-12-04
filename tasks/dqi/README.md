# dqi

Decoded Quantum Interferometry step: a coherent Reed-Solomon decoder over `GF(2^12)`.

**Deliverable:** `dqi.kmb` or `dqi.kmx`.  `python tasks/dqi/generate.py` builds it and writes it
only if the OFFICIAL verifier passes at every salt (same fail-closed rules as
`tasks/invsqrt/generate.py`; shared helpers in `vqcc/generate_common.py`).

**Cost.** `R(eps+) x Q^2 x T` with `Q` the qubit count and `T` the mean Toffoli-like gates per
shot.  The verifier's `R(eps) = ln 2 / -ln(1/2 + 2 sqrt(eps))`; with 0 failures in 102,400 shots
`eps+ = 8.66e-4` and `R = 1.1913`, the floor.

## Result (official verifier, MS-A2, `official_full: true`, salts `""`, `noetl-s1`, `noetl-s2`)

| | reference | round 2 | **round 3 (this branch)** |
| --- | --- | --- | --- |
| Q | 1,893 | 2,730 | **2,720** |
| T (mean Toffoli per shot) | 5,725,109.13 | 916,412 | **728,147** (static: no data-dependent gate) |
| failures / 102,400 shots | | 0 / 0 | **0 value, 0 phase**, on all 3 salts |
| eps+, R | | 8.66e-4, 1.19126 | 8.66e-4, 1.19126 |
| score | 24,439,466,758,900 | 8,136,222,006,454.6 | **6,417,466,368,792.71** |
| ratio | 1.0 | 3.0038x | **3.8083x** |

Round 3 `dqi.kmb` sha256 `ab675bb715c0780312735c9e60fa008feff6180e36f6363fe4e23a5727fa5cc4`
(43,223,643 operations, 418 MB; `official_full: true`, MS-A2, 2026-12-04).  Round 2 sha256
`a3cef505fdbf2f02a1315b2f3e80c2010fb39f5adfd9a8edc9d36ef4d753d5fa` (42,537,069 operations).
Never committed: `submissions/` and `out-dqi/` are git-ignored.  Local official runs; nothing
was submitted to Kaggle.

Round 3 (`feat/dqi-chien-round3`): own 42-AND multiplier for every GF product and a masked,
in-place Chien inverse; T 916,412 -> 728,147, Q 2,730 -> 2,720 (see "Round 3" below).
`DqiParams(**ROUND2)` (`vqcc/dqi_circuit.py`) still rebuilds the round-2 circuit exactly.

## Originality

This is an independent implementation and architecture using standard Berlekamp-Massey (BM),
Forney and Chien, run as a reversible compute / use / uncompute ("Bennett") sandwich.  It is not
derived from the reference circuit (which uses a Proos-Zalka synchronized extended Euclid), the
sample submission or any public competitor circuit (`portfolio/` was not read).  The only inputs
were the verifier's docstring/cost model and the kickmix API.  This is a statement of how it was
built, not a proof of absolute provenance.

## Parameter and provenance notes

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
three `init_and(flag, ., .)` cleared by `del_and`.  No data qubit is measured by any of them.  The in-place Omega stages (B, D) contain no measurement at all: only
Toffoli-class products, CNOTs and SWAPs, plus one inverse whose deletion is the usual `del_and` MBU.  Classical control uses only the `E_j` input bits (the `mask=` of
the final phase) and those uncomputation outcomes.  Every other gate that depends on data is
quantum-controlled (`cswap`, controlled `iadd`, `flip_if_less_than(control=)`).  The `R` gates
only reset freshly allocated ancillas that are exactly |0> by construction (all uncomputation
is exact).  The circuit has no `Z_POW`.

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

### Round 3: considered, not done

* Normalising `Lam` by `1/Lam_0` (so Omega needs no rescale, `v` gets `+1` by an X) costs 35
  in-place scalings = 70 products, exactly the 70 rescale products it saves.  Computing
  `Omega/Lam_0` with an MBU-cleared `tmp` saves one product per k but Forney then needs an extra
  product per Chien position.  Neither helps.
* Chien Q: 89 qubits live per position (11 tree + 75 + 3 + 3 masked).  Masking the GF(8) input
  instead of the output, or folding the flag into the last tree AND, needs the same 3 extra
  qubits or more ANDs; 1 Q is worth ~0.07%.
* Step 0 has `Lam_0 = 1` known, so its d-product could be CNOTs (-42 T, 0.006%): not worth a
  special case.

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
* A cheaper per-position inverse / zero test (round 3: 89 per position, 50% of T).
* Bennett pebbling of the BM garbage (trade ~1.3x BM Toffoli for fewer slots): roughly neutral.
* Static bounds from `L <= r/2 + ...` to drop part of the CSWAP / update ranges.
