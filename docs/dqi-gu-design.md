# dqi: Gu-style decoder — phase-1 design and costing

This is a design and costing study only; no circuit has been built. It uses only the prose and math of
Gu, Kemeny, Yelin and Lukin (arXiv:2610.22367, SI I.1), and every circuit and code here is our own.

Code:
- `vqcc/dqi_gu_model.py`: the cost model.  Current circuit: T 468,172 (see "DQI-4" at the end);
  the gu2..gu6 sections record T 472,048.
- `scripts/dqi_gu_costs.py`: the cost table and score.
- `vqcc/dqi_gu_proto.py`: the classical functional prototype.
- `scripts/dqi_gu_rates.py`: failure rates.
- `scripts/dqi_gu_probe.py`: measured primitive costs, using kickmix.

## Pipeline and stage map

| # | stage | our component | basis |
|---|---|---|---|
| a | BM forward | round-4 slot-free `sf_round`, unchanged (dwin/swin/uwin windows, D register, depth-1 push stack) | measured 146,372 |
| b | normalize σ = Λ/Λ0 | new: readable inverse of Λ0, then one multiply per word with the MBU in-place scalar trick (see below) | exact 1,536 |
| c | evaluator Ω = σS mod z^70 | new: in place over the 70 syndrome words, using two unit-triangular Toeplitz blocks plus a cross block. Recursive evaluation and interpolation: R(n)=R(⌈n/2⌉)+R(⌊n/2⌋)+n−1, so 2·R(35)+69 = 363 multiplies. Words 35..69 become zero on every correct decode and are reused as Euclid workspace. | exact 15,246 (= paper) |
| d | half-degree Euclid on σ = E²+zO² | new: reversed divsteps in two ring registers (details below) | rounds exact; prep and finalize estimated |
| e | scan | new, the Chien-skip fold reused: Ψ(β)=B(β)²+βA(β)² and Ω(β) are advanced by constant multiplies (free). Per position: zero test of σ(β) (11) plus 12 CCZ for flag·Tr(ν Ω(β)Ψ(β)). The bilinear form is reduced to 12 bit pairs by a fixed basis change. | exact 4,025 × 23 |
| f | reverse of d, c, b, a | mirror circuits. BM reverse uses a new discrepancy trick. | see the table |

Where the round-4 tricks apply:
- The slot-free BM with static windows is used as-is in (a) and (f).
- MBU erasure of bilinear quantities, with classically controlled Clifford fix-ups, is used in (b), (d) and (f).
- The static-window idea is reused for the Euclid windows in (d).
- **chien_skip**: masks are classical per-shot inputs, so the cost cannot depend on them. Only the 70 mask-independent positions are skipped. The paper's 71-position skip assumes a fixed mask, which does not apply to us.

### MBU in-place scalar multiply (b, d finalize)

To compute x ← g·x for a quantum scalar g whose inverse Λ0 = 1/g is also held:
1. Compute tmp = g·x (one multiply).
2. X-measure x and apply the fix-up phase (−1)^Tr(m·Λ0·tmp). This phase is bilinear in (Λ0, tmp), so it is a CZ network, which is Clifford.

Cost: one multiply per word instead of two. The round-4 Ω rescale could use the same trick.

### BM reverse discrepancy trick (f)

Each reverse round must restore the discrepancy register. Instead of re-convolving it ((dwin+1)·42), we compute:
1. h = inv(Λ0) (66), readable;
2. Dl = A·h (42).

Then A is erased by MBU with a bilinear fix-up, and Dl is erased by MBU with the convolution fix-up. Per round the cost is min((dwin+1)·42, 108). Total 96,568, compared with 146,302 measured without the trick.

Later (DQI-4, PR #83, see the last section): reusing `1/Λ0` across rounds lowers this from 96,568 to 92,692.

### Euclid (d) — reversed divsteps, verified classically

**Input.** Let m = ⌊ν/2⌋, where ν = deg σ is read from BM's length register. F is whichever of E or O has exact degree m: O when ν is odd, E when ν is even. G is the other one.
- fh = rev_m(F) is built by a static reversal followed by a data-dependent rotation by 17−m (5 barrel stages). gh = rev_m(G) is built the same way.
- fh is normalized so that fh_0 = 1.

**Round.** Each round runs:
1. α = g0·vg0, one multiply, using the invariant f0·vg0 = 1.
2. s = sign(δ), which is free. w = (α≠0) ∧ ¬s, costing a zero test plus one AND.
3. M = w ? 1/α : α, using a masked inverse.
4. Conditionally swap (f, vf) ↔ (g, vg).
5. Update g ^= M·f over i = 1..fw. g0 is erased by MBU, since g0 = M·f0 is bilinear.
6. Update vg ^= M·vf.
7. Restore M to α, using the masked inverse again. Push α on retain rounds, or erase it by MBU using α = f0·vf0.
8. Update δ: w ? −δ : δ, then +1.
9. Erase w using w = (vf0 ≠ 0).
10. Shift g by z^−1 and vf by z.

**Registers.** g ↓ and vf ↑ share one ring of 20 words: g ascends from p and vf descends from p−1. Both shifts are then a single rotation of that ring, i.e. a free relabel. f and vg share a second ring, and they never move.

With 2 × 20 words in the rings, 35 of them sit in the freed syndrome words 35..69. The extra cost is 5 words, or 60 qubits.

**Termination.** Measured on 4e5 shots, termination happens at round 2m+1 for all but one shot. 35 static rounds are enough.

The cofactor freeze after termination costs nothing. After termination α = 0 and w = 0, so the windows are never violated. The extra factor z^(34−2m) on vf only rotates the ring.

**Measured properties** (4e5 shots, `scripts/dqi_gu_rates.py`):
- Windows f = 17−⌈r/2⌉+1, vf = ⌊r/2⌋+1, rem = 17−⌊r/2⌋+1, cof = ⌊r/2⌋+2 (slack 1): 0 violations. With slack 0 there are 187 violations, a rate of 4.7e-4.
- Pushes with α≠0: 1,435 shots have one and 1 shot has two. A depth-1 stack therefore gives 1 overflow per 4e5; depth 2 gives none.
- |δ| ≤ 17, so a 6-bit signed register is enough.
- Bezout A·E + B·O = c holds, and Ω(β)Ψ(β)/c² = e_j at every error position. There were 0 wrong values.

**Finalize** (estimated; this is the main design gap compared with the paper):
1. The garbage cofactor satisfies vg = vg0·fh, which was verified. It is erased as follows: rotate it back, set λ' = vg0/lead, then MBU-erase the other 18 words with Clifford fix-ups against the σ words. The parity selection is done by cswap on σ's even and odd words.
2. The tracked cofactor is rotated back.
3. The other cofactor is (c − T·G)/F mod z^18. This takes a truncated product (171 multiplies schoolbook, about 100 with Karatsuba) and an in-place triangular solve (R(18) = 59).
4. When F0 = 0 (odd ν with σ1 = 0, probability 1e-4), a conditional z-shift is applied first.
5. A and B are scaled by 1/c.

## Open items for a build

- Finalize costs about 14.4k per direction. We expect the paper avoids most of this, which is our largest gap (+39k in total). Reducing it is the most valuable next step, either by tracking both cofactors in the rings or with a cheaper erasure of vg.
- The reverse Euclid round's extra cost (+42) is an estimate.
- The Euclid prep adder (10 Toffoli) is an estimate.
- The ring layout is a design claim. The prototype checks the per-round data extents, not a physical ring simulation.

## gu2: padded normal-orientation Euclid (replaces gu1's (d) and its finalize)

Code: `vqcc/dqi_gu_proto2.py` (classical prototype, every erasure identity checked),
`vqcc/dqi_gu_model.py` (`Gu2Options`, `stages2`, `timeline2`, `summary2`),
`scripts/dqi_gu_layout.py` (word-level register map, checked on prototype data),
`scripts/dqi_gu_rates.py --proto 2` (failure rates), `tests/test_dqi_gu2.py`.

**Why gu1 needed a finalize.** gu1 ran divsteps on reversed halves `rev_m(F)`, `rev_m(G)` so that
the Bezout identity had no power of z.  The data-dependent reversal cost barrels and a normalize
on the way in. On the way out it cost:
- a rotation back;
- the second cofactor via a product and a division by an arbitrary F, which needs a
  normalization when ν is odd;
- scaling.

That came to about 17.5k Toffoli per direction.

**Normal orientation, fixed shift count.** Run the low-end divsteps directly on (E, O). E₀ = 1
because σ₀ = 1. Use N = 35 rounds that all shift. The result is `uE + vO = z^35 c`, and
`Ψ = v² + z u²` satisfies `Ψ(β) = β^70 c² / σ'(β)` at every root β. The factor β^-70 is a fixed
per-position constant, so it folds into the scan's trace constant ν_j for free. This needs no
reversal, rotation or freeze.

**Padding.** The catch is that when ν ≤ 33 (88% of shots) the static-N cofactors have
valuation 34−ν and degree 35−⌊ν/2⌋. That is up to 26, too wide for a static frame. So pad first:
`σ̂ = σ·h_j`, with `j = 17 − ⌊ν/2⌋ = D >> 2` for the *logical* D (gu5: on the physical register
`Dreg = D + 64 mod 128` this is `(Dreg >> 2) XOR 16`, see the gu5 section) (the BM D register ends at 70 − 2ν, so the
control bits are free). Here `h_j = Π_{bits i of j} H_i`, and H_i is the product of 2^i distinct
irreducible quadratics `(z²+z+b)/b` with Tr b = 1.
- h_j has no root in GF(4096). It is squarefree and coprime to σ.
- So σ̂ has exactly σ's roots in F*, its degree is in {34, 35}, σ̂₀ = 1 and gcd(Ê, Ô) = 1.
- The evaluator with σ̂ gives `Ω̂ = h_j Ω` of degree ≤ 34, so S_hi is still zero. Forney then
  gives `e = Ω̂(β)/σ̂'(β)`.
- Cost: five controlled in-place unit lower-Toeplitz maps with classical H_i, at 12 Toffoli per
  word over 35 words: 2,100 per direction.

**Round** (35 static rounds; termination at round 34 or 35 for every shot on 2.4e6). Steps:
1. A ring-wide swap of (f, vf) ↔ (g, vg): 19 word cswaps.
   - The two rings pair slot s ↔ s−r, consistently for g/f and vf/vg, so no swap windows are
     needed.
   - This removes all 764 slack-0 swap-window failures that the gu1-style window check showed.
2. α = g₀·vg₀ (multiply).
3. Zero test, and w = nz ∧ ¬s.
4. Select M = w ? 1/α : α with a readable inverse plus two word cswaps (90).
   - This is built and simulated at gate level: 66 + 12 + 42 + 12 = 132 Toffoli, including one
     use.
   - It is clean on all 4096 × 2 inputs with no phase garbage.
5. Update g ^= M·f over e = 1..17−⌈r/2⌉; g₀ is erased by MBU.
6. Update vg ^= M·vf over e = 0..⌊r/2⌋. Slack 0 gave 0 violations on 2.4e6 shots.
7. Push, or erase α by MBU (α = f₀vf₀).
8. Update δ: cinc4 + inc4 = 7, measured. δ is 4 bits; |δ| ≤ 3 was seen.
9. Erase w against vf₀ ≠ 0: zero test, 11.

The fixed part is 174, plus 228 for the swap, plus 17–18 multiplies. The reverse round adds 42
to recompute g₀.

**Finalize** (all per direction):
1. Erase the garbage `vg = λÊ` (λ = vg₀ = 1/c by the determinant z^35) by MBU against σ̂. In the
   reverse direction this costs 17 multiplies.
2. Compute B = λ·vf: 19 multiplies, with vf erased by MBU against c.
3. Erase λ with an xor inverse: 66.
4. Compute A = B·Ô mod z^19 with a streamed product, P(19) = 83, then solve in place by Ê with a
   unit triangular solve, R(19) = 64.
   - Each off-diagonal block is a middle product with a rank-(a+b−1) evaluation decomposition.
   - It is streamed one rank-1 term at a time with one scratch word.
   - `lower_apply` and `lower_solve_unit` are the reference and count the multiplies.
5. The result is `AÊ + BÔ = z^35` exactly, with deg A, B ≤ 18.

This costs 7,038 forward and 7,752 in reverse. No odd-degree normalization remains, because the
only division is by Ê and Ê₀ = 1.

**Registers** (`scripts/dqi_gu_layout.py`):
- Ring 1 (g ascending, vf descending) is S35..S53.
- Ring 2 (f, vg) is S54..S69 plus 3 extra words.
- In the scan:
  - ring 1 holds B;
  - ring 2 holds c in slot 0 and A in slots 1..18, plus 1 extra word.
- Every nonzero coefficient of every round was placed in its slot on 3,000 uniform-weight shots,
  with no collision; the maximum per-shot occupancy is 19 on 2.4e6 shots.
- Peaks by phase:
  - Euclid: 1,775 + 45 = 1,820;
  - finalize: 1,807;
  - scan: 1,787 + 36 = **1,823**, which is the peak with gu1's 36-qubit scan transient;
  - BM reverse: 1,779.

## gu3: gate-level builds (kickmix), measured

Code: `vqcc/dqi_gu_gates.py` (builders and prototype-driven checks), `scripts/dqi_gu_gates_check.py`
(the MS-A2 run), `tests/test_dqi_gu3.py`. In `vqcc/dqi_circuit.py`, `sf_round(..., rev_trick=True)`
is opt-in; every existing circuit is unchanged. Each build is driven shot by shot from the classical
prototypes. The checks are: registers equal the prototype's next or previous state, every ancilla
is |0>, and no shot has a phase flip. A corrupted input is the negative control.

| item | model (gu2) | measured (gu3) | check |
|---|---|---|---|
| BM reverse with the discrepancy trick (70 rounds) | 96,568 (estimate) | **96,568**; transient 55 (model 56) | full 70-round reverse from the final forward state back to the initial state, 8,192 verifier-weight shots: 0 wrong, dirty or phase |
| Euclid forward, 35 rounds | 39,816 | **41,272** (+1,456 for the top mask) | every round, the 35-round chain and the forward+reverse chain on 39,997 shots: clean |
| Euclid reverse, 35 rounds | 41,286 (+42/round) | **42,707** (+41/round + mask) | as above |
| Euclid transient | 45 | **44** | |
| pad, one controlled map | 420 | **420** for every H_i; transient 12 | 2,048+ shots vs polymul |
| finalize P(19) / R(19) | 83 / 64 multiplies | **83 / 64** (3,486 / 2,688 T); transient 13 | n = 2, 5, 9, 19 vs polymul / series_div |

**Design bug found by the gate build: ring reads on even rounds.** The 19-word rings hold every
coefficient: per-shot occupancy is at most 19, as gu2 checked. But the *static* windows read one
slot too many on even rounds:
- The g-update reads f_e for e = 1..fw with fw = 17 − r/2. Ring-2 slot fw holds either f_fw or
  vg_(18−fw); vg's extent reaches r/2 + 1.
- Likewise ring-1 slot r−1−vfw holds vf_vfw or g_(18−vfw).

Reading the other polynomial's coefficient corrupts g or vg. Without a fix, 7,758 of 2e6 shots
fail (400 per 102,400). R = 20 removes it, but costs +24 qubits.

**Fix: top mask.** Over 640k even-round updates, the post-swap δ is 0 whenever the top coefficient
belongs to f or vf, and −2 whenever the slot holds the other polynomial. So on even rounds 2..32,
both top multiplies are masked by (δ_post ≥ 0):
- δ is negated before the update on those rounds;
- the retain bit becomes sign(δ_post) ∧ ¬w, which costs 1 Toffoli;
- each masked operand c ∧ M costs 12 Toffoli and is erased by measurement.

On masked rounds the readable inverse handle (30 qubits) plus the masked-M word would add 12 qubits
to the peak. So those rounds instead select with an xor-inverse (19-qubit transient only), at the
cost of a second xor-inverse to clear it: +91 Toffoli per masked round per direction, and no qubits.
The alternative (readable + masked word) costs +25 Toffoli but Q 1,831, which gives 12.87x instead
of 12.92x.

In the prototype, every read that still hits the other polynomial is the new failure class
`ring_read`. With the mask it is 0 on 4e5 shots. On 2e6 shots it is 6, all of them shots that
already fail as stack overflows. So any_fail is unchanged: 87 in 2.4e6, or 3.71 expected per
102,400.

**Projection** (`summary2()`, all Euclid, BM-reverse and pad numbers measured): T **472,048**, Q **1,823**:

| R | ratio | geomean |
|---|---|---|
| R(3) | 12.92x | 8.949 |
| R(expected 3.71) | 12.89x | |

The gate is ≥ 12.2x, which means T ≤ 482,888 at Q 1,855. Still unbuilt:
- the evaluator's cross block (its streamed unit is the gate-built Toeplitz class);
- normalize;
- the scan, whose 36-qubit transient is the Q peak;
- the finalize's scalar steps.

## gu4: gate-level scan and evaluator (kickmix), measured

Code: `vqcc/dqi_gu_gates.py` sections 4 (`ScanGates`, `scan_circuit`, `check_scan`) and 5
(`evaluator_cross_circuit`, `evaluator_circuit`, `Toeplitz.lower_apply_unit`),
`scripts/dqi_gu_scan_check.py` (the MS-A2 run), `tests/test_dqi_gu4.py`.

**Scan body, as built.** Live words: σ̂ (36, σ̂₀ = 1), Ω̂ (S0..S34), B and A (19 each).
- A and B are squared in place once before the scan (a CNOT network for the Frobenius map) and
  unsquared after it. Word i of B then holds Ψ₂ᵢ and word i of A holds Ψ₂ᵢ₊₁.
- Every word of degree k holds coeffₖ·βᵏ and advances by the constant α⁻ᵏ per position
  (`gf2_imul`, Clifford). After 4,095 positions every word is back at its start value.
- Per position j ≥ 70:
  1. In-place CNOT sums: sig₀ ← σ̂(β), S₀ ← Ω̂(β), B₀ ← Ψ(β).
  2. flag = zero test of sig₀ (11 Toffoli).
  3. Xf = flag ∧ Ω̂(β) (12 Toffoli).
  4. `gf2_phase_by_product(Xf, Ψ(β), mask = m″)` is a CZ network with no Toffoli. m″ is the
     per-shot classical mask M′ⱼ pushed through the transpose of multiplication by β⁻⁷⁰, using
     classical CNOTs. So the factor β⁻⁷⁰ costs nothing.
  5. Xf and the tree are erased by `del_and`, and the sums are undone.
- **23 Toffoli per position, transient 23** (tree 11 + Xf 12). σ̂ is evaluated in place in its own
  live word 0, so no fresh accumulator is needed. gu1–gu3 assumed a 36-qubit transient.

| item | model | measured (gu4) | check |
|---|---|---|---|
| scan, 4,025 bodies | 92,575 | **92,575** (23 per position) | full 4,095-position scan on 65,536 verifier-weight shots: registers restored, ancillas clean, phase equal to the verifier phase of the true errors under random masks. A flipped σ̂ bit gives ≈50% mismatches. |
| scan transient | 36 (assumed) | **23** | scan peak 1,787 + 23 = 1,810 |
| evaluator cross block | 69 muls = 2,898 | **2,898**, transient 13 | vs polymul, forward and reverse |
| evaluator, whole, in place | 363 muls = 15,246 | **15,246** forward and reverse, transient 13 | vs polymul; on prototype shots S35..69 = 0 and S0..34 = Ω̂ |

**Projection** (`summary2()`): T 472,048 (unchanged), **Q 1,819** (the peak is now Euclid; the
scan is 1,810), so 12.98x at R(3) and 12.95x at R(expected 3.71).

## gu5: storage convention, pad on the physical D register, normalize and finalize (measured)

Code: `vqcc/dqi_gu_gates.py` section 6 (`pad_circuit`, `normalize_circuit`, `euclid_seed_circuit`,
`finalize_circuit` and their `check_*`), `scripts/dqi_gu5_check.py` (the MS-A2 run),
`tests/test_dqi_gu5.py`. This section acts on the gu3 review's P2 and P3 findings.

**Storage convention (review P2-1): zero T, zero Q.** The 36-word σ register's word 0 holds
**Λ₀** from the end of BM until BM reverse. The reverse normalize needs Λ₀, and this keeps it
without an extra word. Everywhere downstream σ̂₀ = 1 is a classical constant:
- **normalize** writes σᵢ = Λᵢ/Λ₀ in place into words 1..35, and word 0 keeps Λ₀;
- **pad**: the H_t·σ̂₀ = H_t term is CNOTs from the control (`_pad_map`);
- **evaluator and finalize**: the unit lower-Toeplitz maps never read h₀ (E₀ = 1 is classical);
- **scan**: σ̂(β) = 1 + Σ_{i≥1} σ̂ᵢβⁱ is summed in place into sig₁, plus a bit-0 flip, then
  zero-tested. Word 0 is never touched;
- **Euclid seed**: E and O are copied into the rings through the √ CNOT network, and f₀ = 1 and
  vg₀ = 1 are set by X gates.

**Pad controls (review P2-2).** BM ends with Dreg = D + 64 mod 128 and D = 70 − 2ν. So
Dreg >> 2 = (j + 16) mod 32 = j XOR 16. The control of H_i is Dreg bit 2 + i, and H_4 is
controlled by NOT bit 6 (one X gate, undone). `pad_controls` derives this from `dgeom`. The literal
"j = Dreg >> 2" wiring is kept as a negative control, and it fails on every shot.

**Normalize.** A readable in-place inverse g = 1/Λ₀ (66) is computed first; Λ₀ stays readable
while it lives. Then, per word:
- forward: tmp = g·Λᵢ (42), Λᵢ is erased by MBU (Λᵢ = Λ₀·tmp, CZ fix-up), and tmp is swapped into
  the word's qubits;
- reverse: tmp = Λ₀·σᵢ, and σᵢ is erased by MBU against g·tmp.

**Finalize**, from the ring state after round 35:
1. √ is applied in place on words 1..35.
2. vgᵢ = λEᵢ is erased by MBU (0 Toffoli).
3. B = λ·vf (19 muls); vf is erased by MBU against c·B, and B takes vf's slots.
4. λ is erased by the xor-inverse (66).
5. A = B·Ô (P(19)) is computed into ring-2 slots 1..18 + Y₀.
6. A is solved in place by Ê (R(19)).
7. √ is undone.

The reverse is the exact inverse, and it recomputes vg with 17 muls.

| item | model | measured (gu5) | check (MS-A2, verifier weights) |
|---|---|---|---|
| pad, 5 maps on Dreg | 2,100 / 2,100 | **2,100 / 2,100**, transient 12 | 16,384 BM end states + 4,096 with ν ≤ 3 (D wraps) vs proto2 `pad()`, forward and reverse: 0 wrong, dirty or phase. The naive wiring is wrong on 16,384 of 16,384 |
| normalize | 1,536 / 1,536 | **1,536 / 1,536**, transient 43 (model 44) | 32,768 (16,384 random + 16,384 BM end states), forward and reverse: clean |
| Euclid seed | 0 | **0** | 16,383 shots vs the prototype's round-0 rings, both directions: clean |
| finalize | 7,038 / 7,752 | **7,038 / 7,752**, transient 19 (model 20) | 16,383 shots from the prototype's Euclid end state to A, B, c and back: clean |
| full scan, final storage form | 92,575 | **92,575**, transient 23 | 65,535 shots: 0 wrong, dirty or phase; negative control 32,615 mismatches |

**Every stage is now measured.** T is still **472,048** and Q is still **1,819** (the Euclid is the
peak; the finalize peak is 1,806, the normalize peak 1,766). That gives:
- **12.949x at R(expected 3.71)**, geomean 8.955;
- **12.979x at R(3)**, geomean 8.962.

The gate is ≥ 12.2x.

**The top mask, proved (review P3-1).** Give f, g, vf and vg *virtual degrees*, which are upper
bounds. The start values are 17, 17, 0, 0, and δ = 0.

Update rules:
- a round with M ≠ 0 sets dg ← max(df, dg) − 1. The shift always drops g₀, and here δ_post ≤ 0, so
  the max is dg;
- with M = 0, dg ← dg − 1;
- the cofactors follow cg ← max(cg, cf) and cf ← cf + 1.

**Invariants.** By induction, at the start of round r, and again after the swap with δ_post:
- deg f ≤ (34 − r + δ)/2 and deg g ≤ (34 − r − δ)/2;
- deg vf ≤ (r + δ)/2 and deg vg ≤ (r − δ)/2;
- r + δ is even.

**Consequences:**
- **The top mask is exact.** On an even round, the top f slot (fw = 17 − r/2) and the top vf slot
  (vfw = r/2) can be nonzero only when δ_post ≥ 0. The other polynomial in the same slot needs
  δ_post ≤ −2. So masking with ¬sign(δ_post) never drops a real term and never reads a foreign one.
- **Ring 19 is sufficient:** deg g + deg vf ≤ 17 and deg f + deg vg ≤ 17.
- **Termination after 35 rounds:** the degrees sum to −1 and f₀ ≠ 0, so g = 0.
- **deg A, B ≤ 18 when δ₃₅ = 1.**

The only static reads that can still hit the other polynomial are δ_post ≤ −3 on odd rounds and
δ_post ≤ −4 on even rounds. These are double α = 0 excursions, which already fail as stack
overflows (`ring_read` ⊂ `stack_overflow` on 2e6 shots).

`vqcc/dqi_gu_proto2.py` (`vdeg_bounds`, `_assert_vdeg`) asserts all four bounds and the parity
before and after every swap on every shot (`Euclid2Options.check_vdeg`, on by default).

**Small fixes:**
- **P3-2:** the model's `topmask_round` now delegates to the prototype's, and a test checks that
  they are equal for every r and slack.
- **P3-3:** the prototype's δ width is now 4 bits, as in the gates. The gu2/gu3 rates used 3 bits,
  so their `dwrap` counts were conservative.
- **P3-5:** `spurious_root` is provably empty on `bm_ok` shots. h_j has no root in GF(4096), so
  σ̂'s roots in F* are σ's. Its 64-shot subsample is therefore a code smoke test, not a sampled
  rate.

## gu6: the whole decoder chained in one opt-in circuit (official verifier, measured)

`DqiParams(decoder="gu")` (`tasks/dqi/generate.py --decoder gu`) builds the decoder as one circuit
(`vqcc/dqi_gu_circuit.py`): chien_skip fold of positions 0..69, BM (round-4 slot-free), normalize,
pad, evaluator, seed, 35 Euclid rounds, finalize, the 4,095-position scan, then finalize, Euclid,
seed, evaluator, pad and normalize reversed, and the BM reverse with `rev_trick`.  Nothing else
changed: the default (`DqiParams()`, sha `36ea019f...`) and `DqiParams(**ROUND4)` (sha
`21c6b04d...`) are rebuilt byte for byte (`tests/test_dqi_gu6.py`).  The option takes no BM, pmjb
or arithmetic flag (refused), and chien_skip must be 70.

**Register map.** S (70 words), Lam/sigma (36), Bt (36), BM stack (1 word) and Dreg (7 bits) are
live from BM to BM reverse (1,723 qubits).  Ring 1 is S_35..53; ring 2 is S_54..69 plus three X
words.  X, the Euclid stack (1 word) and delta (4 bits) are live from the seed to the seed reverse
(1,775 in all).  The A overflow word Y (A_18) is live **only from the finalize to the finalize
reverse**.  The first chain allocated Y with the Euclid registers, which made Q 1,831 =
1,787 + 44: the Euclid round transient is 44 (GU3), and the model's 1,819 = 1,775 + 44 has no Y
during Euclid.  Moving Y restored it.

**Lifetimes.**
- At every block boundary the build asserts that the allocator holds exactly the live map, so
  every transient is freed.
- With `gu_audit` (tests, check script) a builder guard raises on any gate that touches Dreg
  between the pad and the pad reverse, or touches Bt or the BM stack between the BM and the BM
  reverse.  A negative-control test shows that the guard fires.
- The sqrt form is undone inside seed and finalize.
- `scripts/dqi_gu6_check.py cuts` cuts the build at all 18 boundaries.  On 2,048
  verifier-distributed shots, every live register equals the prototype at each boundary: sigma^
  in plain form, Lam_0 in word 0, Dreg, Bt, rings, Y, stack and delta.  Ancillas are |0> and
  there is no phase: 0 / 0 / 0 at every cut.

**Measured (MS-A2).** Every block equals the model and the standalone gate builds exactly:

| block | T | | block | T |
|---|---|---|---|---|
| BM | 146,372 | | finalize rev | 7,752 |
| normalize | 1,536 | | Euclid rev | 42,707 |
| pad | 2,100 | | seed rev, X/stack/delta free | 0 |
| evaluator | 15,246 | | evaluator rev | 15,246 |
| seed | 0 | | pad rev | 2,100 |
| Euclid (35 rounds) | 41,272 | | normalize rev | 1,536 |
| finalize | 7,038 | | BM rev (trick) | 96,568 |
| scan | 92,575 | | **total** | **472,048** |

**Q is 1,819**, peaking in Euclid.  The cut peaks are: BM 1,770, seed 1,775, Euclid 1,819.  The
circuit has 63,142,798 operations, reaction depth 3,628 and a 618 MB `.kmb`.  The T count is
static: no Toffoli is conditioned on a measurement.

**End to end, all shots (`dqi_gu6_check.py e2e`).** This is the verifier's contract: S restored,
every other qubit |0>, phase (-1)^sum popcount(e_j & M_j) under uniform masks.  It runs over
verifier-weighted shots with no prototype filter, on 5 seeds x 102,400 = 512,000 shots:
- 15 failures, all value errors and 0 phase errors: 3.00 per 102,400, against the model's 3.71
  (Poisson P(<= 15 | 18.6) = 0.24);
- each failing shot is one the prototype classes predict, and each predicted shot failed: 11
  `bm_dirty` and 4 `stack_overflow` (with `ring_read` / `alpha_mbu` on the same shots);
  unexplained 0;
- Lam_0 = 0 on no shot.

Negative control: the phase scored against independent masks gives 4,144 / 8,192 phase errors.

**Official verifier, 3 salts** (`scripts/dqi_gu_verify.sh`, `official_full: true`, 112 s wall):

| salt | value / phase | R | score | ratio |
|---|---|---|---|---|
| `""` | 5 / 0 | 1.21311 | 1,894,741,770,382.49 | **12.8986x** |
| `noetl-s1` | 4 / 0 | 1.20946 | 1,889,054,657,775.42 | 12.9374x |
| `noetl-s2` | 1 / 0 | 1.19673 | 1,869,167,763,155.34 | 13.0751x |

- The worst salt gives **12.8986x**, geomean cbrt(11.0899 x 12.8986 x 5.0008) = **8.9434**.
- Main is 11.6289x, geomean 8.6398.
- The projection at R(3.71) was 12.949x; the gate is 12.2x.
- Circuit sha256 `470d9519...d92a`.  The circuit is not committed: it is in
  `~/scratch/gu6/official` on MS-A2.

**gu5 review P3s.**
- A: the evaluator checks feed a random nonzero Lam_0 in word 0.
- B: the headroom is quoted at R(3.71): 501,032 T.
- C: `finalize_shots` takes sigma^, Lam_0, E and O from the `euclid_shots` pass.
- D: finalize `muls` is 166 / 183 (`toeplitz_muls` 147).
- E: `pad_controls(dbits)` goes through `dgeom`.

## DQI-4: reuse 1/Lam_0 across reverse BM rounds (PR #83; current circuit)

Between reverse BM rounds r and r-1 only Bt rotates, so Lam_0 is unchanged.  Round r leaves its
readable `h = 1/Lam_0` open and round r-1 builds `g = f ? h : 0` with 12 ANDs (erased by `del_and`,
0 Toffoli) instead of a 69-Toffoli masked inverse.  Every round r >= 2 uses the reverse trick and
so holds `h`: 68 carries x 57 = 3,876 Toffoli.

- BM reverse: 96,568 -> 92,692 (gate build, MS-A2); its transient: 55 -> 56 qubits.
- Total T: 472,048 -> **468,172**; Q 1,819 (unchanged, the Euclid is the peak).
- Circuit sha256 `acadb164...3caf`; official 3 salts PASS, worst **13.005361x** (`tasks/dqi/README.md`).
- Model: `Gu2Options(bm_rev_carry=True)` (default); `False` gives the gu6 figures.  The gu1
  options (`GuOptions`) default to `False`.
