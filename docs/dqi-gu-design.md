# dqi: Gu-style decoder — phase-1 design and costing

This is a design and costing study only; no circuit has been built. It uses only the prose and math of
Gu, Kemeny, Yelin and Lukin (arXiv:2610.22367, SI I.1), and every circuit and code here is our own.

Code:
- `vqcc/dqi_gu_model.py`: the cost model.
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
