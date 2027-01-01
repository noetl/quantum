# cpl1 — dfthcsos cached-product ANGLE loader spike: **NO-GO (this design class; shared-pool/chained open)**

Date 2026-12-10. Branch `feat/dfthcsos-cploader` (worktree /Volumes/X10/projects/noetl/quantum-cpl),
local commits ead9cbb, 7dd4090 (+ this result's commit), **not pushed**, no PR. Runs on MS-A2 in
~/scratch/cpl1 (src synced copy, `nice -n 10`); G94 table read in place (sha e42d35ac..., untouched).

## Verdict
Gate: J=5 file <= ~450 Toffolis/pass at <= 128 qubits. **Best measured J=5: 909 (6-bit columns
0-4) / 1,030 (8-bit columns 31-35), i.e. 2.0-2.3x over the gate.** J=4 tried as well (best 746, model)
and also misses. **Scope of the NO-GO (narrowed after review cpl1):** it covers this design class
(prefix-tree controls x low-cache forms: 909/1,030 measured, official verifier PASS) and, by its
counting bound, two-disjoint-pool tensor designs (tensor LB 471-620 at J=5; marginal for cols 0-4,
471 vs 450). It does **not** rule out shared-pool bilinear or chained designs (products of forms
over one pool of live signals, optionally kept live): their counting LB is ~260-325 at J=5 / 1,753
rows, below the gate. That direction is **open**, a research-grade GF(2) tensor-decomposition search
with no construction built here, not an engineering follow-up.

## What was built (original code)
`vqcc/dfthcsos_cploader.py`: full monomial cache of the low b address bits (2^b-b-1 ANDs, so any low
function is a free CNOT linear form), a sibling-trick binary tree over the high a=11-b bits, and
products `node_ctl AND g(low)` as a single CNOT-conjugated CCX fanned out to a word-bit subset. Every
leaf slice F_h (rows x 8J bits) costs rank(F_h). Rank-1 terms are shared greedily at internal nodes,
with beta in the intersection of the leaves' column spaces and c in their row spaces with c.x=1, so
each leaf loses one rank. A term at a control-free node, or with g==1, is free. All uncompute is
HMR + conditioned CZ. No Z_POW, and the selection register is never measured. Tests:
`tests/test_dfthcsos_cploader.py` (exact basis simulator + kickmix, synthetic tables) pass on MS-A2.
Driver: `scripts/dfthcsos_cploader_spike.py`.

## Counting model / bounds (L=1753 rows, 11 select bits, brot 8; per file, per pass)
H = information bits = rows x empirical per-row entropy of the slice (uniform in parentheses).
tensor LB: two **disjoint** pools (forms over A high x B low signals) need P >= H/(A+B+m), with the
cap A+B <= 130-m-temps, plus the cache. It covers two-pool designs only, not every non-chained design.
chained / shared-pool LB: P >= H/(2Q+m), Q = 128-m live signals. It applies equally to non-chained
products of forms over one shared pool (absolute counting bound, not constructive). Both LBs ignore
free description bits (data-chosen cache contents, product placement), so they overstate by ~3-10%
(shared-pool ~260-275 rather than 282 for cols 31-35); no conclusion changes.

| J | slice | H/row | qubits (b=6 / b=5) | slice-rank model b=6 | tensor LB | chained LB | unary |
|---|---|---|---|---|---|---|---|
| 4 | cols 0-3 | 23.1 | 104 / 74 | ~ | 398 (519) | 181 (250) | 1741 |
| 4 | cols 31-34 | 28.0 | 104 / 74 | ~ | 465 (519) | 219 (250) | 1741 |
| 5 | cols 0-4 | 29.1 | 112 / 82 | 1189 (generic) | 471 (620) | 236 (325) | 1741 |
| 5 | cols 31-35 | 34.8 | 112 / 82 | 1189 (generic) | 549 (620) | 282 (325) | 1741 |
| 6 | cols 31-36 | 42.4 | 120 / 90 | — | n/a (A*B can't cover rows) | 357 (405) | 1741 |
| 8 | cols 31-38 | 57.4 | 136 (over) / 106 | over cap | n/a | — | 1741 |

Structural reason (this design class only): with prefix-tree controls each product is (one
high-prefix indicator) AND (a low form), so it covers at most 2^b rows, and a b-bit cache gives at best
2^-b Toffolis per (row x bit). At b=6 under the cap that cannot reach 450. The argument does not carry
over to products of arbitrary high-side forms, where one product touches every row. A two-pool tensor
split is already ~1/130 per row-bit (better than unary's ~1/105), but at J=5 even a perfect
generic-rank two-pool split needs >= ~470-620 including cache. For cols 0-4 that is 471 vs the 450
gate, so the two-pool NO-GO is real but marginal; a practical two-pool build would land at ~550-650.
Shared-pool / chained designs (LB ~260-325) are not covered by either argument.

## Measured (model == official simulator exactly; columns 0-30 are effectively 6-bit, 31-74 8-bit)
Planner counts (`--tries 8`, top-down sharing):

| J | cols | b=4 | b=5 | b=6 |
|---|---|---|---|---|
| 4 | 0-3 | 1571 | 1149 | **746** (104 q) |
| 4 | 31-34 | 1701 | 1227 | **913** (104 q) |
| 5 | 0-4 | 1705 | 1223 | **909** (112 q) |
| 5 | 31-35 | 1746 | 1359 | **1030** (112 q) |
| 5 | 50-54 | 1747 | 1399 | **1051** (112 q) |
| 6 | 31-36 | 1747 | 1504 | **1140** (120 q) |

Official verifier per-file check (`scoreinfra.circuits.recover_words_from_circuits`, num_angles=J, all
1753 addresses x 64 shots, forward + reverse, phase / workspace / selection checks, seed 0):

| file | Toffolis/pass | width | words == table |
|---|---|---|---|
| J=5 cols 31-35, b=6 | **1030.0** | 112 | PASS |
| J=5 cols 0-4, b=6 | **909.0** | 112 | PASS |
| J=8 cols 31-38, b=5 | **1728.0** | 106 | PASS (unary same slice: 1741) |

Variants tried: no sharing (b=6 J=5 c31: 1123), more beta tries / 2 passes (1027), bottom-up order
(worse at b=5). Row trimming does nothing here: all 1753 rows are read, and only the 295 rows past L
are don't-care, which the planner already uses. Partial caches: b=7 would need 120 cache qubits, and
even a full b=7 cache is modelled at ~690 for J=5, still over the gate. Word gauge: only the first tree
edge's word has a pi shift that is a global vector sign (1 bit per row), which is negligible. Not
used: Z-measuring address-dependent qubits to make gates conditional. The official verifier is a
per-shot classical basis-trajectory check (it flags phases only from HMR/R kickback), so such tricks,
or gates conditioned on measured address bits, would pass it and would even lower the per-shot
Toffoli count. They are not coherent oracles, and we do not use them. It follows that public
leaderboard numbers are not proof of a coherent construction. (A public number of ~260-290 on 1,220
rows is above the shared-pool LB and therefore not suspicious in itself.)

## Projected full-table pass cost
J=5, K=15 files: about 6 x ~909 (6-bit batches) + 9 x ~1040 (8-bit) ≈ **14.8k Toffolis/pass**, against
10,446 today (J=13 unary, 6 x 1741), so **+42% Toffolis**. It saves 64 persistent word qubits (40 vs 104
in Q_total). Assuming a heuristic of roughly 14k Toffolis, T rises about 25% and Q falls about 9%, so
the score gets worse. J=4 (19 files, ~746-913 each) is worse still. J=8 is no better than unary per file.

## Remaining effort if pursued anyway
A full 15-file build would take about half a day: delta-batch family builder, b picked per file,
family verify. It is not recommended. The open direction is shared-pool bilinear or chained AND
circuits (counting LB ~260-325 for J=5): a joint low-rank GF(2) tensor decomposition over a pool of
~60-80 data-chosen signals, searched with ALS or flip-graph local search. It is research-grade and
needs a new search method. Review cpl1 proposes a scale-model gap test (128-256 rows, SAT/flip-graph)
before any full-scale attempt. Not verified here: the family-level (delta-batch XOR) verify, which a
NO-GO does not need.

---

# cpl3 — scale-model gap test: shared-pool / chained GF(2) AND loaders: **NO-GO for this cycle (no near-LB construction); side finding: a scalable linear shared-pool loader at 662-703 / 755 per file (pass 10,875, x 5.5765 = +11.5 % vs the 5.0008x headline)**

Date 2026-12-10. Same branch, local commits only (not pushed). Code: `vqcc/dfthcsos_mcsearch.py`,
`scripts/dfthcsos_gaptest.py`, `tests/test_dfthcsos_mcsearch.py` (original code; python-sat /
CaDiCaL 1.9.5 used as a library). Runs on MS-A2 in `~/scratch/cpl3` (`nice -n 10`, <= 16 cores,
own venv); G94 table read in place, untouched. No circuits or table data in the repository.

## Question
On random-looking real data, do shared-pool / chained AND circuits get close to the chained
counting LB `H/(2S+m)`, or only to the two-pool LB `H/(A+B+m)`?

## Model (precise)
A loader for a table `F` (`R` rows, `m` output bits) is an AND circuit:
- signals `s_0 = 1`, `s_1..s_n` = address bits, `s_{n+1+i}` = output of AND `i` (circuit order);
- AND `i` computes `(u_i . s)(v_i . s)`: two GF(2) affine forms over the signals live at that
  time (built in place by CNOTs on one of their signals, undone afterwards: free). 1 AND = 1 Toffoli;
- every output bit is an affine form over *all* signals: an AND output is XOR-ed into the
  targets at creation (CNOT fan-out, free);
- width: an AND output read by a later AND occupies one ancilla from creation to its last read;
  an output read by nobody goes straight into a target (one CCX, CNOT-conjugated fan-out, no
  ancilla). `peak_live` = max ancillas held at once; budget `peak_live <= W`, `W` = spare qubits.
- **chained**: forms may read any live earlier AND output. **shared-pool (non-chained)**: `K <= W`
  pool ANDs first (forms over 1, x and earlier pool ANDs; all kept live), then product ANDs
  whose forms read only 1, x and the pool, and that nobody reads. **two-pool**: pool A over the
  high address bits only, pool B over the low bits only, products `(form over 1, x_hi, A) AND
  (form over 1, x_lo, B)`, `|A| + |B| <= W` (cpl1's tensor class, with data-chosen pools).
Uncompute is HMR + conditioned CZ (free), as in cpl1.

**Scaling.** Production: 128 = 11 select + 40 targets + 77 spare, i.e. `W/m = 77/40`, `S = n + W
= 88`. Scale models keep `W = round(1.925 m)`: (n=7, m=8, W=15, S=22) and (n=8, m=16, W=31,
S=39) keep `R/S^2` production-like (0.26 / 0.17 vs 0.23); (n=7, m=16, W=31) is an extra point.
n=8 with m=8 (W=15, `R/S^2` = 0.48) is mis-scaled: non-chained quadratic forms over 23 signals
*cannot* express a generic 256-row table there (the linear constructor saturates; two-pool `A*B <
R` likewise), so it was replaced by m=16. `m = 8J` (J word columns, top 2 bits zero in the
"6-bit" columns 0-30). Sub-instances: real consecutive row blocks (`row0` in the tag) of columns
3, 12 (6-bit) and 40, 55 (8-bit), plus uniform-random controls of the same shape.

**Bounds** (`lower_bounds`). `H` = rows x per-column empirical entropy over the *full* column
(controls: `8J` bits/row). `chained_naive = H/(2S+m)` (cpl1 formula, also the shared-pool LB).
`chained_ref` = smallest P with `sum_i [2(n + min(W, i)) + m - log2 6] - log2 P! + (n+1) m >= H`
(ramp: AND `i` can only read `n + min(i, W)` signals; product depends on its `(u, v)` pair only up
to the >= 6 equivalent pairs; gate order; linear part free). **`chained_ref` is heuristic, not a rigorous LB**: subtracting `log2 P!` assumes every
function has `P!` equivalent descriptions (the maximum multiplicity, not the minimum; a fully
chained circuit has about one valid order), so it can be too high (~8 % of H at n = 7, ~4 % at
full size: 274 / 323 vs naive 236 / 282). A too-high LB flatters (c)/ref, i.e. favours GO, so the
NO-GO is unaffected. **The gate used the naive LB**, which is sound. `H` is a typical-table
(empirical-entropy) measure, not this table's Kolmogorov content; random controls behave the same. `twopool = H/(A+B+m) + cache`, `A+B = S+1`
(`n/a` if `A*B < R`).

## Methods
(a) cpl1 planner (`plan(..., sel_bits=n)`, best `b` with ancilla <= W, checked by the exact basis
simulator of `tests/test_dfthcsos_cploader.py`). (b) two-pool: linear constructor with monomial
caches on each side (split varied), then warm-start local search. (c) shared pool / chained:
- **SAT exact synthesis** (chained, no width cap, forms WLOG without constant): ascending P;
  optimum *proven* when P-1 is UNSAT. Tractable for n <= 5 only.
- **SAT as a heuristic** (`sat_descend`, n=6): from the linear count downward, 600 s per P.
- **Simulated annealing** over read masks + output matrix (objective: wrong row-bits), from
  random (chained) and warm-started from the linear construction with gate-removal descent.
- **Linear constructor** (`linear_construct`): random chained pool of `K <= W` ANDs; for each
  output in turn, products with a random v-form and the u-form *solved exactly* (GF(2)), adding
  products until the output lies in the span; every earlier product is a free span vector for
  later outputs (fan-out). About `S` unknowns per AND; polynomial, scales to full size.
- **Bilinear last product** (`bilinear_t`): the last product of each output is found by an
  exhaustive search of v over a random t-dim subspace (2^t linear solves), so it absorbs ~S+t
  constraints instead of S. A probe of what bilinear search buys; it does not scale (2^t per output).
Every reported circuit is re-verified on all rows by an independent numpy simulator (`verify`:
outputs == table, AND count, peak live).

## Results

### Tiny scale: SAT exact optima vs the bounds (chained, all within the width budget)
`opt` = proven (P-1 UNSAT); `best` = first SAT after a 900 s time-out at P-1. `lin` = linear
constructor (best of 300). Instances are low-bit slices of one word (`mb` bits).

| n | m | W | instances | SAT (opt / best) | chained LB naive | chained LB ref | opt / ref | lin | lin / opt |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 2 | 4 | c3, c40 r0, c40 r512, rand | 4, 3, 3, 4 (opt) | 1.3-1.8 | 2-3 | 1.0-2.0 | 5 | 1.25-1.7 |
| 4 | 3 | 6 | same | 4, 4, 4, 4 (opt) | 1.6-2.1 | 3-4 | 1.0-1.33 | 6 | 1.5 |
| 4 | 4 | 8 | same | 5, 5, 4, 5 (opt) | 1.7-2.3 | 3-4 | 1.0-1.67 | 7 | 1.4-1.75 |
| 5 | 2 | 4 | same | 5, 5, 5, 5 (opt; UNSAT at 4 in 200-370 s) | 2.4-3.2 | 4-5 | 1.0-1.25 | 9-11 | 1.8-2.2 |
| 5 | 3 | 6 | same | 7, 7, 6, 6 (best; 5/6 timed out) | 2.9-3.8 | 5-6 | 1.0-1.4 | 12-13 | ~1.7-2.2 |
| 5 | 4 | 8 | c40 r0 (others stopped) | 7 (best; 6 timed out) | 4.1 | 7 | 1.0 | 14 | 2.0 |
| 6 | 4 | 8 | c40, c3, rand | SAT-descent: P=21 found once (peak live 19 > W), P=21 timed out twice, P=18 timed out | 5.9-8.0 | 9-12 | — | 22-24 | — |

So the refined counting bound is essentially **attained** by exact optima at n <= 5 (opt = ref
in 9 of 16 proven cases, opt <= 1.25 ref in 12 of 16, max 2.0 on the low bits of 6-bit column 3,
whose entropy is below the bit count; real data behaves like random), while the scalable constructor is already 1.25-2.2x
above the optimum and the ratio grows with n. Exact synthesis stops at n=5: at n=6 SAT cannot
even improve on the constructor within 600 s per P (and the one circuit it found violates W).

### Scale models (n = 7, 8): heuristics vs bounds
(a) cpl1 planner; (b) two-pool linear / after warm-start descent; (c) shared pool linear / after
descent, and with the bilinear last product (t = 18); LBs as above. Every circuit verified on all
rows; (c) peak live <= W everywhere (cpl1 ancilla 13 / 27-28 <= W). Budget 700 s per (instance,
method) for (b)/(c), 240 s for (c)+bil, 1 seed.

| instance | n | m | W | (a) cpl1 | (b) two-pool lin / desc | (c) pool lin / desc | (c) pool+bil | (c) SAT | chained LB naive / ref | two-pool LB | (c)/naive | (c)/ref | (c)/(b) | peak live (c) | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n7_J1_c12_r896 | 7 | 8 | 15 | 65 | 78 / 78 | 45 / 45 | 41 | — | 14.4 / 20 | 38.2 | 2.84 | 2.05 | 0.53 | 15 | 1642 |
| n7_J1_c3_r0 | 7 | 8 | 15 | 64 | 78 / 78 | 45 / 45 | 41 | — | 14.6 / 21 | 38.5 | 2.81 | 1.95 | 0.53 | 15 | 1642 |
| n7_J1_c3_r1280 | 7 | 8 | 15 | 66 | 81 / 81 | 49 / 49 | 42 | — | 14.6 / 21 | 38.5 | 2.88 | 2.00 | 0.52 | 15 | 1643 |
| n7_J1_c3_r640 | 7 | 8 | 15 | 64 | 78 / 78 | 45 / 45 | 41 | — | 14.6 / 21 | 38.5 | 2.81 | 1.95 | 0.53 | 15 | 1641 |
| n7_J1_c40_r0 | 7 | 8 | 15 | 79 | 90 / 90 | 53 / 53 | 48 | — | 18.9 / 26 | 45.6 | 2.55 | 1.85 | 0.53 | 15 | 1642 |
| n7_J1_c40_r1280 | 7 | 8 | 15 | 78 | 89 / 89 | 52 / 52 | 48 | — | 18.9 / 26 | 45.6 | 2.55 | 1.85 | 0.54 | 15 | 1642 |
| n7_J1_c40_r640 | 7 | 8 | 15 | 78 | 89 / 89 | 53 / 53 | 48 | — | 18.9 / 26 | 45.6 | 2.55 | 1.85 | 0.54 | 15 | 1643 |
| n7_J1_c55_r896 | 7 | 8 | 15 | 71 | 84 / 84 | 49 / 49 | 45 | — | 16.6 / 23 | 41.9 | 2.70 | 1.96 | 0.54 | 15 | 1642 |
| n7_J2_c3_r0 | 7 | 16 | 31 | 76 | 102 / 102 | 59 / 59 | 55 | — | 16.5 / 28 | 57.6 | 3.33 | 1.96 | 0.54 | 31 | 1644 |
| n7_J2_c40_r512 | 7 | 16 | 31 | 88 | 109 / 109 | 65 / 65 | 61 | — | 19.7 / 32 | 62.9 | 3.10 | 1.91 | 0.56 | 31 | 1643 |
| n7_J2_c55_r1280 | 7 | 16 | 31 | 86 | 109 / 109 | 65 / 65 | 61 | — | 20.0 / 32 | 63.4 | 3.06 | 1.91 | 0.56 | 31 | 1643 |
| n7_J1_rand1 | 7 | 8 | 15 | 78 | 89 / 89 | 53 / 53 | 48 | — | 19.7 / 27 | 47.0 | 2.44 | 1.78 | 0.54 | 15 | 1642 |
| n7_J1_rand2 | 7 | 8 | 15 | 76 | 89 / 89 | 53 / 53 | 48 | — | 19.7 / 27 | 47.0 | 2.44 | 1.78 | 0.54 | 15 | 1642 |
| n7_J2_rand1 | 7 | 16 | 31 | 90 | 110 / 110 | 67 / 67 | 63 | — | 22.3 / 34 | 67.2 | 2.83 | 1.85 | 0.57 | 31 | 1644 |
| n8_J2_c3_r0 | 8 | 16 | 31 | 128 | 152 / 152 | 98 / 98 | 92 | — | 32.3 / 45 | 84.3 | 2.85 | 2.04 | 0.61 | 31 | 1646 |
| n8_J2_c3_r1024 | 8 | 16 | 31 | 128 | 152 / 152 | 97 / 97 | 92 | — | 32.3 / 45 | 84.3 | 2.85 | 2.04 | 0.61 | 31 | 1648 |
| n8_J2_c40_r0 | 8 | 16 | 31 | 153 | 174 / 174 | 114 / 114 | 108 | — | 38.5 / 52 | 94.6 | 2.81 | 2.08 | 0.62 | 31 | 1648 |
| n8_J2_c40_r1024 | 8 | 16 | 31 | 151 | 174 / 174 | 114 / 114 | 108 | — | 38.5 / 52 | 94.6 | 2.81 | 2.08 | 0.62 | 31 | 1649 |
| n8_J2_c55_r512 | 8 | 16 | 31 | 151 | 172 / 172 | 114 / 114 | 108 | — | 39.1 / 52 | 95.6 | 2.76 | 2.08 | 0.63 | 31 | 1652 |
| n8_J2_rand1 | 8 | 16 | 31 | 156 | 176 / 176 | 114 / 114 | 108 | — | 43.6 / 57 | 103.1 | 2.48 | 1.89 | 0.61 | 31 | 1650 |
| n8_J2_rand2 | 8 | 16 | 31 | 159 | 176 / 176 | 114 / 114 | 108 | — | 43.6 / 57 | 103.1 | 2.48 | 1.89 | 0.61 | 31 | 1649 |

(`s` = summed wall-clock seconds of all methods on that instance; tags: n, J words, column, first row.)

Observations:
- **(c) never approaches the chained LB**: linear 2.6-3.6x the naive and 1.96-2.33x the refined
  LB; with the bilinear probe 2.4-3.3x / 1.78-2.08x; uniformly across blocks, column types, n, m. It lands **at ~0.95-1.2x the two-pool LB** (e.g.
  45-53 vs 38.5-45.6 at n=7, m=8; 97-114 vs 84-96 at n=8, m=16): shared pool beats every
  two-pool *construction* we have ((c)/(b) = 0.58-0.66, and below cpl1 by 25-35%), but only
  reaches about the two-pool *bound*.
- Warm-start local search (annealing + gate removal, 11-12 min per instance) removed **zero**
  gates from any linear construction; annealing from random reached only N ~ 118-120 at n=7
  (i.e. "span all 128 rows"). This only says the annealer is weak (it cannot even rediscover the
  linear constructor's 45); it is **not** evidence of a structural barrier.
- Exhaustive bilinear search of each output's last product gains ~t/S products per output
  (t=18: n=7 45 -> 41, 53 -> 48; n=8 98 -> 92, 114 -> 108; t=22 on n=7 c40: 54 -> 47). Still ~1.8-1.95x the refined LB, and the
  gain shrinks with S (production S=89: ~1.5 %) while its cost is 2^t per output.
- Random controls behave like the real 8-bit columns (n=7: 53 vs 52-53; n=8: 114 vs 114).
  The 6-bit columns are cheaper only through their 2 constant bits (m_eff = 6).

### Full size: the linear shared-pool constructor on the real J=5 files
1,753 rows x 40 bits, W = 77 (11 + 40 + 77 = 128 qubits), random chained pool K = 77, best of 6
random constructions (~5-10 s each), verified exactly on all 1,753 rows, peak live 77:

| cols (file) | non-constant bits | ANDs (pool 77 + products) | chained LB naive / ref | two-pool LB | / naive | / ref | / two-pool |
|---|---|---|---|---|---|---|---|
| 0-4 | 33 | 662 (77 + 585) | 236.1 / 274 | 471.3 | 2.80 | 2.42 | 1.40 |
| 5-9 | 33 | 662 (77 + 585) | 237.6 / 275 | 473.8 | 2.79 | 2.41 | 1.40 |
| 10-14 | 33 | 661 (77 + 584) | 238.0 / 276 | 474.5 | 2.78 | 2.39 | 1.39 |
| 15-19 | 36 | 703 (77 + 626) | 238.4 / 276 | 475.2 | 2.95 | 2.55 | 1.48 |
| 20-24 | 36 | 702 (77 + 625) | 238.5 / 276 | 475.3 | 2.94 | 2.54 | 1.48 |
| 25-29 | 35 | 690 (77 + 613) | 236.4 / 274 | 471.8 | 2.92 | 2.52 | 1.46 |
| 30-34 | 40 | 756 (77 + 679) | 275.8 / 316 | 537.8 | 2.74 | 2.39 | 1.41 |
| 35-39 | 40 | 754 (77 + 677) | 292.6 / 333 | 565.9 | 2.58 | 2.26 | 1.33 |
| 40-44 | 40 | 755 (77 + 678) | 292.1 / 333 | 565.0 | 2.58 | 2.27 | 1.34 |
| 45-49 | 40 | 755 (77 + 678) | 292.6 / 333 | 565.9 | 2.58 | 2.27 | 1.33 |
| 50-54 | 40 | 755 (77 + 678) | 298.5 / 340 | 575.8 | 2.53 | 2.22 | 1.31 |
| 55-59 | 40 | 755 (77 + 678) | 284.7 / 325 | 552.7 | 2.65 | 2.32 | 1.37 |
| 60-64 | 40 | 755 (77 + 678) | 302.0 / 343 | 581.7 | 2.50 | 2.20 | 1.30 |
| 65-69 | 40 | 755 (77 + 678) | 292.7 / 334 | 566.2 | 2.58 | 2.26 | 1.33 |
| 70-74 | 40 | 755 (77 + 678) | 293.5 / 334 | 567.5 | 2.57 | 2.26 | 1.33 |
| (31-35, cpl1's file) | 40 | 755 (77 + 678) | 282.3 / 323 | 548.7 | 2.67 | 2.34 | 1.38 |
| **15 files** | | **10,875** | 4,049.5 / 4,642 | | 2.69 | 2.34 | |

The count is essentially **data-independent**: it is fixed by the number of non-constant output
bits (33 -> 661-662, 35 -> 690, 36 -> 702-703, 40 -> 754-756), because the constructor only
uses generic linear algebra. The "6-bit" files carry 33-36 live bits (bit 6 is sometimes set).

i.e. ~2.5-2.95x the naive chained LB, ~2.2-2.55x the refined LB and ~1.3-1.5x the two-pool LB:
the same ratios as the scale models (the small-scale ratio predicts the full-size count to
within ~10-15 %). It beats cpl1 (909 / 1,030) by 27 %.

## Verdict
Gate: GO iff (c) <= 1.5x the chained LB and clearly below (b) / the two-pool LB, consistently.
**NO-GO for this cycle: no polynomial construction we have gets within 2x of the chained
counting LB.** Closing the gap needs a bilinear (MQ-type) solve per product. Exact optima at
n <= 5 reach the LB, so this is a **construction gap, not evidence that shared-pool / chained
circuits cannot approach the LB**.
- (c) is 2.4-3.6x the naive (gate) LB and 1.8-2.3x the heuristic refined LB on every scale-model
  instance (the lower ends only with the non-scalable bilinear probe); our methods get to about
  the two-pool bound (0.95-1.2x), not below it.
- The gap is explained by the constructor: it fixes v at random and solves u, so each AND absorbs
  ~S constraints, while the naive LB credits 2S + m (the v freedom = bilinear, plus the m-bit
  fan-out = a rank / factorization freedom). Full size (2·88 + 40)/88 = 2.45, matching the
  measured 2.5-2.95x.
- The tools that could target this are exponential: SAT stops at n = 5; the bilinear
  last-product search is 2^t per output (gain <= m products). Annealing is too weak to count
  either way (see above).
- At production size (S = 88, ~700 products, 70k constraints) no method here scales. Public
  ~260-290 / 1,220-row numbers therefore use structure we do not see, a much stronger
  (bilinear) construction, or a non-coherent trick (cpl1 review F4).

## Extrapolation (T = 7,784 + 2 x pass, Q = 431 exact per `verify.py`, lambda_eff 47.2722)
**Baseline (corrected, review cpl3 P1-1):** the current headline on main is **5.0008x**:
T 28,676 = 20,892 angles + 7,784 heuristic, Q 495, lambda_eff 47.2722; geomean **8.9434** with
invsqrt 11.0899 and dqi 12.8986 (gu decoder, merged as 817ad17 in #74; later: DQI-4, 13.005361x). The earlier text compared
against the C36 headline 4.8810x (lambda 48.43); that was the wrong baseline.

| case | pass | T | Q | x | vs 5.0008 | geomean |
|---|---|---|---|---|---|---|
| headline today (J=13) | 10,446 | 28,676 | 495 | 5.0008 | - | 8.9434 |
| linear loader, measured | 10,875 (+4.1 %) | 29,534 (+3.0 %) | 431 (-12.9 %) | **5.5765** | **+11.5 %** | 9.274 (+3.7 %) |
| worst case 15 x 756 | 11,340 | 30,464 | 431 | 5.406 | +8.1 % | 9.179 |

**The pass is worse than today's; the whole gain comes from Q** (495 -> 431). Break-even pass at
Q = 431 is **12,575** (headroom 15.6 % over 10,875).

- Ratio method, (c)/naive LB x full-size naive LB: 6-bit ~3.1 x 236 = ~730, 8-bit ~2.9 x 282 =
  ~820; with the refined LB: 2.2 x 274 = ~600, 2.15 x 323 = ~690. The measured full-size
  constructor sits between the two (661-703 / 754-756), so we use the measured numbers.
- Exact 15-file pass (plain J=5 slices) = **10,875** -> T = 29,534, dfthcsos multiplier
  x = 3,355,599,588.3155 / (47.2722 x T x 431) = **5.577**, geomean = cbrt(11.0899 x 12.8986 x x)
  = **9.274**. Brief style 6 x 662 + 9 x 755 = 10,767 -> x = 5.618 (geomean 9.297); worst case
  (all 15 files at 40 live bits, 15 x 756 = 11,340) -> x = 5.406 (geomean 9.179).
- For reference: gate 450/file -> x = 7.738 (geomean 10.34); 1.5x naive LB -> x = 8.38; cpl1
  (909 / 1,040) -> x = 4.40; break-even with the 5.0008x headline (geomean 8.9434) at
  Q = 431: pass 12,575.
- Fits 128 qubits (peak live 77 = W exactly; no slack for an extra temp, see risks).

## Side finding: the linear shared-pool loader clears the score break-even (owner decision)
It misses the 450 gate and the gap-test GO, but it projects to x = 5.5765 vs 5.0008 today
(**+11.5 %** dfthcsos, geomean 9.274 = +3.7 %; worst case 15 x 756: x 5.406 = +8.1 %, geomean
9.179). The pass is 4.1 % worse than today's J=13 unary pass (10,446 -> 10,875, T +3.0 %); **the
whole gain is from Q** (495 -> 431, -12.9 %). It needs no
search (polynomial, seconds per file). **Proposed build (~1.5-2 agent-days):**
1. kickmix emitter (0.5 d): pool ANDs as `and_init` on in-place forms (pivot choice so the two
   forms never share a modified pivot), products as one CCX onto one target with CNOT-conjugated
   fan-out, pool uncompute HMR + conditioned CZ in reverse order; exact basis-sim tests.
2. Official per-file verifier (0.25 d): `recover_words_from_circuits`, cols 0-4 and 31-35;
   Toffolis/pass must equal the AND count.
3. Delta-batch family (0.5 d): 15 files on XOR deltas, family verify, re-derive Q (= 431?) and T
   in the real layout.
4. Integration + score (0.5 d); then optionally polish (more tries, K and order search: ~1-3 %).
Risks: (i) retired: Q = 431 is exact per `verify.py` (heuristic persistent 87 + J·brot +
max(heuristic temp 304, angles temp 128 - 11 - J·brot = 77)); break-even pass 12,575, headroom
15.6 %; (ii) zero qubit slack
(11 + 40 + 77); if any temp is needed, K = 76 costs ~+8 ANDs/file; (iii) delta tables could be
less compressible than plain slices (6-bit XOR stays 6-bit; expected equal); (iv) in-place forms
touch selection qubits (restored; cpl1 did the same and passed the verifier).

## Open items (review cpl3, not yet done)
- **Delta tables (P2-4).** Full-size counts use raw slices `w[:, col:col+5]`; each file must load
  delta_k = batch_k XOR batch_(k-1) in the column order generate.py emits (also run in reverse).
  Expect at most a few dozen extra ANDs, bounded by the 15 x 756 worst case. `nonzero_bits`
  counts `F.any(axis=0)`, not non-constant bits (conservative, mislabelled).
- **Emitter risks (P2-5).** `verify()` checks the algebra, not emittability: (i) pivot feasibility
  of the in-place forms (u = v or a constant-only form must become CNOT/X or a counted CCX);
  (ii) the MBU phase fix must pass `_check_state`; (iii) CCX targets must be word bits, never
  controls; (iv) `num_qubits` <= 128 with no stray ids, zero slack (11 + 40 + 77). Do "emit one
  file + official `recover_words_from_circuits`, forward and reverse" first (~1 h de-risk).
- **J sweep (P3-2).** The angles workspace hides under the heuristic's 304 temps, so smaller J
  lowers Q and grows the pool: J = 3/4/5/6 -> Q 415/423/431/439, W 93/85/77/69. Rough model puts
  J = 4 at ~10.5k/pass, Q 423 (~+1-2 % over J = 5). ~30 min count sweep on deltas; also K < W.
- **Fan-out rank heuristic (P3-3, speculative).** Reuse each v_p across outputs and minimise the
  per-block rank of the u-coefficients (greedy over the nullspace): polynomial, targets the
  non-MQ (+m) part of the gap. Follow-up, not needed for the build.

## Scale-up risk of the near-LB direction (for the record)
The exact / bilinear methods are exponential (SAT dies at n=6; bilinear probe 2^t per output);
local search shows no gain even at n=7. A full-size 1,753 x 40 instance has ~700 ANDs and 70k
GF(2) constraints; even verifying a candidate needs a 1,753-dim span check per output (cheap),
but finding near-LB circuits would need a new idea, not more compute.

## Reproduce (MS-A2, `~/scratch/cpl3`, own venv with numpy, numba, python-sat)
    python scripts/dfthcsos_gaptest.py TABLE.npz --suite sat  --methods sat --budget 300 --workers 8 --out sat.jsonl
    python scripts/dfthcsos_gaptest.py TABLE.npz --suite sat5 --methods sat --budget 900 --workers 3 --out sat5.jsonl
    python scripts/dfthcsos_gaptest.py TABLE.npz --suite main --methods cpl1 pool twopool --budget 700 --workers 12 --out main.jsonl
    python scripts/dfthcsos_gaptest.py TABLE.npz --suite main --methods poolbil --budget 240 --workers 10 --out poolbil.jsonl
    python scripts/dfthcsos_gaptest.py TABLE.npz --suite satdesc --methods satdesc --budget 600 --workers 1 --out satdesc.jsonl
    python scripts/dfthcsos_gaptest.py --report main.jsonl poolbil.jsonl

## cpl5 — linear shared-pool loader de-risk (2026-12-10)
Real loaded tables (delta_k = batch_k XOR batch_(k-1), `qrom.delta_tables`), linear constructor, best of 16 seeds,
pool K = W, every circuit verified on all 1,753 rows:

| J | files | pass | Q | T | x | vs 5.0008x | geomean |
|---|---|---|---|---|---|---|---|
| 5 | 15 | 10,912 | 431 | 29,608 | 5.5626 | +11.2 % | 9.267 |
| 4 | 19 | 11,123 | 423 | 30,030 | 5.5882 | +11.7 % | 9.281 |

Deltas add +37 ANDs per pass over raw columns (J=5). Break-even pass: 12,575 (J=5) and 12,887 (J=4).
Emitter `vqcc/dfthcsos_linloader.py`:
- in-place affine forms with non-shared pivots; degenerate gates emitted as CNOT/X;
- products as a CCX with CNOT-conjugated fan-out;
- pool cleared with HMR + conditioned CZ;
- width n + 8J + K = 128.

Official `recover_words_from_circuits` on J=5 file 0 (all addresses, forward + reverse): **PASS**, 663 Toffolis/pass
= ANDs, 128 qubits. The middle-file verify with batch k-1 present (`scripts/dfthcsos_linloader_derisk.py verify
--file 7`) is still pending. Gate: GO iff that passes.

## cpl6 — build: opt-in generator option `--loader linear` (2026-12-11)
`tasks/dfthcsos/generate.py --loader {unary,linear}` (default `unary` when cpl6 landed; **`linear` since cpl8**, `--loader unary` opts out, output unchanged). With `linear` the generator
builds the loader on the FINAL words it writes (after the gauge, which leaves the words alone, and after the address
order decision), via `linloader.plan_family` (file `k`: best of 16 constructions seeded `seed + 1000*k`, each verified
on all rows; worker count does not change the result) and `linloader.family_circuits`. `--batch-size auto` measures
every `J in {4, 5}` x address order and keeps the lowest `T*Q` priced with the official heuristic
(`linloader.price`). Details and flags: `tasks/dfthcsos/README.md`, section "Linear shared-pool ANGLE loader".

The full family's official 3-salt verify settles the cpl5 middle-file gate. Every file k > 0 runs with batch k-1
already in the registers. The official verify proves every circuit is clean and forward/reverse consistent; that the loaded words equal the table was inferred from the identical metrics (error_1/2, Lambda, E_gap) and, since cpl7, is asserted directly by the generator (recovered `angle_words` == the final words, fail closed).

| run (MS-A2, G94 frozen, `official_full`) | J | pass | T | Q | lambda_eff | score | x | salts |
|---|---|---|---|---|---|---|---|---|
| `--loader unary` (cpl6 default), control | 13 | 10,446 | 28,676 | 495 | 47.2721776 | 671,010,597.56 | 5.0008 | 3/3 PASS |
| `--loader linear` | 4 | 11,123 | 30,030 | 423 | 47.2721776 | 600,483,817.64 | **5.5882** | 3/3 PASS |

- Measured: J=4 T*Q 12,702,690 (picked) vs J=5 12,761,048 (pass 10,912). Both equal the cpl5 counts exactly.
  The optimized address order returns the given rows (skipped).
- Toffolis per pass (official) = ANDs = 11,123, 0 degenerate. Every file is 128 qubits, pool 85.
- The control is byte-identical to the 817ad17 main build: same 6 kmb + submission.npz sha256.
- error_1 / error_2 / Lambda / E_gap are identical in both runs (same submission.npz). Worst-salt multiplier 5.5882x
  (+11.7 % vs 5.0008x), geomean 9.2807.

## cpl8 — linear loader is the default (2026-12-11)
Owner-approved. `generate.py --loader` defaults to `linear`; `--loader unary` is the opt-out and stays byte-identical
(5.0008x, T 28,676, Q 495, `submission_sha256` `00515ed6...`). `--linloader-jobs` defaults to `min(cpu count, 12)` (the
result does not depend on it) and `--linloader-tries/-seed/-jobs` default to `None`, so any explicit value with
`--loader unary` is refused. The b8/compact pipeline scripts pin `--loader unary` (their recorded results are unary);
`scripts/dfthcsos_c36_verify.sh` expects the linear headline for G94 (`LOADER=unary` for 5.0008x; the older C36 table is
unary only). Official 3-salt on the frozen G94 table, MS-A2: default (linear) J=4, T 30,030, Q 423, **5.5882x**,
score 600,483,817.6411, `submission_sha256` `c09ae29c...`; `--loader unary` control 5.0008x, T 28,676, Q 495. Local geomean
**9.2807** = cbrt(11.0899 x 12.8986 x 5.5882), previous 8.9434 (5.0008x) (computed with the pre-DQI-4 dqi 12.8986x; the dqi circuit is now DQI-4, 13.005361x). Kaggle submission: pending.
