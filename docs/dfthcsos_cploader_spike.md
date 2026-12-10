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
