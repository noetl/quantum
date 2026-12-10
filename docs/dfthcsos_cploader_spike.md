# cpl1 — dfthcsos cached-product ANGLE loader spike: **NO-GO**

Date 2026-12-10. Branch `feat/dfthcsos-cploader` (worktree /Volumes/X10/projects/noetl/quantum-cpl),
local commits ead9cbb, 7dd4090 (+ this result's commit), **not pushed**, no PR. Runs on MS-A2 in
~/scratch/cpl1 (src synced copy, `nice -n 10`); G94 table read in place (sha e42d35ac..., untouched).

## Verdict
Gate: J=5 file <= ~450 Toffolis/pass at <= 128 qubits. **Best measured J=5: 909 (6-bit columns
0-4) / 1,030 (8-bit columns 31-35), i.e. 2.0-2.3x over the gate.** J=4 tried as well (best 746, model)
and also misses. The counting bounds below say the gate cannot be reached by *any* non-chained
cached-product design under the 128-qubit cap. Only a chained AND circuit could do it in principle,
and I know of no constructive method that gets near that bound on random-looking data.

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
tensor LB: non-chained products need P >= H/(A+B+m), with the cap A+B <= 130-m-temps, plus the cache.
chained LB: P >= H/(2Q+m), Q = 128-m live signals (absolute counting bound, not constructive).

| J | slice | H/row | qubits (b=6 / b=5) | slice-rank model b=6 | tensor LB | chained LB | unary |
|---|---|---|---|---|---|---|---|
| 4 | cols 0-3 | 23.1 | 104 / 74 | ~ | 398 (519) | 181 (250) | 1741 |
| 4 | cols 31-34 | 28.0 | 104 / 74 | ~ | 465 (519) | 219 (250) | 1741 |
| 5 | cols 0-4 | 29.1 | 112 / 82 | 1189 (generic) | 471 (620) | 236 (325) | 1741 |
| 5 | cols 31-35 | 34.8 | 112 / 82 | 1189 (generic) | 549 (620) | 282 (325) | 1741 |
| 6 | cols 31-36 | 42.4 | 120 / 90 | — | n/a (A*B can't cover rows) | 357 (405) | 1741 |
| 8 | cols 31-38 | 57.4 | 136 (over) / 106 | over cap | n/a | — | 1741 |

Structural reason: a b-bit cache gives at best 2^-b Toffolis per (row x bit), against unary J=13's
1/104. Beating unary needs b>=7, which is 120 cache qubits and does not fit. At J=5 even a perfect
generic-rank tensor split needs >= ~470-620 including cache.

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
used: Z-measuring address-dependent qubits to make gates conditional. That would pass the classical
per-address simulation but is not a coherent oracle.

## Projected full-table pass cost
J=5, K=15 files: about 6 x ~909 (6-bit batches) + 9 x ~1040 (8-bit) ≈ **14.8k Toffolis/pass**, against
10,446 today (J=13 unary, 6 x 1741), so **+42% Toffolis**. It saves 64 persistent word qubits (40 vs 104
in Q_total). Assuming a heuristic of roughly 14k Toffolis, T rises about 25% and Q falls about 9%, so
the score gets worse. J=4 (19 files, ~746-913 each) is worse still. J=8 is no better than unary per file.

## Remaining effort if pursued anyway
A full 15-file build would take about half a day: delta-batch family builder, b picked per file,
family verify. It is not recommended. The only open direction is genuinely *chained* AND circuits
(counting bound ~280 for J=5), which needs a new search method and has no known construction near
the bound. I would treat that as research, not an engineering follow-up.
