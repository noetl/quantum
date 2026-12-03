# dfthcsos

Block encoding of a double-factorized / tensor-hypercontraction chemistry
Hamiltonian (FeMoCo). The kickmix piece is the angle lookup; the rest of the
block encoding is priced with the published cost formula.

**Deliverable:** `dfthcsos/angle_k_0` through `dfthcsos/angle_k_N` with no gaps,
plus `dfthcsos/submission.npz` holding `U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`,
and `tree_edges`. `python tasks/dfthcsos/generate.py` builds the family (our own loaders,
`vqcc/dfthcsos_qrom.py`) and writes it to `submissions/dfthcsos/` only if the OFFICIAL
verifier (`<data>/verifiers/dfthcsos/verify.py`) passes at every salt.

**Cost.** `score = lambda_eff * T_total * Q_total` (official verifier, lower is better), with
`lambda_eff = sqrt(E_gap (2 Lambda - E_gap))`; `T_total = 2 * sum_k Toffoli(ANGLE_k) +
heuristic(R, B, C, brot)` and `Q_total = 90 + J * brot + max(544, angles_temp)` for the baseline
shape (`R, B, C = 65, 60, 60`). Constraints: every ANGLE_k has at most 128 qubits, `error_1,
error_2 <= 20 mHa`, `Lambda > 49.0`, `E_gap > 3.914898`.

## Result (official verifier, MS-A2, `official_full: true`, salts `""`, `noetl-s1`, `noetl-s2`)

Local runs; nothing was submitted to Kaggle. Words from the organisers' baseline factorization
(`--words baseline12`, their 12-bit table) or its plain nearest rounding (`--words nearest`);
only the circuits are ours.

| | reference (10 QROMs, J 8) | ours, J 8 | **ours, J 9** | ours, brot 13 J 8 (`nearest`) |
| --- | --- | --- | --- | --- |
| brot / J / K | 12 / 8 / 10 | 12 / 8 / 10 | **12 / 9 / 9** | 13 / 8 / 10 |
| angle qubits (12 selection + J*brot + ancillas) | 119 (11) | 119 (11) | **128 (8)** | 127 (11) |
| Toffolis per circuit (one pass) | 3,974 | 3,974 | **4,083.5** (mean, see below) | 3,974 |
| ANGLES T (both passes) | 79,480 | 79,480 | **73,503** | 79,480 |
| heuristic T (846 + 9,461 + Givens) | 13,757 | 13,757 | 13,757 | 14,057 |
| **T_total** | 93,237 | 93,237 | **87,260** | 93,537 |
| **Q_total** (90 + J*brot + 544) | 730 | 730 | **742** | 738 |
| Lambda / E_gap | 308.456 / 3.9655 | same | same | 308.447 / 3.9566 |
| error_1 / error_2 (mHa) | 3.19 / 18.64 | same | same | 1.59 / 16.80 |
| lambda_eff | 49.301369 | 49.301369 | 49.301369 | 49.246058 |
| **score** (worst of 3 salts) | 3,355,599,588.3 | 3,355,599,588.3 | **3,192,113,376.0** | 3,399,470,431.1 |
| **ratio** | 1.0 | 1.0000 | **1.0512** | 0.9871 |

* J 8 reproduces the reference exactly (same `lambda_eff`, T 93,237, Q 730, 3,974 Toffolis per
  circuit): our unary iteration is as cheap as the reference QROM when the ancillas are free, so
  that run isolates the circuits.
* **J 9 is the best J at brot 12.** `12 + 9*12 = 120` leaves 8 qubits under the 128 cap, and 8
  ancillas are what the budgeted loader needs (J 10 would need 132 qubits for the registers alone).
  K drops from 10 to 9. The per-circuit Toffoli count is a mean over shots (the conditioned
  `CCZ` of the dropped levels fires on half of them), so the verifier's T differs slightly per
  salt (87,259.99 / 87,260.04 / 87,260.04); the score above is the worst salt.
* brot 13 (`nearest`) is worse than brot 12: `lambda_eff` is 0.11 % lower but brot 13 forces
  J 8 (`12 + 9*13 = 129 > 128`) and raises the heuristic term (+300 Toffolis).
* The ancilla column is `angles_temporary_qubits` in the verifier JSON; `Q_total` only charges
  `max(544, angles_temp)`, so the ancillas matter through the 128 cap alone.

## Design (`vqcc/dfthcsos_qrom.py`, written from scratch)

`ANGLE_k : |a>|z> -> |a>|z XOR delta[k, a]>` is a table lookup XOR-ed into `J` registers. The
loader walks the binary tree of the 12 selection bits (most significant first):

* a node's control is the AND of its prefix literals; **materialised** nodes (kept levels) hold it
  in one ancilla. A child whose parent is a single qubit is built with the sibling trick: one
  Toffoli computes `parent AND NOT bit`, `CNOT(parent, x)` turns it into `parent AND bit`, and
  `HMR` plus a `CZ` conditioned on the outcome uncomputes it. This is `L - 2 = 3,974` Toffolis for
  the 3,976 addresses.
* the data bits are a CNOT fan-out from a node's control into the word registers; the selection
  register is only used as controls (X-conjugated around single gates) and is never measured.
* **Ancilla budget.** Dropping a level (not holding its AND) saves one ancilla; its nodes are then
  built by an AND ladder from the nearest kept ancestor (intermediates cleared at once by `HMR` +
  `CZ`), and cleared by `HMR` plus a *conditioned* multi-controlled `Z` (`c - 2` Toffoli-like gates
  on the half of the shots whose outcome is 1). Dropping is cheap near the root (few nodes) and
  expensive near the leaves; `plan_loader` picks the kept set within a budget (greedy, equal to
  the exhaustive optimum on the real tables at 8 and 7 ancillas).
* **Deferred phase fixes.** The fix for a node built from selection bits only is a function of the
  (unchanged) selection register, so all of them are merged into one GF(2) polynomial applied at
  the end: the classical XOR of the contributing `HMR` outcomes is free, each monomial of degree
  `d` costs `d - 2` Toffoli-like gates on half the shots. With 8 ancillas this took 4,120 to
  4,083.5 Toffolis per circuit.
* **Pruning.** Addresses `>= L` are don't-cares (a node whose right half is out of range ignores
  its split bit); an all-zero subtree emits nothing; a subtree with equal rows fans out from its
  own control; two equal halves ignore the split bit. Random 12-bit angle deltas hit none of
  these, so they are for correctness at the edges (and for tiny tables), not a saving here.

Measured model (real baseline tables, K circuits equal): ancillas 11 → 3,974; 10 → 3,984.5;
9 → 4,011; **8 → 4,083.5**; 7 → 4,270; 6 → 4,704; 5 → 5,820; fewer than 5 is infeasible with
this scheme.

`vqcc/dfthcsos_baseline_words.py` provides the words (`get_words(data_dir, brot, method)`),
`vqcc/dfthcsos_submission.py` writes the directory and computes the verifier's
`submission_sha256` (cross-checked against the verifier's JSON before anything is written).

## Originality and data provenance

The loader, planner, deferred-phase scheme and generator are our own code. The reference
`example_submission/angle_k_reference_circuit.py` was skimmed for kickmix API idioms only (its
structure is the textbook Qualtran QROM; ours differs: kept-level budget, ladder materialisation,
deferred phase polynomial, don't-care pruning) and `portfolio/` and public competitor circuits
were not read. The organisers' baseline factorization
(`<data>/sample_submission/dfthcsos/submission.npz`: `U`, `W`, `H2_I`, `H1_I`, `Hsym_lower`,
`tree_edges`, and its 12-bit `angle_words` for `baseline12`) is the starting point the organisers
provide and is read at run time from `--data-dir`. The competition data is license-restricted:
nothing from it (angle words, weights, tables derived from them) is stored in the repository, and
the generated `.kmb`/`.npz` go to the git-ignored `submissions/`. `--words nearest` rounds the
baseline's exact vectors (plain nearest, no error-aware rounding or weight refit); the
error-aware quantizer is the separate `vqcc/dfthcsos_words.py` (`--words codex`, not in this
checkout yet).

## Physical validity

Measurements are only measurement-based uncomputation: `HMR` of ancillas that hold an AND, whose
outcomes feed `CZ`/`CCZ`/`Z`/`NEG` conditioned phase fix-ups (and classical XORs of those bits).
The selection register, which holds the address, is never measured; the word registers are only
targets of CNOTs. No `Z_POW`. Every ancilla is returned to `|0>` by `HMR` (which resets). The
verifier checks every address at 64 shots for phase, selection, workspace and padding.

## Reproduce

```
# on a Linux x86-64 CPython 3.13 host with <data>/kickmix first on PYTHONPATH (MS-A2 / AMD box)
python tasks/dfthcsos/generate.py --words baseline12 --brot 12 --batch-size 9
python tasks/dfthcsos/generate.py --words baseline12 --brot 12 --batch-size 8
python tasks/dfthcsos/generate.py --words nearest --brot 13 --batch-size 8
```

Word tables and auto parameters:

```
# error-aware table from vqcc/dfthcsos_words.py (build_table(data_dir, brot, profile)); fails closed
python tasks/dfthcsos/generate.py --words codex --profile default --brot 11 \
    --batch-size auto --ancillas auto
# a prebuilt table npz kept outside the repo (keys words, tree_edges, W, H2_I, brot; brot must match)
python tasks/dfthcsos/generate.py --words-npz ~/scratch/vqcc-runs/dfthcsos/words/b11.npz \
    --brot 11 --batch-size auto --ancillas auto
```

`--batch-size auto` / `--ancillas auto` minimise the predicted `T_total * Q_total` over `(J, ancilla
budget)` with the measured Toffoli-vs-ancilla table above (`vqcc/dfthcsos_plan.py`; respects
`12 + J*brot + anc <= 128`) and print the predicted table; explicit integers still work. It picks
J 9 / 8 ancillas at brot 12, J 9 / 11 at brot 11, J 10 / 11 at brot 10, J 11 / 11 at brot 9. The
words come back as decoded `U` (`(R, B, 76)` float32), with `W`, `H2_I`, `tree_edges` from the table
and `H1_I`, `Hsym_lower` from the baseline; the JSON report records `words_table` (`words_sha256`,
`weights_sha256`, metrics) and `auto_prediction`.

`--salts` defaults to `"",noetl-s1,noetl-s2`; a reduced run (`--shots-per-address`), installed
kickmix, fixture data or unpinned verifier files make the output a `*.dev` directory with
`official_full: false`. The pinned sha256s are the dfthcsos `verify.py`, `dfthcsos/__init__.py`,
`scoreinfra/*.py` and `kickmix.so` of the competition data of 2026-10-22.

## Next ideas

* The lever is now the words: each brot step down shrinks `J*brot` room. brot 11 / J 10 and
  brot 10 / J 11 need <= 6 ancillas, where our loader costs 4,704 Toffolis per circuit (K 8 or 7),
  so it only wins with the error-aware quantizer (brot 11 `nearest` fails at 25 mHa) and a cheaper
  low-ancilla loader; brot 9 / J 12 fits 8 ancillas (K 7, 4,083.5 each).
* A cheaper low-ancilla loader: share ladders between sibling dropped nodes without holding an
  extra qubit during descent, and a floor below 5 ancillas.
* Lower `lambda_eff` with a better factorization / weight refit (the other factor).
