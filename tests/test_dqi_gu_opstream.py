"""Invariant-aware operation-stream provenance scan of the active ``gu`` DQI decoder
(``DqiParams(decoder="gu")``, the default).

Plain ``unittest`` on purpose: ``tests/test_dqi_gu6.py`` is pytest-style and skips itself when
pytest is missing, and baseline CI runs ``python -m unittest discover`` without pytest, so this
scan lives in its own module (no ``import pytest`` anywhere).  The scanner
(:class:`GuOpStreamScan` / :func:`scan_gu_opstream`) only reads attributes of the operations
(``name``, ``qubits``, ``bits``, ``condition``, ``info``), so the negative tests feed it small
synthetic op lists and need no kickmix build; only the full-circuit test needs kickmix.  That
test is deliberately always-on when kickmix is importable (the repo has no slow-test env-var
convention; ``VQCC_DATA_DIR`` etc. gate on external data, not on runtime).

Why the older "HMR never targets a syndrome qubit" rule (``OpStreamProvenance``) cannot be reused
----------------------------------------------------------------------------------------------
The gu decoder deliberately measures (HMR) words that sit on the physical S_hi qubits S[35..69]:

* ``vqcc/dqi_gu_circuit.py`` step 4: the evaluator computes S := (sigma^ * S) mod z^70 in place,
  leaving Omega^ in S[0..34] and **S[35..69] = 0 on every correctly decoded shot**.
* Steps 5-7 then reuse those qubits as Euclid ring 1 = S[35..53], ring 2 = S[54..69] + X_0..2
  (``hi = S[t:n] + X``), and finalize keeps B / c / A in them.  The ring words are erased by
  measurement-based uncomputation (MBU): ``EuclidGates._mbu`` (``g(0) == M f0``, ``alpha ==
  f0 vf0``, ``alpha == g0 vg0``), the ``mbu`` of ``finalize_apply`` (``vg_i == lam E_i``,
  ``vf_e == c B_e``) are HMR of a *word* (12 qubits, ``D``) that equals a *bilinear product* of
  other live words, followed immediately by ``gf2_phase_by_product(x, y, mask=bits)``, the
  Clifford phase fix-up: CZ (or Z) phase operations conditioned on the 12 HMR outcome bits,
  inside an ``@enter:gf_phase_by_product`` block.
* ``free_zero_words`` (``GuChain``: X / eustack / delta in ``euclid_free``, Y in
  ``finalize_rev``) and ``sf_free_zero`` HMR *without* a fix-up: they are only sound for words
  that are exactly |0> on every correctly decoded shot.

The refined invariant implemented here
--------------------------------------
Every qubit carries a provenance tag ``(mask, origin)``: mask bit 1 = "holds S[0..34] (Omega)
data", bit 2 = "holds S[35..69] (S_hi) lineage"; ``origin`` = the set of ``(physical S_hi word
id, bit position)`` pairs whose data may sit in the qubit (bit-level lineage).  Initially a physical
S qubit of word i < 35 has bit 1, i >= 35 has bit 2 and, for qubit k of word i, origin {(i, k)}.  Provenance moves only through SWAP (exchange) and CSWAP (conservative
union into both targets); an HMR or R leaves the qubit clean.  A CSWAP is *undone* (tags restored
exactly) only when it is the exact inverse of the most recent controlled swap of both targets:
same control qubit, same target pair, no intervening HMR/R/SWAP on either target (those drop the
records of that qubit), no intervening change of the control's value (CX/CCX/X target, SWAP,
HMR, R or a CSWAP target), and the targets still carry exactly the tags the forward swap left.
Otherwise the union stays (never clears); that is conservative for the window and ancilla checks
(it can only add tags there).

Round-symbolic ring swaps (``round_marks``; off by default)
------------------------------------------------------------
The Euclid ring swap of forward round r (``eu_fwd_r``: ``CSWAP(w, ring1[s], ring2[(s - r) % 19])``
for every ring slot s and bit k, one control ``w``) is undone by the reverse round r (``eu_rev_r``),
but the reverse round *re-derives* its control (``w`` is freed by an HMR after the forward round and
recomputed from ``vf0``), so the strict undo above (same control, same version) can never match
it.  Without a match the conservative union leaves the ring-2 ancilla words X_0..2 tagged with S_hi
lineage until ``euclid_free`` (commit ef6d21d: 36 false "S-origin HMR" violations there).  With
``round_marks`` set, a forward CSWAP inside a mark ``fwd_<key>`` leaves a *round-symbolic* record,
and a CSWAP inside the mark ``rev_<key>`` of the same key undoes it when ALL of:

* both targets' newest record is that very record (per-qubit LIFO: no other swap, nested round or
  unmatched controlled swap touched either qubit since), still valid;
* same target pair, control is neither target, reverse run (consecutive CSWAPs with one control
  inside one mark) maps 1:1 onto the forward run (mixed controls or a split run do not match);
* nothing that can move *foreign* lineage into a target happened since.  Sym records are
  POSITIONAL: they belong to the physical qubits / physical pair, never follow a SWAP (the real
  reverse ring swap acts on the same physical pairs as the forward one, whatever bit permutation the
  scan block applied in between).  HMR / R only *clean* a qubit and keep the record.  A SWAP(a, c)
  keeps the records of a and c only when it is provably invisible to the lineage lattice, else it
  kills every sym record on a and c (fail closed: the union stays and is reported):
    - both untagged (finalize's ``rescale`` swaps a cleaned ring word with the clean tmp word): no
      lineage moves; or
    - *exchange symmetry*: a and c carry the same tag AND the same record signature (same depth;
      per level the same forward run, the same pre-forward tag of the qubit and of its partner
      qubit; neither is the other's partner).  Then the two qubits are interchangeable in the
      abstraction (a within-word bit permutation: every op of the ring protocol is bit-parallel over
      a word, so all bits of a word share tags and signature), the reverse run restores the same
      tag onto either, and no lineage can enter a qubit that the restore would clean.  A swap with a
      differently tagged / differently recorded qubit (cross-word, Omega, an outside dirty qubit with
      a coincidentally equal tag) is NOT symmetric and kills the records.
  Generic (non-round) records are always dropped by a SWAP.  A controlled swap foreign to the
  record sits on top of it (LIFO) and blocks the match.
On a match both targets get their pre-forward tags back.  Soundness (the within-word exchange argument above included): if the reverse control equals
the forward control (the premise), the pair of swaps is the identity on every execution branch, and
between them tokens only move through records that are themselves matched in mirrored order, or are
erased by HMR / R, so each qubit holds either its pre-forward lineage or none.  Restoring the
pre-forward tag over-approximates that.  The ONE premise the scan cannot prove is "the reverse
round's control equals the forward round's" (Euclid reversibility: ``w`` is a function of the same
ring state, re-derived by ``_w_from_vf0``; simulation-checked elsewhere, like the bilinear
identity).  It is guarded structurally instead: the restore is REFUSED (the conservative union
stays and is reported) unless BOTH the forward and the reverse control have the protocol's shape
since the qubit was last clean (HMR / R / never used): exactly one unconditioned CX / CCX write (the
derivation), an even number of X toggles (``_push`` brackets the control by ``X ... X``), and no
SWAP / CSWAP-target / NEG / conditional write.  The real stream has no CX/CCX/X/NEG/HMR/R/SWAP on
the control between its derivation and the ring swap other than the balanced X pairs, so every
deviation Codex listed (X, NEG, an extra CX/CCX write, HMR, R, SWAP, CSWAP target) is caught
(``test_ring_control_history_is_checked``).  What stays a premise: that the single derivation write
computes the same function in both rounds (a CX from a different source qubit is not detected).  In particular the forward and the reverse
control are different physical qubits with different derivation sequences on the real circuit
(forward: one CCX; reverse: CX-based), so "reverse control == forward control" is a premise guarded
ONLY by the *shape* of each control's own history; differing derivation sources are not detected.
Only lineage-bearing records (a pre-forward tag on a or b) are accounted: untagged scratch CSWAPs inside a
round mark are matched like any record but never counted as unmatched / refused.
Unmatched round-symbolic records at ``evaluator_rev`` / the end of the stream are violations.  A forward round with no
reverse partner, a different pairing or order, or an intervening foreign swap still leaves the
union and is reported at the first uncorrected HMR / ``evaluator_rev``.

Classical conditions: the real gu stream conditions only phase / bit-arithmetic operations (the
CZ fix-ups, ``CX`` mask pushes).  Any HMR, R, SWAP or CSWAP carrying an op-level condition or
sitting inside a ``PUSH_CONDITION`` scope is therefore reported as a violation (modelling a
branch-dependent provenance move conservatively would need a full dataflow analysis; refusing it
is sound and keeps the scan simple).  PUSH/POP scopes must balance.

Rules:

1. HMR on a qubit that is physically in S[0..34] or carries Omega lineage: forbidden always.
2. HMR on a qubit that is physically in S[35..69] or carries S_hi lineage is allowed only when
   (a) inside the window after ``@exit:evaluator`` (S_hi proven zeroed by the evaluator, the
   ring words are scratch) and before ``@enter:evaluator_rev`` (which restores S_hi), and
   (b) it belongs to a *whole-word fix-up group*: exactly ``word_size`` (12) consecutive S-origin
   HMRs on distinct qubits with distinct outcome bits (never an E bit) that form one word: some
   physical S_hi word w whose ``word_size`` DISTINCT bit positions can be assigned one-to-one to
   the group's qubits through their bit-level lineage (a perfect matching; this covers S_hi
   lineage that moved into an ancilla word by SWAP / CSWAP, and is invariant under within-word
   permutations), immediately followed by ``@enter:gf_phase_by_product`` (ANY other INFO_TAG,
   including a balanced exit or an unrecognised tag, in between is a violation; evaluator
   boundaries inside an open fix-up or with a pending group are violations); inside that
   block every outcome bit must be read by a phase operation (CZ / Z, op-level condition or
   ``PUSH_CONDITION`` scope) before its ``@exit``, no phase operand may be one of the group's own
   measured qubits, and no qubit-changing non-phase operation may be conditioned on an outcome bit (or on a classical
   scratch bit derived from one by conditioned BIT_INVERT / BIT_STORE*) anywhere in the block (also
   after all bits were discharged); classical bit ops writing only scratch bits are allowed (any BIT_STORE* / BIT_INVERT
   writing a group outcome bit inside the block is a violation).  Each scratch bit is tracked as an
   XOR of outcome bits (BIT_STORE0/1 reset it, a conditioned BIT_INVERT toggles it by the
   condition's expression, transitively); a CZ / Z conditioned on it discharges exactly the
   outcome bits in its current expression (empty or constant-containing expressions, and
   non-linear ones from conditioned stores, discharge nothing).  A phase term (op, operand set,
   condition expression) applied an even number of times within the block cancels: it is
   flagged, and discharges nothing.  Not checked (documented limitation): that the CZ operands
   are the right product words.  Soundness argument: inside the window the word equals a bilinear product
   of words that stay live, so the HMR outcome's phase kickback is exactly corrected by the CZ
   fix-up; without the fix-up (or outside the window, where the qubit still holds syndrome
   data) the outcome would leave a random phase on the syndrome.
3. R on a qubit that is a physical S qubit, carries any S provenance, or whose last operation
   was not HMR/R (never used counts as clean): forbidden.
4. HMR on a clean-provenance ancilla needs no fix-up here (``free_zero_words``: zero by the
   circuit's own invariant, which this stream scan does not try to prove); an ancilla that
   received S content by SWAP/CSWAP and still holds it is subject to rules 1-2 instead.
5. At ``@enter:evaluator_rev`` and at the end of the stream no non-S qubit may still carry S
   provenance (an un-zeroed ancilla holding S data); S_hi provenance is re-established on the
   physical S_hi qubits when evaluator_rev restores them (a stray Omega tag there is a violation,
   and every physical Omega qubit must carry exactly the Omega tag, no S_hi lineage).
6. Every classical condition reads an E bit or a bit written earlier by HMR / BIT_*.
7. Only the ALLOWED op set occurs.
8. INFO_TAG marks form a balanced state machine: exits close the top of the mark stack, the stack
   is empty at the end, and ``evaluator`` (enter, exit) strictly precedes ``evaluator_rev``
   (enter, exit), each exactly once when ``require_window`` is set.

What this does not prove: that the S_hi words are actually zero or that the bilinear identity
holds (those are simulation-checked elsewhere); it checks that every measurement of S-origin
content happens only where, and with the correction, that argument requires.  A CZ/Z in the
fix-up block that reads the outcome bits is accepted without checking its *operands* are the
right product words (only that they are not the measured qubits themselves).  Bit labels are exact
through SWAP / CSWAP; after a round-symbolic restore they are exact only up to a within-word
permutation, which the set-level word-cover check is invariant to.

Out of scope: non-phase uses of the outcome bits AFTER the fix-up block exits (the bits are only
tracked inside the block; BIT_STORE* writes to E input bits are likewise not flagged).  Inside an
open fix-up block only CZ / Z and classical bit ops are accepted (every other quantum op, incl.
HMR / R, is a violation), and a lineage-bearing round-symbolic record may only be undone by its
reverse round, never killed.

Known limitation (documented by ``test_cx_lineage_is_not_tracked``): provenance is NOT tracked
through CX / CCX.  S content copied or computed into an ancilla by CX/CCX leaves that ancilla
untagged, so a later uncorrected HMR there is accepted as a "clean ancilla" (rule 4); this scan
therefore catches dirty-register reuse by SWAP / CSWAP movement only, not by arithmetic copies
(the MBU HMRs themselves measure computed words, so this is inherent).  Assumption on the kmb
layout: CSWAP stores the control first, then the two swapped qubits.
"""

from __future__ import annotations

import gc
import os
import re
import tempfile
import unittest
from collections import namedtuple

try:
    import kickmix as km
except ImportError:  # pragma: no cover
    km = None

ALLOWED = {"CX", "CZ", "CCX", "SWAP", "CSWAP", "X", "Z", "R", "HMR", "BIT_STORE0",
           "BIT_STORE1", "BIT_INVERT", "PUSH_CONDITION", "POP_CONDITION", "NEG", "INFO_TAG"}
PHASE_OPS = frozenset({"CZ", "Z"})          # may discharge a fix-up outcome bit
PROV_OPS = frozenset({"HMR", "R", "SWAP", "CSWAP"})   # must never be classically conditioned
# ops that change the computational-basis value of the *control* of a controlled swap
# (CX / CCX targets are handled separately)
_VALUE_MUTATORS = frozenset({"X", "NEG", "SWAP", "HMR", "R"})

OMEGA, HI = 1, 2                 # provenance mask bits
GF = "gf_phase_by_product"
D_WORD = 12                      # D: qubits per GF(4096) word == outcome bits per MBU group
# Euclid round marks of the real circuit (``eu_fwd_<r>`` / ``eu_rev_<r>``): the ring-swap CSWAPs of
# forward round r are undone by the reverse round r (see "Round-symbolic ring swaps" below).
EU_ROUND_MARKS = r"^eu_(?P<dir>fwd|rev)_(?P<key>\d+)$"
_TAG = re.compile(r"^@(enter|exit):(.+)$")
_BLOCK_NUM = re.compile(r"_\d+$")
CONST1 = "1"                     # constant-1 symbol inside a derived scratch-bit XOR expression


class ScanResult:
    def __init__(self, violations, count, stats):
        self.violations, self.count, self.stats = violations, count, stats

    @property
    def ok(self):
        return self.count == 0

    def assert_clean(self):
        if self.count:
            raise AssertionError(f"{self.count} violation(s); first: " + " | ".join(self.violations[:10]))


class _Rec:
    """A forward CSWAP: control, targets, tags before / after, control version.  ``sym`` is the
    round key of a *round-symbolic* record (forward CSWAP inside a round mark, see
    ``round_marks``); ``batch`` the id of the run of CSWAPs (same control) it belongs to."""
    __slots__ = ("ctl", "a", "b", "pre_a", "pre_b", "post_a", "post_b", "ver", "valid",
                 "sym", "batch", "ctl_ok", "ppa", "ppb")

    def __init__(self, ctl, a, b, pre_a, pre_b, post_a, post_b, ver, sym=None, batch=0,
                 ctl_ok=False):
        self.ctl, self.a, self.b, self.pre_a, self.pre_b = ctl, a, b, pre_a, pre_b
        self.post_a, self.post_b, self.ver, self.valid = post_a, post_b, ver, True
        self.sym, self.batch, self.ctl_ok = sym, batch, ctl_ok
        self.ppa, self.ppb = _proj(pre_a), _proj(pre_b)     # word-level pre-forward tags

    @property
    def counted(self):
        """A round-symbolic record is *accounted* (``sym_open``, control-history refusals) only
        when it carries lineage (a pre-forward tag on a or b).  A scratch CSWAP between two
        untagged qubits has nothing to hide or move; it stays in the LIFO record stacks (so the
        matching of the lineage-bearing records is exactly as before) but is never counted."""
        return self.sym is not None and (self.pre_a is not None or self.pre_b is not None)


def _proj(t):
    """Word-level projection of a tag (bit positions erased): within-word bit permutations (SWAPs)
    exchange tags that differ only in the bit index."""
    return None if t is None else (t[0], frozenset(w for w, _ in t[1]))


def _union(x, y):
    if x is None:
        return y
    if y is None:
        return x
    return (x[0] | y[0], x[1] | y[1])


class GuOpStreamScan:
    """Streaming scanner; ``run(ops)`` returns a :class:`ScanResult` (see the module docstring).

    ``hi`` is a mapping physical-S_hi qubit -> word id (or an iterable of qubits, all of one
    word); ``word_size`` is the number of qubits of one MBU word (12 for the real circuit).
    """

    def __init__(self, omega, hi, e_bits, require_window=False, max_listed=50,
                 word_size=D_WORD, round_marks=None):
        self.round_marks = re.compile(round_marks) if round_marks else None
        self.omega = frozenset(omega)
        self.hi_word = dict(hi) if isinstance(hi, dict) else {q: 0 for q in hi}
        self.hi = frozenset(self.hi_word)
        # bit position of every physical S_hi qubit inside its word: order of appearance (the
        # real circuit lists a register's qubits in bit order); only *distinctness* matters
        self.hi_bit, seen = {}, {}
        for q, w in self.hi_word.items():
            self.hi_bit[q] = seen.get(w, 0)
            seen[w] = self.hi_bit[q] + 1
        self.e_bits = frozenset(e_bits)
        self.require_window, self.max_listed = require_window, max_listed
        self.word_size = word_size

    def run(self, ops) -> ScanResult:
        omega, hi, hi_word, wsize = self.omega, self.hi, self.hi_word, self.word_size
        hi_bit = self.hi_bit
        # provenance origin = set of (physical S_hi word id, bit position) pairs
        hi_origin = {q: frozenset(((w, hi_bit[q]),)) for q, w in hi_word.items()}
        written = set(self.e_bits)
        tags = {q: (OMEGA, frozenset()) for q in omega}
        tags.update({q: (HI, hi_origin[q]) for q in hi_word})
        dirty = set()                    # qubits touched by something other than HMR/R since
        records = {}                     # qubit -> stack of CSWAP records
        ver = {}                         # qubit -> value-change counter (CSWAP control validity)
        stack, scope = [], []            # INFO_TAG mark stack / open PUSH_CONDITION bits
        group = []                       # [(qubit, bit, origin)] S-origin HMRs awaiting fix-up
        need, gbits = set(), frozenset() # outcome bits of the open fix-up not yet read / all
        gqs = frozenset()                # qubits measured by the open fix-up's group
        derived = {}                     # classical scratch bit -> (linear?, XOR symbol set), see expr_of
        pterms = {}                      # (op, operand set, condition exprs) -> [count, discharged bits]
        chist = {}                       # qubit -> [CX/CCX writes, X parity, tainted] since clean
        track = self.round_marks is not None
        ev = 0                           # 0 none, 1 in evaluator, 2 window open, 3 evaluator_rev
        marks = dict(ev_enter=0, ev_exit=0, rev_enter=0, rev_exit=0)
        window = False
        viol, count = [], 0
        rmarks = self.round_marks
        cur_sym = None                   # (dir, key) of the innermost round mark, or None
        last_sig, batch_id = None, 0     # CSWAP run bookkeeping (control, dir, key)
        rev_map, fwd_map = {}, {}        # reverse run <-> forward run (1:1)
        sym_open = 0                     # valid round-symbolic records
        stats = dict(ops=0, hmr=0, resets=0, conds=0, swaps=0, cswaps=0, cswap_undos=0,
                     cswap_sym_undos=0, sym_open=0, sym_swap_kept=0, sym_swap_killed=0,
                     sym_ctl_refused=0,
                     s_hmr_ops=0, s_hmr_lineage_only=0, s_hmr_by_block={}, s_hmr_qubits=set(),
                     s_hmr_groups=0, fixups=0, windows_opened=0)
        max_listed = self.max_listed
        allowed = ALLOWED
        cur_k = -1                       # index of the op being scanned (for kill())

        def expr_of(c_):
            """(linear, XOR symbol set) of a classical bit; a bit never derived is its own symbol."""
            return derived.get(c_, (True, frozenset((c_,))))

        def bad(k, msg):
            nonlocal count
            count += 1
            if len(viol) < max_listed:
                viol.append(f"op {k}: {msg}")

        def origin_of(q, tg):
            if tg is not None and tg[1]:
                return tg[1]
            return hi_origin[q] if q in hi else frozenset()

        def kill(r):
            nonlocal sym_open
            if r.valid:
                r.valid = False
                if r.counted:
                    sym_open -= 1
                    # a lineage-bearing round-symbolic record must be undone by its reverse round,
                    # never destroyed (once per record: ``valid`` guards re-entry)
                    bad(cur_k, "round-symbolic ring-swap record killed (lineage-bearing forward "
                               "round destroyed before its reverse round)")

        def drop_records(q, keep_sym=False, nonsym_only=False):
            """Invalidate the CSWAP records of ``q``.  Round-symbolic (positional) records survive
            only when ``keep_sym`` (an HMR / R clean, or a lineage-invisible SWAP, see run())."""
            lst = records.pop(q, None)
            if not lst:
                return
            keep = []
            for r in lst:
                if (keep_sym and r.sym is not None and r.valid) or (nonsym_only and r.sym is not None):
                    keep.append(r)
                else:
                    kill(r)
            if keep:
                records[q] = keep

        def set_tag(q, t):
            if t is None:
                tags.pop(q, None)
            else:
                tags[q] = t

        def bump(q):
            ver[q] = ver.get(q, 0) + 1

        def ch_taint(q):
            if track:
                chist.setdefault(q, [0, 0, False])[2] = True

        def ch_write(q, tainted):
            if track:
                c = chist.setdefault(q, [0, 0, False])
                c[0] += 1
                if tainted:
                    c[2] = True

        def ctl_clean(q):
            """Structural control-history token: since the qubit was last clean (HMR / R / never
            used) it was written by exactly ONE unconditioned CX / CCX target (the derivation),
            X-toggled an even number of times (the protocol's balanced ``X ... X`` pairs), and
            never moved (SWAP / CSWAP target), NEG'd or written conditionally."""
            c = chist.get(q)
            return c is not None and c[0] == 1 and c[1] == 0 and not c[2]

        def ctl_refuse(r):
            # the undo is refused either way; only lineage-bearing records are reported
            if r.counted:
                stats["sym_ctl_refused"] += 1
            return False

        def covers_word(origins):
            """True when for some physical S_hi word w the qubits can be assigned DISTINCT bit
            positions 0..wsize-1 of w (a perfect matching qubit <-> bit over their (word, bit)
            lineage): the group then holds one whole word's worth of distinct bits."""
            cands = set()
            for o in origins:
                cands.update(w for w, _ in o)
            for w in sorted(cands):
                adj = [[kk for ww, kk in o if ww == w and kk < wsize] for o in origins]
                match = {}

                def aug(i, seen):
                    for kk in adj[i]:
                        if kk not in seen:
                            seen.add(kk)
                            if kk not in match or aug(match[kk], seen):
                                match[kk] = i
                                return True
                    return False
                if all(aug(i, set()) for i in range(len(adj))):
                    return True
            return False

        def check_group(k):
            """Validate the HMR group when the fix-up block opens; True if usable."""
            qs_ = [g[0] for g in group]
            bs_ = [g[1] for g in group]
            ok = True
            if len(group) != wsize:
                bad(k, f"fix-up group is a partial word: {len(group)} S-origin HMR(s), "
                       f"expected {wsize}")
                ok = False
            if len(set(qs_)) != len(qs_):
                bad(k, "fix-up group measures a qubit twice (need distinct qubits)")
                ok = False
            if len(set(bs_)) != len(bs_):
                bad(k, "fix-up group has duplicate outcome bits")
                ok = False
            if len(group) == wsize and not covers_word([g[2] for g in group]):
                bad(k, "fix-up group qubits do not form a single word (no S_hi word whose "
                       f"{wsize} distinct bit positions are all in their lineage)")
                ok = False
            return ok

        def sym_sig(q):
            """Exchange signature of ``q``: per valid sym record (oldest first) the forward run and
            the pre-forward tags of ``q`` and of its partner qubit."""
            out = []
            for r in records.get(q, ()):
                if r.sym is not None and r.valid:
                    mine, other = (r.ppa, r.ppb) if r.a == q else (r.ppb, r.ppa)
                    out.append((r.batch, mine, other))
            return tuple(out)

        def partners(a, b):
            return any(r.valid and {r.a, r.b} == {a, b} for r in records.get(a, ()))

        def sym_now():
            for n in reversed(stack):
                m = rmarks.match(n)
                if m:
                    return (m.group("dir"), m.group("key"))
            return None

        for k, op in enumerate(ops):
            cur_k = k
            stats["ops"] += 1
            name = op.name
            if name != "CSWAP":
                last_sig = None
            if name not in allowed:
                bad(k, f"unexpected op {name}")
                continue
            cond = op.condition
            if cond is not None:
                stats["conds"] += 1
                if cond not in written:
                    bad(k, f"{name} reads an unwritten bit {cond}")
            # effective classical conditions: own condition (a PUSH's is the scope it opens)
            eff = ([cond] if cond is not None and name != "PUSH_CONDITION" else []) + scope

            if name == "INFO_TAG":
                info = op.info
                if isinstance(info, (bytes, bytearray)):
                    info = bytes(info).decode("utf-8", "replace")
                m = _TAG.match((info or "").strip())
                kind, nm = (m.group(1), m.group(2)) if m else (None, None)
                # a pending group must be IMMEDIATELY followed by the fix-up entry: any other
                # INFO_TAG (another block's enter, a balanced exit, an unrecognised tag) breaks it
                if group and GF not in stack and not (kind == "enter" and nm == GF):
                    bad(k, "S-origin HMR not followed by the gf_phase_by_product fix-up")
                    group.clear()
                if nm in ("evaluator", "evaluator_rev") and (GF in stack or group or need):
                    bad(k, f"@{kind}:{nm} inside an open fix-up block / with a pending HMR group")
                if not m:
                    continue
                if kind == "enter":
                    if nm == GF and group and GF not in stack:
                        if check_group(k):
                            need, gbits = set(g[1] for g in group), frozenset(g[1] for g in group)
                            stats["s_hmr_groups"] += 1
                        gqs = frozenset(g[0] for g in group)
                        group.clear()
                    stack.append(nm)
                    if rmarks:
                        cur_sym = sym_now()
                    if nm == "evaluator":
                        marks["ev_enter"] += 1
                        if ev != 0:
                            bad(k, "evaluator block re-opened / out of order")
                        else:
                            ev = 1
                    elif nm == "evaluator_rev":
                        marks["rev_enter"] += 1
                        if ev != 2:
                            bad(k, "evaluator_rev without a preceding closed evaluator block "
                                   "(or repeated)")
                        ev = 3
                        window = False
                        if sym_open:
                            bad(k, f"{sym_open} unmatched round-symbolic ring-swap record(s) at "
                                   "evaluator_rev (forward round without its reverse partner)")
                        for q, tg in tags.items():
                            if q not in omega and q not in hi:
                                bad(k, f"qubit {q} still holds S provenance {tg[0]} at "
                                       "evaluator_rev (un-zeroed ancilla)")
                        for q in omega:
                            tg = tags.get(q)
                            if tg is None or tg != (OMEGA, frozenset()):
                                bad(k, f"Omega qubit {q} carries tag {tg} at evaluator_rev "
                                       "(expected exactly Omega, no S_hi lineage)")
                        for q in hi:
                            tg = tags.get(q)
                            if tg is not None and tg[0] & OMEGA:
                                bad(k, f"physical S_hi qubit {q} carries Omega provenance at "
                                       "evaluator_rev")
                            tags[q] = (HI, hi_origin[q])
                else:
                    if stack and stack[-1] == nm:
                        stack.pop()
                    else:
                        bad(k, f"unbalanced @exit:{nm} (top of the mark stack is "
                               f"{stack[-1] if stack else None!r})")
                        if nm in stack:             # resync so one slip does not cascade
                            while stack.pop() != nm:
                                pass
                    if rmarks:
                        cur_sym = sym_now()
                    if nm == GF:
                        stats["fixups"] += 1
                        if GF not in stack:
                            odd = set()
                            for (pn, pq, _pc), (cnt_, dis_) in pterms.items():
                                if cnt_ % 2:
                                    odd |= dis_
                                else:
                                    bad(k, f"fix-up phase term {pn}{sorted(pq)} applied {cnt_}x "
                                           "under the same condition (the corrections cancel)")
                            need.difference_update(odd)
                            if need:
                                bad(k, f"fix-up block never read outcome bits {sorted(need)}")
                            need, gbits, gqs = set(), frozenset(), frozenset()
                            derived.clear()
                            pterms.clear()
                    elif nm == "evaluator":
                        marks["ev_exit"] += 1
                        if ev == 1:
                            window = True
                            stats["windows_opened"] += 1
                            ev = 2
                        else:
                            bad(k, "@exit:evaluator without a matching open evaluator block")
                    elif nm == "evaluator_rev":
                        marks["rev_exit"] += 1
                continue

            qs = op.qubits
            gf_open = GF in stack
            if name == "HMR":
                stats["hmr"] += 1
                q, bit = qs[0], op.bits[0]
                if eff:
                    bad(k, f"conditioned HMR (condition(s) {eff}) is not modelled")
                if bit in self.e_bits:
                    bad(k, f"HMR outcome bit {bit} overwrites an E input bit")
                if gbits:                    # inside an open (tracked) fix-up block
                    if bit in gbits:
                        bad(k, f"HMR overwrites fix-up outcome bit {bit} inside the fix-up block")
                    bad(k, f"HMR on qubit {q} inside a fix-up block (only CZ / Z and classical "
                           "bit ops are allowed there)")
                    # whatever the HMR wrote is unknown and non-linear: it discharges nothing
                    derived[bit] = (False, frozenset({bit}))
                if track:
                    chist.pop(q, None)
                tg = tags.pop(q, None)
                phys_hi = q in hi
                s_origin = phys_hi or bool(tg and tg[0] & HI)
                if group and not gf_open and not s_origin:
                    bad(k, "S-origin HMR not followed by the gf_phase_by_product fix-up")
                    group.clear()
                dirty.discard(q)
                drop_records(q, keep_sym=True)
                bump(q)
                written.add(bit)
                if q in omega or (tg and tg[0] & OMEGA):
                    bad(k, f"HMR on qubit {q} holding S[0..34] (Omega) content")
                elif s_origin:
                    if not window:
                        bad(k, f"HMR on S_hi content (qubit {q}) outside the evaluator window")
                    elif gf_open:
                        bad(k, f"S-origin HMR on qubit {q} inside a fix-up block")
                    else:
                        if len(group) >= wsize:
                            bad(k, f"more than {wsize} S-origin HMRs before the fix-up block "
                                   "(more than one word per group)")
                            group.clear()
                        group.append((q, bit, origin_of(q, tg)))
                        stats["s_hmr_ops"] += 1
                        if phys_hi:                  # physical S_hi qubits (the measured 1056)
                            stats["s_hmr_qubits"].add(q)
                            blk = next((_BLOCK_NUM.sub("", n) for n in reversed(stack)
                                        if n.startswith(("eu_", "finalize"))), "?")
                            stats["s_hmr_by_block"][blk] = stats["s_hmr_by_block"].get(blk, 0) + 1
                        else:
                            stats["s_hmr_lineage_only"] += 1
                continue

            if group and not gf_open:
                bad(k, f"{name} between an S-origin HMR and its gf_phase_by_product fix-up")
                group.clear()

            if name == "PUSH_CONDITION":
                if cond is None:
                    bad(k, "malformed PUSH_CONDITION (no condition bit)")
                else:
                    # a scope inside the fix-up block is equivalent to op-level conditions: the
                    # ops under it are checked individually (only CZ / Z / classical bit ops)
                    scope.append(cond)
                continue
            if name == "POP_CONDITION":
                if scope:
                    scope.pop()
                else:
                    bad(k, "POP_CONDITION without an open PUSH_CONDITION scope")
                continue

            if eff and name in PROV_OPS:
                bad(k, f"conditioned {name} (condition(s) {eff}) is not modelled")
            if gbits:                        # inside an open fix-up block (even once all discharged)
                bitop = name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT")
                # Each classical scratch bit is tracked as an XOR (symmetric difference) of
                # symbols: group outcome bits, other bits, and CONST1.  ``linear`` is False once
                # it went through a conditioned store / an AND of several conditions: such a bit
                # still *depends* on its symbols (so conditioning a qubit op on it is flagged) but
                # never discharges an outcome bit.
                if not bitop and name not in PHASE_OPS:
                    bad(k, f"quantum op {name} inside a fix-up block (only CZ / Z and classical "
                           "bit ops are allowed: other gates break phase commutation)")
                exprs = [expr_of(c_) for c_ in eff]
                src = set()
                for _l, e_ in exprs:
                    src |= e_ & gbits
                single = len(exprs) == 1
                if bitop:
                    tb_ = op.bits[0]
                    if tb_ in gbits:
                        bad(k, f"{name} writes fix-up outcome bit {tb_} inside the fix-up block")
                    lin_t, e_t = expr_of(tb_)
                    if name == "BIT_STORE0" and not eff:
                        derived[tb_] = (True, frozenset())
                    elif name == "BIT_STORE1" and not eff:
                        derived[tb_] = (True, frozenset({CONST1}))
                    elif name == "BIT_INVERT" and not eff:
                        derived[tb_] = (lin_t, e_t ^ {CONST1})
                    elif name == "BIT_INVERT" and single:
                        lin_c, e_c = exprs[0]
                        derived[tb_] = (lin_t and lin_c, e_t ^ e_c)
                    else:                     # conditioned store / several conditions: nonlinear
                        deps = set(e_t)
                        for _l, e_ in exprs:
                            deps |= e_
                        derived[tb_] = (False, frozenset(deps))
                elif eff and name in PHASE_OPS:
                    # discharged outcome bits: those in the XOR expression of the condition, and
                    # only when it is linear, constant-free and non-empty (empty = never fires)
                    dis = set()
                    if single and exprs[0][0] and CONST1 not in exprs[0][1]:
                        dis = set(exprs[0][1] & gbits)
                    # the key carries each condition's linearity and constant presence (the
                    # constant is part of the XOR symbol set), so a linear and a non-linear
                    # condition on the same symbols never share a parity bucket
                    key = (name, frozenset(qs), frozenset((l_, e_) for l_, e_ in exprs))
                    ent = pterms.setdefault(key, [0, set()])
                    ent[0] += 1
                    ent[1] |= dis
                elif src:
                    bad(k, f"non-phase {name} conditioned on a fix-up outcome bit "
                           f"{sorted(src)}")
                if name in PHASE_OPS and gqs.intersection(qs):
                    bad(k, f"fix-up {name} operand {sorted(gqs.intersection(qs))} is one of the "
                           "group's own measured qubits (no-op correction)")

            if name == "R":
                stats["resets"] += 1
                q = qs[0]
                if q in omega or q in hi:
                    bad(k, f"R on S qubit {q}")
                elif tags.get(q):
                    bad(k, f"R on qubit {q} holding S-origin content")
                elif q in dirty:
                    bad(k, f"R on dirty qubit {q} (last op was not HMR/R)")
                tags.pop(q, None)
                dirty.discard(q)
                drop_records(q, keep_sym=True)
                bump(q)
                if track:
                    chist.pop(q, None)
                continue

            dirty.update(qs)
            if name == "CSWAP":
                stats["cswaps"] += 1
                ctl, a, b = qs
                ctl_ok = ctl_clean(ctl) if track else False
                sa, sb = records.get(a), records.get(b)
                r = sa[-1] if sa and sb and sa[-1] is sb[-1] else None
                sig = (ctl, cur_sym)
                if sig != last_sig:
                    batch_id += 1
                last_sig = sig
                if (r is not None and r.valid and r.ctl == ctl and {r.a, r.b} == {a, b}
                        and ver.get(ctl, 0) == r.ver
                        and tags.get(r.a) == r.post_a and tags.get(r.b) == r.post_b):
                    sa.pop()
                    sb.pop()
                    if r.counted:
                        sym_open -= 1
                    stats["cswap_undos"] += 1
                    set_tag(r.a, r.pre_a)
                    set_tag(r.b, r.pre_b)
                elif (cur_sym is not None and cur_sym[0] == "rev" and r is not None and r.valid
                        and r.sym == cur_sym[1] and ctl not in (a, b) and {r.a, r.b} == {a, b}
                        and rev_map.get(batch_id, r.batch) == r.batch
                        and fwd_map.get(r.batch, batch_id) == batch_id
                        and (ctl_ok and r.ctl_ok or ctl_refuse(r))):
                    # round-symbolic undo: the reverse round re-derives its control, so it is
                    # matched by round key, run and pair, not by control qubit / version.
                    rev_map[batch_id], fwd_map[r.batch] = r.batch, batch_id
                    sa.pop()
                    sb.pop()
                    if r.counted:
                        sym_open -= 1
                    r.valid = False
                    stats["cswap_sym_undos"] += 1
                    set_tag(r.a, r.pre_a)
                    set_tag(r.b, r.pre_b)
                else:
                    ta, tb = tags.get(a), tags.get(b)
                    u = _union(ta, tb)
                    for q in (a, b):
                        set_tag(q, u)
                    sym = cur_sym[1] if cur_sym is not None and cur_sym[0] == "fwd" else None
                    rec = _Rec(ctl, a, b, ta, tb, u, u, ver.get(ctl, 0), sym, batch_id, ctl_ok)
                    if rec.counted:
                        sym_open += 1
                    records.setdefault(a, []).append(rec)
                    records.setdefault(b, []).append(rec)
                bump(a)
                bump(b)
                ch_taint(a)
                ch_taint(b)
                continue

            # everything below changes provenance records or a CSWAP control's value
            if name == "SWAP":
                stats["swaps"] += 1
                a, b = qs
                ta, tb = tags.pop(a, None), tags.pop(b, None)
                if tb is not None:
                    tags[a] = tb
                if ta is not None:
                    tags[b] = ta
                # Round-symbolic records are positional (the reverse ring swap hits the same
                # physical pairs), so a SWAP never renames them.  Generic records die; sym records
                # survive only a lineage-invisible SWAP, else they are killed (fail closed).
                drop_records(a, keep_sym=True, nonsym_only=True)
                drop_records(b, keep_sym=True, nonsym_only=True)
                if ta is not None or tb is not None:
                    if _proj(ta) == _proj(tb) and sym_sig(a) == sym_sig(b) and not partners(a, b):
                        stats["sym_swap_kept"] += 1
                    else:
                        for q_ in (a, b):
                            for r_ in records.get(q_, ()):
                                if r_.sym is not None:
                                    if r_.valid:
                                        stats["sym_swap_killed"] += 1
                                    kill(r_)
            elif name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                written.add(op.bits[0])
            if name in _VALUE_MUTATORS:
                for q in qs:
                    bump(q)
                if track:
                    if name == "X":
                        c_ = chist.setdefault(qs[0], [0, 0, False])
                        c_[1] ^= 1
                        if eff:
                            c_[2] = True
                    else:                    # NEG / SWAP: value moved or altered
                        for q in qs:
                            ch_taint(q)
            elif name == "CX":
                bump(qs[1])
                ch_write(qs[1], bool(eff))
            elif name == "CCX":
                bump(qs[2])
                ch_write(qs[2], bool(eff))

        stats["sym_open"] = sym_open
        if sym_open:
            bad(-1, f"{sym_open} unmatched round-symbolic ring-swap record(s) at the end of the "
                    "stream (forward round without its reverse partner)")
        if group or need:
            bad(-1, f"stream ended with unfixed S-origin HMR bits "
                    f"{sorted(set(g[1] for g in group) | need)}")
        if stack:
            bad(-1, f"INFO_TAG block(s) never closed: {stack}")
        if scope:
            bad(-1, f"PUSH_CONDITION scope(s) never closed: {scope}")
        for q, tg in tags.items():
            if q not in omega and q not in hi:
                bad(-1, f"qubit {q} still holds S provenance {tg[0]} at the end (un-zeroed ancilla)")
        if ev == 3:                          # same physical-S checks as at @enter:evaluator_rev
            for q in omega:
                tg = tags.get(q)
                if tg != (OMEGA, frozenset()):
                    bad(-1, f"Omega qubit {q} carries tag {tg} at the end "
                            "(expected exactly Omega, no S_hi lineage)")
            for q in hi:
                tg = tags.get(q)
                if tg is not None and tg[0] & OMEGA:
                    bad(-1, f"physical S_hi qubit {q} carries Omega provenance at the end")
        if ev == 2:
            bad(-1, "evaluator window never closed by evaluator_rev")
        if self.require_window and marks != dict(ev_enter=1, ev_exit=1, rev_enter=1, rev_exit=1):
            bad(-1, f"evaluator / evaluator_rev block marks not seen exactly once each: {marks}")
        return ScanResult(viol, count, stats)


def scan_gu_opstream(ops, omega, hi, e_bits, **kw) -> ScanResult:
    return GuOpStreamScan(omega, hi, e_bits, **kw).run(ops)


# ---------------------------------------------------------------- synthetic op helpers

_Op = namedtuple("_Op", "name qubits bits condition info")


def op(name, *qubits, bit=None, cond=None):
    return _Op(name, tuple(qubits), () if bit is None else (bit,), cond, None)


def tag(kind, name):
    return _Op("INFO_TAG", (), (), None, f"@{kind}:{name}".encode())


W = 3                                      # synthetic word size (12 in the real circuit)
OM = (0, 1)                                # synthetic S[0..34] qubits
WA, WB = (20, 21, 22), (23, 24, 25)        # two synthetic S_hi words (ids 0 and 1)
HI_MAP = {**{q: 0 for q in WA}, **{q: 1 for q in WB}}
ANC, ANC2, ANC3, CTL, CTL2 = 10, 11, 12, 13, 14
FQ1, FQ2 = 16, 17                          # fix-up CZ operands (the live product words)
E = (100, 101)
BA, BB = (200, 201, 202), (203, 204, 205)  # outcome bits


def stream(body, window=True):
    pre = [tag("enter", "evaluator"), tag("exit", "evaluator")] if window else []
    post = [tag("enter", "evaluator_rev"), tag("exit", "evaluator_rev")] if window else []
    return pre + body + post


def hmr_word(word, bits):
    return [op("HMR", q, bit=b) for q, b in zip(word, bits)]


def gf(bits, name="CZ"):
    """The fix-up block: one phase op per outcome bit (op-level conditions)."""
    return ([tag("enter", GF)] + [op(name, FQ1, FQ2, cond=b) for b in bits]
            + [tag("exit", GF)])


def fixed_word(word, bits, read=True):
    """HMR of a whole word + the bilinear fix-up block (reads every outcome bit when ``read``)."""
    return hmr_word(word, bits) + gf(bits if read else ())


def scan(ops, **kw):
    kw.setdefault("word_size", W)
    return scan_gu_opstream(ops, OM, HI_MAP, E, **kw)



def _euclid_ring_replay():
    """Op stream with the tag-relevant structure of the real gu Euclid ring protocol
    (``vqcc/dqi_gu_gates.py``: ``EuclidGates._ring_swap`` / ``forward`` / ``reverse``,
    ``finalize_apply`` ``mbu`` + ``rescale``; ``GuChain``: ``free_zero_words``): ring 1 =
    S[35..53], ring 2 = S[54..69] + X_0..2; same qubit indexing and mark names."""
    d, ring, rounds = D_WORD, 19, 35
    S = [[d * i + k for k in range(d)] for i in range(70)]
    X = [[1000 + d * i + k for k in range(d)] for i in range(3)]
    eus, delta = [1100 + k for k in range(d)], [1112 + k for k in range(4)]
    tmp, wq, c1, c2 = [1200 + k for k in range(d)], 1400, 1500, 1501
    ring1, ring2 = S[35:54], S[54:70] + X
    nb = iter(range(10 ** 6, 10 ** 7))

    def mbu(word):
        bs = [next(nb) for _ in word]
        return ([op("HMR", q, bit=b) for q, b in zip(word, bs)] + [tag("enter", GF)]
                + [op("CZ", c1, c2, cond=b) for b in bs] + [tag("exit", GF)])

    def ring_swap(r):
        return [op("CSWAP", wq, ring1[s][k], ring2[(s - r) % ring][k])
                for s in range(ring) for k in range(d)]

    vf = [ring1[(rounds - 1 - e) % ring] for e in range(19)]
    vg = [ring2[(-1 - e) % ring] for e in range(18)]

    def rescale():
        o = []
        for wd in vf:
            o += mbu(wd) + [op("SWAP", wd[q], tmp[q]) for q in range(d)]
        return o + [op("HMR", q, bit=next(nb)) for q in tmp]

    ops = [tag("enter", "evaluator"), tag("exit", "evaluator")]
    for r in range(rounds):
        ops += ([tag("enter", f"eu_fwd_{r}"), op("CX", c1, wq)] + ring_swap(r) + mbu(ring1[r % ring])
                + [op("HMR", wq, bit=next(nb)), tag("exit", f"eu_fwd_{r}")])
    # scan block (square / inverse square): bit permutations *within* 12-bit words, odd repetition
    # counts (4095) so the net permutation is NOT the identity, on the X scratch words and on a
    # ring-2 word.  Contents move, the physical ring-swap pairs of the reverse rounds do not.
    ops.append(tag("enter", "scan"))
    for wd in (X[0], X[1], X[2], S[54], S[60]):
        for k in range(0, d - 1, 2):
            ops += [op("SWAP", wd[k], wd[k + 1])] * 4095
        ops += [op("SWAP", wd[1], wd[2]), op("SWAP", wd[2], wd[3]), op("SWAP", wd[5], wd[9])]
    ops.append(tag("exit", "scan"))
    ops.append(tag("enter", "finalize"))
    for i in range(1, 18):
        ops += mbu(vg[i])
    ops += rescale() + [tag("exit", "finalize"), tag("enter", "finalize_rev")] + rescale()
    ops.append(tag("exit", "finalize_rev"))
    for r in reversed(range(rounds)):
        ops += ([tag("enter", f"eu_rev_{r}"), op("CX", c1, wq)] + ring_swap(r)
                + [op("HMR", wq, bit=next(nb)), tag("exit", f"eu_rev_{r}")])
    ops.append(tag("enter", "euclid_free"))
    for w in X + [eus, delta]:
        ops += [op("HMR", q, bit=next(nb)) for q in w]
    ops += [tag("exit", "euclid_free"), tag("enter", "evaluator_rev"), tag("exit", "evaluator_rev")]
    return (ops, {q for i in range(35) for q in S[i]},
            {q: i for i in range(35, 70) for q in S[i]})


class GuOpStreamScannerSynthetic(unittest.TestCase):
    def assertViolation(self, res, text):
        self.assertFalse(res.ok, "scanner accepted a bad stream")
        self.assertTrue(any(text in v for v in res.violations), (text, res.violations))

    def test_allowed_case_passes(self):
        """(f) S_hi word HMR inside the window + phase fix-up; uncorrected ancilla HMR; R on a
        clean ancilla; a swap-in / swap-out round trip of S content through an ancilla; a word
        that moved into ancilla qubits by SWAP and is erased with its fix-up; scope-style fix-up."""
        moved = [op("SWAP", WB[i], (ANC, ANC2, ANC3)[i]) for i in range(W)]
        body = (fixed_word(WA, BA)
                + [op("CX", ANC, ANC2, cond=200), op("HMR", ANC2, bit=210), op("R", ANC2)]
                + [op("SWAP", WA[1], ANC), op("SWAP", WA[1], ANC)]
                + moved + fixed_word((ANC, ANC2, ANC3), BB)       # lineage-only group
                + hmr_word(WA, (206, 207, 208))
                + [tag("enter", GF)]
                + [x for b in (206, 207, 208)
                   for x in (op("PUSH_CONDITION", cond=b), op("CZ", ANC, CTL), op("POP_CONDITION"))]
                + [tag("exit", GF)])
        res = scan(stream(body), require_window=True)
        res.assert_clean()
        self.assertEqual(res.stats["s_hmr_ops"], 9)
        self.assertEqual(res.stats["s_hmr_groups"], 3)
        self.assertEqual(res.stats["s_hmr_lineage_only"], 3)
        self.assertEqual(res.stats["fixups"], 3)

    def test_a_hmr_on_omega(self):
        self.assertViolation(scan(stream(fixed_word(OM + (OM[0],), BA))), "Omega")
        # ... also on an ancilla that only carries Omega lineage
        res = scan(stream([op("SWAP", OM[0], ANC), op("HMR", ANC, bit=200)]))
        self.assertViolation(res, "Omega")

    def test_b_hmr_s_hi_outside_window(self):
        self.assertViolation(scan(fixed_word(WA, BA) + stream([])), "outside the evaluator window")
        late = stream([]) + fixed_word(WA, BA)          # after evaluator_rev
        self.assertViolation(scan(late), "outside the evaluator window")

    def test_c_hmr_without_fixup(self):
        self.assertViolation(scan(stream(hmr_word(WA, BA) + [op("CX", ANC, ANC2)])),
                             "between an S-origin HMR and its")
        self.assertViolation(scan(stream(hmr_word(WA, BA) + [tag("enter", "other")])),
                             "not followed by")
        # the fix-up block exists but never reads the outcome bits / reads only some of them
        self.assertViolation(scan(stream(fixed_word(WA, BA, read=False))), "never read")
        partial = hmr_word(WA, BA) + gf(BA[:2])
        res = scan(stream(partial))
        self.assertViolation(res, f"never read outcome bits {[BA[2]]}")
        # the stream ends right after the HMRs
        self.assertViolation(scan([tag("enter", "evaluator"), tag("exit", "evaluator")]
                                  + hmr_word(WA, BA)), "unfixed")

    def test_c_fixup_group_is_a_whole_word(self):
        # duplicate outcome bit
        self.assertViolation(scan(stream(fixed_word(WA, (200, 200, 201)))), "duplicate outcome")
        # partial word (2 of 3 qubits), even though both bits are read
        self.assertViolation(scan(stream(fixed_word(WA[:2], BA[:2]))), "partial word")
        # one HMR is not a word either
        self.assertViolation(scan(stream(fixed_word(WA[:1], BA[:1]))), "partial word")
        # same qubit measured twice (distinct bits, right count)
        self.assertViolation(scan(stream(fixed_word((WA[0], WA[0], WA[1]), BA))), "twice")
        # qubits of two different words
        self.assertViolation(scan(stream(fixed_word((WA[0], WA[1], WB[0]), BA))), "single word")
        # too many HMRs before the block
        self.assertViolation(scan(stream(hmr_word(WA, BA) + hmr_word(WB[:1], (210,)))),
                             "more than")
        # a non-phase conditioned op does not count as the fix-up
        cx = [tag("enter", GF)] + [op("CX", ANC, ANC2, cond=b) for b in BA] + [tag("exit", GF)]
        res = scan(stream(hmr_word(WA, BA) + cx))
        self.assertViolation(res, "non-phase CX")
        self.assertViolation(res, "never read")
        # reading the bits OUTSIDE the block (after its exit) does not discharge them
        late = hmr_word(WA, BA) + gf(()) + [op("CZ", ANC, ANC2, cond=b) for b in BA]
        self.assertViolation(scan(stream(late)), "never read")
        # an S-origin HMR inside the fix-up block
        inside = (hmr_word(WA, BA) + [tag("enter", GF)] + hmr_word(WB[:1], (210,))
                  + [op("CZ", ANC, ANC2, cond=b) for b in BA] + [tag("exit", GF)])
        self.assertViolation(scan(stream(inside)), "inside a fix-up block")

    def test_d_dirty_register_reuse(self):
        # ancilla receives S_hi data, then is HMR'd uncorrected outside the window
        res = scan([op("SWAP", WA[0], ANC), op("HMR", ANC, bit=200)])
        self.assertViolation(res, "outside the evaluator window")
        # ... or inside the window without a fix-up
        self.assertViolation(scan(stream([op("SWAP", WA[0], ANC), op("HMR", ANC, bit=200),
                                          op("CX", ANC2, ANC2)])), "between an S-origin HMR and its")
        # ... via a controlled swap (conservative union into both targets)
        self.assertViolation(scan([op("CSWAP", CTL, WA[0], ANC), op("HMR", ANC, bit=200)]),
                             "outside the evaluator window")
        # R on S-origin content / on an S qubit / on a dirty qubit
        self.assertViolation(scan(stream([op("SWAP", WA[0], ANC), op("R", ANC)])), "S-origin")
        self.assertViolation(scan(stream([op("R", WA[0])])), "R on S qubit")
        self.assertViolation(scan([op("CX", ANC, ANC2), op("R", ANC)]), "dirty")
        # an ancilla still holding S_hi data when evaluator_rev starts / at the end
        self.assertViolation(scan(stream([op("SWAP", WA[0], ANC)])), "un-zeroed ancilla")
        self.assertViolation(scan([op("SWAP", WA[0], ANC)]), "un-zeroed ancilla")
        # evaluator_rev must not silently overwrite a stray Omega tag on a physical S_hi qubit
        self.assertViolation(scan(stream([op("SWAP", OM[0], WA[0])])), "carries Omega")

    def test_d_cswap_undo_is_precise(self):
        """A reverse round (same control, same pair, nothing in between) restores the ancilla to
        clean, so a later uncorrected ancilla HMR (free_zero_words on X) is accepted."""
        fwd = [op("CSWAP", CTL, WA[0], ANC)]
        undone = stream(fwd + [op("CX", ANC2, ANC)] + fwd + [op("HMR", ANC, bit=200)])
        res = scan(undone, require_window=True)
        res.assert_clean()
        self.assertEqual(res.stats["cswap_undos"], 1)
        kept = stream(fwd + [op("HMR", ANC, bit=200)])
        self.assertViolation(scan(kept), "not followed by")

    def test_d_cswap_undo_needs_same_control(self):
        res = scan(stream([op("CSWAP", CTL2, WA[0], ANC), op("CSWAP", CTL, WA[0], ANC),
                           op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        self.assertViolation(res, "not followed by")

    def test_d_cswap_undo_stale_records(self):
        fwd = op("CSWAP", CTL, WA[0], ANC)
        # intervening SWAP moves Omega content into ANC: a stale undo would wipe it
        res = scan(stream([fwd, op("SWAP", OM[0], ANC), fwd, op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        self.assertViolation(res, "Omega")
        # intervening HMR of the S word qubit (with fix-up) drops the record
        res = scan(stream([fwd] + fixed_word(WA, BA) + [fwd, op("CX", ANC2, ANC),
                                                        op("HMR", ANC, bit=210)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        self.assertViolation(res, "not followed by")
        # intervening R / dirtied control: no undo either
        res = scan(stream([fwd, op("CX", ANC2, CTL), fwd, op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        self.assertViolation(res, "not followed by")
        res = scan(stream([fwd, op("HMR", CTL, bit=210), fwd, op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        # the control used only as a CX/CCX *control* does not invalidate the undo
        res = scan(stream([fwd, op("CX", CTL, ANC2), op("CCX", CTL, ANC3, ANC2), fwd,
                           op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 1)
        res.assert_clean()


    # ---- round-symbolic ring swaps (reverse round re-derives its control) ----

    def _ring(self, key_f="0", key_r="0", ctl_f=CTL, ctl_r=CTL2, pairs_r=None, mid=(), tail=None,
              fctl=(), rctl=()):
        """fwd round swap WA<->(ANC..ANC3) ; clean WA ; mid ; rev round swap ; uncorrected HMR of
        the ancilla word (free_zero_words)."""
        pf = list(zip(WA, (ANC, ANC2, ANC3)))
        pr = pf if pairs_r is None else pairs_r
        body = ([tag("enter", f"r_fwd_{key_f}"), op("CX", ANC, ctl_f)] + list(fctl)
                + [op("CSWAP", ctl_f, a, b) for a, b in pf] + [tag("exit", f"r_fwd_{key_f}")]
                + fixed_word(WA, BA) + list(mid)
                + [tag("enter", f"r_rev_{key_r}"), op("CX", ANC, ctl_r)] + list(rctl)
                + [op("CSWAP", ctl_r, a, b) for a, b in pr] + [tag("exit", f"r_rev_{key_r}")]
                + (tail if tail is not None else hmr_word((ANC, ANC2, ANC3), (210, 211, 212))))
        return body

    RM = r"^r_(?P<dir>fwd|rev)_(?P<key>\d+)$"

    def test_round_symbolic_roundtrip_restores_ancilla(self):
        res = scan(stream(self._ring()), require_window=True, round_marks=self.RM)
        res.assert_clean()
        self.assertEqual(res.stats["cswap_sym_undos"], 3)
        self.assertEqual(res.stats["sym_open"], 0)
        self.assertEqual(res.stats["sym_ctl_refused"], 0)
        # off by default: the strict undo cannot match a re-derived control (the ef6d21d failure)
        res = scan(stream(self._ring()), round_marks=None)
        self.assertEqual(res.stats["cswap_sym_undos"], 0)
        self.assertViolation(res, "not followed by")
        # an untagged-untagged SWAP (finalize's rescale) keeps the record
        res = scan(stream(self._ring(mid=[op("SWAP", WA[0], 30)])), round_marks=self.RM)
        res.assert_clean()
        self.assertEqual(res.stats["cswap_sym_undos"], 3)

    def test_round_symbolic_holes_stay_closed(self):
        def bad(**kw):
            res = scan(stream(self._ring(**kw)), round_marks=self.RM)
            self.assertEqual(res.stats["cswap_sym_undos"] < 3, True, kw)
            self.assertViolation(res, "not followed by")
            return res
        bad(key_r="1")                                          # other round key
        bad(pairs_r=[(WA[0], ANC), (WA[1], ANC3), (WA[2], ANC2)])   # different pairing
        bad(pairs_r=[(WA[0], ANC), (WA[1], ANC2)], tail=hmr_word((ANC, ANC2, ANC3), BB))
        # the reverse run is split by a foreign op: one forward run, two reverse runs
        res = scan(stream(self._ring_split()), round_marks=self.RM)
        self.assertViolation(res, "un-zeroed ancilla")
        # intervening tagged SWAP drops the record (Omega content must not be wiped)
        res = scan(stream(self._ring(mid=[op("SWAP", OM[0], ANC)])), round_marks=self.RM)
        self.assertLess(res.stats["cswap_sym_undos"], 3)
        self.assertViolation(res, "Omega")
        # a foreign controlled swap on top of the record blocks the match
        bad(mid=[op("CSWAP", CTL2, ANC, 31)])
        # reverse swap inside a *forward* mark never undoes anything
        body = self._ring()
        body = [o if o.info != b"@enter:r_rev_0" else tag("enter", "r_fwd_1") for o in body]
        body = [o if o.info != b"@exit:r_rev_0" else tag("exit", "r_fwd_1") for o in body]
        res = scan(stream(body), round_marks=self.RM)
        self.assertEqual(res.stats["cswap_sym_undos"], 0)
        self.assertViolation(res, "not followed by")

    def _ring_split(self):
        """reverse run split by a foreign op between its CSWAPs (not one run)."""
        pf = list(zip(WA, (ANC, ANC2, ANC3)))
        return ([tag("enter", "r_fwd_0"), op("CX", ANC, CTL)]
                + [op("CSWAP", CTL, a, b) for a, b in pf] + [tag("exit", "r_fwd_0")]
                + fixed_word(WA, BA)
                + [tag("enter", "r_rev_0"), op("CX", ANC, CTL2), op("CSWAP", CTL2, *pf[0]),
                   op("CX", ANC, CTL2), op("CSWAP", CTL2, *pf[1]), op("CSWAP", CTL2, *pf[2]),
                   tag("exit", "r_rev_0")])

    def test_round_symbolic_run_mapping_and_control(self):
        """One reverse run must not undo two forward runs; the control is never a target."""
        X3 = (ANC, ANC2, ANC3)
        pf = list(zip(WA, X3))
        two = ([tag("enter", "r_fwd_0"), op("CX", ANC, CTL)] + [op("CSWAP", CTL, *p) for p in pf[:2]]
               + [op("CX", ANC, CTL2)] + [op("CSWAP", CTL2, *pf[2])] + [tag("exit", "r_fwd_0")]
               + fixed_word(WA, BA)
               + [tag("enter", "r_rev_0"), op("CX", ANC, 15)] + [op("CSWAP", 15, *p) for p in pf]
               + [tag("exit", "r_rev_0")] + hmr_word(X3, (210, 211, 212)))
        res = scan(stream(two), round_marks=self.RM)
        self.assertLess(res.stats["cswap_sym_undos"], 3)
        self.assertViolation(res, "not followed by")
        selfctl = self._ring(pairs_r=[(WA[0], ANC), (WA[1], ANC2), (WA[2], ANC3)], ctl_r=ANC)
        res = scan(stream(selfctl), round_marks=self.RM)
        self.assertLessEqual(res.stats["cswap_sym_undos"], 2)   # control-is-target guard + history
        self.assertFalse(res.ok)

    def test_round_symbolic_lifo_rounds(self):
        """Two forward rounds on overlapping qubits are undone only in mirrored order."""
        def fwd(k, ctl, pairs):
            return ([tag("enter", f"r_fwd_{k}"), op("CX", ANC, ctl)]
                    + [op("CSWAP", ctl, a, b) for a, b in pairs] + [tag("exit", f"r_fwd_{k}")])

        def rev(k, ctl, pairs):
            return ([tag("enter", f"r_rev_{k}"), op("CX", ANC, ctl)]
                    + [op("CSWAP", ctl, a, b) for a, b in pairs] + [tag("exit", f"r_rev_{k}")])
        X3 = (ANC, ANC2, ANC3)
        p0 = list(zip(WA, X3))
        p1 = list(zip(WA, X3[1:] + X3[:1]))
        tail = hmr_word(X3, (210, 211, 212))
        ok = fwd(0, CTL, p0) + fwd(1, CTL2, p1) + rev(1, 15, p1) + rev(0, 18, p0) + tail
        res = scan(stream(ok), round_marks=self.RM, require_window=True)
        res.assert_clean()
        self.assertEqual(res.stats["cswap_sym_undos"], 6)
        wrong = fwd(0, CTL, p0) + fwd(1, CTL2, p1) + rev(0, 15, p0) + rev(1, 18, p1) + tail
        res = scan(stream(wrong), round_marks=self.RM)
        self.assertEqual(res.stats["cswap_sym_undos"], 0)
        self.assertFalse(res.ok)

    def test_ring_control_history_is_checked(self):
        """The round-symbolic undo's one premise is 'reverse control == forward control'.  The scan
        cannot prove that, but it requires each ring-swap control to have the protocol's shape:
        exactly one unconditioned CX / CCX write since it was last clean, an even number of X
        toggles, never moved / NEG'd / reset in between.  Any deviation refuses the restore."""
        # positive: balanced X pair, use as CX / CCX *control*, CZ / Z on it
        good = [op("X", CTL2), op("X", CTL2), op("CX", CTL2, ANC2), op("CCX", CTL2, ANC2, ANC3),
                op("CZ", CTL2, ANC2), op("Z", CTL2)]
        res = scan(stream(self._ring(rctl=good, fctl=good[:3] + [op("X", CTL)] * 2)),
                   round_marks=self.RM, require_window=True)
        res.assert_clean()
        self.assertEqual(res.stats["cswap_sym_undos"], 3)
        self.assertEqual(res.stats["sym_ctl_refused"], 0)
        e = E[0]
        muts = {"X": [op("X", CTL2)], "X+X+X": [op("X", CTL2)] * 3,
                "NEG": [op("NEG", CTL2)],
                "CX target": [op("CX", ANC2, CTL2)], "CCX target": [op("CCX", ANC2, ANC3, CTL2)],
                "conditioned CX target": [op("CX", ANC2, CTL2, cond=e)],
                "conditioned X": [op("X", CTL2, cond=e), op("X", CTL2, cond=e)],
                "HMR": [op("HMR", CTL2, bit=220)], "R": [op("R", CTL2)],
                "SWAP": [op("SWAP", CTL2, 41), op("SWAP", CTL2, 41)],
                "CSWAP target": [op("CSWAP", 15, CTL2, 41)]}
        for nm, rctl in muts.items():
            res = scan(stream(self._ring(rctl=rctl)), round_marks=self.RM)
            self.assertFalse(res.ok, nm)
            self.assertEqual(res.stats["cswap_sym_undos"], 0, nm)
            self.assertEqual(res.stats["sym_ctl_refused"], 3, nm)
            if nm != "R":                                    # (R on a dirty qubit is its own error)
                self.assertViolation(res, "not followed by")
        # the same deviations on the FORWARD control are refused as well
        for nm, fctl in {"X": [op("X", CTL)], "CX target": [op("CX", ANC2, CTL)],
                         "HMR": [op("HMR", CTL, bit=220)], "NEG": [op("NEG", CTL)]}.items():
            res = scan(stream(self._ring(fctl=fctl)), round_marks=self.RM)
            self.assertFalse(res.ok, nm)
            self.assertEqual(res.stats["cswap_sym_undos"], 0, nm)
            self.assertViolation(res, "not followed by")
        # a control with no derivation at all (never written) is refused too
        res = scan(stream(self._ring()[:1] + self._ring()[2:]), round_marks=self.RM)
        self.assertEqual(res.stats["cswap_sym_undos"], 0)

    def test_unmatched_symbolic_records_are_flagged(self):
        """A forward round without its reverse partner is reported at evaluator_rev / stream end
        (even when it only moved lineage between physical S_hi qubits)."""
        fwd = [tag("enter", "r_fwd_0"), op("CX", ANC, CTL), op("CSWAP", CTL, WB[0], WA[0]),
               tag("exit", "r_fwd_0")]
        res = scan(stream(fwd), round_marks=self.RM)
        self.assertEqual(res.stats["sym_open"], 1)
        self.assertViolation(res, "unmatched round-symbolic")
        res = scan(fwd, round_marks=self.RM)                 # no window: reported at the end
        self.assertViolation(res, "unmatched round-symbolic")

    def test_untagged_scratch_cswap_is_not_accounted(self):
        """Lineage-free CSWAPs (both targets untagged) inside a forward round are scratch: not
        unmatched, not control-refused.  A lineage-bearing ring swap stays flagged."""
        S1, S2 = 40, 41                                      # untagged scratch qubits
        scratch = [tag("enter", "r_fwd_0"), op("CX", ANC, CTL), op("CSWAP", CTL, S1, S2),
                   tag("exit", "r_fwd_0")]
        res = scan(stream(scratch), round_marks=self.RM)
        res.assert_clean()
        self.assertEqual(res.stats["sym_open"], 0)
        # same with the end-of-stream check (no window)
        res = scan(scratch, round_marks=self.RM)
        self.assertEqual(res.stats["sym_open"], 0)
        self.assertFalse(any("unmatched" in str(v) for v in res.violations))
        # reverse undo of a scratch record with a deviating control history: refused, uncounted
        rev = [tag("enter", "r_rev_0"), op("CX", ANC, CTL2), op("CX", ANC, CTL2),
               op("CSWAP", CTL2, S1, S2), tag("exit", "r_rev_0")]
        res = scan(stream(scratch + rev), round_marks=self.RM)
        self.assertEqual(res.stats["sym_ctl_refused"], 0)
        self.assertEqual(res.stats["sym_open"], 0)
        # a lineage-bearing forward ring swap with no reverse partner is still flagged,
        # even next to a scratch CSWAP in the same round
        fwd = [tag("enter", "r_fwd_0"), op("CX", ANC, CTL), op("CSWAP", CTL, WB[0], WA[0]),
               op("CSWAP", CTL, S1, S2), tag("exit", "r_fwd_0")]
        res = scan(stream(fwd), round_marks=self.RM)
        self.assertEqual(res.stats["sym_open"], 1)
        self.assertViolation(res, "unmatched round-symbolic")

    def test_group_needs_distinct_bits_of_one_word(self):
        """Bit-level lineage: a whole-word group holds W DISTINCT bit positions of one word."""
        three = (ANC, ANC2, ANC3)
        # Codex probe: one source bit CSWAPped into three ancillas, then the three are HMR'd
        rep = [op("CSWAP", CTL, WA[0], a) for a in three]
        self.assertViolation(scan(stream(rep + fixed_word(three, BA))), "single word")
        # Claude probe: bit 0 of two different words + one more bit of one of them
        mix = [op("CSWAP", CTL, WA[0], WB[0])]
        self.assertViolation(scan(stream(mix + fixed_word((WA[0], WB[0], WA[1]), BA))),
                             "single word")
        # three different words / words' bits, still not one word
        self.assertViolation(scan(stream(fixed_word((WA[0], WB[1], WA[2]), BA))), "single word")
        # positives: a within-word bit permutation, bits moved to ancillas by SWAP and CSWAP
        perm = [op("SWAP", WA[0], WA[2]), op("SWAP", WA[0], WA[1])]
        scan(stream(perm + fixed_word(WA, BA)), require_window=True).assert_clean()
        moved = [op("SWAP", WB[i], three[i]) for i in range(W)]
        scan(stream(moved + fixed_word(three, BA)), require_window=True).assert_clean()
        cs = [op("CSWAP", CTL, WA[i], three[i]) for i in range(W)]      # union, still bits 0..2
        scan(stream(cs + fixed_word(three, BA)), require_window=True).assert_clean()

    def test_non_phase_use_of_outcome_bit_late_in_block(self):
        """Once every outcome bit was discharged by phase ops, a conditioned non-phase op later in
        the same fix-up block is still a violation."""
        late = (hmr_word(WA, BA) + [tag("enter", GF)]
                + [op("CZ", FQ1, FQ2, cond=b) for b in BA]
                + [op("CX", FQ1, FQ2, cond=BA[0])] + [tag("exit", GF)])
        self.assertViolation(scan(stream(late)), "non-phase CX")
        scoped = (hmr_word(WA, BA) + [tag("enter", GF)]
                  + [op("CZ", FQ1, FQ2, cond=b) for b in BA]
                  + [op("PUSH_CONDITION", cond=BA[1]), op("X", FQ1), op("POP_CONDITION")]
                  + [tag("exit", GF)])
        self.assertViolation(scan(stream(scoped)), "non-phase X")

    def test_parity_scratch_bit_in_fixup_block(self):
        """gf_phase_by_product computes parities of outcome bits into a classical scratch bit with
        conditioned BIT_INVERT, applies CZ on the scratch bit, and uncomputes it: legitimate."""
        SC = 300

        def parity(bits):
            return ([op("BIT_STORE0", bit=SC)] + [op("BIT_INVERT", bit=SC, cond=b) for b in bits])

        body = (hmr_word(WA, BA) + [tag("enter", GF)]
                + parity(BA[:2]) + [op("CZ", FQ1, FQ2, cond=SC)]
                + [op("BIT_INVERT", bit=SC, cond=b) for b in BA[:2]] + [op("BIT_STORE0", bit=SC)]
                + parity(BA[2:]) + [op("CZ", FQ1, FQ2, cond=SC)]
                + [op("BIT_INVERT", bit=SC, cond=BA[2]), op("BIT_STORE0", bit=SC)]
                + [tag("exit", GF)])
        res = scan(stream(body), require_window=True)
        res.assert_clean()
        # transitive: a scratch bit derived from another scratch bit
        SC2 = 301
        body = (hmr_word(WA, BA) + [tag("enter", GF), op("BIT_STORE0", bit=SC),
                                    op("BIT_STORE0", bit=SC2)]
                + [op("BIT_INVERT", bit=SC, cond=b) for b in BA]
                + [op("BIT_INVERT", bit=SC2, cond=SC), op("CZ", FQ1, FQ2, cond=SC2),
                   tag("exit", GF)])
        scan(stream(body), require_window=True).assert_clean()
        # a derived scratch bit that never reaches a phase op does not discharge the outcome bits
        body = (hmr_word(WA, BA) + [tag("enter", GF), op("BIT_STORE0", bit=SC)]
                + [op("BIT_INVERT", bit=SC, cond=b) for b in BA] + [tag("exit", GF)])
        self.assertViolation(scan(stream(body)), "never read outcome bits")
        # only the outcome bits the scratch bit actually derives from are discharged
        body = (hmr_word(WA, BA) + [tag("enter", GF), op("BIT_STORE0", bit=SC),
                                    op("BIT_INVERT", bit=SC, cond=BA[0]),
                                    op("CZ", FQ1, FQ2, cond=SC)] + [tag("exit", GF)])
        self.assertViolation(scan(stream(body)), "never read outcome bits")

    def test_cancelled_or_overwritten_fixup_is_flagged(self):
        SC = 300
        inv = lambda b: op("BIT_INVERT", bit=SC, cond=b)
        czs = lambda: op("CZ", FQ1, FQ2, cond=SC)

        def blk(*body):
            return stream(hmr_word(WA, BA) + [tag("enter", GF)] + list(body) + [tag("exit", GF)])

        rest = [op("CZ", FQ1, FQ2, cond=b) for b in BA[1:]]
        # net-zero parity: o1 toggled twice before the CZ leaves scratch = 0
        self.assertViolation(scan(blk(op("BIT_STORE0", bit=SC), inv(BA[0]), inv(BA[0]), czs(),
                                      *rest)), "never read outcome bits")
        # same conditioned CZ twice cancels
        self.assertViolation(scan(blk(*[op("CZ", FQ1, FQ2, cond=b) for b in BA],
                                      op("CZ", FQ1, FQ2, cond=BA[0]))), "cancel")
        self.assertViolation(scan(blk(op("BIT_STORE0", bit=SC), inv(BA[0]), czs(), czs(),
                                      *rest)), "cancel")
        # scratch reset by a store before the CZ: discharges nothing
        self.assertViolation(scan(blk(op("BIT_STORE0", bit=SC), inv(BA[0]),
                                      op("BIT_STORE0", bit=SC), czs(), *rest)),
                             "never read outcome bits")
        # outcome bit overwritten by BIT_STORE0 / BIT_INVERT inside the block, then used
        for w in (op("BIT_STORE0", bit=BA[0]), op("BIT_STORE1", bit=BA[0]),
                  op("BIT_INVERT", bit=BA[0])):
            self.assertViolation(scan(blk(w, *[op("CZ", FQ1, FQ2, cond=b) for b in BA])),
                                 "writes fix-up outcome bit")
        # legitimate: toggle, use, and uncompute AFTER the use is still a single odd use
        ok = blk(op("BIT_STORE0", bit=SC), inv(BA[0]), inv(BA[1]), czs(), inv(BA[0]), inv(BA[1]),
                 op("CZ", FQ1, FQ2, cond=BA[2]))
        scan(ok, require_window=True).assert_clean()

    def test_derived_scratch_bit_conditioning_qubit_ops_is_flagged(self):
        SC = 300
        for bad_op, text in ((op("CX", FQ1, FQ2, cond=SC), "non-phase CX"),
                             (op("X", FQ1, cond=SC), "non-phase X"),
                             (op("CCX", FQ1, FQ2, ANC, cond=SC), "non-phase CCX"),
                             (op("SWAP", FQ1, FQ2, cond=SC), "conditioned SWAP")):
            pre = [op("BIT_STORE0", bit=SC)] + [op("BIT_INVERT", bit=SC, cond=b) for b in BA]
            # while the scratch bit is live, and late (after all bits were discharged)
            live = (hmr_word(WA, BA) + [tag("enter", GF)] + pre + [bad_op]
                    + [op("CZ", FQ1, FQ2, cond=SC), tag("exit", GF)])
            self.assertViolation(scan(stream(live)), text)
            late = (hmr_word(WA, BA) + [tag("enter", GF)]
                    + [op("CZ", FQ1, FQ2, cond=b) for b in BA] + pre + [bad_op, tag("exit", GF)])
            self.assertViolation(scan(stream(late)), text)
        # once the scratch bit is overwritten by an unconditioned store it is no longer derived
        ok = (hmr_word(WA, BA) + [tag("enter", GF)]
              + [op("CZ", FQ1, FQ2, cond=b) for b in BA]
              + [op("BIT_STORE0", bit=SC)] + [op("BIT_INVERT", bit=SC, cond=BA[0])]
              + [op("BIT_STORE0", bit=SC), op("CZ", FQ1, FQ2, cond=SC), tag("exit", GF)])
        scan(stream(ok), require_window=True).assert_clean()

    def test_hmr_inside_fixup_block_is_flagged(self):
        """An HMR inside the open fix-up block may overwrite an outcome / derived scratch bit."""
        SC = 300
        probe = (hmr_word(WA, BA) + [tag("enter", GF), op("HMR", ANC, bit=BA[0])]
                 + [op("CZ", FQ1, FQ2, cond=b) for b in BA] + [tag("exit", GF)])
        res = scan(stream(probe))
        self.assertViolation(res, "HMR overwrites fix-up outcome bit")
        self.assertViolation(res, "HMR on qubit")
        # an HMR writing a derived scratch bit makes it unknown / non-linear: it discharges nothing
        body = (hmr_word(WA, BA) + [tag("enter", GF), op("BIT_STORE0", bit=SC)]
                + [op("BIT_INVERT", bit=SC, cond=b) for b in BA] + [op("HMR", ANC, bit=SC),
                                                                    op("CZ", FQ1, FQ2, cond=SC),
                                                                    tag("exit", GF)])
        res = scan(stream(body))
        self.assertViolation(res, "HMR on qubit")
        self.assertViolation(res, "never read outcome bits")

    def test_phase_parity_key_separates_linear_and_nonlinear(self):
        """A linear CZ if b, a non-linear condition and another non-linear one over the same
        symbols must not share a parity bucket (counted 3x = odd) and discharge b."""
        NL1, NL2 = 300, 301

        # BIT_INVERT with one linear condition stays linear; force non-linear via a store under cond
        def nonlin(x):
            return [op("BIT_STORE0", bit=x), op("BIT_STORE1", bit=x, cond=BA[0])]
        body = (hmr_word(WA, BA) + [tag("enter", GF)] + nonlin(NL1) + nonlin(NL2)
                + [op("CZ", FQ1, FQ2, cond=NL1), op("CZ", FQ1, FQ2, cond=NL2),
                   op("CZ", FQ1, FQ2, cond=BA[0]),
                   op("CZ", FQ1, FQ2, cond=BA[1]), op("CZ", FQ1, FQ2, cond=BA[2]),
                   tag("exit", GF)])
        self.assertViolation(scan(stream(body)), "cancel")
        # a non-linear condition alone never discharges the outcome bit it depends on
        body = (hmr_word(WA, BA) + [tag("enter", GF)] + nonlin(NL1)
                + [op("CZ", FQ1, FQ2, cond=NL1), op("CZ", FQ1, FQ2, cond=BA[1]),
                   op("CZ", FQ1, FQ2, cond=BA[2]), tag("exit", GF)])
        self.assertViolation(scan(stream(body)), "never read outcome bits")
        # constant-containing conditions never discharge either
        body = (hmr_word(WA, BA) + [tag("enter", GF), op("BIT_STORE1", bit=NL1),
                                    op("BIT_INVERT", bit=NL1, cond=BA[0]),
                                    op("CZ", FQ1, FQ2, cond=NL1),
                                    op("CZ", FQ1, FQ2, cond=BA[1]),
                                    op("CZ", FQ1, FQ2, cond=BA[2]), tag("exit", GF)])
        self.assertViolation(scan(stream(body)), "never read outcome bits")

    def test_phase_ops_do_not_commute_with_other_gates_in_the_block(self):
        """U^b X U^b X U^b: three identical terms, but the intervening X breaks cancellation."""
        for g in (op("X", FQ1), op("CX", FQ1, FQ2), op("CCX", FQ1, FQ2, ANC), op("SWAP", FQ1, FQ2),
                  op("CSWAP", ANC, FQ1, FQ2), op("NEG", FQ1), op("R", ANC3)):
            body = (hmr_word(WA, BA) + [tag("enter", GF)]
                    + [op("CZ", FQ1, FQ2, cond=BA[0]), g, op("CZ", FQ1, FQ2, cond=BA[0]), g,
                       op("CZ", FQ1, FQ2, cond=BA[0]),
                       op("CZ", FQ1, FQ2, cond=BA[1]), op("CZ", FQ1, FQ2, cond=BA[2]),
                       tag("exit", GF)])
            self.assertViolation(scan(stream(body)), f"quantum op {g.name} inside a fix-up block")
        # phase ops, classical bit ops and a scope around phase ops stay allowed
        ok = (hmr_word(WA, BA) + [tag("enter", GF), op("Z", FQ1, cond=BA[0]),
                                  op("PUSH_CONDITION", cond=BA[1]), op("CZ", FQ1, FQ2),
                                  op("POP_CONDITION"), op("CZ", FQ1, FQ2, cond=BA[2]),
                                  tag("exit", GF)])
        scan(stream(ok), require_window=True).assert_clean()

    def test_killed_lineage_bearing_ring_record_is_flagged(self):
        """A forward ring swap whose record is killed by a foreign cross-word SWAP must not be
        clean just because the union stays on physical S_hi qubits."""
        pf = list(zip(WA, (ANC, ANC2, ANC3)))
        body = ([tag("enter", "r_fwd_0"), op("CX", ANC, CTL)]
                + [op("CSWAP", CTL, a, b) for a, b in pf] + [tag("exit", "r_fwd_0")]
                + [op("SWAP", WA[0], WB[0])]
                + fixed_word(WA, BA))
        res = scan(stream(body), round_marks=self.RM)
        self.assertViolation(res, "round-symbolic ring-swap record killed")
        # the clean round trip (no kill) has no such violation
        res = scan(stream(self._ring()), round_marks=self.RM)
        self.assertFalse(any("killed" in v for v in res.violations), res.violations)
        self.assertEqual(res.stats["sym_swap_killed"], 0)

    def test_infotag_adjacency_and_nesting(self):
        ev, evx = tag("enter", "evaluator"), tag("exit", "evaluator")
        rv, rvx = tag("enter", "evaluator_rev"), tag("exit", "evaluator_rev")
        hm = hmr_word(WA, BA)
        # a balanced exit / an unrecognised tag between the HMRs and the fix-up block
        blk = [tag("enter", "blk")] + hm + [tag("exit", "blk")] + gf(BA)
        self.assertViolation(scan([ev, evx] + blk + [rv, rvx]), "not followed by")
        odd = _Op("INFO_TAG", (), (), None, b"hello")
        self.assertViolation(scan([ev, evx] + hm + [odd] + gf(BA) + [rv, rvx]), "not followed by")
        # the real thing (HMRs immediately followed by the GF entry) is fine
        scan([ev, evx] + hm + gf(BA) + [rv, rvx], require_window=True).assert_clean()
        # evaluator_rev / evaluator boundaries inside an open fix-up block or with a pending group
        nested = (hm + [tag("enter", GF)] + [op("CZ", FQ1, FQ2, cond=b) for b in BA]
                  + [rv, rvx, tag("exit", GF)])
        self.assertViolation(scan([ev, evx] + nested, require_window=True), "inside an open fix-up")
        self.assertViolation(scan([ev, evx] + hm + [rv, rvx], require_window=True),
                             "not followed by")

    def test_fixup_operands_and_outcome_bits(self):
        # a fix-up CZ / Z whose operand is one of the group's own measured qubits is a no-op fix
        for o in (op("CZ", WA[0], WA[1], cond=BA[0]), op("CZ", FQ1, WA[2], cond=BA[0]),
                  op("Z", WA[1], cond=BA[0])):
            blk = ([tag("enter", GF)] + [o] + [op("CZ", FQ1, FQ2, cond=b) for b in BA[1:]]
                   + [tag("exit", GF)])
            self.assertViolation(scan(stream(hmr_word(WA, BA) + blk)), "own measured qubits")
        # an HMR outcome bit must not overwrite an E input bit
        self.assertViolation(scan(stream(fixed_word(WA, (E[0], 201, 202)))), "overwrites an E")
        self.assertViolation(scan(stream([op("HMR", ANC, bit=E[1])])), "overwrites an E")

    def test_physical_s_provenance_is_checked_at_the_end(self):
        """After evaluator_rev, an Omega <-> S_hi SWAP is caught by the end-of-stream checks."""
        body = stream([]) + [op("SWAP", OM[0], WA[0])]
        res = scan(body)
        self.assertViolation(res, "Omega qubit")
        self.assertViolation(res, "physical S_hi qubit")
        self.assertViolation(res, "at the end")
        scan(stream([]), require_window=True).assert_clean()

    def test_omega_qubits_carry_no_hi_lineage_at_evaluator_rev(self):
        body = [op("SWAP", WA[0], ANC), op("CSWAP", CTL, OM[0], ANC)]
        res = scan(stream(body))
        self.assertViolation(res, "Omega qubit")
        self.assertViolation(res, "un-zeroed ancilla")

    def test_euclid_ring_replay(self):
        """Tag-level replay of the real Euclid / finalize ring protocol (no kickmix needed):
        35 forward rounds, finalize / finalize_rev (HMR word groups + tmp SWAPs), 35 reverse
        rounds with a re-derived control, then ``free_zero_words`` on X / eustack / delta."""
        ops, omega, hi = _euclid_ring_replay()
        old = scan_gu_opstream(ops, omega, hi, {5000}, require_window=True, word_size=D_WORD)
        self.assertGreater(old.count, 0)                    # the ef6d21d false positive
        self.assertTrue(all("S-origin HMR" in v or "more than" in v for v in old.violations))
        new = scan_gu_opstream(ops, omega, hi, {5000}, require_window=True, word_size=D_WORD,
                               round_marks=EU_ROUND_MARKS)
        new.assert_clean()
        self.assertEqual(new.stats["cswap_sym_undos"], 35 * 19 * D_WORD)
        self.assertEqual(new.stats["sym_open"], 0)
        self.assertEqual(new.stats["sym_ctl_refused"], 0)
        self.assertGreater(new.stats["sym_swap_kept"], 0)   # scan permutations were exercised
        self.assertEqual(new.stats["sym_swap_killed"], 0)
        # a cross-word scan SWAP (different tags) kills records and fails closed
        k0 = next(j for j, o in enumerate(ops) if o.info == b"@enter:scan") + 1
        bad = list(ops)
        bad.insert(k0, op("SWAP", 1000, 1012))               # X_0[0] <-> X_1[0]
        res = scan_gu_opstream(bad, omega, hi, {5000}, require_window=True, word_size=D_WORD,
                               round_marks=EU_ROUND_MARKS)
        self.assertFalse(res.ok)
        # a stray X on the re-derived control of reverse round 17 (odd parity): refused, fail closed
        j = next(j for j, o in enumerate(ops) if o.info == b"@enter:eu_rev_17")
        mut = list(ops)
        mut.insert(j + 2, op("X", 1400))                     # after CX(c1, wq)
        res = scan_gu_opstream(mut, omega, hi, {5000}, require_window=True, word_size=D_WORD,
                               round_marks=EU_ROUND_MARKS)
        self.assertFalse(res.ok)
        self.assertEqual(res.stats["sym_ctl_refused"], 19 * D_WORD)
        # drop one reverse round: X stays dirty again (fail closed)
        cut = [o for o in ops]
        i = next(j for j, o in enumerate(cut) if o.info == b"@enter:eu_rev_17")
        e = next(j for j, o in enumerate(cut) if o.info == b"@exit:eu_rev_17")
        del cut[i:e + 1]
        res = scan_gu_opstream(cut, omega, hi, {5000}, require_window=True, word_size=D_WORD,
                               round_marks=EU_ROUND_MARKS)
        self.assertFalse(res.ok)

    def test_swap_keeps_positional_records_but_never_hides_dirt(self):
        X3 = (ANC, ANC2, ANC3)
        pf = list(zip(WA, X3))
        tail = hmr_word(X3, (210, 211, 212))

        def run(mid, pr=pf, tl=tail, pre=()):
            return scan(stream(list(pre) + self._ring(mid=mid, pairs_r=pr, tail=tl)),
                        round_marks=self.RM)
        # within-word permutations (any parity): same tags, same signature -> records stay positional
        perm = [op("SWAP", ANC, ANC2)] * 5 + [op("SWAP", ANC, ANC3)]
        res = run(perm)
        res.assert_clean()
        self.assertEqual(res.stats["cswap_sym_undos"], 3)
        self.assertEqual(res.stats["sym_swap_killed"], 0)
        res = run([op("SWAP", ANC2, ANC3)])                 # odd permutation, same physical pairs
        res.assert_clean()
        self.assertEqual(res.stats["cswap_sym_undos"], 3)
        # reverse pairs that FOLLOW the permuted content are physically different: no match
        res = run([op("SWAP", ANC2, ANC3)], pr=[(WA[0], ANC), (WA[1], ANC3), (WA[2], ANC2)])
        self.assertLess(res.stats["cswap_sym_undos"], 3)
        self.assertFalse(res.ok)
        # content swapped to an outside clean qubit: tags differ -> records killed, 40 stays dirty
        res = run([op("SWAP", ANC, 40)])
        self.assertEqual(res.stats["cswap_sym_undos"], 2)
        self.assertViolation(res, "still holds S provenance")
        # ... even when the reverse pair is renamed to follow it (no rename-following any more)
        res = run([op("SWAP", ANC, 40)], pr=[(WA[0], 40), (WA[1], ANC2), (WA[2], ANC3)])
        self.assertFalse(res.ok)
        # a tagged Omega qubit swapped into the record: no undo wipes Omega content
        res = run([op("SWAP", OM[0], ANC)])
        self.assertLess(res.stats["cswap_sym_undos"], 3)
        self.assertViolation(res, "Omega")
        # swapped there and back: still fail closed (the kill is not undone by the second SWAP)
        res = run([op("SWAP", OM[0], ANC), op("SWAP", OM[0], ANC)])
        self.assertLess(res.stats["cswap_sym_undos"], 3)
        self.assertFalse(res.ok)
        # a swap with a record's *own* partner exchanges the pair names, not the content
        res = run([op("SWAP", WA[0], ANC)])
        self.assertLess(res.stats["cswap_sym_undos"], 3)
        self.assertViolation(res, "not followed by")
        # an outside qubit carrying the SAME tag but no record history (dirty S content that the
        # restore would otherwise clean): signature differs -> records killed, dirt reported
        dirty30 = [op("CSWAP", CTL2, WA[0], 30)]
        res = run([op("SWAP", ANC, 30)], pre=dirty30)
        self.assertLess(res.stats["cswap_sym_undos"], 3)
        self.assertFalse(res.ok)
        res = run([], pre=dirty30)                          # control without the swap: 30 dirty
        self.assertViolation(res, "still holds S provenance")
        # generic (non-round) records never survive a SWAP
        g = [op("CSWAP", CTL, ANC, 31), op("SWAP", ANC, ANC2), op("CSWAP", CTL, ANC, 31)]
        self.assertEqual(scan(stream(g)).stats["cswap_undos"], 0)

    def test_conditioned_provenance_ops_are_flagged(self):
        e = E[0]
        for o in (op("HMR", ANC, bit=200, cond=e), op("R", ANC, cond=e),
                  op("SWAP", ANC, ANC2, cond=e), op("CSWAP", CTL, ANC, ANC2, cond=e)):
            self.assertViolation(scan(stream([o])), f"conditioned {o.name}")
        scoped = [op("PUSH_CONDITION", cond=e), op("SWAP", WA[0], ANC), op("POP_CONDITION")]
        self.assertViolation(scan(stream(scoped)), "conditioned SWAP")
        # conditioned phase / arithmetic ops stay allowed, scopes must balance
        scan(stream([op("PUSH_CONDITION", cond=e), op("CX", ANC, ANC2), op("POP_CONDITION")]),
             require_window=True).assert_clean()
        self.assertViolation(scan(stream([op("POP_CONDITION")])), "POP_CONDITION without")
        self.assertViolation(scan(stream([op("PUSH_CONDITION", cond=e)])), "never closed")
        self.assertViolation(scan(stream([op("PUSH_CONDITION", cond=999), op("POP_CONDITION")])),
                             "unwritten bit")

    def test_infotag_state_machine(self):
        ev, evx = tag("enter", "evaluator"), tag("exit", "evaluator")
        rv, rvx = tag("enter", "evaluator_rev"), tag("exit", "evaluator_rev")
        scan([ev, evx, rv, rvx], require_window=True).assert_clean()
        # bare exit, then evaluator_rev
        self.assertViolation(scan([evx, rv, rvx], require_window=True), "unbalanced @exit:evaluator")
        # reversed boundaries
        self.assertViolation(scan([rv, rvx, ev, evx], require_window=True), "evaluator_rev without")
        # evaluator_rev with no evaluator, evaluator never exited
        self.assertViolation(scan([ev, rv, rvx]), "evaluator_rev without")
        # window re-opened after evaluator_rev / evaluator repeated
        self.assertViolation(scan([ev, evx, rv, rvx, ev, evx]), "re-opened")
        self.assertViolation(scan([ev, evx, rv, rvx, ev, evx, rv, rvx], require_window=True),
                             "not seen exactly once")
        # evaluator window never closed by evaluator_rev
        self.assertViolation(scan([ev, evx]), "never closed by evaluator_rev")
        self.assertViolation(scan([ev], require_window=True), "not seen")
        # missing GF exit / crossed exits / unclosed marks at EOF
        miss = hmr_word(WA, BA) + [tag("enter", GF)] + [op("CZ", ANC, ANC2, cond=b) for b in BA]
        res = scan([ev, evx] + miss + [rv, rvx])
        self.assertViolation(res, "never closed")
        crossed = [tag("enter", "a"), tag("enter", "b"), tag("exit", "a"), tag("exit", "b")]
        self.assertViolation(scan(crossed), "unbalanced @exit:a")
        self.assertViolation(scan([tag("exit", "zzz")]), "unbalanced @exit:zzz")
        self.assertViolation(scan([tag("enter", "a")]), "never closed")

    def test_e_unwritten_condition(self):
        self.assertViolation(scan(stream([op("CZ", ANC, ANC2, cond=999)])), "unwritten bit")

    def test_other_hazards(self):
        self.assertViolation(scan([op("MYSTERY", ANC)]), "unexpected op")
        self.assertViolation(scan([tag("enter", "evaluator")], require_window=True), "not seen")

    def test_cx_lineage_is_not_tracked(self):
        """Documents a known gap (module docstring): S content copied into an ancilla by CX is
        not tagged, so an uncorrected HMR of that ancilla is accepted as a clean ancilla."""
        scan(stream([op("CX", WA[0], ANC), op("HMR", ANC, bit=200)]),
             require_window=True).assert_clean()


@unittest.skipIf(km is None, "kickmix not installed")
class GuOpStreamProvenance(unittest.TestCase):
    def test_full_default_gu_circuit(self):
        """Scan the full default gu circuit (~63M ops; streamed, never materialised)."""
        from vqcc.dqi_circuit import DqiParams, build_dqi_circuit
        from vqcc.dqi_gu_model import summary2
        from vqcc.kickmix_file import _parse_kmb, iter_kmb_ops, open_kmb

        dp = DqiParams()
        # dp.decoder is "auto"; decoder_impl is the resolved implementation (the default is gu)
        self.assertEqual(dp.decoder_impl, "gu")
        circuit = build_dqi_circuit(dp)
        regs = circuit.register_data
        # the analytic cost model totals exactly this built circuit (same build, no second one)
        model = summary2()
        self.assertEqual((model["Q"], model["T"]),
                         (circuit.num_qubits, circuit.operation_statistics().num_toffoli_like))
        # Default-parameter constants (a change detector, deliberately not derived from dp):
        # S has 70 words S0..S69 (syndrome degree 70); S[0..34] = Omega, S[35..69] = S_hi;
        # E has 4095 words (one per GF(4096)* position) whose bits are the classical inputs.
        word_of = {q.id: i for i in range(70) for q in regs[f"S{i}"]}
        omega = {q for q, i in word_of.items() if i < 35}
        hi = {q: i for q, i in word_of.items() if i >= 35}
        e_bits = {b.id for j in range(4095) for b in regs[f"E{j}"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.kmb")
            circuit.to_file(path, format="kmb")
            del circuit, regs, dp                          # free the 63M-op circuit before the scan
            gc.collect()
            mapped, handle = open_kmb(path, 1 << 30)       # 1 GiB mmap budget
            try:
                view = _parse_kmb(mapped)
                res = scan_gu_opstream(iter_kmb_ops(view), omega, hi, e_bits,
                                       require_window=True, word_size=D_WORD,
                                       round_marks=EU_ROUND_MARKS)
                del view
            finally:
                mapped.close()
                handle.close()
        res.assert_clean()
        st = res.stats
        self.assertGreater(st["ops"], 10_000_000)
        self.assertEqual(st["windows_opened"], 1)
        self.assertTrue(st["hmr"] and st["resets"] and st["conds"] and st["swaps"] and st["cswaps"])
        # not vacuous: the allowed S_hi HMRs were seen (88 words = 1056 ops: eu_fwd 35, finalize
        # 34, finalize_rev 19; D = 12 qubits each), each group of 12 followed by a fix-up block
        words = {word_of[q] for q in st["s_hmr_qubits"]}
        self.assertEqual(words, set(range(35, 54)) | set(range(55, 70)))
        self.assertEqual(st["s_hmr_ops"] - st["s_hmr_lineage_only"], 1056)
        self.assertEqual(st["s_hmr_by_block"],
                         {"eu_fwd": 35 * 12, "finalize": 34 * 12, "finalize_rev": 19 * 12})
        self.assertEqual(st["s_hmr_ops"], st["s_hmr_groups"] * D_WORD)
        self.assertGreaterEqual(st["fixups"], 88)
        self.assertGreater(st["cswap_undos"], 0)
        # Euclid ring swaps: 35 rounds x 19 ring slots x 12 bits, every one undone by its reverse
        # round (round-symbolic), none left open or refused (control history), none killed.
        # (With undos == total and open == 0, killed == 0 follows: a killed record can never undo.)
        sym = {k: st[k] for k in ("cswap_sym_undos", "sym_open", "sym_ctl_refused",
                                  "sym_swap_kept", "sym_swap_killed", "cswap_undos")}
        self.assertEqual(st["cswap_sym_undos"], 35 * 19 * D_WORD, sym)
        self.assertEqual(st["sym_open"], 0, sym)
        self.assertEqual(st["sym_ctl_refused"], 0, sym)
        self.assertEqual(st["sym_swap_killed"], 0, sym)
        # SWAPs that kept sym records: exact count measured on MS-A2 (change detector)
        self.assertEqual(st["sym_swap_kept"], 790933, sym)


if __name__ == "__main__":
    unittest.main()
