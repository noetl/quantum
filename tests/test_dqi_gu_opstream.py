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
data", bit 2 = "holds S[35..69] (S_hi) lineage"; ``origin`` = the set of physical S_hi word ids
whose data may sit in the qubit.  Initially a physical S qubit of word i < 35 has bit 1, i >= 35
has bit 2 and origin {i}.  Provenance moves only through SWAP (exchange) and CSWAP (conservative
union into both targets); an HMR or R leaves the qubit clean.  A CSWAP is *undone* (tags restored
exactly) only when it is the exact inverse of the most recent controlled swap of both targets:
same control qubit, same target pair, no intervening HMR/R/SWAP on either target (those drop the
records of that qubit), no intervening change of the control's value (CX/CCX/X target, SWAP,
HMR, R or a CSWAP target), and the targets still carry exactly the tags the forward swap left.
Otherwise the union stays (never clears), which can only add violations, not hide them.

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
   HMRs on distinct qubits with distinct outcome bits that form one word (their provenance
   origins share a physical S_hi word, which covers S_hi lineage that moved into an ancilla
   word by SWAP / CSWAP), immediately followed by ``@enter:gf_phase_by_product``; inside that
   block every outcome bit must be read by a phase operation (CZ / Z, op-level condition or
   ``PUSH_CONDITION`` scope) before its ``@exit``, and no non-phase operation may be conditioned
   on an outcome bit.  Soundness argument: inside the window the word equals a bilinear product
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
   physical S_hi qubits when evaluator_rev restores them (a stray Omega tag there is a violation).
6. Every classical condition reads an E bit or a bit written earlier by HMR / BIT_*.
7. Only the ALLOWED op set occurs.
8. INFO_TAG marks form a balanced state machine: exits close the top of the mark stack, the stack
   is empty at the end, and ``evaluator`` (enter, exit) strictly precedes ``evaluator_rev``
   (enter, exit), each exactly once when ``require_window`` is set.

What this does not prove: that the S_hi words are actually zero or that the bilinear identity
holds (those are simulation-checked elsewhere); it checks that every measurement of S-origin
content happens only where, and with the correction, that argument requires.  A CZ/Z in the
fix-up block that reads the outcome bits is accepted without checking its *operands* are the
right product words.

Known limitation (documented by ``test_cx_lineage_is_not_tracked``): provenance is NOT tracked
through CX / CCX.  S content copied or computed into an ancilla by CX/CCX leaves that ancilla
untagged, so a later uncorrected HMR there is accepted as a "clean ancilla" (rule 4); this scan
therefore catches dirty-register reuse by SWAP / CSWAP movement only, not by arithmetic copies
(the MBU HMRs themselves measure computed words, so this is inherent).  Assumption on the kmb
layout: CSWAP stores the control first, then the two swapped qubits.
"""

from __future__ import annotations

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
_TAG = re.compile(r"^@(enter|exit):(.+)$")
_BLOCK_NUM = re.compile(r"_\d+$")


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
    """A forward CSWAP: control, targets, tags before / after, control version."""
    __slots__ = ("ctl", "a", "b", "pre_a", "pre_b", "post_a", "post_b", "ver", "valid")

    def __init__(self, ctl, a, b, pre_a, pre_b, post_a, post_b, ver):
        self.ctl, self.a, self.b, self.pre_a, self.pre_b = ctl, a, b, pre_a, pre_b
        self.post_a, self.post_b, self.ver, self.valid = post_a, post_b, ver, True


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
                 word_size=D_WORD):
        self.omega = frozenset(omega)
        self.hi_word = dict(hi) if isinstance(hi, dict) else {q: 0 for q in hi}
        self.hi = frozenset(self.hi_word)
        self.e_bits = frozenset(e_bits)
        self.require_window, self.max_listed = require_window, max_listed
        self.word_size = word_size

    def run(self, ops) -> ScanResult:
        omega, hi, hi_word, wsize = self.omega, self.hi, self.hi_word, self.word_size
        written = set(self.e_bits)
        tags = {q: (OMEGA, frozenset()) for q in omega}
        tags.update({q: (HI, frozenset((w,))) for q, w in hi_word.items()})
        dirty = set()                    # qubits touched by something other than HMR/R since
        records = {}                     # qubit -> stack of CSWAP records
        ver = {}                         # qubit -> value-change counter (CSWAP control validity)
        stack, scope = [], []            # INFO_TAG mark stack / open PUSH_CONDITION bits
        group = []                       # [(qubit, bit, origin)] S-origin HMRs awaiting fix-up
        need, gbits = set(), frozenset() # outcome bits of the open fix-up not yet read / all
        ev = 0                           # 0 none, 1 in evaluator, 2 window open, 3 evaluator_rev
        marks = dict(ev_enter=0, ev_exit=0, rev_enter=0, rev_exit=0)
        window = False
        viol, count = [], 0
        stats = dict(ops=0, hmr=0, resets=0, conds=0, swaps=0, cswaps=0, cswap_undos=0,
                     s_hmr_ops=0, s_hmr_lineage_only=0, s_hmr_by_block={}, s_hmr_qubits=set(),
                     s_hmr_groups=0, fixups=0, windows_opened=0)
        max_listed = self.max_listed
        allowed = ALLOWED

        def bad(k, msg):
            nonlocal count
            count += 1
            if len(viol) < max_listed:
                viol.append(f"op {k}: {msg}")

        def origin_of(q, tg):
            if tg is not None and tg[1]:
                return tg[1]
            return frozenset((hi_word[q],)) if q in hi else frozenset()

        def drop_records(q):
            for r in records.pop(q, ()):
                r.valid = False

        def bump(q):
            ver[q] = ver.get(q, 0) + 1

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
            common = frozenset.intersection(*(g[2] for g in group)) if group else frozenset()
            if not common:
                bad(k, "fix-up group qubits do not form a single word (no shared S_hi origin)")
                ok = False
            return ok

        for k, op in enumerate(ops):
            stats["ops"] += 1
            name = op.name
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
                if not m:
                    continue
                kind, nm = m.group(1), m.group(2)
                if kind == "enter":
                    if (group or need) and not GF in stack and nm != GF:
                        bad(k, "S-origin HMR not followed by the gf_phase_by_product fix-up")
                        group.clear()
                    if nm == GF and group and GF not in stack:
                        if check_group(k):
                            need, gbits = set(g[1] for g in group), frozenset(g[1] for g in group)
                            stats["s_hmr_groups"] += 1
                        group.clear()
                    stack.append(nm)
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
                        for q, tg in tags.items():
                            if q not in omega and q not in hi:
                                bad(k, f"qubit {q} still holds S provenance {tg[0]} at "
                                       "evaluator_rev (un-zeroed ancilla)")
                        for q in hi:
                            tg = tags.get(q)
                            if tg is not None and tg[0] & OMEGA:
                                bad(k, f"physical S_hi qubit {q} carries Omega provenance at "
                                       "evaluator_rev")
                            tags[q] = (HI, frozenset((hi_word[q],)))
                else:
                    if stack and stack[-1] == nm:
                        stack.pop()
                    else:
                        bad(k, f"unbalanced @exit:{nm} (top of the mark stack is "
                               f"{stack[-1] if stack else None!r})")
                        if nm in stack:             # resync so one slip does not cascade
                            while stack.pop() != nm:
                                pass
                    if nm == GF:
                        stats["fixups"] += 1
                        if GF not in stack:
                            if need:
                                bad(k, f"fix-up block never read outcome bits {sorted(need)}")
                            need, gbits = set(), frozenset()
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
                tg = tags.pop(q, None)
                phys_hi = q in hi
                s_origin = phys_hi or bool(tg and tg[0] & HI)
                if group and not gf_open and not s_origin:
                    bad(k, "S-origin HMR not followed by the gf_phase_by_product fix-up")
                    group.clear()
                dirty.discard(q)
                drop_records(q)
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
            if need and eff:
                if name in PHASE_OPS:
                    need.difference_update(eff)
                elif gbits.intersection(eff):
                    bad(k, f"non-phase {name} conditioned on a fix-up outcome bit "
                           f"{sorted(gbits.intersection(eff))}")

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
                drop_records(q)
                bump(q)
                continue

            dirty.update(qs)
            if name == "CSWAP":
                stats["cswaps"] += 1
                ctl, a, b = qs
                sa, sb = records.get(a), records.get(b)
                r = sa[-1] if sa and sb and sa[-1] is sb[-1] else None
                if (r is not None and r.valid and r.ctl == ctl and {r.a, r.b} == {a, b}
                        and ver.get(ctl, 0) == r.ver
                        and tags.get(r.a) == r.post_a and tags.get(r.b) == r.post_b):
                    sa.pop()
                    sb.pop()
                    stats["cswap_undos"] += 1
                    for q, t in ((r.a, r.pre_a), (r.b, r.pre_b)):
                        if t is not None:
                            tags[q] = t
                        else:
                            tags.pop(q, None)
                else:
                    ta, tb = tags.get(a), tags.get(b)
                    u = _union(ta, tb)
                    for q in (a, b):
                        if u is not None:
                            tags[q] = u
                        else:
                            tags.pop(q, None)
                    rec = _Rec(ctl, a, b, ta, tb, u, u, ver.get(ctl, 0))
                    records.setdefault(a, []).append(rec)
                    records.setdefault(b, []).append(rec)
                bump(a)
                bump(b)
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
                drop_records(a)
                drop_records(b)
            elif name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                written.add(op.bits[0])
            if name in _VALUE_MUTATORS:
                for q in qs:
                    bump(q)
            elif name == "CX":
                bump(qs[1])
            elif name == "CCX":
                bump(qs[2])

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
    return ([tag("enter", GF)] + [op(name, ANC, ANC2, cond=b) for b in bits]
            + [tag("exit", GF)])


def fixed_word(word, bits, read=True):
    """HMR of a whole word + the bilinear fix-up block (reads every outcome bit when ``read``)."""
    return hmr_word(word, bits) + gf(bits if read else ())


def scan(ops, **kw):
    kw.setdefault("word_size", W)
    return scan_gu_opstream(ops, OM, HI_MAP, E, **kw)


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
        self.assertViolation(scan(stream(hmr_word(WA, BA) + [op("CX", ANC, ANC2)])), "fix-up")
        self.assertViolation(scan(stream(hmr_word(WA, BA) + [tag("enter", "other")])), "fix-up")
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
                                          op("CX", ANC2, ANC2)])), "fix-up")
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
        self.assertViolation(scan(kept), "fix-up")

    def test_d_cswap_undo_needs_same_control(self):
        res = scan(stream([op("CSWAP", CTL2, WA[0], ANC), op("CSWAP", CTL, WA[0], ANC),
                           op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        self.assertViolation(res, "fix-up")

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
        self.assertViolation(res, "fix-up")
        # intervening R / dirtied control: no undo either
        res = scan(stream([fwd, op("CX", ANC2, CTL), fwd, op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        self.assertViolation(res, "fix-up")
        res = scan(stream([fwd, op("HMR", CTL, bit=210), fwd, op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 0)
        # the control used only as a CX/CCX *control* does not invalidate the undo
        res = scan(stream([fwd, op("CX", CTL, ANC2), op("CCX", CTL, ANC3, ANC2), fwd,
                           op("HMR", ANC, bit=200)]))
        self.assertEqual(res.stats["cswap_undos"], 1)
        res.assert_clean()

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
        from vqcc.kickmix_file import _parse_kmb, iter_kmb_ops, open_kmb

        dp = DqiParams()
        # dp.decoder is "auto"; decoder_impl is the resolved implementation (the default is gu)
        self.assertEqual(dp.decoder_impl, "gu")
        circuit = build_dqi_circuit(dp)
        regs = circuit.register_data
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
            mapped, handle = open_kmb(path, 1 << 30)       # 1 GiB mmap budget
            try:
                view = _parse_kmb(mapped)
                res = scan_gu_opstream(iter_kmb_ops(view), omega, hi, e_bits,
                                       require_window=True, word_size=D_WORD)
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


if __name__ == "__main__":
    unittest.main()
