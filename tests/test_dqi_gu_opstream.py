"""Invariant-aware operation-stream provenance scan of the active ``gu`` DQI decoder
(``DqiParams(decoder="gu")``, the default).

Plain ``unittest`` on purpose: ``tests/test_dqi_gu6.py`` is pytest-style and skips itself when
pytest is missing, and baseline CI runs ``python -m unittest discover`` without pytest, so this
scan lives in its own module (no ``import pytest`` anywhere).  The scanner
(:class:`GuOpStreamScan` / :func:`scan_gu_opstream`) only reads attributes of the operations
(``name``, ``qubits``, ``bits``, ``condition``, ``info``), so the negative tests feed it small
synthetic op lists and need no kickmix build; only the full-circuit test needs kickmix.

Why the older "HMR never targets a syndrome qubit" rule (``OpStreamProvenance``) cannot be reused
----------------------------------------------------------------------------------------------
The gu decoder deliberately measures (HMR) words that sit on the physical S_hi qubits S[35..69]:

* ``vqcc/dqi_gu_circuit.py`` step 4: the evaluator computes S := (sigma^ * S) mod z^70 in place,
  leaving Omega^ in S[0..34] and **S[35..69] = 0 on every correctly decoded shot**.
* Steps 5-7 then reuse those qubits as Euclid ring 1 = S[35..53], ring 2 = S[54..69] + X_0..2
  (``hi = S[t:n] + X``), and finalize keeps B / c / A in them.  The ring words are erased by
  measurement-based uncomputation (MBU): ``EuclidGates._mbu`` (``g(0) == M f0``, ``alpha ==
  f0 vf0``, ``alpha == g0 vg0``), the ``mbu`` of ``finalize_apply`` (``vg_i == lam E_i``,
  ``vf_e == c B_e``) are HMR of a word that equals a *bilinear product* of other live words,
  followed immediately by ``gf2_phase_by_product(x, y, mask=bits)``, the Clifford phase fix-up
  conditioned on the 12 HMR outcome bits (``@enter:gf_phase_by_product`` block).
* ``free_zero_words`` (``GuChain``: X / eustack / delta in ``euclid_free``, Y in
  ``finalize_rev``) and ``sf_free_zero`` HMR *without* a fix-up: they are only sound for words
  that are exactly |0> on every correctly decoded shot.

The refined invariant implemented here
--------------------------------------
Every qubit carries a provenance mask: bit 1 = "holds S[0..34] (Omega) data", bit 2 = "holds
S[35..69] (S_hi) lineage".  Initially a physical S qubit of word i < 35 has bit 1, i >= 35 has
bit 2.  Provenance moves only through SWAP (exchange) and CSWAP (conservative union into both
targets, undone exactly when the identical pair is swapped again while it is still the
most recent controlled swap of both qubits, i.e. the reverse Euclid round); an HMR or R leaves
the qubit clean.  Rules:

1. HMR on a qubit that is physically in S[0..34] or carries Omega lineage: forbidden always.
2. HMR on a qubit that is physically in S[35..69] or carries S_hi lineage is allowed only when
   (a) inside the window after ``@exit:evaluator`` (S_hi proven zeroed by the evaluator, the
   ring words are scratch) and before ``@enter:evaluator_rev`` (which restores S_hi), and
   (b) the 12 outcome bits are read by the fix-up block: the HMR group is immediately followed
   by ``@enter:gf_phase_by_product`` and, before its ``@exit``, every outcome bit has been used
   as a condition.  Soundness argument: inside the window the word equals a bilinear product of
   words that stay live, so the HMR outcome's phase kickback is exactly corrected by the CZ
   fix-up; without the fix-up (or outside the window, where the qubit still holds syndrome
   data) the outcome would leave a random phase on the syndrome.
3. R on a qubit that is a physical S qubit, carries any S provenance, or whose last operation
   was not HMR/R (never used counts as clean): forbidden.
4. HMR on a clean-provenance ancilla needs no fix-up here (``free_zero_words``: zero by the
   circuit's own invariant, which this stream scan does not try to prove); an ancilla that
   received S content by SWAP/CSWAP and still holds it is subject to rules 1-2 instead.
5. At ``@enter:evaluator_rev`` and at the end of the stream no non-S qubit may still carry S
   provenance (an un-zeroed ancilla holding S data); S_hi provenance is re-established on the
   physical S_hi qubits when evaluator_rev restores them.
6. Every classical condition reads an E bit or a bit written earlier by HMR / BIT_*.
7. Only the ALLOWED op set occurs.

What this does not prove: that the S_hi words are actually zero or that the bilinear identity
holds (those are simulation-checked elsewhere); it checks that every measurement of S-origin
content happens only where, and with the correction, that argument requires.  Assumption on the
kmb layout: CSWAP stores the control first, then the two swapped qubits.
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

OMEGA, HI = 1, 2                 # provenance mask bits
GF = "gf_phase_by_product"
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


class GuOpStreamScan:
    """Streaming scanner; ``run(ops)`` returns a :class:`ScanResult` (see the module docstring)."""

    def __init__(self, omega, hi, e_bits, require_window=False, max_listed=50):
        self.omega, self.hi = frozenset(omega), frozenset(hi)
        self.e_bits = frozenset(e_bits)
        self.require_window, self.max_listed = require_window, max_listed

    def run(self, ops) -> ScanResult:
        omega, hi = self.omega, self.hi
        written = set(self.e_bits)
        tags = {q: OMEGA for q in omega}
        tags.update({q: HI for q in hi})
        dirty = set()                    # qubits touched by something other than HMR/R since
        records = {}                     # qubit -> stack of CSWAP records (a, b, tag_a, tag_b)
        stack, pending = [], set()
        gf_depth = 0
        window = saw_open = saw_close = False
        viol, count = [], 0
        stats = dict(ops=0, hmr=0, resets=0, conds=0, swaps=0, cswaps=0, cswap_undos=0,
                     s_hmr_ops=0, s_hmr_lineage_only=0, s_hmr_by_block={}, s_hmr_qubits=set(),
                     fixups=0, windows_opened=0)
        max_listed = self.max_listed
        allowed = ALLOWED

        def bad(k, msg):
            nonlocal count
            count += 1
            if len(viol) < max_listed:
                viol.append(f"op {k}: {msg}")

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
                elif gf_depth:
                    pending.discard(cond)

            if name == "INFO_TAG":
                info = op.info
                if isinstance(info, (bytes, bytearray)):
                    info = bytes(info).decode("utf-8", "replace")
                m = _TAG.match((info or "").strip())
                if not m:
                    continue
                kind, nm = m.group(1), m.group(2)
                if kind == "enter":
                    if pending and not gf_depth and nm != GF:
                        bad(k, "S-origin HMR not followed by the gf_phase_by_product fix-up")
                        pending.clear()
                    stack.append(nm)
                    gf_depth = stack.count(GF)
                    if nm == "evaluator_rev":
                        saw_close = True
                        window = False
                        for q, mk in tags.items():
                            if q not in omega and q not in hi:
                                bad(k, f"qubit {q} still holds S provenance {mk} at "
                                       "evaluator_rev (un-zeroed ancilla)")
                        for q in hi:
                            tags[q] = HI
                else:
                    for i in range(len(stack) - 1, -1, -1):
                        if stack[i] == nm:
                            del stack[i:]
                            break
                    gf_depth = stack.count(GF)
                    if nm == GF:
                        stats["fixups"] += 1
                        if pending and not gf_depth:
                            bad(k, f"fix-up block never read outcome bits {sorted(pending)}")
                            pending.clear()
                    elif nm == "evaluator":
                        window = saw_open = True
                        stats["windows_opened"] += 1
                continue

            qs = op.qubits
            if name == "HMR":
                stats["hmr"] += 1
                q, bit = qs[0], op.bits[0]
                mk = tags.pop(q, 0)
                phys_hi = q in hi
                s_origin = phys_hi or bool(mk & HI)
                if pending and not gf_depth and not s_origin:
                    bad(k, "S-origin HMR not followed by the gf_phase_by_product fix-up")
                    pending.clear()
                dirty.discard(q)
                written.add(bit)
                if q in omega or mk & OMEGA:
                    bad(k, f"HMR on qubit {q} holding S[0..34] (Omega) content")
                elif s_origin:
                    if not window:
                        bad(k, f"HMR on S_hi content (qubit {q}) outside the evaluator window")
                    else:
                        pending.add(bit)
                        stats["s_hmr_ops"] += 1
                        if phys_hi:                  # physical S_hi qubits (the measured 1056)
                            stats["s_hmr_qubits"].add(q)
                            blk = next((_BLOCK_NUM.sub("", n) for n in stack
                                        if n.startswith(("eu_", "finalize"))), "?")
                            stats["s_hmr_by_block"][blk] = stats["s_hmr_by_block"].get(blk, 0) + 1
                        else:
                            stats["s_hmr_lineage_only"] += 1
                continue

            if pending and not gf_depth:
                bad(k, f"{name} between an S-origin HMR and its gf_phase_by_product fix-up")
                pending.clear()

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
                continue

            dirty.update(qs)
            if name == "SWAP":
                stats["swaps"] += 1
                a, b = qs
                ta, tb = tags.pop(a, 0), tags.pop(b, 0)
                if tb:
                    tags[a] = tb
                if ta:
                    tags[b] = ta
            elif name == "CSWAP":
                stats["cswaps"] += 1
                _, a, b = qs
                sa, sb = records.get(a), records.get(b)
                if sa and sb and sa[-1] is sb[-1]:
                    ra, rb, ta, tb = sa.pop()
                    sb.pop()
                    stats["cswap_undos"] += 1
                    for q, t in ((ra, ta), (rb, tb)):
                        if t:
                            tags[q] = t
                        else:
                            tags.pop(q, None)
                else:
                    ta, tb = tags.get(a, 0), tags.get(b, 0)
                    rec = (a, b, ta, tb)
                    records.setdefault(a, []).append(rec)
                    records.setdefault(b, []).append(rec)
                    if ta | tb:
                        tags[a] = tags[b] = ta | tb
            elif name in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
                written.add(op.bits[0])

        if pending:
            bad(-1, f"stream ended with unfixed S-origin HMR bits {sorted(pending)}")
        for q, mk in tags.items():
            if q not in omega and q not in hi:
                bad(-1, f"qubit {q} still holds S provenance {mk} at the end (un-zeroed ancilla)")
        if self.require_window and not (saw_open and saw_close):
            bad(-1, "evaluator / evaluator_rev block marks not seen")
        return ScanResult(viol, count, stats)


def scan_gu_opstream(ops, omega, hi, e_bits, **kw) -> ScanResult:
    return GuOpStreamScan(omega, hi, e_bits, **kw).run(ops)


# ---------------------------------------------------------------- synthetic op helpers

_Op = namedtuple("_Op", "name qubits bits condition info")


def op(name, *qubits, bit=None, cond=None):
    return _Op(name, tuple(qubits), () if bit is None else (bit,), cond, None)


def tag(kind, name):
    return _Op("INFO_TAG", (), (), None, f"@{kind}:{name}".encode())


OM, HQ = (0, 1), (2, 3)          # synthetic S[0..34] qubits / S_hi qubits
ANC, ANC2 = 10, 11
E = (100, 101)


def stream(body, window=True):
    pre = [tag("enter", "evaluator"), tag("exit", "evaluator")] if window else []
    post = [tag("enter", "evaluator_rev"), tag("exit", "evaluator_rev")] if window else []
    return pre + body + post


def fixed_hmr(q, bit, read=True):
    """HMR + the bilinear fix-up block (reads the outcome bit when ``read``)."""
    return [op("HMR", q, bit=bit), tag("enter", GF),
            op("CZ", ANC, ANC2, cond=bit if read else None), tag("exit", GF)]


def scan(ops, **kw):
    return scan_gu_opstream(ops, OM, HQ, E, **kw)


class GuOpStreamScannerSynthetic(unittest.TestCase):
    def assertViolation(self, res, text):
        self.assertFalse(res.ok, "scanner accepted a bad stream")
        self.assertTrue(any(text in v for v in res.violations), (text, res.violations))

    def test_allowed_case_passes(self):
        """(f) S_hi HMR inside the window + phase fix-up; uncorrected ancilla HMR; R on a clean
        ancilla; a swap-in / swap-out round trip of S content through an ancilla."""
        body = (fixed_hmr(HQ[0], 200)
                + [op("CX", ANC, ANC2, cond=200), op("HMR", ANC2, bit=201), op("R", ANC2)]
                + [op("SWAP", HQ[1], ANC), op("SWAP", HQ[1], ANC)]
                + fixed_hmr(HQ[1], 202))
        res = scan(stream(body), require_window=True)
        res.assert_clean()
        self.assertEqual(res.stats["s_hmr_ops"], 2)
        self.assertEqual(res.stats["fixups"], 2)

    def test_a_hmr_on_omega(self):
        res = scan(stream(fixed_hmr(OM[0], 200)))
        self.assertViolation(res, "Omega")

    def test_b_hmr_s_hi_outside_window(self):
        self.assertViolation(scan(fixed_hmr(HQ[0], 200) + stream([])), "outside the evaluator window")
        late = stream([]) + fixed_hmr(HQ[0], 200)          # after evaluator_rev
        self.assertViolation(scan(late), "outside the evaluator window")

    def test_c_hmr_without_fixup(self):
        self.assertViolation(scan(stream([op("HMR", HQ[0], bit=200), op("CX", ANC, ANC2)])),
                             "fix-up")
        self.assertViolation(scan(stream([op("HMR", HQ[0], bit=200)] + [tag("enter", "other")])),
                             "fix-up")
        # the fix-up block exists but never reads the outcome bit
        self.assertViolation(scan(stream(fixed_hmr(HQ[0], 200, read=False))), "never read")
        # the stream ends right after the HMR
        self.assertViolation(scan([tag("enter", "evaluator"), tag("exit", "evaluator"),
                                   op("HMR", HQ[0], bit=200)]), "unfixed")

    def test_d_dirty_register_reuse(self):
        # ancilla receives S_hi data, then is HMR'd uncorrected outside the window
        res = scan([op("SWAP", HQ[0], ANC), op("HMR", ANC, bit=200)])
        self.assertViolation(res, "outside the evaluator window")
        # ... or inside the window without a fix-up
        self.assertViolation(scan(stream([op("SWAP", HQ[0], ANC), op("HMR", ANC, bit=200),
                                          op("CX", ANC2, ANC2)])), "fix-up")
        # ... via a controlled swap (conservative union into both targets)
        self.assertViolation(scan([op("CSWAP", ANC2, HQ[0], ANC), op("HMR", ANC, bit=200)]),
                             "outside the evaluator window")
        # R on S-origin content / on an S qubit / on a dirty qubit
        self.assertViolation(scan(stream([op("SWAP", HQ[0], ANC), op("R", ANC)])), "S-origin")
        self.assertViolation(scan(stream([op("R", HQ[0]) ])), "R on S qubit")
        self.assertViolation(scan([op("CX", ANC, ANC2), op("R", ANC)]), "dirty")
        # an ancilla still holding S_hi data when evaluator_rev starts / at the end
        self.assertViolation(scan(stream([op("SWAP", HQ[0], ANC)])), "un-zeroed ancilla")
        self.assertViolation(scan([op("SWAP", HQ[0], ANC)]), "un-zeroed ancilla")

    def test_d_cswap_undo_is_precise(self):
        """A reverse round (same pair swapped again) restores the ancilla to clean, so a later
        uncorrected ancilla HMR (free_zero_words on X) is accepted; without the undo it is not."""
        fwd = [op("CSWAP", ANC2, HQ[0], ANC)]
        undone = stream(fwd + fwd + [op("CX", ANC2, ANC), op("HMR", ANC, bit=200)])
        scan(undone, require_window=True).assert_clean()
        kept = stream(fwd + [op("HMR", ANC, bit=200)])
        self.assertViolation(scan(kept), "fix-up")

    def test_e_unwritten_condition(self):
        self.assertViolation(scan(stream([op("CZ", ANC, ANC2, cond=999)])), "unwritten bit")

    def test_other_hazards(self):
        self.assertViolation(scan([op("MYSTERY", ANC)]), "unexpected op")
        self.assertViolation(scan([tag("enter", "evaluator")], require_window=True), "not seen")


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
        word_of = {q.id: i for i in range(70) for q in regs[f"S{i}"]}
        omega = {q for q, i in word_of.items() if i < 35}
        hi = {q for q, i in word_of.items() if i >= 35}
        e_bits = {b.id for j in range(4095) for b in regs[f"E{j}"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.kmb")
            circuit.to_file(path, format="kmb")
            mapped, handle = open_kmb(path, 1 << 30)
            try:
                view = _parse_kmb(mapped)
                res = scan_gu_opstream(iter_kmb_ops(view), omega, hi, e_bits, require_window=True)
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
        # 34, finalize_rev 19), each group of 12 followed by a fix-up block
        words = {word_of[q] for q in st["s_hmr_qubits"]}
        self.assertEqual(words, set(range(35, 54)) | set(range(55, 70)))
        self.assertEqual(st["s_hmr_ops"] - st["s_hmr_lineage_only"], 1056)
        self.assertEqual(st["s_hmr_by_block"],
                         {"eu_fwd": 35 * 12, "finalize": 34 * 12, "finalize_rev": 19 * 12})
        self.assertGreaterEqual(st["fixups"], 88)
        self.assertGreater(st["cswap_undos"], 0)


if __name__ == "__main__":
    unittest.main()
