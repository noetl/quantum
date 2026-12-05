"""Emit a ``vqcc.dqi_pmjb_model.Prog`` op list as a kickmix circuit (dqi round 5).

One op = one primitive of ``vqcc.dqi_circuit._Builder``:

* ``xm`` target ^= a*b: mul42; controlled: fresh product, controlled CNOT copy, MBU delete.
* ``mk`` / ``dl``: fresh product / its measurement-based deletion (HMR + phase fix-up).
* ``iv`` / ``id``: streamed in-place inverse (masked by the control literal), CNOT-copied into
  the target, deleted at once (the copy is erased by the same sequence: ``id``).
* ``zt`` / ``zd``: zero-test tree, CNOT the flag into the bit, delete the tree.
* ``ab`` / ``ad``: AND bit by ``init_and`` / ``del_and`` (chains for > 2 literals).
* ``xb``: bit ^= AND(literals) with a Toffoli; ``xw``: the same into bit 0 of a word (word ^= 1).  ``cx`` / ``sw``: CNOT / swap of words,
  controlled ones with Toffolis / Fredkins; an uncontrolled word swap is 3 CNOTs per bit.

Physical validity: the only measurements are X-basis HMRs of measurement-based uncomputation
(a register whose value is a known function of live registers, with the phase fix-up) and
the HMR of every released scratch register, which is |0> on every model-clean row (no
fix-up; the model executor checks each release).  On a model-dirty row (an approximation
failure) the released register is nonzero; its fix-up-free HMR then randomises the phase, and
the mirrored half does not restore the syndrome / ancilla registers: a value error, which
the verifier counts as such, never as a phase error (tests/test_dqi_pmjb.py: every dirty shot,
several HMR seeds).  Every reset
follows an HMR.  Classical control reads only the E_j input bits and HMR outcomes (phase
fix-ups).  No syndrome-dependent data is measured in the Z basis to branch on it.
"""

from __future__ import annotations

import kickmix as km


class Emitter:
    def __init__(self, B, regs: dict):
        """B: a ``vqcc.dqi_circuit._Builder``; regs: name -> qubit array (the tape words)."""

        self.B = B
        self.b = B.b
        self.R = dict(regs)

    # -- literals -----------------------------------------------------------------------
    def _lits(self, lits):
        qs, neg = [], []
        for l in lits:
            if l[0] == "!":
                q = self.R[l[1:]][0]
                neg.append(q)
            else:
                q = self.R[l][0]
            qs.append(q)
        return qs, neg

    def _ctrl_open(self, lits):
        """-> (single control qubit, cleanup)."""
        b = self.b
        qs, neg = self._lits(lits)
        for q in neg:
            b.x(q)
        if len(qs) == 1:
            def done():
                for q in neg:
                    b.x(q)
            return qs[0], done
        chain = []
        cur = qs[0]
        for q in qs[1:]:
            t = self.B.alloc(1)
            b.init_and(cur, q, t[0])
            chain.append((cur, q, t))
            cur = t[0]

        def done():
            for c0, c1, t in reversed(chain):
                b.del_and(c0, c1, t[0])
                b.free(t)
            for q in neg:
                b.x(q)
        return cur, done

    # -- ops -------------------------------------------------------------------------------
    def run(self, prog, ops=None):
        B, b, R = self.B, self.b, self.R
        d = B.p.degree
        rev = getattr(prog, "rev", 5)
        for op in (prog.ops if ops is None else ops):
            k = op[0]
            if k == "st":
                B.stage("pmjb:" + op[1])
            elif k == "al":
                R[op[1]] = B.alloc(1 if prog.sizes.get(op[1], 12) == 1 else d)
            elif k == "fr":
                # the register is |0> on every model-clean row (the model checks every free);
                # HMR it before release: on |0> the outcome has no effect (no fix-up).  On a
                # dirty row (approximation failure) it is nonzero: the HMR randomises the phase
                # of a shot that is a value error anyway
                qs = R.pop(op[1])
                bits = b.alloc_bits(len(qs))
                b.hmr(qs, bits)
                b.free(bits)
                b.free(qs)
            elif k == "xm":
                _, t, x, y, ctrl = op
                if not ctrl:
                    B.mul(R[x], R[y], R[t])
                else:
                    tmp = B.alloc(d)
                    B.mul(R[x], R[y], tmp)
                    c, done = self._ctrl_open(ctrl)
                    for i in range(d):
                        b.ccx(c, tmp[i], R[t][i])
                    done()
                    B.mbu_sum(tmp, [(R[x], R[y])])
                    b.free(tmp)
            elif k == "xq":
                # round 6: controlled product without a held product (ixor_cmul63)
                from vqcc.gf4096_mul import ixor_cmul63
                _, t, x, y, ctrl = op
                c, done = self._ctrl_open(ctrl)
                ixor_cmul63(b, c, R[x], R[y], R[t], field=B.field)
                done()
            elif k == "mk":
                _, t, x, y = op
                B.mul(R[x], R[y], R[t])
            elif k == "dl":
                _, t, x, y = op
                B.mbu_sum(R[t], [(R[x], R[y])])
            elif k == "cx":
                _, t, a, ctrl = op
                if not ctrl:
                    b.cx(R[a], R[t])
                else:
                    c, done = self._ctrl_open(ctrl)
                    for i in range(d):
                        b.ccx(c, R[a][i], R[t][i])
                    done()
            elif k == "sw":
                _, x, y, ctrl = op
                if not ctrl:
                    # physical swap (3 CNOTs per bit, no Toffoli): every name keeps its qubits,
                    # so the syndrome registers stay the S registers and freed scratch is scratch
                    for i in range(d):
                        b.cx(R[x][i], R[y][i])
                        b.cx(R[y][i], R[x][i])
                        b.cx(R[x][i], R[y][i])
                else:
                    c, done = self._ctrl_open(ctrl)
                    for i in range(d):
                        b.cswap(c, R[x][i], R[y][i])
                    done()
            elif k in ("iv", "id", "ix") and rev == 6:
                # round 6: t ^= 1/a with the output node streamed straight into t (and the
                # lean schedule where the op is flagged "lean"); same values
                from vqcc.gf4096_inverse import xor_gf_inverse
                t, a, ctrl = op[1], op[2], op[3]
                lean = len(op) > 4 and op[4] == "lean"
                c, done = self._ctrl_open(ctrl) if ctrl else (None, None)
                xor_gf_inverse(b, R[a], R[t], B.field, mask=c, lean=lean)
                if done:
                    done()
            elif k in ("iv", "id", "ix"):
                _, t, a, ctrl = op
                if ctrl:
                    c, done = self._ctrl_open(ctrl)
                    y, tok = B.inv.init(R[a], in_place=True, mask=c)
                else:
                    done = None
                    y, tok = B.inv.init(R[a], in_place=True)
                b.cx(y, R[t])
                B.inv.delete(R[a], tok)
                if done:
                    done()
            elif k in ("zt", "zd"):
                _, bit, a = op
                f, tree = B.zero_test_compute(R[a])
                b.cx(f, R[bit][0])
                B.zero_test_delete(R[a], tree)
            elif k in ("ab", "ad"):
                _, bit, lits = op
                self._and(R[bit][0], lits, k == "ab")
            elif k == "wb":
                _, bit, w = op
                b.cx(R[w][0], R[bit][0])
            elif k == "xb":
                _, bit, lits = op
                if len(lits) == 1:
                    qs, neg = self._lits(lits)
                    for q in neg:
                        b.x(q)
                    b.cx(qs[0], R[bit][0])
                    for q in neg:
                        b.x(q)
                else:
                    c, done = self._ctrl_open(lits[:-1])
                    qs, neg = self._lits(lits[-1:])
                    for q in neg:
                        b.x(q)
                    b.ccx(c, qs[0], R[bit][0])
                    for q in neg:
                        b.x(q)
                    done()
            elif k == "xw":
                _, w, lits = op
                tq = R[w][0]               # the constant 1 is bit 0 (polynomial basis)
                if not lits:
                    b.x(tq)
                elif len(lits) == 1:
                    qs, neg = self._lits(lits)
                    for q in neg:
                        b.x(q)
                    b.cx(qs[0], tq)
                    for q in neg:
                        b.x(q)
                else:
                    c, done = self._ctrl_open(lits[:-1])
                    qs, neg = self._lits(lits[-1:])
                    for q in neg:
                        b.x(q)
                    b.ccx(c, qs[0], tq)
                    for q in neg:
                        b.x(q)
                    done()
            else:
                raise ValueError(op)

    def _and(self, bit, lits, compute):
        b = self.b
        if len(lits) == 1:
            qs, neg = self._lits(lits)
            for q in neg:
                b.x(q)
            b.cx(qs[0], bit)
            for q in neg:
                b.x(q)
            return
        c, done = self._ctrl_open(lits[:-1])
        qs, neg = self._lits(lits[-1:])
        for q in neg:
            b.x(q)
        if compute:
            b.init_and(c, qs[0], bit)
        else:
            b.del_and(c, qs[0], bit)
        for q in neg:
            b.x(q)
        done()


def pmjb_programs(p, gf):
    """(J stage, continuants, Lambda names, Omega names) op programs of ``DqiParams`` p:
    ``pmjb_m``, ``pmjb_rev`` and the ``pmjb_qcap`` rewrite (``lower_peaks``)."""

    from vqcc.dqi_pmjb_model import build_continuants2, build_j_stage, lower_peaks

    PJ, _ = build_j_stage(gf, p.n, p.pmjb_m, rev=p.pmjb_rev)
    PC, lam_n, om_n, _ = build_continuants2(p.n, rev=p.pmjb_rev)
    if p.pmjb_qcap is not None:
        lower_peaks([PJ, PC], p.pmjb_qcap)
    return PJ, PC, lam_n, om_n


def build_pmjb(B):
    """Decoder "pmjb" on a ``_Builder``: J stage (block-Moebius, m = B.p.pmjb_m) forward on the
    syndrome tape, in-place continuants -> (Lambda, Omega), the unchanged Chien scan, then both
    programs reversed.  Returns the finished circuit."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_pmj_model import GF
    from vqcc.dqi_pmjb_model import reverse_ops, tape

    p, b = B.p, B.b
    if (p.n, p.degree) != (70, 12):
        raise ValueError("decoder='pmjb' is built for n=70, degree=12")
    gf = GF(Field(Params()))
    PJ, PC, lam_n, om_n = pmjb_programs(p, gf)
    em = Emitter(B, {tape(i): B.S[i] for i in range(p.n)})
    with b.mark("j_forward"):
        em.run(PJ)
    if B.stage("j_forward"):
        return b.finish_circuit()
    with b.mark("continuants"):
        em.run(PC)
    if B.stage("continuants"):
        return b.finish_circuit()
    lam = [em.R[x] for x in lam_n]
    om = [em.R[x] for x in om_n]
    for j in range(p.m):
        with b.mark("chien"):
            B.chien_position(j, lam, om)
    if B.stage("chien"):
        return b.finish_circuit()
    with b.mark("continuants_rev"):
        em.run(PC, reverse_ops(PC.ops))
    if B.stage("continuants_rev"):
        return b.finish_circuit()
    with b.mark("j_reverse"):
        em.run(PJ, reverse_ops(PJ.ops))
    # the relabels (uncontrolled word swaps) are undone exactly by the reversed program
    assert all(em.R[tape(i)] is B.S[i] for i in range(p.n))
    B.stage("final")
    return b.finish_circuit()
