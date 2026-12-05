"""Emit a ``vqcc.dqi_pmjb_model.Prog`` op list as a kickmix circuit (dqi round 5).

One op = one primitive of ``vqcc.dqi_circuit._Builder``:

* ``xm`` target ^= a*b: mul42; controlled: fresh product, controlled CNOT copy, MBU delete.
* ``mk`` / ``dl``: fresh product / its measurement-based deletion (HMR + phase fix-up).
* ``iv`` / ``id``: streamed in-place inverse (masked by the control literal), CNOT-copied into
  the target, deleted at once (the copy is erased by the same sequence: ``id``).
* ``zt`` / ``zd``: zero-test tree, CNOT the flag into the bit, delete the tree.
* ``ab`` / ``ad``: AND bit by ``init_and`` / ``del_and`` (chains for > 2 literals).
* ``xb``: bit ^= AND(literals) with a Toffoli.  ``cx`` / ``sw``: CNOT / swap of words,
  controlled ones with Toffolis / Fredkins; an uncontrolled word swap is a relabel.

Physical validity: the only measurements are those of measurement-based uncomputation
(HMR of a register whose value is a known function of live registers, with the phase
fix-up), and no classical control depends on any measurement outcome other than through
those fix-ups.  No syndrome-dependent data is measured in the Z basis.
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
        for op in (prog.ops if ops is None else ops):
            k = op[0]
            if k == "st":
                B.stage("pmjb:" + op[1])
            elif k == "al":
                R[op[1]] = B.alloc(1 if prog.sizes.get(op[1], 12) == 1 else d)
            elif k == "fr":
                b.free(R.pop(op[1]))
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
                    R[x], R[y] = R[y], R[x]
                else:
                    c, done = self._ctrl_open(ctrl)
                    for i in range(d):
                        b.cswap(c, R[x][i], R[y][i])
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
            elif k == "or":
                raise NotImplementedError("oracle ops cannot be emitted")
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
