"""Block-Moebius PMJ ("pmjb") J stage for dqi round 5: a static reversible op program.

The J-tape of ``vqcc/dqi_pmj_model.py`` (per-level in-place series inversion, ~N^2/2
products per level, ~1.32M T per direction) is produced here m levels at a time with ONE
long series inversion per chunk.  Everything is a static program (shot independent) of
reversible ops on named registers, so the same op list is

* run on a numpy batch of shots (``Exec``): exact word-level model, MBU legality and
  zero-at-free checks per shot (a violation marks the shot dirty = failed);
* counted (``cost``): exact Toffoli per stage and peak live qubits;
* (later) emitted as a circuit.

The reverse pass is the op list reversed with compute/delete roles swapped; it is the exact
inverse on every input tape, valid or not (all ops are XOR-type or swaps whose controls
and operands are not their target).

Series view (z-domain): the stored active series at even position b is T(z) = sum W[b+i] z^i.
A block with o leading zero markers (o = 0 regular, 1 gap) maps
T = z^o c^2 / (Qrev(z) + z^(o+2) T_next), i.e. T = M(T_next) with
M = [[0, z^o c^2], [z^(o+2), Qrev]], det M = c^2 z^(2o+2).  A chunk of blocks covering L words
gives P = prod M = [[P1, P2], [P3, P4]] with T_b = P(T_e), det = Delta = prod c^2 z^L and

    T_e = z^-s (V + R) / C,   C = P3 / (z^s P3_s) (C_0 = 1),   V = P4 / P3_s,
    R = D0^2 / Y,  Y = (P3 T_b) / (P3_s z^(L-s))  (D0 = Y_0),

using lambda = Delta_lead / P4(0)^2 = 1 (every M has Qrev(0) = c).  P1 never reaches the
targets (deg P1 <= L - 3), so Y is read off the dn pass ``slot_t ^= sum_k C_k slot_(t-k)``.

Chunk at static base b (relative indices, n_b = n - b words), K = 2m + 2:
 1. X ^= T[0..K); per-level J of levels 0..m-1 on X (window J: exact prefix of the full J).
 2. Decisions from X: type a (gap block at level m-1 straddles the edge: L = 2m+2, s = 3,
    o = 1), type b (gap block ends at 2m, level m regular: grow by it, L = 2m+2, s = 2,
    o = 2), normal (L = 2m, s = 2, o = 0); terminated (a null level, or type b with a null
    level m): C = P4_r / P4_r(0) of the r real levels, V = 0 -- the dn pass then zeroes the
    right part exactly (P4_r T_b = P2_r is a polynomial of degree < 2m - 2).
 3. C, V (cv transform of X; see ``CV_NOTE``).
 4. dn pass (descending t >= 2m-2; t = 2m-2, 2m-1 into fresh D0, D1, the rest in place).
 5. Ser = [D0, D1, T[2m..]] rotated left by o (the o leading zeros are parked at the end
    and frozen), in-place inversion Ser -> Ser_0^2 / Ser, Ser ^= V, Ser /= C (ascending),
    rotate back: D0, D1 are 0 (freed) and T[L..] = T_e.
 6. X's last two words: non-grown: X ^= T (they equal T_e[0..1]); grown: swap into the
    zeroed T[2m], T[2m+1].  Swap X[0..2m) <-> T[0..2m): T holds the J'd left block, X the
    raw words; per-level window J on X; X ^= T -> 0.
 7. Grown: rotate T[2m..n) left by 2 (the two J'd words parked at the tape end, frozen for
    the later chunks: growth is capped at one per shot; a second one is a counted failure).
The tail [b_last, n) is a per-level window J (frozen-aware), then growth is un-rotated.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from vqcc.dqi_pmj_model import GF

CV_NOTE = ("cv transform (blocks in X -> C, V and back) is modelled out of place with an "
           "estimated in-place cost: Q counted as X's 2m+2 words, T from cv_cost()")

# ------------------------------------------------------------------------------------------
# program


class Prog:
    """Static op list.  Literals in ``ctrl``: bit name, '!name' for its complement."""

    def __init__(self):
        self.ops: list = []
        self.sizes: dict = {}
        self.oracles: dict = {}
        self._n = 0

    def fresh(self, stem):
        self._n += 1
        return f"{stem}#{self._n}"

    def stage(self, name):
        self.ops.append(("st", name))

    def alloc(self, r, size=12, q=True):
        self.sizes[r] = size if q else 0
        self.ops.append(("al", r))

    def free(self, r):
        self.ops.append(("fr", r))

    def xm(self, t, a, b, ctrl=()):
        assert t != a and t != b
        self.ops.append(("xm", t, a, b, tuple(ctrl)))

    def mk(self, t, a, b):
        self.ops.append(("mk", t, a, b))

    def dl(self, t, a, b):
        self.ops.append(("dl", t, a, b))

    def cx(self, t, a, ctrl=()):
        assert t != a
        self.ops.append(("cx", t, a, tuple(ctrl)))

    def sw(self, a, b, ctrl=()):
        self.ops.append(("sw", a, b, tuple(ctrl)))

    def iv(self, t, a, ctrl=()):
        self.ops.append(("iv", t, a, tuple(ctrl)))

    def ix(self, t, a, ctrl=()):
        """t ^= 1/a (masked), self-inverse: an erasure or restoration, no zero check."""
        self.ops.append(("ix", t, a, tuple(ctrl)))

    def idl(self, t, a, ctrl=()):
        self.ops.append(("id", t, a, tuple(ctrl)))

    def zt(self, bit, a):
        self.ops.append(("zt", bit, a))

    def zd(self, bit, a):
        self.ops.append(("zd", bit, a))

    def ab(self, bit, lits):
        self.ops.append(("ab", bit, tuple(lits)))

    def ad(self, bit, lits):
        self.ops.append(("ad", bit, tuple(lits)))

    def xw(self, word, lits):
        """word ^= 1 (bit 0) if AND(lits): CNOT/Toffoli into one qubit."""
        self.ops.append(("xw", word, tuple(lits)))

    def xb(self, bit, lits):
        """bit ^= AND(lits), self-inverse (accumulation, no delete check)."""
        self.ops.append(("xb", bit, tuple(lits)))

    def oracle(self, key, fwd, rev, t_cost, role):
        self.oracles[key] = (fwd, rev, t_cost)
        self.ops.append(("or", key, role))

    # bit helpers
    def new_and(self, stem, lits):
        b = self.fresh(stem)
        self.alloc(b, 1)
        self.ab(b, lits)
        return b, tuple(lits)

    def del_and(self, b, lits):
        self.ad(b, lits)
        self.free(b)


INV = {"mk": "dl", "dl": "mk", "iv": "id", "id": "iv", "zt": "zd", "zd": "zt", "ab": "ad",
       "ad": "ab", "al": "fr", "fr": "al"}


def reverse_ops(ops):
    out = []
    for op in reversed(ops):
        k = op[0]
        if k in INV:
            op = (INV[k],) + op[1:]
        elif k == "or":
            op = ("or", op[1], "rev" if op[2] == "fwd" else "fwd")
        out.append(op)
    return out


# ------------------------------------------------------------------------------------------
# executor


class Exec:
    def __init__(self, gf: GF, B: int):
        self.gf = gf
        self.B = B
        self.R: dict = {}
        self.dirty = np.zeros(B, dtype=bool)
        self.stash: dict = {}

    def word(self, r, val=None):
        self.R[r] = np.zeros(self.B, dtype=np.int64) if val is None else np.asarray(val, np.int64).copy()

    def mask(self, ctrl):
        m = None
        for c in ctrl:
            v = ~self.R[c[1:]] if c[0] == "!" else self.R[c]
            m = v if m is None else (m & v)
        return m

    def _chk0(self, r):
        v = self.R[r]
        self.dirty |= (v != 0)
        v[...] = 0

    def run(self, prog: Prog, ops=None):
        gf = self.gf
        R = self.R
        for op in (prog.ops if ops is None else ops):
            k = op[0]
            if k == "st":
                continue
            if k == "al":
                if prog.sizes[op[1]] == 1:
                    R[op[1]] = np.zeros(self.B, dtype=bool)
                else:
                    self.word(op[1])
            elif k == "fr":
                self._chk0(op[1])
                del R[op[1]]
            elif k == "xm":
                _, t, a, b, ctrl = op
                v = gf.mul(R[a], R[b])
                if ctrl:
                    v = np.where(self.mask(ctrl), v, 0)
                R[t] ^= v
            elif k in ("mk", "dl"):
                _, t, a, b = op
                R[t] ^= gf.mul(R[a], R[b])
                if k == "dl":
                    self._chk0(t)
            elif k == "cx":
                _, t, a, ctrl = op
                R[t] ^= R[a] if not ctrl else np.where(self.mask(ctrl), R[a], 0)
            elif k == "sw":
                _, a, b, ctrl = op
                if not ctrl:
                    R[a], R[b] = R[b], R[a]
                else:
                    m = self.mask(ctrl)
                    x, y = R[a], R[b]
                    R[a], R[b] = np.where(m, y, x), np.where(m, x, y)
            elif k in ("iv", "id", "ix"):
                _, t, a, ctrl = op
                v = gf.inv(R[a])
                if ctrl:
                    v = np.where(self.mask(ctrl), v, 0)
                R[t] ^= v
                if k == "id":
                    self._chk0(t)
            elif k in ("zt", "zd"):
                _, b, a = op
                R[b] ^= (R[a] == 0)
                if k == "zd":
                    self.dirty |= R[b]
                    R[b][...] = False
            elif k == "xb":
                _, b, lits = op
                R[b] ^= self.mask(lits)
            elif k == "xw":
                _, w, lits = op
                mk_ = self.mask(lits)
                R[w] ^= 1 if mk_ is None else mk_.astype(np.int64)
            elif k in ("ab", "ad"):
                _, b, lits = op
                R[b] ^= self.mask(lits)
                if k == "ad":
                    self.dirty |= R[b]
                    R[b][...] = False
            elif k == "or":
                fwd, rev, _ = prog.oracles[op[1]]
                (fwd if op[2] == "fwd" else rev)(self)
            else:
                raise ValueError(op)


# ------------------------------------------------------------------------------------------
# cost


@dataclasses.dataclass
class StageCost:
    toffoli: int = 0
    products: int = 0
    ctrl_products: int = 0
    inverses: int = 0
    zero_tests: int = 0
    cswaps: int = 0
    cnots_ctrl: int = 0
    ands: int = 0
    oracle: int = 0


MUL_T, CMUL_T, INV_T, MINV_T, ZT_T, W = 42, 54, 66, 69, 11, 12


def cost(prog: Prog, ops=None, base_q=840):
    """(per-stage StageCost dict, peak qubits, stage at peak).  Inverses: compute 66 (69
    masked) and deletion again 66/69 (copy trick: the 30-qubit workspace is not held).
    Controlled product = fresh product (42) + controlled XOR (12), MBU delete: 54."""

    st = {}
    cur = StageCost()
    st["-"] = cur
    live = base_q
    peak, at = live, "-"
    name = "-"
    for op in (prog.ops if ops is None else ops):
        k = op[0]
        tr = 0
        if k == "st":
            name = op[1]
            cur = st.setdefault(name, StageCost())
            continue
        if k == "al":
            live += prog.sizes[op[1]]
        elif k == "fr":
            live -= prog.sizes[op[1]]
        elif k == "xm":
            if op[4]:
                cur.ctrl_products += 1
                cur.toffoli += CMUL_T + len(op[4]) - 1
                tr = W + 1 + len(op[4]) - 1
            else:
                cur.products += 1
                cur.toffoli += MUL_T
                tr = 1
        elif k == "mk":
            cur.products += 1
            cur.toffoli += MUL_T
            tr = 1
        elif k in ("iv", "id", "ix"):
            cur.inverses += 1
            cur.toffoli += MINV_T if op[3] else INV_T
            tr = 33 + 1 + len(op[3])
        elif k in ("zt", "zd"):        # tree computed, flag copied, tree deleted (both ways)
            cur.zero_tests += 1
            cur.toffoli += ZT_T
            tr = 11
        elif k == "cx" and op[3]:
            cur.cnots_ctrl += 1
            cur.toffoli += W + len(op[3]) - 1
        elif k == "sw" and op[3]:
            cur.cswaps += 1
            cur.toffoli += W + len(op[3]) - 1
            tr = len(op[3]) - 1
        elif k in ("ab", "xb", "xw"):
            n = max(len(op[2]) - 1, 0)
            cur.ands += n
            cur.toffoli += n
        elif k == "ad":                 # chains of > 2 literals are recomputed
            n = max(len(op[2]) - 2, 0)
            cur.ands += n
            cur.toffoli += n
        elif k == "or":
            t = prog.oracles[op[1]][2]
            cur.oracle += t
            cur.toffoli += t
        if live + tr > peak:
            peak, at = live + tr, name
    return st, peak, at


# ------------------------------------------------------------------------------------------
# emitters


def series_inv(P: Prog, regs, gctrl=(), tctrl=None, g_ext=None):
    """regs (stored series T, T_0 = c) -> c^2 / T in place; g = 1/c masked by gctrl
    (or a live register g_ext holding 1/c).  Writes to index i are controlled by tctrl[i]
    (frozen positions)."""

    N = len(regs)
    if N < 3:
        return          # 1 or 2 words: the map is the identity
    tctrl = tctrl or {}
    if g_ext is None:
        g = P.fresh("g")
        P.alloc(g)
        P.iv(g, regs[0], gctrl)
    else:
        g = g_ext

    def row(kk, first):
        w = P.fresh("w")
        P.alloc(w)
        P.mk(w, regs[kk], g)
        if first is not None:
            P.xm(regs[first], w, regs[kk], tctrl.get(first, ()))
        for i in range(2 * kk + 1, N):
            P.xm(regs[i], w, regs[i - kk], tctrl.get(i, ()))
        P.dl(w, regs[kk], g)
        P.free(w)

    for kk in range(1, N):
        if 2 * kk + 1 > N - 1:
            break
        row(kk, None)
    for kk in range(N - 1, 0, -1):
        if 2 * kk > N - 1:
            continue
        row(kk, 2 * kk)
    if g_ext is None:
        P.idl(g, regs[0], gctrl)
        P.free(g)


def rot_left(P, regs, amt, ctrl):
    for i in range(len(regs) - amt):
        P.sw(regs[i], regs[i + amt], ctrl)


def rot_right(P, regs, amt, ctrl):
    for i in reversed(range(len(regs) - amt)):
        P.sw(regs[i], regs[i + amt], ctrl)


def j_window(P: Prog, regs, nlev, gp=None):
    """Per-level J (cap 1) of levels 0..nlev-1 on the window ``regs``.  Returns the decision
    bits [(z0, z1, off, off_lits, extra)] (live; delete with ``j_window_del``).
    gp: a bit meaning "the last two registers are parked words (frozen)"."""

    bits = []
    inside = None
    for k in range(nlev):
        p = 2 * k
        win = regs[p:]
        N = len(win)
        if N < 2:
            break
        z0, z1 = P.fresh("z0"), P.fresh("z1")
        P.alloc(z0, 1)
        P.alloc(z1, 1)
        P.zt(z0, win[0])
        P.zt(z1, win[1])
        lits = [z0, "!" + z1] + (["!" + inside] if inside else [])
        off, offl = P.new_and("off", lits)
        gctrl = ("!" + inside,) if inside else ()
        extra = []
        if gp is None:
            rot_left(P, win, 1, (off,))
            series_inv(P, win, gctrl, {N - 1: ("!" + off,)})
            rot_right(P, win, 1, (off,))
        else:
            a, al = P.new_and("ra", [off, "!" + gp])
            bb, bl = P.new_and("rb", [off, gp])
            nf1, nl = P.new_and("nf", ["!" + gp, "!" + off])
            extra = [(nf1, nl), (bb, bl), (a, al)]
            rot_left(P, win, 1, (a,))
            if N > 3:
                rot_left(P, win[:-2], 1, (bb,))
            tc = {N - 1: (nf1,), N - 2: ("!" + gp,)}
            if N >= 3:
                tc[N - 3] = ("!" + bb,)
            series_inv(P, win, gctrl, tc)
            if N > 3:
                rot_right(P, win[:-2], 1, (bb,))
            rot_right(P, win, 1, (a,))
        bits.append((z0, z1, off, offl, extra, win[0], win[1]))
        inside = off
    return bits


def j_decisions(P: Prog, regs, nlev):
    """Recompute the decision bits of ``j_window`` from the J'd words (no level ops)."""

    bits = []
    inside = None
    for k in range(nlev):
        win = regs[2 * k:]
        if len(win) < 2:
            break
        z0, z1 = P.fresh("z0"), P.fresh("z1")
        P.alloc(z0, 1)
        P.alloc(z1, 1)
        P.zt(z0, win[0])
        P.zt(z1, win[1])
        lits = [z0, "!" + z1] + (["!" + inside] if inside else [])
        off, offl = P.new_and("off", lits)
        bits.append((z0, z1, off, offl, [], win[0], win[1]))
        inside = off
    return bits


def j_window_del(P: Prog, bits, regs_for=None):
    """Delete window decision bits (their words are invariant after their level).
    regs_for: optional map from the window's register names to where they live now."""

    rf = regs_for or {}
    for z0, z1, off, offl, extra, r0, r1 in reversed(bits):
        for b, l in extra:
            P.del_and(b, l)
        P.del_and(off, offl)
        P.zd(z1, rf.get(r1, r1))
        P.zd(z0, rf.get(r0, r0))
        P.free(z1)
        P.free(z0)


# ------------------------------------------------------------------------------------------
# cv: C, V from the J'd window (exact polynomial algebra, vectorised)


def _pmul(gf, a, b):
    out = np.zeros((a.shape[0], a.shape[1] + b.shape[1] - 1), dtype=np.int64)
    for i in range(a.shape[1]):
        ai = a[:, i]
        if not ai.any():
            continue
        for j in range(b.shape[1]):
            out[:, i + j] ^= gf.mul(ai, b[:, j])
    return out


def _pad(a, D):
    out = np.zeros((a.shape[0], D), dtype=np.int64)
    w = min(D, a.shape[1])
    out[:, :w] = a[:, :w]
    return out


def cv_compute(gf: GF, X: np.ndarray, m: int):
    """X [B, 2m+2] (window J'd over levels 0..m-1) -> C [B, m+1] (C_0 = 1), V [B, m+2],
    and flags dict.  Same decision rule as ``j_window``."""

    B = X.shape[0]
    D = 2 * m + 8
    one = np.zeros((B, D), dtype=np.int64)
    one[:, 0] = 1
    zero = np.zeros((B, D), dtype=np.int64)
    P1, P2, P3, P4 = one.copy(), zero.copy(), zero.copy(), one.copy()
    inside = np.zeros(B, dtype=bool)
    done = np.zeros(B, dtype=bool)       # terminated (null level seen)
    offs = []

    def apply(sel, a, bpoly, q):
        nonlocal P1, P2, P3, P4
        n1 = _pad(_pmul(gf, P2, bpoly), D)
        n2 = _pad(_pmul(gf, P1, a), D) ^ _pad(_pmul(gf, P2, q), D)
        n3 = _pad(_pmul(gf, P4, bpoly), D)
        n4 = _pad(_pmul(gf, P3, a), D) ^ _pad(_pmul(gf, P4, q), D)
        s = sel[:, None]
        P1, P2, P3, P4 = (np.where(s, n1, P1), np.where(s, n2, P2),
                          np.where(s, n3, P3), np.where(s, n4, P4))

    def mats(k, gap):
        if gap:
            c, q1, q2 = X[:, 2 * k + 1], X[:, 2 * k + 2], X[:, 2 * k + 3]
            a = np.zeros((B, 2), np.int64)
            a[:, 1] = gf.mul(c, c)
            bp = np.zeros((B, 4), np.int64)
            bp[:, 3] = 1
            q = np.stack([c, q1, q2], axis=1)
        else:
            c, q1 = X[:, 2 * k], X[:, 2 * k + 1]
            a = gf.mul(c, c)[:, None]
            bp = np.zeros((B, 3), np.int64)
            bp[:, 2] = 1
            q = np.stack([c, q1], axis=1)
        return a, bp, q

    P4r = None
    for k in range(m + 1):
        z0 = X[:, 2 * k] == 0
        z1 = X[:, 2 * k + 1] == 0
        off = z0 & ~z1 & ~inside
        null = z0 & z1 & ~inside
        offs.append(off)
        if k < m:
            reg = ~inside & ~z0 & ~done
            gap = off & ~done
            if gap.any():
                apply(gap, *mats(k, True))
            if reg.any():
                apply(reg, *mats(k, False))
            done |= null
        inside = off
    off_m1, off_m2 = offs[m - 1], offs[m - 2]
    z0m = X[:, 2 * m] == 0
    z1m = X[:, 2 * m + 1] == 0
    oa = off_m1 & ~done
    ob = off_m2 & ~z0m & ~done
    term = done | (off_m2 & z0m & z1m)
    fail_gap_m = off_m2 & z0m & ~z1m & ~done          # type b with a gap block at level m
    if ob.any():
        apply(ob, *mats(m, False))
    C = np.zeros((B, m + 1), np.int64)
    V = np.zeros((B, m + 2), np.int64)
    bad = np.zeros(B, dtype=bool)
    # terminated: C = P4 / P4(0)
    i4 = gf.inv(P4[:, 0])
    Ct = np.stack([gf.mul(P4[:, k], i4) for k in range(m + 1)], axis=1)
    bad |= term & (P4[:, m + 1:] != 0).any(axis=1)
    # live: s = val P3
    nz = P3 != 0
    s = np.where(nz.any(axis=1), nz.argmax(axis=1), 0)
    rows = np.arange(B)
    p3s = P3[rows, s]
    ip = gf.inv(p3s)
    Cl = np.zeros((B, m + 1), np.int64)
    for k in range(m + 1):
        idx = np.minimum(s + k, D - 1)
        Cl[:, k] = gf.mul(P3[rows, idx], ip)
    Vl = np.stack([gf.mul(P4[:, i], ip) for i in range(m + 2)], axis=1)
    live = ~term
    bad |= live & (p3s == 0)
    hi = np.zeros(B, dtype=bool)
    for j in range(D):
        hi |= (j > s + m) & (P3[:, j] != 0)
    bad |= live & (hi | (P4[:, m + 2:] != 0).any(axis=1))
    exp_s = np.where(oa, 3, 2)
    bad |= live & (s != exp_s)
    C = np.where(term[:, None], Ct, Cl)
    V = np.where(term[:, None], 0, Vl)
    return C, V, dict(term=term, oa=oa, ob=ob, bad=bad | fail_gap_m, s=s)


def cv_cost(m: int) -> int:
    """Estimated T of ONE in-place cv transform (blocks -> C, V) for a chunk of m(+1) levels:
    head-first monic continuants p^_(j+1) = Q^_j p^_j + (gamma_j/Gamma) p^_(j-1) with a
    running Gamma.  Per level j: v = beta/gamma (in-place scaling: 2 products), c = gamma/Gamma
    and the erasure of Gamma (2 products), 3 products per carried coefficient (in-place
    scaling by c + the v term), 2 inverses (1/gamma, 1/c), each compute + copy-trick delete.
    Every product controlled (regular/gap routing): 54 T."""

    t = 0
    for j in range(m + 1):
        t += (4 + 3 * j) * CMUL_T + 2 * 2 * MINV_T + 24
    return t


# ------------------------------------------------------------------------------------------
# the J stage program


def tape(i):
    return f"T{i}"


def chunk_bases(n, m, slack=2):
    out, b = [], 0
    while b + 2 * m + 4 + slack <= n:
        out.append(b)
        b += 2 * m
    return out, b


def build_j_stage(gf: GF, n: int = 70, m: int = 4, unrotate: bool = True):
    """Forward J stage program.  Leaves the growth bits G_k and gp live (uncomputed by the
    mirrored reverse pass).  Returns (prog, info)."""

    P = Prog()
    gp = "gp"
    P.alloc(gp, 1)
    bases, tail = chunk_bases(n, m)
    Gs = []
    K = 2 * m + 2
    for ci, b in enumerate(bases):
        T = [tape(i) for i in range(b, n)]
        nb = len(T)
        P.stage("chunk-J(X)")
        X = [f"X{ci}_{i}" for i in range(K)]
        for r in X:
            P.alloc(r)
        for i in range(K):
            P.cx(X[i], T[i])
        bits = j_window(P, X, m)
        z0m, z1m = P.fresh("z0m"), P.fresh("z1m")
        P.alloc(z0m, 1)
        P.alloc(z1m, 1)
        P.zt(z0m, X[2 * m])
        P.zt(z1m, X[2 * m + 1])
        oa, ob, G = f"oa{ci}", f"ob{ci}", f"G{ci}"
        for r in (oa, ob, G):
            P.alloc(r, 1)
        oal, obl = [bits[m - 1][2]], [bits[m - 2][2], "!" + z0m]
        P.xb(oa, oal)
        P.xb(ob, obl)
        P.xb(G, [oa])
        P.xb(G, [ob])
        Gs.append(G)
        nf1, nf1l = P.new_and("nf1", ["!" + gp, "!" + oa, "!" + ob])
        nf2, nf2l = P.new_and("nf2", ["!" + gp, "!" + ob])
        # the decision chain is not needed any more: delete it now (recomputed at the end)
        P.zd(z1m, X[2 * m + 1])
        P.zd(z0m, X[2 * m])
        P.free(z1m)
        P.free(z0m)
        j_window_del(P, bits)
        # cv (in place on X): Cn (monic C_1..C_m), An (p^_last), iG = 1/Gamma = g
        P.stage("chunk-cv")
        cb = cv_chain(P, X, m, oa, ob)
        s0 = len(P.ops)
        Cn, An, iG = cv_program(P, X, m, cb)
        cv_ops = P.ops[s0:]
        nrm, nterm = cb["normal"], cb["nterm"]
        # dn pass
        P.stage("chunk-dn")
        D0, D1 = f"D0_{ci}", f"D1_{ci}"
        P.alloc(D0)
        P.alloc(D1)
        for t in range(nb - 1, 2 * m - 3, -1):
            ctrl = ("!" + gp,) if b + t >= n - 2 else ()
            dst = D0 if t == 2 * m - 2 else D1 if t == 2 * m - 1 else T[t]
            if dst in (D0, D1):
                P.cx(dst, T[t])
            for k in range(1, m + 1):
                if t - k >= 0:
                    cc = ctrl + (("!" + nrm,) if k == m else ())
                    P.xm(dst, Cn[k - 1], T[t - k], cc)
        Ser = [D0, D1] + T[2 * m:]
        L = len(Ser)
        P.stage("chunk-rot")
        rot_left(P, Ser, 1, (oa,))
        rot_left(P, Ser, 2, (ob,))
        P.stage("chunk-inv")
        tc = {L - 1: (nf1,), L - 2: (nf2,)}
        series_inv(P, Ser, (), tc, g_ext=iG)
        P.stage("chunk-div")
        for i in range(1, m + 2):          # V_i = Gamma a_i, Gamma = Ser[0] = Y_0
            P.xm(Ser[i], Ser[0], An[i - 1], ("!" + nrm,) if i == m + 1 else ())
        P.free(D1)                         # (V + R)_1 = 0 (s >= 2)
        P.ix(Ser[0], iG, (nterm,))         # V_0 = Gamma cancels Ser[0]
        P.free(D0)
        for i in range(2, L):              # division by C; Ser[0] = Ser[1] = 0 are skipped
            for k in range(1, m + 1):
                if i - k >= 2:
                    cc = tc.get(i, ()) + (("!" + nrm,) if k == m else ())
                    P.xm(Ser[i], Cn[k - 1], Ser[i - k], cc)
        P.alloc(D0)
        P.alloc(D1)
        P.stage("chunk-rot")
        rot_right(P, Ser, 2, (ob,))
        rot_right(P, Ser, 1, (oa,))
        P.free(D0)
        P.free(D1)
        P.stage("chunk-cv")
        P.ops.extend(reverse_ops(cv_ops))
        cv_chain_del(P, X, m, cb)
        # left block: X (J'd) <-> T[0..2m) (raw); X's last two words: T_e[0..1] (normal) or the
        # grown block's (into the zeroed T[2m], T[2m+1]); window J on the raw words; X ^= T
        P.stage("chunk-left")
        for i in (2 * m, 2 * m + 1):
            P.cx(X[i], T[i], ("!" + G,))
            P.sw(X[i], T[i], (G,))
        for i in range(2 * m):
            P.sw(X[i], T[i])
        P.stage("chunk-J(X)")
        bits2 = j_window(P, X[:2 * m], m)
        j_window_del(P, bits2)
        for i in range(2 * m):
            P.cx(X[i], T[i])
        for r in X:
            P.free(r)
        P.del_and(nf2, nf2l)
        P.del_and(nf1, nf1l)
        rb = j_decisions(P, T[:K], m)
        z0m, z1m = P.fresh("z0m"), P.fresh("z1m")
        P.alloc(z0m, 1)
        P.alloc(z1m, 1)
        P.zt(z0m, T[2 * m])
        P.zt(z1m, T[2 * m + 1])
        P.xb(ob, [rb[m - 2][2], "!" + z0m])
        P.xb(oa, [rb[m - 1][2]])
        P.free(ob)
        P.free(oa)
        P.zd(z1m, T[2 * m + 1])
        P.zd(z0m, T[2 * m])
        P.free(z1m)
        P.free(z0m)
        j_window_del(P, rb)
        P.stage("growth-rot")
        rot_left(P, T[2 * m:], 2, (G,))
        P.xb(gp, [G])
    P.stage("tail-J")
    T = [tape(i) for i in range(tail, n)]
    bits = j_window(P, T, (len(T) + 1) // 2, gp=gp)
    j_window_del(P, bits)
    if unrotate:
        P.stage("growth-rot")
        for ci in reversed(range(len(bases))):
            b = bases[ci]
            rot_right(P, [tape(i) for i in range(b + 2 * m, n)], 2, (Gs[ci],))
    return P, dict(bases=bases, tail=tail, G=Gs)


def run_tape(gf, P, S, ops=None, extra=None):
    B, n = S.shape
    ex = Exec(gf, B)
    for i in range(n):
        ex.word(tape(i), S[:, i])
    if extra:
        for k, v in extra.items():
            ex.R[k] = v.copy()
    ex.run(P, ops)
    W = np.stack([ex.R[tape(i)] for i in range(n)], axis=1)
    return W, ex


# ------------------------------------------------------------------------------------------
# in-place cv transform (replaces the oracle): head-first monic continuants on X


def permute(P: Prog, src, dst, ctrl):
    """Controlled register permutation: the value in src[i] moves to dst[i] (src and dst are
    the same set of names).  Emitted as controlled swaps."""

    where = {r: r for r in src}          # value originally at r is now in register where[r]
    at = {r: r for r in src}             # register -> original owner of the value in it
    for s_, d_ in zip(src, dst):
        cur = where[s_]
        if cur == d_:
            continue
        other = at[d_]
        P.sw(cur, d_, ctrl)
        where[s_], where[other] = d_, cur
        at[d_], at[cur] = s_, other


def cv_chain(P: Prog, X, m, oa, ob):
    """Lean slot-control bits from X's J'd words (X must be unmodified): live off_k, al_k
    (k < m), z0m, z1m, tb, nterm, normal, rm.  z0/z1/null of levels < m are transient."""

    off, al = [], []
    for k in range(m):
        ins = off[k - 1] if k else None
        z0, z1 = P.fresh("z0"), P.fresh("z1")
        P.alloc(z0, 1)
        P.alloc(z1, 1)
        P.zt(z0, X[2 * k])
        P.zt(z1, X[2 * k + 1])
        ol = [z0, "!" + z1] + (["!" + ins] if ins else [])
        o, _ = P.new_and("off", ol)
        nl = [z0, z1] + (["!" + ins] if ins else [])
        nb_, _ = P.new_and("nl", nl)
        a_, _ = P.new_and("al", ["!" + nb_] + ([al[-1]] if al else []))
        P.del_and(nb_, nl)
        P.zd(z1, X[2 * k + 1])
        P.zd(z0, X[2 * k])
        P.free(z1)
        P.free(z0)
        off.append(o)
        al.append(a_)
    z0m, z1m = P.fresh("z0m"), P.fresh("z1m")
    P.alloc(z0m, 1)
    P.alloc(z1m, 1)
    P.zt(z0m, X[2 * m])
    P.zt(z1m, X[2 * m + 1])
    bits = {"off": off, "al": al, "z0m": z0m, "z1m": z1m, "oa": oa, "ob": ob}
    bits["tb"], _ = P.new_and("tb", [off[m - 2], z0m, z1m])
    bits["nterm"], _ = P.new_and("nterm", [al[m - 1], "!" + bits["tb"]])
    bits["normal"], _ = P.new_and("normal", [bits["nterm"], "!" + oa, "!" + ob])
    bits["rm"], _ = P.new_and("rm", ["!" + oa, "!" + ob])
    return bits


def cv_chain_del(P: Prog, X, m, bits):
    """Delete ``cv_chain`` bits; X must hold the J'd words again."""

    oa, ob, off, al = bits["oa"], bits["ob"], bits["off"], bits["al"]
    P.del_and(bits["rm"], ["!" + oa, "!" + ob])
    P.del_and(bits["normal"], [bits["nterm"], "!" + oa, "!" + ob])
    P.del_and(bits["nterm"], [al[m - 1], "!" + bits["tb"]])
    P.del_and(bits["tb"], [off[m - 2], bits["z0m"], bits["z1m"]])
    P.zd(bits["z1m"], X[2 * m + 1])
    P.zd(bits["z0m"], X[2 * m])
    P.free(bits["z1m"])
    P.free(bits["z0m"])
    for k in reversed(range(m)):
        ins = off[k - 1] if k else None
        z0, z1 = P.fresh("z0"), P.fresh("z1")
        P.alloc(z0, 1)
        P.alloc(z1, 1)
        P.zt(z0, X[2 * k])
        P.zt(z1, X[2 * k + 1])
        nl = [z0, z1] + (["!" + ins] if ins else [])
        nb_, _ = P.new_and("nl", nl)
        P.del_and(al[k], ["!" + nb_] + ([al[k - 1]] if k else []))
        P.del_and(nb_, nl)
        P.del_and(off[k], [z0, "!" + z1] + (["!" + ins] if ins else []))
        P.zd(z1, X[2 * k + 1])
        P.zd(z0, X[2 * k])
        P.free(z1)
        P.free(z0)


def j_decisions_more(P: Prog, regs, k0, k1, inside):
    """Decision bits of levels k0..k1-1 given the previous level's off bit ``inside``."""

    bits = []
    for k in range(k0, k1):
        win = regs[2 * k:]
        z0, z1 = P.fresh("z0"), P.fresh("z1")
        P.alloc(z0, 1)
        P.alloc(z1, 1)
        P.zt(z0, win[0])
        P.zt(z1, win[1])
        lits = [z0, "!" + z1] + (["!" + inside] if inside else [])
        off, offl = P.new_and("off", lits)
        bits.append((z0, z1, off, offl, [], win[0], win[1]))
        inside = off
    return bits


def cv_bits_del(P: Prog, dl, chain):
    for b, l in reversed(dl):
        P.del_and(b, l)
    j_window_del(P, chain)


def _scale_inplace(P, regs, c, ic, ctrl):
    """regs[l] := c * regs[l] where ctrl (c != 0 there); elsewhere c = ic = 0 and nothing moves."""
    for r in regs:
        t = P.fresh("t")
        P.alloc(t)
        P.mk(t, c, r)
        P.xm(r, t, ic)
        P.sw(r, t, ctrl)
        P.free(t)


def _scale_by_ig(P, r, ig, g_, ctrl):
    """r := r / gamma in place (ig = 1/gamma where ctrl, else 0)."""
    t = P.fresh("t")
    P.alloc(t)
    P.mk(t, r, ig)
    P.xm(r, t, g_)
    P.sw(r, t, ctrl)
    P.free(t)


def _c_and_scale(P, g_, iG, B, lit, nscale):
    """c = gamma/Gamma, B[0..nscale) *= c in place.  Returns c (live)."""
    c, ic = P.fresh("c"), P.fresh("ic")
    P.alloc(c)
    P.xm(c, g_, iG, (lit,))
    P.alloc(ic)
    P.iv(ic, c)
    _scale_inplace(P, B[:nscale], c, ic, (lit,))
    P.idl(ic, c)
    P.free(ic)
    return c


def _new_ig(P, g_, iG, c, lit):
    """ig = 1/gamma (masked: 0 where not lit, which every later op of the step relies on);
    the old iG is erased (iG = c * ig) where lit.  Merge with ``_merge_ig`` at the end."""
    ig = P.fresh("ig")
    P.alloc(ig)
    P.iv(ig, g_, (lit,))
    if iG is not None and c is not None:
        P.xm(iG, c, ig)
    return ig


def _merge_ig(P, ig, iG, lit):
    if iG is not None:
        P.sw(ig, iG, ("!" + lit,))
        P.free(iG)
    return ig


def _reg_step(P, k, X, A, B, iG, R, PG):
    g_, b_ = X[2 * k], X[2 * k + 1]
    c = _c_and_scale(P, g_, iG, B, R, k) if k >= 1 else None
    ig = _new_ig(P, g_, iG, c, R)
    if c is not None:                  # c sits in B[0] (b'_0 = 1) or B[1] (after a gap)
        P.cx(c, B[0], (R, "!" + PG) if PG else (R,))
        if PG:
            P.cx(c, B[1], (R, PG))
        P.free(c)
    _scale_by_ig(P, b_, ig, g_, (R,))  # beta -> v in place
    for i in range(2, k + 2):          # new_i = a_i + v a_(i-1) + c b'_(i-2)  (into B[i-2])
        if i <= k:
            P.cx(B[i - 2], A[i - 1], (R,))
        P.xm(B[i - 2], b_, A[i - 2], (R,))
    if k >= 1:                         # new_1 = a_1 + v (into beta's register)
        P.cx(b_, A[0], (R,))
    P.ix(g_, ig)                       # gamma -> 0 -> const 1 (b'_0 of the next B)
    P.xw(g_, (R,))
    return _merge_ig(P, ig, iG, R)


def _gap_step(P, k, X, A, B, iG, G):
    mu, g_, b1, b2 = X[2 * k], X[2 * k + 1], X[2 * k + 2], X[2 * k + 3]
    c = _c_and_scale(P, g_, iG, B, G, k) if k >= 1 else None
    ig = _new_ig(P, g_, iG, c, G)
    if c is not None:                  # b'_0 = 1 (two gap blocks in a row: counted failure)
        P.cx(c, B[0], (G,))
        P.free(c)
    _scale_by_ig(P, b1, ig, g_, (G,))  # beta1 -> v1
    _scale_by_ig(P, b2, ig, g_, (G,))  # beta2 -> v2
    # new_i = a_i + v1 a_(i-1) + v2 a_(i-2) + c b'_(i-3)  (i >= 3, into B[i-3])
    for i in range(3, k + 3):
        tg = B[i - 3]
        if i <= k:
            P.cx(tg, A[i - 1], (G,))
        if i - 1 <= k:
            P.xm(tg, b1, A[i - 2], (G,))
        P.xm(tg, b2, A[i - 3], (G,))
    # new_2 = a_2 + v1 a_1 + v2 (into b2), new_1 = a_1 + v1 (into b1)
    if k >= 1:
        P.xm(b2, b1, A[0], (G,))
    if k >= 2:
        P.cx(b2, A[1], (G,))
    if k >= 1:
        P.cx(b1, A[0], (G,))
    P.ix(g_, ig)
    P.xw(g_, (G,))
    # layout: new_1 -> b2, new_2 -> mu, b1 -> 0 (b1 = new_1, b2 = new_2, mu = 0 now)
    P.sw(b2, mu, (G,))                 # b2 = 0, mu = new_2
    P.sw(b1, b2, (G,))                 # b1 = 0, b2 = new_1
    for l in range(k):
        P.sw(A[l], B[l], (G,))
    return _merge_ig(P, ig, iG, G)


def _cv_step(P, k, X, A, B, iG, lit, G, PG):
    """Merged head-first slot k.  ``lit`` = R xor G (active rows).  Regular rows: words
    (gamma, beta) = X[2k], X[2k+1]; gap rows (G): [0, gamma, beta1, beta2] = X[2k..2k+3]
    (slot k+1 is a no-op for them).  Shared c-scaling and v-row; gap adds the v2-row."""

    if G:
        P.sw(X[2 * k], X[2 * k + 1], (G,))          # gap: X[2k] = gamma, X[2k+1] = 0
        P.sw(X[2 * k + 1], X[2 * k + 2], (G,))      # gap: X[2k+1] = beta1, X[2k+2] = 0
    g_, b_ = X[2 * k], X[2 * k + 1]
    c = _c_and_scale(P, g_, iG, B, lit, k) if k >= 1 else None
    ig = _new_ig(P, g_, iG, c, lit)
    if c is not None:                  # c sits in B[0] (b'_0 = 1) or B[1] (after a gap)
        P.cx(c, B[0], (lit, "!" + PG) if PG else (lit,))
        if PG:
            P.cx(c, B[1], (lit, PG))
        P.free(c)
    vr = P.fresh("v")
    P.alloc(vr)
    P.mk(vr, b_, ig)
    P.xm(b_, vr, g_)                   # beta -> 0 (active rows), vr = v (0 elsewhere)
    if G:
        b2w, z = X[2 * k + 3], X[2 * k + 2]
        v2 = P.fresh("v2")
        P.alloc(v2)
        P.xm(v2, b2w, ig, (G,))
        P.xm(b2w, v2, g_)              # gap: beta2 -> 0
        ext = [z] + A                  # z = 0 on gap rows
        rot_left(P, ext, 1, (G,))
        As = lambda l: ext[l + 1]      # noqa: E731
    else:
        As = lambda l: A[l]            # noqa: E731
    for j in range(k):                 # into B[j]: regular new_(j+2), gap new_(j+3)
        if j + 1 <= k - 1:
            P.cx(B[j], As(j + 1), (lit,))
        P.xm(B[j], vr, As(j))
        if G:
            P.xm(B[j], v2, As(j - 1))
    if G:
        rot_right(P, ext, 1, (G,))
    if k >= 1:                         # new_1 = a_1 + v -> b_
        P.cx(b_, A[0], (lit,))
    P.cx(b_, vr)
    if G:                              # gap new_2 = a_2 + v1 a_1 + v2 -> b2w
        if k >= 2:
            P.cx(b2w, A[1], (G,))
        if k >= 1:
            P.xm(b2w, vr, A[0], (G,))
        P.cx(b2w, v2)
        P.cx(v2, b2w, (G,))
        if k >= 2:
            P.cx(v2, A[1], (G,))
        if k >= 1:
            P.xm(v2, vr, A[0], (G,))
        P.free(v2)
    P.cx(vr, b_, (lit,))
    if k >= 1:
        P.cx(vr, A[0], (lit,))
    P.free(vr)
    P.ix(g_, ig)                       # gamma -> 0 -> const 1
    P.xw(g_, (lit,))
    return _merge_ig(P, ig, iG, lit)


def _cv_gap_layout(P, k, X, A, B, G):
    """Gap rows: (X[2k], X[2k+1], X[2k+3]) = (1, new_1, new_2) -> (new_2, 1, new_1); A <-> B."""
    P.sw(X[2 * k], X[2 * k + 1], (G,))
    P.sw(X[2 * k], X[2 * k + 3], (G,))
    for l in range(k):
        P.sw(A[l], B[l], (G,))


def cv_program(P: Prog, X, m, bits):
    """In-place: X (J'd window, 2m+2 words) -> (Cn [m names], An [m+1 names], iG name).

    ``bits``: chain off_k (k <= m) and al_k (k < m) live; R_k, G_k computed per slot from the
    off/al chain plus transient zero tests (inside levels give 0 whatever their words hold).
    Cn = monic C_1..C_m (C_m meaningful only for grown/terminated chunks), An = p^_last
    coefficients (V_i = Gamma An[i-1], Gamma = 1/iG; An[m] meaningful only when grown)."""

    A, B, iG = [], [], None
    off, al = bits["off"], bits["al"]
    for k in range(m + 1):
        if k < m:
            ins = off[k - 1] if k else None
            z0 = P.fresh("z0")
            P.alloc(z0, 1)
            P.zt(z0, X[2 * k])
            rl = (["!" + ins] if ins else []) + ["!" + z0] + ([al[k - 1]] if k else [])
            R, Rl = P.new_and("R", rl)
            Gs, Gl = P.new_and("Gs", [off[k]] + ([al[k - 1]] if k else []))
            act = P.fresh("act")
            P.alloc(act, 1)
            P.xb(act, [R])
            P.xb(act, [Gs])
            P.del_and(R, Rl)
            iG = _cv_step(P, k, X, A, B, iG, act, Gs, off[k - 2] if k >= 2 else None)
            # act = R xor Gs: R now reads !ins & al & !Gs & !z0 (regular rows: X[2k] = 1)
            P.xb(act, [Gs])
            P.xb(z0, [Gs])              # gap rows: X[2k] = 1 now
            P.xb(act, (["!" + ins] if ins else []) + ["!" + z0, "!" + Gs] + ([al[k - 1]] if k else []))
            P.free(act)
            P.zd(z0, X[2 * k])
            P.free(z0)
            _cv_gap_layout(P, k, X, A, B, Gs)
            P.del_and(Gs, Gl)
            route = ("!" + al[k],)
        else:
            iG = _cv_step(P, k, X, A, B, iG, bits["ob"], None, off[m - 2])
            route = (bits["rm"],)
        A1 = [X[2 * k + 1]] + B
        B1 = [X[2 * k]] + A
        permute(P, A + [X[2 * k + 1]] + B + [X[2 * k]], A1 + B1, route)
        A, B = A1, B1
    rot_left(P, B, 1, (bits["oa"],))
    for i in range(m):
        P.sw(A[i], B[i + 1], ("!" + bits["nterm"],))
    return B[1:m + 1], A[:m + 1], iG

def _rename(ops, ren):
    """Rename bit literals in ops (controls and AND literal lists)."""

    def lit(l):
        if l[0] == "!":
            return "!" + ren.get(l[1:], l[1:])
        return ren.get(l, l)

    out = []
    for op in ops:
        k = op[0]
        if k in ("xm",):
            out.append(op[:4] + (tuple(lit(c) for c in op[4]),))
        elif k in ("cx", "sw", "iv", "id", "ix"):
            out.append(op[:3] + (tuple(lit(c) for c in op[3]),))
        elif k in ("ab", "ad", "xb", "xw"):
            out.append((k, op[1], tuple(lit(c) for c in op[2])))
        else:
            out.append(op)
    return out


# ------------------------------------------------------------------------------------------
# continuants: J-tape -> (sigma, Omega) in place, tail first


def _ct_reg(P, k, W, A, B, S, R, PG):
    """Tail-first regular level k: M^ <- (x + v) M^ + (Gamma/gamma) M^_prev (explicit-lead B)."""
    g_, b_ = W[2 * k], W[2 * k + 1]
    D = len(A)
    ig, c, ic, vr = P.fresh("ig"), P.fresh("c"), P.fresh("ic"), P.fresh("v")
    P.alloc(ig)
    P.iv(ig, g_, (R,))
    if D:
        P.alloc(c)
        P.mk(c, S, ig)                     # c = Gamma / gamma (0 where not R or Gamma = 0)
        P.alloc(ic)
        P.iv(ic, c)
        _scale_inplace(P, B, c, ic, (R,))
        P.idl(ic, c)
        P.free(ic)
        P.xm(S, c, g_)                     # Gamma = c gamma -> 0
        P.cx(c, B[0], (R, "!" + PG) if PG else (R,))
        if PG:
            P.cx(c, B[1], (R, PG))
        P.free(c)
    P.alloc(vr)
    P.mk(vr, b_, ig)
    P.xm(b_, vr, g_)                       # beta -> 0, vr = v
    for i in range(2, D + 2):
        if i <= D:
            P.cx(B[i - 2], A[i - 1], (R,))
        P.xm(B[i - 2], vr, A[i - 2])
    if D:
        P.cx(b_, A[0], (R,))
    P.cx(b_, vr)
    P.cx(vr, b_, (R,))
    if D:
        P.cx(vr, A[0], (R,))
    P.free(vr)
    P.cx(S, g_, (R,))                      # Gamma <- gamma
    P.idl(ig, g_, (R,))
    P.free(ig)
    P.cx(g_, S, (R,))                      # gamma -> 0 -> const 1 (b'_0 of the next B)
    P.xw(g_, (R,))


def _ct_gap(P, k, W, A0, B0, S, G):
    """Tail-first gap block at levels k, k+1 (words [0, gamma, beta1, beta2]); slot k+1 was a
    no-op for these rows.  Writes new into [W[2k+1], W[2k+2]] + A0, B <- [0, 1] + a (in B0)."""
    mu, g_, b1, b2 = W[2 * k], W[2 * k + 1], W[2 * k + 2], W[2 * k + 3]
    D = len(A0)
    ig, c, ic, v1, v2 = (P.fresh(x) for x in ("ig", "c", "ic", "v1", "v2"))
    P.alloc(ig)
    P.iv(ig, g_, (G,))
    if D:
        P.alloc(c)
        P.mk(c, S, ig)
        P.alloc(ic)
        P.iv(ic, c)
        _scale_inplace(P, B0, c, ic, (G,))
        P.idl(ic, c)
        P.free(ic)
        P.xm(S, c, g_)
        P.cx(c, B0[0], (G,))               # b'_0 = 1 (two gap blocks in a row: failure)
        P.free(c)
    P.alloc(v1)
    P.mk(v1, b1, ig)
    P.xm(b1, v1, g_)
    P.alloc(v2)
    P.mk(v2, b2, ig)
    P.xm(b2, v2, g_)
    for i in range(3, D + 3):
        tg = B0[i - 3]
        if i <= D:
            P.cx(tg, A0[i - 1], (G,))
        if i - 1 <= D:
            P.xm(tg, v1, A0[i - 2])
        P.xm(tg, v2, A0[i - 3])
    # new_2 -> b1 (zero), new_1 -> gamma's register (after gamma moves to S)
    if D >= 2:
        P.cx(b1, A0[1], (G,))
    if D >= 1:
        P.xm(b1, v1, A0[0])
    P.cx(b1, v2)
    P.cx(S, g_, (G,))
    P.idl(ig, S, (G,))
    P.free(ig)
    P.cx(g_, S, (G,))                      # gamma reg -> 0
    if D >= 1:
        P.cx(g_, A0[0], (G,))
    P.cx(g_, v1)
    # erase v2 = new_2 + a_2 + v1 a_1, then v1 = new_1 + a_1
    P.cx(v2, b1, (G,))
    if D >= 2:
        P.cx(v2, A0[1], (G,))
    if D >= 1:
        P.xm(v2, v1, A0[0])
    P.free(v2)
    P.cx(v1, g_, (G,))
    if D >= 1:
        P.cx(v1, A0[0], (G,))
    P.free(v1)
    P.xw(b2, (G,))                         # b'_1 = 1
    for l in range(D):
        P.sw(A0[l], B0[l], (G,))


def build_continuants(n: int = 70):
    """Continuant program on the final J tape (registers T0..T{n-1}).  Returns
    (prog, lam names [t+1] (lam[0] = const 1 register), om names [t], live decision bits).

    sigma_i = lam[i], Omega_k = om[k] (Omega = sigma S mod z^t), exact for every shot whose
    J tape has gap <= 1 blocks, no two gap blocks in a row and nulls only at the tail."""

    P = Prog()
    t = n // 2
    W = [tape(i) for i in range(n)]
    # decision chain (lean: z1 transient), kept live: z0_k, off_k
    z0s, offs, z1tmp = [], [], []
    for k in range(t):
        ins = offs[k - 1] if k else None
        z0, z1 = P.fresh("cz0"), P.fresh("cz1")
        P.alloc(z0, 1)
        P.alloc(z1, 1)
        P.zt(z0, W[2 * k])
        P.zt(z1, W[2 * k + 1])
        o, _ = P.new_and("coff", [z0, "!" + z1] + (["!" + ins] if ins else []))
        z0s.append(z0)
        offs.append(o)
        z1tmp.append(z1)
    P.stage("cont")
    S = "Sg"
    P.alloc(S)
    A, B = [], []
    names = {}
    for k in reversed(range(t)):
        ins = offs[k - 1] if k else None
        R, Rl = P.new_and("cR", (["!" + ins] if ins else []) + ["!" + z0s[k]])
        PG = offs[k + 1] if k + 2 < t else None   # a gap block needs levels k+1, k+2
        A0, B0 = A, B
        _ct_reg(P, k, W, A, B, S, R, PG)
        P.del_and(R, Rl)
        A1 = [W[2 * k + 1]] + B
        B1 = [W[2 * k]] + A
        if k + 2 < t:
            # gap block at k (covers k+1): uses the names from before slot k+1
            Ap, Bp = names[k + 1]
            _ct_gap(P, k, W, Ap, Bp, S, offs[k])
        names[k] = (A, B)
        A, B = A1, B1
    # Omega = Gamma * B (in place), then Gamma erased by Omega_0 (Omega_1 if level 0 is a gap)
    P.stage("cont-omega")
    ig = P.fresh("ig")
    P.alloc(ig)
    P.iv(ig, S)
    for r in B:
        tt = P.fresh("t")
        P.alloc(tt)
        P.mk(tt, S, r)
        P.xm(r, tt, ig)
        P.sw(r, tt)
        P.free(tt)
    P.idl(ig, S)
    P.free(ig)
    P.cx(S, B[0], ("!" + offs[0],))
    P.cx(S, B[1], (offs[0],))
    P.free(S)
    L0 = "L0"
    P.alloc(L0)
    P.xw(L0, ())
    return P, [L0] + A, B, dict(z0=z0s, off=offs, z1=z1tmp)


def _ct_step(P, s, W, A, B, S, R, G, PG):
    """Merged tail-first slot s.  Regular rows (R): words (gamma, beta) = W[2s], W[2s+1],
    M <- (x + v) M + c M_prev.  Gap rows (G, block at levels s-1, s, slot s-1 a no-op for them):
    words [0, gamma, beta1, beta2] = W[2s-2..2s+1], M <- (x^2 + v1 x + v2) M + c M_prev, laid
    out in the names after slot s-1.  Both share the c-scaling of B and the v-row; gap rows add
    the v2-row on A shifted by one."""

    D = len(A)
    g_, b_ = W[2 * s], W[2 * s + 1]
    act = P.fresh("act")
    P.alloc(act, 1)
    P.xb(act, [R])
    if G:
        b2w, mu = W[2 * s - 1], W[2 * s - 2]
        P.xb(act, [G])
        P.sw(W[2 * s - 1], W[2 * s], (G,))      # gap: W[2s] = gamma, W[2s-1] = beta1
        P.sw(W[2 * s - 1], W[2 * s + 1], (G,))  # gap: W[2s+1] = beta1, W[2s-1] = beta2
    ig, vr = P.fresh("ig"), P.fresh("v")
    P.alloc(ig)
    P.iv(ig, g_, (act,))
    if D:
        c, ic = P.fresh("c"), P.fresh("ic")
        P.alloc(c)
        P.mk(c, S, ig)                          # c = Gamma / gamma (0 off act)
        P.alloc(ic)
        P.iv(ic, c)
        _scale_inplace(P, B, c, ic, (act,))
        P.idl(ic, c)
        P.free(ic)
        P.xm(S, c, g_)                          # Gamma = c gamma -> 0
        P.cx(c, B[0], (act, "!" + PG) if PG else (act,))
        if PG:
            P.cx(c, B[1], (act, PG))
        P.free(c)
    P.alloc(vr)
    P.mk(vr, b_, ig)
    P.xm(b_, vr, g_)                            # beta -> 0, vr = v (v1 on gap rows)
    if G:
        v2 = P.fresh("v2")
        P.alloc(v2)
        P.xm(v2, b2w, ig, (G,))
        P.xm(b2w, v2, g_)                       # gap: beta2 -> 0 (v2 = 0 elsewhere)
        ext = [mu] + A                          # gap rows: mu = 0
        rot_left(P, ext, 1, (G,))               # gap view: As[l] = A[l+1], As[-1] = A[0]
        As = lambda l: ext[l + 1]               # noqa: E731
    else:
        As = lambda l: A[l]                     # noqa: E731
    for j in range(D):                          # new into B[j]: regular new_{j+2}, gap new_{j+3}
        if j + 1 <= D - 1:
            P.cx(B[j], As(j + 1), (act,))
        P.xm(B[j], vr, As(j))
        if G:
            P.xm(B[j], v2, As(j - 1))
    if G:
        rot_right(P, ext, 1, (G,))
    if D:                                       # new_1 = a_1 + v (both kinds) -> b_
        P.cx(b_, A[0], (act,))
    P.cx(b_, vr)
    if G:                                       # gap new_2 = a_2 + v1 a_1 + v2 -> b2w
        if D >= 2:
            P.cx(b2w, A[1], (G,))
        if D >= 1:
            P.xm(b2w, vr, A[0], (G,))
        P.cx(b2w, v2)
        P.cx(v2, b2w, (G,))
        if D >= 2:
            P.cx(v2, A[1], (G,))
        if D >= 1:
            P.xm(v2, vr, A[0], (G,))
        P.free(v2)
    P.cx(vr, b_, (act,))
    if D:
        P.cx(vr, A[0], (act,))
    P.free(vr)
    P.cx(S, g_, (act,))                         # Gamma <- gamma
    P.idl(ig, g_, (act,))
    P.free(ig)
    P.cx(g_, S, (act,))
    P.xw(g_, (act,))                            # gamma -> const 1
    if G:   # gap layout: (W[2s-1], W[2s], W[2s+1]) = (new_1, new_2, 1), new_(>=3) -> A, a -> B
        P.sw(W[2 * s - 1], b_, (G,))            # (new_2, 1, new_1) -> (new_1, 1, new_2)
        P.sw(g_, b_, (G,))                      # -> (new_1, new_2, 1)
        for l in range(D):
            P.sw(A[l], B[l], (G,))
        P.xb(act, [G])
    P.xb(act, [R])
    P.free(act)


def build_continuants2(n: int = 70):
    """``build_continuants`` with merged regular/gap slots (same interface and semantics)."""

    P = Prog()
    t = n // 2
    W = [tape(i) for i in range(n)]
    z0s, offs, z1tmp = [], [], []
    for k in range(t):
        ins = offs[k - 1] if k else None
        z0, z1 = P.fresh("cz0"), P.fresh("cz1")
        P.alloc(z0, 1)
        P.alloc(z1, 1)
        P.zt(z0, W[2 * k])
        P.zt(z1, W[2 * k + 1])
        o, _ = P.new_and("coff", [z0, "!" + z1] + (["!" + ins] if ins else []))
        z0s.append(z0)
        offs.append(o)
        z1tmp.append(z1)
    P.stage("cont")
    S = "Sg"
    P.alloc(S)
    A, B = [], []
    for s in reversed(range(t)):
        ins = offs[s - 1] if s else None
        R, Rl = P.new_and("cR", (["!" + ins] if ins else []) + ["!" + z0s[s]])
        PG = offs[s + 1] if s + 2 < t else None
        G = offs[s - 1] if s >= 1 else None     # gap block (s-1, s), incl. the last two levels
        _ct_step(P, s, W, A, B, S, R, G, PG)
        P.del_and(R, Rl)
        A, B = [W[2 * s + 1]] + B, [W[2 * s]] + A
    P.stage("cont-omega")
    ig = P.fresh("ig")
    P.alloc(ig)
    P.iv(ig, S)
    for r in B:
        tt = P.fresh("t")
        P.alloc(tt)
        P.mk(tt, S, r)
        P.xm(r, tt, ig)
        P.sw(r, tt)
        P.free(tt)
    P.idl(ig, S)
    P.free(ig)
    P.cx(S, B[0], ("!" + offs[0],))
    P.cx(S, B[1], (offs[0],))
    P.free(S)
    L0 = "L0"
    P.alloc(L0)
    P.xw(L0, ())
    return P, [L0] + A, B, dict(z0=z0s, off=offs, z1=z1tmp)
