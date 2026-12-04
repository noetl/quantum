"""Classical register-level model of the original dqi decoder ("Bennett BM").

Pure Python.  It performs exactly the algorithm that ``vqcc/dqi_circuit.py`` builds, with
the same scaling, the same static index windows and the same cyclic ``Bt`` window, so the
circuit can be checked against it and the algorithm can be validated on many shots without
a quantum simulator.

Algorithm (all values are GF(2^b) elements, t = n // 2, 2t = n steps):

A. Unnormalised Berlekamp-Massey over S_0..S_{n-1} (S_i = sum_j e_j alpha^{(i+1) j}).
   Registers: Lam[0..t] (Lam = 1), Bt[0..t] (Bt = x), b = 1, L = 0.  Step r:
     d := sum_{i<=min(r,t)} Lam_i S_{r-i}           (kept: the "slot")
     f := (d != 0) and (2L <= r)                    (kept)
     if f: swap(Lam, Bt); swap(b, d)
     c := d / b; Lam_i += c Bt_i; if f: L := r + 1 - L; Bt := x * Bt   (cyclic, mod x^(t+1) - 1)
   Lam is a nonzero scalar multiple of the textbook locator.
   The update runs over i = 0..update_top(r) = ceil(r/2) (``bm_bound="half"``, round 3b) instead
   of 0..min(r+1, t) (``"full"``); see :func:`update_top` for the promise-specific proof.  The
   model ASSERTS on every step that every omitted product c*Bt_i is 0.
B. Omega_k := sum_{i<=k} Lam_i S_{k-i}, k = 0..t-1, stored IN PLACE in the S registers
   (:func:`omega_inplace_forward`): g = 1/Lam_0 (Lam_0 is a nonzero scalar, not 1); for
   k = t-1..0 (descending, so S_{k-i}, i >= 1, are still the original syndromes):
   S_k := Lam_0 S_k (tmp = Lam_0 S_k; S_k ^= g tmp = 0; swap), then S_k ^= sum_{i=1..k} Lam_i S_{k-i}.
   Uncompute (:func:`omega_inplace_reverse`): k = 0..t-1 ascending, the exact inverse.
C. Chien over j = 0..m-1 at x_j = alpha^-j: e_j = (x Omega(x)) / (x Lam'(x)) when Lam(x_j) = 0, else 0.
"""

from __future__ import annotations

import dataclasses

import numpy as np

MODULI = {2: 7, 3: 11, 4: 19, 5: 37, 6: 67, 7: 131, 8: 285, 9: 529, 10: 1033, 11: 2053, 12: 4179}


@dataclasses.dataclass(frozen=True)
class Params:
    """``m`` positions, ``n`` syndromes (t = n // 2 errors), field GF(2^degree), alpha = 2."""

    m: int = 4095
    n: int = 70
    degree: int = 12

    @property
    def t(self) -> int:
        return self.n // 2

    @property
    def modulus(self) -> int:
        return MODULI[self.degree]

    @property
    def order(self) -> int:
        return (1 << self.degree) - 1


class Field:
    def __init__(self, p: Params):
        self.p = p
        q = 1 << p.degree
        self.exp = [0] * (2 * p.order)
        self.log = [0] * q
        x = 1
        for k in range(p.order):
            self.exp[k] = x
            self.log[x] = k
            x <<= 1
            if x & q:
                x ^= p.modulus
        if x != 1:
            raise ValueError("alpha = 2 is not primitive for this modulus")
        for k in range(p.order, 2 * p.order):
            self.exp[k] = self.exp[k - p.order]

    def mul(self, a: int, b: int) -> int:
        return 0 if a == 0 or b == 0 else self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        return 0 if a == 0 else self.exp[self.p.order - self.log[a]]


def syndromes(f: Field, error: dict[int, int]) -> list[int]:
    p = f.p
    out = []
    for i in range(p.n):
        s = 0
        for j, v in error.items():
            s ^= f.mul(v, f.exp[((i + 1) * j) % p.order])
        out.append(s)
    return out


def update_top(r: int, t: int, bm_bound: str = "half") -> int:
    """Last index of the BM update ``Lam_i += c Bt_i`` at step r (0-based).

    ``"full"``: min(r+1, t), the support bound of the cyclic window.  ``"half"``: ceil(r/2) (<= the
    full bound for every r <= 2t-1).  Proof that the omitted products c*Bt_i (i > ceil(r/2)) are 0
    for every promised input (syndromes of <= t errors), with L the length BEFORE step r:
      * c = 0: every omitted product is 0, even where the cyclic Bt has wrapped.
      * c != 0, no swap: then d != 0, so no swap means 2L > r, i.e. L >= floor(r/2) + 1.  The Bt
        used is x^(r - r') B (r' the step of the last length change, B the locator before it, deg B
        <= L_B, L = r' + 1 - L_B), so deg Bt <= r - r' + L_B = r + 1 - L <= ceil(r/2).
      * swap: the Bt used is the old Lam, deg <= L <= floor(r/2) (swap needs 2L <= r).
    The degree bounds are those of the textbook (unbounded) BM; the cyclic window equals it
    whenever c != 0 (no wrap is read; ``test_bound_windows``).  It is promise-specific: it is
    asserted here, per step, by :func:`bm_forward`.
    """

    if bm_bound == "full":
        return min(r + 1, t)
    if bm_bound == "half":
        return min((r + 1) // 2, t)
    raise ValueError(f"unknown bm_bound {bm_bound!r}")


def bm_forward(f: Field, S: list[int], trace=None, bm_bound: str = "half"):
    """Steps A.  Returns (Lam, Bt, b, L, slots, flags); asserts the static bounds.

    With ``bm_bound="half"`` the update is restricted to i <= ceil(r/2) and every omitted
    product c*Bt_i is asserted to be 0 (so Lam is identical to the ``"full"`` result).
    """

    p = f.p
    t = p.t
    W = t + 1
    Lam = [0] * W
    Lam[0] = 1
    Bt = [0] * W
    Bt[1 % W] = 1
    b = 1
    L = 0
    slots, flags = [], []
    for r in range(p.n):
        top = min(r, t)
        d = 0
        for i in range(top + 1):
            d ^= f.mul(Lam[i], S[r - i])
        slots.append(d)
        fl = int(d != 0 and 2 * L <= r)
        if r == p.n - 1:
            # Last step never swaps for <= t errors: a swap needs 2L <= n-1 (so L <= t-1 for
            # n = 2t, L <= t for n = 2t+1) and gives L' = n - L >= t+1 > t = max final L.
            assert fl == 0, "last-step swap: more than t errors"
        flags.append(fl)
        sw_top = min(r + 1, t)
        if fl:
            for i in range(sw_top + 1):
                Lam[i], Bt[i] = Bt[i], Lam[i]
            b, d = d, b
        c = f.mul(d, f.inv(b))
        up_top = update_top(r, t, bm_bound)
        for i in range(up_top + 1):
            Lam[i] ^= f.mul(c, Bt[i])
        for i in range(up_top + 1, sw_top + 1):
            assert f.mul(c, Bt[i]) == 0, f"step {r}: omitted update product c*Bt_{i} != 0"
        if fl:
            L = r + 1 - L
        Bt = [Bt[(k - 1) % W] for k in range(W)]  # Bt := x * Bt (cyclic)
        if trace is not None:
            trace(r, Lam, Bt, b, L, fl)
    return Lam, Bt, b, L, slots, flags


def omega(f: Field, Lam: list[int], S: list[int]) -> list[int]:
    t = f.p.t
    out = []
    for k in range(t):
        acc = 0
        for i in range(k + 1):
            acc ^= f.mul(Lam[i], S[k - i])
        out.append(acc)
    return out


def omega_inplace_forward(f: Field, Lam: list[int], S: list[int]) -> list[int]:
    """Omega computed in place in a copy of the syndrome registers (the circuit's stage B)."""

    t = f.p.t
    g = f.inv(Lam[0])
    R = list(S)
    for k in reversed(range(t)):
        tmp = f.mul(Lam[0], R[k])
        R[k] ^= f.mul(g, tmp)  # zeroes R[k] when Lam_0 != 0
        R[k], tmp = tmp, R[k]
        assert tmp == 0, "Lam_0 == 0: in-place scaling impossible"
        for i in range(1, k + 1):
            R[k] ^= f.mul(Lam[i], R[k - i])
    return R


def omega_inplace_reverse(f: Field, Lam: list[int], R: list[int]) -> list[int]:
    """Exact inverse of :func:`omega_inplace_forward` (stage D): returns the original S[0..t-1]."""

    t = f.p.t
    g = f.inv(Lam[0])
    R = list(R)
    for k in range(t):
        for i in range(1, k + 1):
            R[k] ^= f.mul(Lam[i], R[k - i])
        tmp = f.mul(g, R[k])
        R[k] ^= f.mul(Lam[0], tmp)
        R[k], tmp = tmp, R[k]
        assert tmp == 0
    return R


def chien(f: Field, Lam: list[int], Om: list[int]) -> dict[int, int]:
    """Position loop with in-place constant multiplications, exactly as in the circuit."""

    p = f.p
    t = p.t
    lam = list(Lam)
    om = list(Om)
    out = {}
    for j in range(p.m):
        v = 0
        for x in lam:
            v ^= x
        u = 0
        for i in range(1, len(lam), 2):
            u ^= lam[i]
        w = 0
        for x in om:
            w ^= x
        if v == 0:
            e = f.mul(w, f.inv(u))
            if e:
                out[j] = e
        # multiply by alpha^-i (Lam_i) and alpha^-(k+1) (Omega_k)
        for i in range(len(lam)):
            lam[i] = f.mul(lam[i], f.exp[(-i * 1) % p.order])
        for k in range(len(om)):
            om[k] = f.mul(om[k], f.exp[(-(k + 1)) % p.order])
    return out


def chien_fast(f: Field, Lam: list[int], Om: list[int]) -> dict[int, int]:
    """Same result as :func:`chien` (direct evaluation at x_j = alpha^-j with numpy)."""

    p = f.p
    exp = np.array(f.exp[: p.order], dtype=np.int64)
    log = np.array(f.log, dtype=np.int64)
    j = np.arange(p.m, dtype=np.int64)

    def ev(coeffs, shift, odd_only=False):
        acc = np.zeros(p.m, dtype=np.int64)
        for i, c in enumerate(coeffs):
            if c == 0 or (odd_only and i % 2 == 0):
                continue
            acc ^= exp[(log[c] - (i + shift) * j) % p.order]
        return acc

    v = ev(Lam, 0)
    u = ev(Lam, 0, odd_only=True)
    w = ev(Om, 1)
    out = {}
    for jj in np.flatnonzero(v == 0).tolist():
        e = f.mul(int(w[jj]), f.inv(int(u[jj])))
        if e:
            out[jj] = e
    return out


def decode(f: Field, S: list[int], fast: bool = True) -> dict[int, int]:
    Lam, Bt, b, L, slots, flags = bm_forward(f, S)
    Om = omega(f, Lam, S)
    return (chien_fast if fast else chien)(f, Lam, Om)


def decode_phase(f: Field, S, M) -> tuple[dict[int, int], int]:
    e = decode(f, S)
    ph = 0
    for j, v in e.items():
        ph ^= bin(v & M[j]).count("1") & 1
    return e, ph


def random_error(f: Field, rng: np.random.Generator, weight: int) -> dict[int, int]:
    p = f.p
    pos = rng.choice(p.m, size=weight, replace=False).tolist()
    vals = rng.integers(1, 1 << p.degree, size=weight).tolist()
    return dict(zip(pos, vals))
