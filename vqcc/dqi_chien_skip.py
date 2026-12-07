"""Skip the Chien body at k <= n fixed positions by folding their mask words into the syndrome.

The target phase is ``<e, M> = sum_j popcount(e_j & M_j)`` (mod 2) and ``S = H e`` with
``H_ij = alpha^((i+1) j)``.  Let ``J = {0, .., k-1}``.  The k x k block of H on J and syndromes
``0..k-1`` is a scaled Vandermonde matrix with distinct nodes, so it is invertible and there is a
unique ``a`` supported on the first k syndromes with ``(H^T a)_j = M_j`` for j in J.  With
``M' = M + H^T a``::

    <e, M> = <H e, a> + <e, M'> = <S, a> + <e, M'>,      M'_j = 0 for j in J,

for EVERY error e (also with errors on J).  ``(-1)^<S,a>`` is a Z on syndrome qubits conditioned
on classical parities of M, and the Chien scan runs with the masks M' and omits the body on J.

Compared with the scan over all positions with the masks M, on a decoder output ``ee`` (the error
the scan finds from (Lambda, Omega)) the phase differs by exactly ``<S + H ee, a>``: nothing when
``ee`` reproduces the syndrome (every correct decode), a mask-dependent bit when the decoder is
already wrong.  There the new phase error is ``<e + ee, M'>``: probability 1/2 over uniform M, or
0 if ``e + ee`` is supported on J; the old one is ``<e + ee, M>``, probability 1/2.  Qubit values
are unchanged for every input (the body is compute / phase / uncompute).

Everything here is classical and build-time: the matrices are constants, so the circuit computes
``a`` and ``M'`` with CNOTs on classical bits only (:class:`Rows`).
"""

from __future__ import annotations

import numpy as np

from vqcc.dqi_decoder_model import Field

CHUNK = 8
"""Bits per parity table (four-Russians): each row is an XOR of one table bit per chunk."""


def coefficients(f: Field, k: int):
    """``(mu, lam)`` for ``J = {0..k-1}`` over the field of ``f`` (nodes ``x_j = alpha^j``).

    ``mu[q][i]`` (q in J, i < k): an error supported on J is ``e_q = sum_i mu[q][i] S_i``.
    ``lam[j - k][q]`` (j >= k): the syndromes ``0..k-1`` of an error v at j equal those of the
    errors ``lam[j - k][q] v`` at the positions q in J."""

    p = f.p
    if not 0 <= k <= min(p.n, p.m):
        raise ValueError(f"k={k} must be in 0..min(n, m) = {min(p.n, p.m)}")
    x = [f.exp[j % p.order] for j in range(p.m)]
    P = [1]  # prod_{q in J} (z + x_q), low degree first
    for q in range(k):
        nxt = [0] + P
        for i, c in enumerate(P):
            nxt[i] ^= f.mul(c, x[q])
        P = nxt
    mu, scale = [], []
    for q in range(k):
        quo = [0] * k  # P(z) / (z + x_q) by synthetic division
        carry = 0
        for i in range(k, 0, -1):
            carry = P[i] ^ f.mul(carry, x[q])
            quo[i - 1] = carry
        den = 0
        for c in reversed(quo):
            den = f.mul(den, x[q]) ^ c
        w = f.inv(f.mul(den, x[q]))
        scale.append(w)
        mu.append([f.mul(c, w) for c in quo])
    lam = []
    for j in range(k, p.m):
        val = 0
        for c in reversed(P):
            val = f.mul(val, x[j]) ^ c
        head = f.mul(x[j], val)
        lam.append([f.mul(f.mul(head, f.inv(x[j] ^ x[q])), scale[q]) for q in range(k)])
    return mu, lam


class Rows:
    """The GF(2) rows over the ``k * degree`` bits of ``M_J`` (bit ``q * degree + c`` = bit c of
    ``M_q``): ``a[i * degree + b]`` is bit b of ``a_i``; ``corr[(j - k) * degree + b]`` is bit b of
    ``M'_j + M_j``.  Each row is stored as one table index per :data:`CHUNK` bits."""

    def __init__(self, f: Field, k: int):
        d = f.p.degree
        self.k, self.degree, self.bits = k, d, k * d
        mu, lam = coefficients(f, k)
        times = np.array([[f.mul(c, 1 << b) for b in range(d)] for c in range(1 << d)],
                         dtype=np.int64)

        def chunked(const):  # const[r, q] = field constant of row block r at position q
            const = np.asarray(const, dtype=np.int64).reshape(-1, k)
            words = times[const].transpose(0, 2, 1)  # [r, b, q]
            row_bits = ((words[..., None] >> np.arange(d)) & 1).reshape(len(const) * d, k * d)
            pad = -self.bits % CHUNK
            row_bits = np.pad(row_bits, ((0, 0), (0, pad)))
            return (row_bits.reshape(len(row_bits), -1, CHUNK) << np.arange(CHUNK)).sum(axis=2)

        self.chunks = (self.bits + CHUNK - 1) // CHUNK
        if k:
            self.a = chunked([[mu[q][i] for q in range(k)] for i in range(k)])
            self.corr = chunked(lam) if lam else np.zeros((0, self.chunks), dtype=np.int64)
        else:
            self.a = np.zeros((0, 0), dtype=np.int64)
            self.corr = np.zeros((f.p.m * d, 0), dtype=np.int64)

    def apply(self, rows: np.ndarray, M: np.ndarray) -> np.ndarray:
        """Classical evaluation: ``M`` [shots, m] -> words [shots, len(rows) / degree] (tests)."""

        d = self.degree
        M = np.asarray(M, dtype=np.int64)
        mb = ((M[:, :self.k, None] >> np.arange(d)) & 1).reshape(len(M), self.bits)
        mb = np.pad(mb, ((0, 0), (0, -self.bits % CHUNK)))
        mc = (mb.reshape(len(M), self.chunks, CHUNK) << np.arange(CHUNK)).sum(axis=2)
        parity = np.array([bin(v).count("1") & 1 for v in range(1 << CHUNK)], dtype=np.int64)
        out = np.zeros((len(M), len(rows)), dtype=np.int64)
        for c in range(self.chunks):
            out ^= parity[rows[None, :, c] & mc[:, c:c + 1]]
        return (out.reshape(len(M), len(rows) // d, d) << np.arange(d)).sum(axis=2)

    def fold(self, S: np.ndarray, M: np.ndarray):
        """-> (<S, a> [shots] as bool, M' [shots, m]) for tapes S [shots, n] and masks M: on a
        decoder output ``ee`` the circuit's phase is ``<S, a> + <ee, M'>``.  k = 0: (False, M)."""

        S, Mp = np.asarray(S, dtype=np.int64), np.array(M, dtype=np.int64)
        x = np.bitwise_xor.reduce(S[:, :self.k] & self.apply(self.a, Mp), axis=1)
        Mp[:, self.k:] ^= self.apply(self.corr, Mp)
        Mp[:, :self.k] = 0
        return ((x[:, None] >> np.arange(self.degree)) & 1).sum(axis=1) % 2 == 1, Mp


class Emitter:
    """The classical-bit side of the circuit: parity tables of ``M_J``, the Z gates of
    ``(-1)^<S,a>`` and the 12-bit mask ``M'_j`` of each scanned position."""

    def __init__(self, b, field: Field, k: int, E, S):
        self.b = b
        self.rows = Rows(field, k)
        self.E = E
        d = self.rows.degree
        src = [E[q][c] for q in range(k) for c in range(d)]
        self.tables = []
        for c in range(self.rows.chunks):
            group = src[c * CHUNK:(c + 1) * CHUNK]
            tab = b.alloc_bits((1 << len(group)) - 1)  # entry v at tab[v - 1] = parity(v & chunk)
            b.bit_store(tab, False)
            for v in range(1, 1 << len(group)):
                top = v.bit_length() - 1
                rest = v ^ (1 << top)
                if rest:
                    b.cx(tab[rest - 1], tab[v - 1])
                b.cx(group[top], tab[v - 1])
            self.tables.append(tab)
        self.mask = b.alloc_bits(d)
        for i in range(k):
            b.bit_store(self.mask, False)
            self._accumulate(self.rows.a[i * d:(i + 1) * d])
            b.cz(self.mask, S[i])

    def _accumulate(self, rows):
        """``mask[bit] ^= parity(rows[bit] & M_J)``."""

        for bit, row in enumerate(rows):
            for c, v in enumerate(row.tolist()):
                if v:
                    self.b.cx(self.tables[c][v - 1], self.mask[bit])

    def position_mask(self, j: int):
        """The classical bits holding ``M'_j`` (j >= k), valid until the next call."""

        d, k = self.rows.degree, self.rows.k
        self.b.bit_store(self.mask, False)
        self.b.cx(self.E[j], self.mask)
        self._accumulate(self.rows.corr[(j - k) * d:(j - k + 1) * d])
        return self.mask

    def release(self):
        for tab in self.tables:
            self.b.free(tab)
        self.b.free(self.mask)
        self.tables = []
