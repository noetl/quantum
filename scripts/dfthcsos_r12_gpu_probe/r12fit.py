"""Quantization-aware GPU fitter for (R, B, C) dfthcsos tables at brot bits (research scratch).

Loss (= official error_2^2 on unit rows u_rb and weights w_rbc):
    f = ||Xp^T Xp - Mp||_F^2,   Xp_(rc) = sum_b w_rbc K(u_rb),   K(u) = packed(u u^T)

Levenberg-Marquardt (Gauss-Newton + Jacobi-PCG).  Loss, gradient and the accept test are float64;
the CG Hessian actions are float32.  Two parameterisations of the rows:
  * "u": unit vectors, tangent steps,
  * "x": Givens angles of the official tree in word units (integers = the b-bit grid), with the
    analytic decode Jacobian; individual words or whole rows can be frozen on the grid.
Optional extra terms: LCU-norm penalty mu, rounding-sensitivity penalty nu, annealed grid pull tau.
"""

import math
import time

import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
F64, F32 = torch.float64, torch.float32


def t64(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float64), device=DEV).clone()


def mha(f):
    return 1e3 * math.sqrt(max(float(f), 0.0))


def unit(u):
    return u / u.norm(dim=-1, keepdim=True)


def lam_h2(w):
    return 0.25 * float((w.abs().sum(dim=1) ** 2).sum())


class Problem:
    def __init__(self, mp, m2, tree, brot):
        p = mp.shape[0]
        self.N = int(round((math.sqrt(8 * p + 1) - 1) / 2))
        self.mp = t64(mp)
        self.m2 = float(m2)
        ii, jj = np.triu_indices(self.N)
        self.i = torch.as_tensor(ii, device=DEV)
        self.j = torch.as_tensor(jj, device=DEV)
        self.sc = t64(np.where(ii == jj, 1.0, math.sqrt(2.0)))
        self.sc32 = self.sc.to(F32)
        self.edges = [(int(a), int(b)) for a, b in np.asarray(tree)]
        self.brot = int(brot)
        self.dth = math.pi / (1 << (self.brot - 1))  # radians per word unit

    def _sc(self, t):
        return self.sc32 if t.dtype == F32 else self.sc

    def atoms(self, u):
        return u[..., self.i] * u[..., self.j] * self._sc(u)

    def atoms_jvp(self, u, du):
        return (du[..., self.i] * u[..., self.j] + u[..., self.i] * du[..., self.j]) * self._sc(u)

    def atoms_vjp(self, u, gk):
        n = self.N
        v = gk / self._sc(gk)
        gm = torch.zeros(gk.shape[:-1] + (n, n), dtype=gk.dtype, device=DEV)
        gm[..., self.i, self.j] = v
        gm[..., self.j, self.i] = v
        return 2.0 * torch.matmul(gm, u.unsqueeze(-1)).squeeze(-1)

    def loss(self, u, w):
        x = torch.bmm(w.transpose(1, 2), self.atoms(u)).reshape(w.shape[0] * w.shape[2], -1)
        g = x @ x.T
        return float((g * g).sum() - 2.0 * ((x @ self.mp) * x).sum() + self.m2)

    def err(self, u, w):
        return mha(self.loss(u, w))

    # ---------------------------------------------------------------- tree <-> vectors
    def to_words_real(self, u):
        """Real-valued angles of u in word units (inverse of decode)."""
        shape = u.shape[:-1]
        v = unit(u).reshape(-1, self.N).clone()
        out = torch.zeros(v.shape[0], len(self.edges), dtype=F64, device=DEV)
        for k in range(len(self.edges) - 1, -1, -1):
            p, c = self.edges[k]
            a, b = v[:, p].clone(), v[:, c].clone()
            th = torch.atan2(b, a)
            out[:, k] = th
            cs, sn = th.cos(), th.sin()
            v[:, p] = cs * a + sn * b
            v[:, c] = -sn * a + cs * b
        return (out / self.dth).reshape(shape + (len(self.edges),))

    def decode(self, x, jac=False):
        shape = x.shape[:-1]
        th = x.reshape(-1, len(self.edges)) * self.dth
        cos, sin = th.cos(), th.sin()
        m, k = th.shape
        u = torch.zeros(self.N, m, dtype=F64, device=DEV)
        u[0] = 1.0
        jt = torch.zeros(self.N, k, m, dtype=F64, device=DEV) if jac else None
        for q, (p, c) in enumerate(self.edges):
            cs, sn = cos[:, q], sin[:, q]
            a, b = u[p].clone(), u[c].clone()
            if jac:
                if q:
                    ja, jb = jt[p, :q].clone(), jt[c, :q].clone()
                    jt[p, :q] = cs * ja - sn * jb
                    jt[c, :q] = sn * ja + cs * jb
                jt[p, q] = (-sn * a - cs * b) * self.dth
                jt[c, q] = (cs * a - sn * b) * self.dth
            u[p] = cs * a - sn * b
            u[c] = sn * a + cs * b
        uu = u.T.contiguous().reshape(shape + (self.N,))
        if not jac:
            return uu
        return uu, jt.permute(2, 1, 0).contiguous()  # (rows, angle, component)

    def aware_round(self, x, u_target, radius=2, passes=2):
        """Per-row integer words maximising |<u_target, decode(words)>| (exact coordinate sweeps)."""
        shape = x.shape
        xi = x.reshape(-1, shape[-1]).round().clone()
        ut = unit(u_target).reshape(-1, self.N)
        m, k = xi.shape
        near = (self.decode(xi) * ut).sum(1).abs()
        offs = torch.arange(-radius, radius + 1, dtype=F64, device=DEV)
        for _ in range(passes):
            u = torch.zeros(m, self.N, dtype=F64, device=DEV)
            u[:, 0] = 1.0
            pre = []
            for q, (p, c) in enumerate(self.edges):
                pre.append(u.clone())
                th = xi[:, q] * self.dth
                a, b = u[:, p].clone(), u[:, c].clone()
                u[:, p] = th.cos() * a - th.sin() * b
                u[:, c] = th.sin() * a + th.cos() * b
            t = ut.clone()
            sign = torch.where((u * t).sum(1) < 0, -1.0, 1.0).to(F64)
            for q in range(k - 1, -1, -1):
                p, c = self.edges[q]
                pj = pre[q]
                pp, pc, tp, tc = pj[:, p], pj[:, c], t[:, p].clone(), t[:, c].clone()
                base = (t * pj).sum(1) - tp * pp - tc * pc
                cand = xi[:, q:q + 1] + offs[None, :]
                th = cand * self.dth
                cs, sn = th.cos(), th.sin()
                ov = base[:, None] + tp[:, None] * (cs * pp[:, None] - sn * pc[:, None]) \
                    + tc[:, None] * (sn * pp[:, None] + cs * pc[:, None])
                best = (ov * sign[:, None]).argmax(1, keepdim=True)
                xi[:, q] = cand.gather(1, best).squeeze(1)
                th = xi[:, q] * self.dth
                t[:, p] = th.cos() * tp + th.sin() * tc
                t[:, c] = -th.sin() * tp + th.cos() * tc
        got = (self.decode(xi) * ut).sum(1).abs()
        worse = got < near
        xi[worse] = x.reshape(-1, k).round()[worse]
        return xi.reshape(shape)


def lm(pb, mode, z, w, steps, *, free=None, mu=6e-6, nu=0.0, tau=0.0, cg=50, lam=1e-2,
       max_seconds=None, peps=1e-8):
    """LM on (z, w).  mode 'u': z = unit rows; mode 'x': z = word-unit angles, `free` = bool mask
    of the angles that may move.  Returns (z, w, loss).  Deterministic up to GPU reductions."""
    r, b, c = w.shape
    z = unit(z) if mode == "u" else z.clone()
    w = w.clone()
    kap = 4.0 * pb.dth ** 2 / 12.0 * nu
    fm = None if free is None else free.to(F64)
    t0 = time.time()

    def mu_terms(wv):
        phi = torch.sqrt(wv * wv + peps)
        s = phi.sum(dim=1)
        return 0.25 * mu * float((s * s).sum()), s, wv / phi

    def nu_value(u, wv, arb):
        x3 = torch.bmm(wv.transpose(1, 2), pb.atoms(u))
        grr = torch.bmm(x3, x3.transpose(1, 2))
        return kap * float((torch.bmm(wv, grr) * wv * arb[..., None]).sum())

    f = float("nan")
    for _ in range(int(steps)):
        J = None
        arb = None
        if mode == "x":
            u, J = pb.decode(z, jac=True)
            jn = (J * J).sum(2).reshape(r, b, -1)  # |du/dx_j|^2
            if kap:
                jf = jn if fm is None else jn * fm
                arb = jf.sum(2) / pb.dth ** 2
        else:
            u = z
            if kap:
                _, Ju = pb.decode(pb.to_words_real(u), jac=True)
                arb = (Ju * Ju).sum(dim=(1, 2)).reshape(r, b) / pb.dth ** 2
                del Ju
        k = pb.atoms(u)
        x3 = torch.bmm(w.transpose(1, 2), k)
        X = x3.reshape(r * c, -1)
        G = X @ X.T
        XM = X @ pb.mp
        f = float((G * G).sum() - 2.0 * (XM * X).sum() + pb.m2)
        gX = (4.0 * (G @ X - XM)).reshape(r, c, -1)
        del XM
        pmu, ps, pd = mu_terms(w)
        obj = f + pmu
        gw_extra = 0.5 * mu * ps[:, None, :] * pd
        A32 = grr = None
        if kap:
            grr = torch.bmm(x3, x3.transpose(1, 2))
            A = torch.bmm((w * arb[..., None]).transpose(1, 2), w)
            gX = gX + 2.0 * kap * torch.bmm(A, x3)
            gw_nu = torch.bmm(w, grr) * arb[..., None]
            obj += kap * float((gw_nu * w).sum())
            gw_extra = gw_extra + 2.0 * kap * gw_nu
            A32 = (2.0 * kap * A).to(F32)
        gk = torch.bmm(w, gX)
        gw = torch.bmm(k, gX.transpose(1, 2)) + gw_extra
        del gX
        gu = pb.atoms_vjp(u, gk)
        del gk
        xn = (x3 * x3).sum(2)  # (r, c)
        xk = torch.bmm(k, x3.transpose(1, 2))
        dw_diag = 4.0 * (xk * xk + xn[:, None, :]) + 0.5 * mu * pd * pd
        if kap:
            dw_diag = dw_diag + 2.0 * kap * arb[..., None] * torch.diagonal(grr, dim1=1, dim2=2)[:, None, :]
        row_curv = 8.0 * torch.einsum("rbc,rc->rb", w * w, xn)
        pull = None
        if mode == "u":
            gz = gu - u * (u * gu).sum(2, keepdim=True)
            dz_diag = row_curv[..., None].expand_as(z).clone()
        else:
            gz = torch.bmm(J, gu.reshape(r * b, -1, 1)).reshape(r, b, -1)
            dz_diag = row_curv[..., None] * jn
            if tau:
                pull = tau * row_curv[..., None] * jn
                anchor = z.round()
                gz = gz + 2.0 * pull * (z - anchor)
                obj += float((pull * (z - anchor) ** 2).sum())
                dz_diag = dz_diag + 2.0 * pull
            if fm is not None:
                gz = gz * fm
        del gu
        floor = 1e-10 * max(float(dw_diag.max()), float(dz_diag.max()), 1e-300)
        dw_diag = dw_diag.clamp_min(floor)
        dz_diag = dz_diag.clamp_min(floor)
        u32, w32, k32, X32, G32 = u.to(F32), w.to(F32), k.to(F32), X.to(F32), G.to(F32)
        J32 = J.to(F32) if J is not None else None
        pd32 = pd.to(F32)
        grr32 = (2.0 * kap * grr).to(F32) if kap else None
        arb32 = arb.to(F32) if kap else None
        fm32 = fm.to(F32) if fm is not None else None
        pull32 = (2.0 * pull).to(F32) if pull is not None else None
        del J

        def hv(pz, pw):
            a, q = pz.to(F32), pw.to(F32)
            if mode == "u":
                du = a
            else:
                if fm32 is not None:
                    a = a * fm32
                du = torch.bmm(a.reshape(r * b, 1, -1), J32).reshape(r, b, -1)
            dx3 = torch.bmm(w32.transpose(1, 2), pb.atoms_jvp(u32, du)) + torch.bmm(q.transpose(1, 2), k32)
            dX = dx3.reshape(r * c, -1)
            hx = (4.0 * ((X32 @ dX.T) @ X32 + G32 @ dX)).reshape(r, c, -1)
            if kap:
                hx = hx + torch.bmm(A32, dx3)
            hu = pb.atoms_vjp(u32, torch.bmm(w32, hx))
            hw = torch.bmm(k32, hx.transpose(1, 2))
            if mu:
                hw = hw + 0.5 * mu * pd32 * (pd32 * q).sum(1, keepdim=True)
            if kap:
                hw = hw + torch.bmm(q, grr32) * arb32[..., None]
            if mode == "u":
                hz = hu - u32 * (u32 * hu).sum(2, keepdim=True)
            else:
                hz = torch.bmm(J32, hu.reshape(r * b, -1, 1)).reshape(r, b, -1)
                if pull32 is not None:
                    hz = hz + pull32 * a
                if fm32 is not None:
                    hz = hz * fm32
            return hz.to(F64) + lam * dz_diag * pz, hw.to(F64) + lam * dw_diag * pw

        accepted = False
        while True:
            vz, vw = torch.zeros_like(gz), torch.zeros_like(gw)
            rz_, rw_ = -gz, -gw
            mz, mw = 1.0 / ((1.0 + lam) * dz_diag), 1.0 / ((1.0 + lam) * dw_diag)
            yz, yw = rz_ * mz, rw_ * mw
            pz, pw = yz.clone(), yw.clone()
            rho = float((rz_ * yz).sum() + (rw_ * yw).sum())
            rho0 = rho
            for _ in range(cg):
                az, aw = hv(pz, pw)
                pap = float((pz * az).sum() + (pw * aw).sum())
                if not pap > 0:
                    break
                al = rho / pap
                vz += al * pz
                vw += al * pw
                rz_ -= al * az
                rw_ -= al * aw
                yz, yw = rz_ * mz, rw_ * mw
                new = float((rz_ * yz).sum() + (rw_ * yw).sum())
                if new < 1e-12 * rho0:
                    break
                pz = yz + (new / rho) * pz
                pw = yw + (new / rho) * pw
                rho = new
            if mode == "u":
                zt = unit(z + vz)
                ut = zt
            else:
                zt = z + (vz if fm is None else vz * fm)
                ut = pb.decode(zt)
            wt = w + vw
            ft = pb.loss(ut, wt)
            ot = ft + mu_terms(wt)[0]
            if kap:
                ot += nu_value(ut, wt, arb)
            if pull is not None:
                ot += float((pull * (zt - anchor) ** 2).sum())
            if ot < obj:
                z, w, f = zt, wt, ft
                lam = max(lam / 3.0, 1e-7)
                accepted = True
                break
            lam *= 4.0
            if lam > 1e6:
                break
        if not accepted or (max_seconds and time.time() - t0 > max_seconds):
            break
    u = z if mode == "u" else pb.decode(z)
    return z, w, pb.loss(u, w)


def nu_for_fraction(pb, u, w, frac):
    """nu such that the rounding-sensitivity penalty equals frac * loss at (u, w)."""
    if not frac:
        return 0.0
    r, b, c = w.shape
    _, Ju = pb.decode(pb.to_words_real(u), jac=True)
    arb = (Ju * Ju).sum(dim=(1, 2)).reshape(r, b) / pb.dth ** 2
    x3 = torch.bmm(w.transpose(1, 2), pb.atoms(u))
    grr = torch.bmm(x3, x3.transpose(1, 2))
    s = 4.0 * pb.dth ** 2 / 12.0 * float((torch.bmm(w, grr) * w * arb[..., None]).sum())
    return frac * pb.loss(u, w) / s


def quantize(pb, u, w, *, unit_kind, stages, steps, mu, nu, tau_max=0.0, cg=40, log=None,
             abort_above=None, deadline=None, order="desc"):
    """Progressive snapping to the grid with LM refits of everything still free.

    unit_kind 'row': whole rows, error-aware words; 'word': single angle words, nearest value,
    most sensitive first.  Returns (integer words as float tensor R x B x N-1, w, grid loss)."""
    r, b, c = w.shape
    x = pb.to_words_real(u)
    k = x.shape[-1]
    free = torch.ones(r, b, k, dtype=torch.bool, device=DEV)
    units = r * b if unit_kind == "row" else r * b * k
    fixed = 0
    t0 = time.time()
    for st in range(stages):
        target = int(math.ceil(units * (st + 1) / stages))
        need = target - fixed
        if need > 0:
            dec, J = pb.decode(x, jac=True)
            if unit_kind == "row":
                xi = pb.aware_round(x, dec)
                grid = pb.decode(xi)
                sens = (grid - dec).norm(dim=2) * w.norm(dim=2)
                sens[~free.any(2)] = -1.0
                pick = torch.topk(sens.reshape(-1), need).indices
                rows = torch.zeros(r * b, dtype=torch.bool, device=DEV)
                rows[pick] = True
                rows = rows.reshape(r, b)
                x = torch.where(rows[..., None], xi, x)
                free = free & ~rows[..., None]
            else:
                x3 = torch.bmm(w.transpose(1, 2), pb.atoms(dec))
                xn = (x3 * x3).sum(2)
                curv = torch.einsum("rbc,rc->rb", w * w, xn)
                jn = (J * J).sum(2).reshape(r, b, k)
                sens = curv[..., None] * jn * ((x - x.round()) ** 2 + 1e-4)
                if order == "asc":  # cheapest words first
                    sens = 1.0 / (sens + 1e-300)
                elif order == "amp":  # largest decode amplitude first, whatever the residual
                    sens = curv[..., None] * jn
                sens[~free] = -1.0
                pick = torch.topk(sens.reshape(-1), need).indices
                sel = torch.zeros(r * b * k, dtype=torch.bool, device=DEV)
                sel[pick] = True
                sel = sel.reshape(r, b, k)
                x = torch.where(sel, x.round(), x)
                free = free & ~sel
            del J
            fixed = target
        frac = (st + 1) / stages
        last = st == stages - 1
        tau = 0.0 if (unit_kind == "row" or last) else tau_max * frac ** 2
        n_steps = steps if not last else max(steps, 15)
        x, w, f = lm(pb, "x", x, w, n_steps, free=free, mu=mu,
                     nu=0.0 if last else nu * (1.0 - frac), tau=tau, cg=cg, lam=1e-3)
        e = mha(f)
        if log and ((st + 1) % max(1, stages // 8) == 0 or last):
            log(f"    {unit_kind} stage {st + 1}/{stages} frozen {fixed}/{units} err2 {e:.3f} "
                f"lam_h2 {lam_h2(w):.1f} ({time.time() - t0:.0f}s)")
        if abort_above is not None and e > abort_above:
            if log:
                log(f"    abandoned at stage {st + 1}: err2 {e:.3f} > {abort_above:.2f}")
            return None, w, f
        if deadline is not None and time.time() > deadline:
            if log:
                log(f"    abandoned at stage {st + 1}: arm deadline")
            return None, w, f
    xi = x.round()
    return xi, w, pb.loss(pb.decode(xi), w)
