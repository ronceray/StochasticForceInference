r"""Overdamped diffusion field after a linear force fit: ``infer_diffusion_linear(method="drift-corrected")``.

Private module behind :meth:`SFI.OverdampedLangevinInference.infer_diffusion_linear` (its default method), with the
frame-t combination of the force preset (:mod:`SFI.inference._oli_instrument`).  The variance bound of the constant
:math:`\bar D` with the localisation noise unknown, which the efficient lag weights attain, is that of Aït-Sahalia,
Mykland & Zhang (Rev. Financ. Stud., 2005, Prop. 2).

Residuals
    :math:`r_t = \Delta Y_t - \Delta t\,[\hat F_{\rm raw}(Y_t) + \hat F_{\rm raw}(Y_{t+1})]/2` of the linear force fit,
    on the features at the observed positions (:math:`C_{\rm raw} = E^{-1} C` after ``preset="instrument"``).  With
    white localisation noise :math:`r` is MA(1) up to :math:`O(\Delta t^2)`: :math:`\gamma_0 = 2\Delta t\,\bar D +
    2\Lambda + \tfrac{\Delta t^2}{2}\langle J\Lambda J^\top\rangle`, :math:`\gamma_1 = -\Lambda + \tfrac{\Delta
    t^2}{4}\langle J\Lambda J^\top\rangle` (:math:`J` the fitted force's Jacobian, single-particle bases).

Constant :math:`\bar D` and :math:`\hat\Lambda`
    Whittle-efficient lag weights :math:`W_m = \kappa_1 c_m + \kappa_2 (c_{m-1} + c_{m+1})/2` on the residual lag
    products, in the generalized eigenbasis of :math:`(2\Delta t\bar D, \hat\Lambda)`, with the MA(1) roots of each
    component (conditional sum of squares); the :math:`\langle J\Lambda J^\top\rangle` pattern removed exactly.

Noise-robust field
    :math:`z_t = r_t r_t^\top + \mathcal A[r_t r_{t+1}^\top + r_{t+1} r_t^\top] - 2(\hat\Lambda -
    \mathcal A[\hat\Lambda])`, :math:`E[z_t\,|\,X] = 2\Delta t\,D(X_t) + \Delta t^2 LD`, with :math:`\mathcal A` the
    element-wise :math:`\alpha^*_{kl} = -(g_{0k}g_{1l} + g_{1k}g_{0l})/(g_{0k}g_{0l} + 3g_{1k}g_{1l})` in the local
    generalized eigenbasis of :math:`(\Gamma_0(x), \hat\Lambda)` (minimum long-run variance of the stencil).
    Instrument:
    the force's past-frame filter :math:`\sum_{j\ge1} j\theta^{j-1} b(Y_{t-j})`; regressor: the trapezoid
    :math:`[b(Y_t) + b(Y_{t+1})]/2` (matches the :math:`\Delta t^2 LD` term); Fisher weights of the stencil at a pilot
    field (frame :math:`t-1`); noise map :math:`C = E\,C_{\rm raw}` (exact on spans closed under
    :math:`\hat\Lambda:\nabla\nabla`, else the forward-noise L2 map); level fix: the GLS control variate with the
    efficient :math:`\bar D` (:math:`\Delta = \bar D - \langle\bar b\rangle C`, mean zero).

Frame t (the λ = 0 rule)
    The same-frame clean field (:math:`z_t = r_t r_t^\top`, :math:`\Lambda = 0` assumed, instrument :math:`b(Y_t)`, no
    noise map): unbiased and sharper on clean data, biased by :math:`2\Lambda` under noise.  Combined with the
    noise-robust field as the force (:mod:`SFI.inference._oli_instrument`): :math:`C = C_R + c\,d`,
    :math:`d = -SV^+\Delta`,
    :math:`c = \min(1, 1/\varphi_0, {\rm tr}(QV_0)/d^\top Qd)` (Mallows' weight capped by the Hausman overdispersion),
    covariance :math:`V_R - (2c - c^2\varphi_0)V_0 + c^2(dd^\top - \varphi_0 V_0)_+`, from the long-run covariance of
    the stacked per-frame rows.

Uniform sampling, one frame interval, localisation noise independent between frames; feature rows are evaluated in blocks of frames when they exceed the memory budget."""
from __future__ import annotations

import numpy as np

from SFI.inference import _oli_instrument as _oi

THETA_MAX, RTOL, CLOSURE_TOL, FWD_DRAWS = _oi.THETA_MAX, _oi.RTOL, _oi.CLOSURE_TOL, _oi.FWD_DRAWS  # shared
TAIL = 1e-10               # long-run window: lags holding all but TAIL of the filters' weight
CHUNK_FRAMES = 1 << 15     # frames per chunk of the field passes (memory only)
N_CLOSURE_PTS = 400        # observed positions sampled for the closure fit


# --------------------------------------------------------------------------- MA(1) algebra and filters

def _c_coef(tk, tl, m):
    """c_m = sum_j tk^|j| tl^|m-j| (Fourier coefficients of 1 / (|1 - tk z|^2 |1 - tl z|^2), up to normalisation)."""
    m = abs(int(m))
    tk, tl = float(tk), float(tl)
    if abs(tk - tl) < 1e-12:
        t = 0.5 * (tk + tl)
        return t ** m * (m + (1.0 + t * t) / (1.0 - t * t))
    return (tk ** (m + 1) - tl ** (m + 1)) / (tk - tl) + (tk ** m + tl ** m) * tk * tl / (1.0 - tk * tl)


def _kappas(tk, tl, target):
    """(kappa_1, kappa_2) of W_m = k1 c_m + k2 (c_{m-1} + c_{m+1}) / 2 with W_0, W_1 fixed: D (1, 1), Lam (0, -1/2)."""
    c0, c1, c2 = (_c_coef(tk, tl, m) for m in range(3))
    A = np.array([[c0, c1], [c1, 0.5 * (c0 + c2)]])
    return np.linalg.solve(A, np.asarray({"D": (1.0, 1.0), "L": (0.0, -0.5)}[target], dtype=float))


def _burn(theta):
    """Lags holding all but TAIL of the weight of (|m| + K) theta^|m| (the long-run window)."""
    a = abs(float(theta))
    if a == 0.0:
        return 1
    J = 1
    while (J + 1) * a ** J * (1.0 - a) + a ** (J + 1) > TAIL:
        J += 1
    return J + 1


def _sym_exp(x, th):
    """s_t = sum_m th^|m| x_{t+m} along axis 0 (zeros outside), O(N)."""
    if th == 0.0:
        return x.copy()
    from scipy.signal import lfilter

    f = lfilter([1.0], [1.0, -th], x, axis=0)
    b = lfilter([1.0], [1.0, -th], x[::-1], axis=0)[::-1]
    return f + b - x


def _wfilter(x, tk, tl, k1, k2):
    """y_t = sum_m W_m x_{t+m}, W_m = k1 c_m + k2 (c_{m-1} + c_{m+1}) / 2; x zero-filled, axis 0."""
    s = _sym_exp(_sym_exp(x, tl), tk)
    y = k1 * s
    if k2 != 0.0:
        y[1:] += 0.5 * k2 * s[:-1]
        y[:-1] += 0.5 * k2 * s[1:]
    return y


def _box(x, K):
    """sum_{s=t-K}^{t+K} x_s along axis 0 (zeros outside), by cumulative sums."""
    T = x.shape[0]
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)])
    lo = np.clip(np.arange(T) - K, 0, T)
    hi = np.clip(np.arange(T) + K + 1, 0, T)
    return c[hi] - c[lo]


def _lrv(rows_list, K):
    """sum_{|k| <= K} sum_t x_t x_{t+k}^T over datasets (rows (T, p), centred by the caller), uniform window."""
    S = 0.0
    for x in rows_list:
        x2 = np.asarray(x, dtype=float).reshape(x.shape[0], -1)
        S = S + x2.T @ _box(x2, K)
    S = np.atleast_2d(S)
    return 0.5 * (S + S.T)


def _filter_past(x, theta, zi=None):
    """y_t = sum_{j>=1} j theta^(j-1) x_{t-j} along axis 0 (the force fit's instrument filter), state carried."""
    from scipy.signal import lfilter

    den = np.array([1.0, -2.0 * theta, theta * theta])
    if zi is None:
        zi = np.zeros((2,) + x.shape[1:])
    return lfilter([0.0, 1.0], den, x, axis=0, zi=zi)


# --------------------------------------------------------------------------- constant D-bar / Lam-hat

def _gen_eig(S, L):
    """V with V S V^T = I and V L V^T = diag(mu) (S positive definite); (None, None) otherwise."""
    S = 0.5 * (S + S.T)
    w, U = np.linalg.eigh(S)
    if not np.all(np.isfinite(w)) or w.min() <= 0.0:
        return None, None
    Si = U @ np.diag(w ** -0.5) @ U.T
    mu, Q = np.linalg.eigh(Si @ (0.5 * (L + L.T)) @ Si)
    return Q.T @ Si, mu


def _lag_sums(res):
    """Zero-filled residuals and the lag-0 / lag-1 sums with their pair counts, per dataset."""
    out = []
    d = res[0].shape[-1]
    S0, S1 = np.zeros((d, d)), np.zeros((d, d))
    n0 = n1 = 0
    for r in res:
        ok = np.isfinite(r).all(-1)
        z = np.where(ok[..., None], r, 0.0)
        S0 += np.einsum("tpk,tpl->kl", z, z)
        k1 = ok[:-1] & ok[1:]
        P1 = np.einsum("tpk,tpl->kl", z[:-1] * k1[..., None], z[1:])
        S1 += P1 + P1.T
        n0 += int(ok.sum())
        n1 += int(k1.sum())
        out.append((z, ok))
    return out, S0, S1, n0, n1


def _jpattern_solve(K, h, L_base, D_base2h):
    """Remove the <J Lam J^T> noise pattern: Lam = (I - h^2/4 K)^-1 Lam_base;  2h D = 2h D_base - h^2 K : Lam."""
    if K is None:
        return L_base, D_base2h
    d = L_base.shape[0]
    lam = np.linalg.solve(np.eye(d * d) - 0.25 * h * h * K.reshape(d * d, d * d), L_base.ravel()).reshape(d, d)
    lam = 0.5 * (lam + lam.T)
    return lam, D_base2h - h * h * np.einsum("mnkl,kl->mn", K, lam)


def _theta_css(x, ok):
    """MA(1) root in [0, THETA_MAX] by conditional sum of squares (the concentrated Whittle likelihood)."""
    from scipy.optimize import minimize_scalar
    from scipy.signal import lfilter

    n = max(int(ok.sum()), 1)

    def f(th):
        e = lfilter([1.0], [1.0, -th], x, axis=0)
        return float(np.sum((e * ok) ** 2)) / n

    return float(minimize_scalar(f, bounds=(0.0, THETA_MAX), method="bounded", options=dict(xatol=1e-6)).x)


def _eff_pass(zs, V, th, S0, S1, n0, n1, K, h):
    """One efficient-weights pass in the basis V with roots th: (Lam, 2h D, per-dataset rows of the bases, V^-1)."""
    d = S0.shape[0]
    Vi = np.linalg.inv(V)
    rowsD, rowsL = [], []
    for z, ok in zs:
        zt = np.einsum("kl,tpl->tpk", V, z)
        T = zt.shape[0]
        fD, fL = np.zeros((T, d, d)), np.zeros((T, d, d))
        for k in range(d):
            for q in range(k, d):
                for tgt, out in (("D", fD), ("L", fL)):
                    k1, k2 = _kappas(th[k], th[q], tgt)
                    y = _wfilter(zt[:, :, q], th[k], th[q], k1, k2)
                    v = np.sum(zt[:, :, k] * y, axis=1)
                    if k != q:
                        v = 0.5 * (v + np.sum(zt[:, :, q] * _wfilter(zt[:, :, k], th[k], th[q], k1, k2), axis=1))
                    out[:, k, q] = out[:, q, k] = v
        rowsD.append(fD)
        rowsL.append(fL)
    St0, St1 = V @ S0 @ V.T, V @ S1 @ V.T
    QD, QL = sum(r.sum(0) for r in rowsD), sum(r.sum(0) for r in rowsL)
    eD = St0 / n0 + St1 / n1 + (QD - St0 - St1) / n0       # lags 0/1 by their own pair counts, control variates by n0
    eL = -0.5 * St1 / n1 + (QL + 0.5 * St1) / n0
    L_base, D_base2h = Vi @ eL @ Vi.T, Vi @ eD @ Vi.T
    lam, s2h = _jpattern_solve(K, h, 0.5 * (L_base + L_base.T), 0.5 * (D_base2h + D_base2h.T))
    return lam, s2h, rowsD, rowsL, Vi


def dbar_lambda(res, h, K=None):
    """Efficient constant D-bar and Lam-hat from residual arrays [(T, P, d)] (NaN = invalid), with their per-frame
    influence rows.  Pass 1: original basis, per-component roots; pass 2: the generalized eigenbasis of the pass-1
    (2h D-bar, Lam-hat).  Every pass is unbiased (roots and basis set the variance only)."""
    zs, S0, S1, n0, n1 = _lag_sums(res)
    if n0 == 0 or n1 == 0:
        raise ValueError("no pair of consecutive valid residuals")
    d = S0.shape[0]

    def roots(V):
        okc = np.concatenate([ok for _, ok in zs])
        return np.array([_theta_css(np.concatenate([np.einsum("l,tpl->tp", V[k], z) for z, _ in zs]), okc)
                         for k in range(d)])

    V = np.eye(d)
    th = roots(V)
    if d > 1:
        lam, s2h, *_ = _eff_pass(zs, V, th, S0, S1, n0, n1, K, h)
        V2, _mu = _gen_eig(s2h, lam)
        if V2 is not None:
            V, th = V2, roots(V2)
    lam, s2h, rowsD, rowsL, Vi = _eff_pass(zs, V, th, S0, S1, n0, n1, K, h)
    D = s2h / (2.0 * h)
    d2 = d * d
    Ainv = np.linalg.inv(np.eye(d2) - 0.25 * h * h * K.reshape(d2, d2)) if K is not None else None
    rD, rL = [], []
    for fD, fL, (_, ok) in zip(rowsD, rowsL, zs):
        nv = ok.sum(1)
        lb = np.einsum("ij,tjk,lk->til", Vi, fL, Vi)
        db = np.einsum("ij,tjk,lk->til", Vi, fD, Vi)
        if Ainv is not None:
            lr = (lb.reshape(-1, d2) @ Ainv.T).reshape(-1, d, d)
            dr = db - h * h * np.einsum("mnkl,tkl->tmn", K, lr)
        else:
            lr, dr = lb, db
        rD.append((dr / (2.0 * h) - nv[:, None, None] * D[None]) / n0)
        rL.append((lr - nv[:, None, None] * lam[None]) / n0)
    return dict(D=0.5 * (D + D.T), Lam=0.5 * (lam + lam.T), rowsD=rD, rowsL=rL, K_window=_burn(float(np.max(th))),
                theta=th.tolist(), n0=n0)


# --------------------------------------------------------------------------- field: stencil algebra

def _lrv_L(g0, g1, a):
    """Long-run variance factor of stencil element (k, l), independent Gaussian MA(1) components (g0, g1: (..., d))."""
    A0 = g0[..., :, None] * g0[..., None, :]
    A1 = g1[..., :, None] * g1[..., None, :]
    X = g0[..., :, None] * g1[..., None, :] + g1[..., :, None] * g0[..., None, :]
    return A0 + 2 * A1 + 4 * a * X + a * a * (2 * A0 + 6 * A1)


def _alpha_star(g0, g1):
    """Element-wise minimiser of _lrv_L: alpha_kl = -(g0_k g1_l + g1_k g0_l) / (g0_k g0_l + 3 g1_k g1_l)."""
    X = g0[..., :, None] * g1[..., None, :] + g1[..., :, None] * g0[..., None, :]
    return -X / (g0[..., :, None] * g0[..., None, :] + 3 * g1[..., :, None] * g1[..., None, :])


def _gen_eig_batch(G, L):
    """Per point V (n, d, d) with V G V^T = I, V L V^T = diag(mu) (G (n, d, d) positive definite, L (d, d))."""
    w, U = np.linalg.eigh(G)
    Si = np.einsum("nij,nj,nkj->nik", U, w ** -0.5, U)
    mu, Q = np.linalg.eigh(np.einsum("nij,jk,nkl->nil", Si, L, Si))
    return np.einsum("nji,njk->nik", Q, Si), mu


def _sym_op(V, a, M):
    """A[M] = V^-1 (a o (V M V^T)) V^-T, the element-wise operator a in the basis V (broadcast over leading axes)."""
    Vi = np.linalg.inv(V)
    T = np.einsum("...ij,...jk,...lk->...il", V, M, V) * a
    return np.einsum("...ij,...jk,...lk->...il", Vi, T, Vi)


def _mat_index(d):
    """Upper-triangle index pairs and the symmetric unit matrices E_kl."""
    iu = [(k, q) for k in range(d) for q in range(k, d)]
    Es = []
    for k, q in iu:
        E = np.zeros((d, d))
        E[k, q] = E[q, k] = 1.0
        Es.append(E)
    return iu, Es


class _Field:
    """Frame data and feature passes of the field fit: residual products, diffusion-basis rows (T, P, d, d, nb)."""

    def __init__(self, res_list, Bd_list, val_list, h, lam, Dbar, theta_I, chunk=CHUNK_FRAMES):
        self.Bd, self.h, self.theta_I, self.chunk = Bd_list, h, float(theta_I), chunk
        self.d = d = res_list[0].shape[-1]
        self.lam = 0.5 * (lam + lam.T)
        self.G0bar = 2.0 * h * Dbar + 2.0 * self.lam
        self.iu, self.Es = _mat_index(d)
        Vg, mug = _gen_eig(self.G0bar, self.lam)
        if Vg is None:
            Vg, mug = np.eye(d), np.zeros(d)
        self.Vg, self.a_g = Vg, _alpha_star(np.ones(d), -mug)
        self.pre = []
        for r, val in zip(res_list, val_list):
            okr = np.isfinite(r).all(-1)
            z = np.where(okr[..., None], r, 0.0)
            A = np.einsum("tpk,tpl->tpkl", z, z)
            B = np.zeros_like(A)
            B[:-1] = np.einsum("tpk,tpl->tpkl", z[:-1], z[1:])
            B[:-1] += np.swapaxes(B[:-1], -1, -2)
            okB = np.zeros_like(okr)
            okB[:-1] = okr[:-1] & okr[1:]
            self.pre.append(dict(T=r.shape[0], A=A, B=B, okB=okB, okA=okr, okY=np.asarray(val, bool)))

    def chunks(self, ds):
        """Per chunk: features at t (Bn), past-filtered instrument (I, okI), trapezoid regressor (bb, okb), features at
        t-1 (Bprev, okprev)."""
        p, Bfull = self.pre[ds], self.Bd[ds]
        T, ch = p["T"], self.chunk
        okY = p["okY"]
        ziI = ziN = None
        last = None
        for t0 in range(0, T, ch):
            t1 = min(T, t0 + ch)
            te = min(T, t1 + 1)
            Bc = Bfull[t0:te] * okY[t0:te, :, None, None, None]
            n = t1 - t0
            Bn = Bc[:n]
            Ins, ziI = _filter_past(Bn, self.theta_I, ziI)
            N, ziN = _filter_past(okY[t0:t1].astype(float), self.theta_I, ziN)
            okI = N > 0
            Ins = Ins / np.where(okI, N, 1.0)[..., None, None, None]
            bb = np.zeros_like(Bn)
            okb = np.zeros(Bn.shape[:2], bool)
            m = min(n, Bc.shape[0] - 1)
            bb[:m] = 0.5 * (Bc[:m] + Bc[1:m + 1])
            okb[:m] = okY[t0:t0 + m] & okY[t0 + 1:t0 + m + 1]
            Bprev = np.concatenate([last if last is not None else np.zeros_like(Bn[:1]), Bn[:-1]])
            okprev = np.concatenate([[last is not None], np.ones(n - 1, bool)])[:, None] & np.concatenate(
                [okY[t0 - 1:t0] if t0 > 0 else np.zeros((1,) + okY.shape[1:], bool), okY[t0:t1 - 1]])
            last = Bn[-1:].copy()
            yield dict(t0=t0, t1=t1, Bn=Bn, I=Ins, okI=okI, bb=bb, okb=okb, Bprev=Bprev, okprev=okprev,
                       A=p["A"][t0:t1], B=p["B"][t0:t1], okA=p["okA"][t0:t1], okB=p["okB"][t0:t1], okY=okY[t0:t1])

    def metric(self, c, pilot_C):
        """Local generalized eigenbasis of (Gamma_0(x), Lam-hat) at frame t-1: Gamma_0 = 2h D_p + 2 Lam-hat, D_p the
        pilot
        field; the global Gamma_0 where the pilot is not positive definite or the previous frame is missing."""
        d = self.d
        shp = c["Bn"].shape[:2]
        if pilot_C is None:
            Gx = np.broadcast_to(self.G0bar, shp + (d, d)).copy()
        else:
            Dp = c["Bprev"] @ pilot_C
            good = c["okprev"] & (np.linalg.eigvalsh(Dp).min(-1) > 0.0)
            Gx = np.where(good[..., None, None], 2.0 * self.h * Dp + 2.0 * self.lam, self.G0bar)
        V, mu = _gen_eig_batch(Gx.reshape(-1, d, d), self.lam)
        return V.reshape(shp + (d, d)), mu.reshape(shp + (d,))

    def variant(self, v, c, Vx, mux):
        """(z_t, weighted instrument Iw, d z / d Lam_kl list) of variant v ('ag', 'al' or 'clean') on chunk c."""
        lam, d = self.lam, self.d
        A, B = c["A"], c["B"]
        ones = np.ones_like(mux)
        if v == "ag":
            op = lambda M: _sym_op(self.Vg, self.a_g, M)                      # noqa: E731
            zt = A + op(B) - 2.0 * (lam - op(lam))
            aloc = float(np.mean(self.a_g[np.triu_indices(d)]))
            dz = [-2.0 * (E - op(E)) for E in self.Es]
            Ii, okv = c["I"], c["okb"] & c["okB"] & c["okI"]
        elif v == "al":
            al = _alpha_star(ones, -mux)
            op = lambda M: _sym_op(Vx, al, np.broadcast_to(M, B.shape))      # noqa: E731
            zt = A + op(B) - 2.0 * (lam - op(lam))
            aloc = al
            dz = [-2.0 * (E - op(E)) for E in self.Es]
            Ii, okv = c["I"], c["okb"] & c["okB"] & c["okI"]
        elif v == "clean":
            zt, aloc, dz = A, 0.0, []
            Ii, okv = c["Bn"], c["okb"] & c["okA"] & c["okY"]
        else:
            raise ValueError(v)
        om = 1.0 / (2.0 * _lrv_L(ones, -mux, aloc))
        VI = np.einsum("tpij,tpjka,tplk->tpila", Vx, Ii, Vx) * om[..., None]
        Iw = np.einsum("tpji,tpjka,tpkl->tpila", Vx, VI, Vx) * okv[..., None, None, None]
        return zt, Iw, dz, okv

    def accumulate(self, v, pilot_C):
        """G, M and d M / d Lam_kl of variant v."""
        G = M = JL = None
        for ds in range(len(self.pre)):
            for c in self.chunks(ds):
                Vx, mux = self.metric(c, pilot_C)
                zt, Iw, dz, _ = self.variant(v, c, Vx, mux)
                if G is None:
                    nb = Iw.shape[-1]
                    G, M, JL = np.zeros((nb, nb)), np.zeros(nb), np.zeros((nb, len(self.Es)))
                G += 2.0 * self.h * np.einsum("tpija,tpijb->ab", Iw, c["bb"])
                M += np.einsum("tpija,tpij->a", Iw, zt)
                for k, dzk in enumerate(dz):
                    JL[:, k] += (np.einsum("tpija,ij->a", Iw, dzk) if dzk.ndim == 2
                                 else np.einsum("tpija,tpij->a", Iw, dzk))
        return G, M, JL

    def rows(self, v, pilot_C, C_raw):
        """Per dataset: moment rows psi_t (T, nb), level rows sum_p b-bar_t C_raw (T, d, d), counts; mean of b-bar."""
        out, bsum, ntot = [], 0.0, 0
        for ds in range(len(self.pre)):
            psi, fr, nv = [], [], []
            for c in self.chunks(ds):
                Vx, mux = self.metric(c, pilot_C)
                zt, Iw, _, okv = self.variant(v, c, Vx, mux)
                bbv = c["bb"] * okv[..., None, None, None]
                psi.append(np.einsum("tpija,tpij->ta", Iw, zt - 2.0 * self.h * (c["bb"] @ C_raw)))
                fr.append(np.einsum("tpija,a->tij", bbv, C_raw))
                nv.append(okv.sum(1))
                bsum = bsum + np.einsum("tpija->ija", bbv)
                ntot += int(okv.sum())
            out.append((np.concatenate(psi), np.concatenate(fr), np.concatenate(nv)))
        return out, bsum / max(ntot, 1), ntot

    def feature_gram(self):
        """sum over valid frames and particles of b b^T (trace-normalised): the metric of the field's error."""
        Q = 0.0
        for ds in range(len(self.pre)):
            for c in self.chunks(ds):
                b = c["Bn"]
                Q = Q + np.einsum("tpija,tpijb->ab", b, b)
        return Q / max(np.trace(Q), 1e-300)


# --------------------------------------------------------------------------- diffusion-basis rows and noise map

def _rank2_program(basis):
    from SFI.integrate.integrand import ExprOperand, Integrand, Term
    from SFI.integrate.timeops import stream

    return Integrand(exprs=[ExprOperand(expr=basis, x=stream("X"), alias="B")],
                     terms=[Term(eq="imna->imna", ops=("B",))])


def _basis_rows(collection, basis, Y_list):
    """Per dataset (T, P, d, d, nb) rows of the diffusion basis on the frame grid (zero where invalid) and validity."""
    from SFI.integrate.api import integrate_rows

    rows = integrate_rows(collection, _rank2_program(basis), reduce_over_particles=False, weight_by_dt=False,
                          return_weights=True)
    out, val = [], []
    for k, Y in enumerate(Y_list):
        t, v, w = rows[k]
        t = np.asarray(t)
        A = np.zeros((Y.shape[0],) + tuple(np.shape(v)[1:]))
        A[t] = np.asarray(v, dtype=float)
        ok = np.zeros(Y.shape[:2], bool)
        ok[t] = np.asarray(w) > 0
        ok &= np.isfinite(Y).all(-1)
        A[~ok] = 0.0
        out.append(A)
        val.append(ok)
    return out, val


def _closure_map(basis, Y_list, val_list):
    """Lam -> (L, closure residual) with (Lam : grad grad) b_a = sum_c L_ac b_c on the span of a single-particle rank-2
    basis, fitted on sampled observed positions (L is linear in Lam)."""
    import jax
    import jax.numpy as jnp

    pts = []
    for Y, ok in zip(Y_list, val_list):
        idx = np.argwhere(ok)
        if idx.size:
            take = idx[np.linspace(0, len(idx) - 1, min(N_CLOSURE_PTS, len(idx))).astype(int)]
            pts.append(Y[take[:, 0], take[:, 1]])
    pts = np.concatenate(pts)[:N_CLOSURE_PTS]
    f = lambda x: basis(x[None])[0]                                         # noqa: E731  (d, d, nb)
    H = np.asarray(jax.vmap(jax.hessian(f))(jnp.asarray(pts)))             # (n, d, d, nb, d, d)
    Bp = np.asarray(jax.vmap(f)(jnp.asarray(pts)))
    nb = Bp.shape[-1]
    Bs = Bp.reshape(-1, nb)
    pinv = np.linalg.pinv(Bs)

    def L_of(L_):
        Ls = np.einsum("kl,nijakl->nija", L_, H).reshape(-1, nb)
        Lt = pinv @ Ls
        res = float(np.linalg.norm(Ls - Bs @ Lt) / max(np.linalg.norm(Ls), 1e-300)) if np.any(Ls) else 0.0
        return Lt.T, res

    return L_of


def _l2_map(Bd, Bk, val, chunk=CHUNK_FRAMES):
    """A = Q1^-1 Q2: least-squares map of the noisier features onto the raw ones over every observed frame."""
    nb = Bd[0].shape[-1]
    Q1, Q2 = np.zeros((nb, nb)), np.zeros((nb, nb))
    for B, K, v in zip(Bd, Bk, val):
        for t0 in range(0, v.shape[0], chunk):
            t1 = min(v.shape[0], t0 + chunk)
            b = B[t0:t1] * v[t0:t1, :, None, None, None]
            Q1 += np.einsum("tpija,tpijc->ac", b, b)
            Q2 += np.einsum("tpija,tpijc->ac", b, K[t0:t1])
    return np.linalg.solve(Q1, Q2)


def _forward_rows(collection, basis, Y_list, lam_half, seed):
    """Rows of mean_m b(Y + g_m S^T), g ~ N(0, 1) per frame (:func:`_oli_instrument._frame_normals`),
    antithetic pairs (S S^T = the noise covariance part)."""
    draws = [_oi._frame_normals(seed, ds, 0, Y.shape[0], Y.shape[1:], (FWD_DRAWS + 1) // 2)
             for ds, Y in enumerate(Y_list)]
    acc, g = None, None
    for m in range(FWD_DRAWS):
        g = [x[m // 2] @ lam_half.T for x in draws] if m % 2 == 0 else [-x for x in g]
        Bm, _ = _basis_rows(_oi._perturbed(collection, basis, g), basis, Y_list)
        acc = Bm if acc is None else [a + b for a, b in zip(acc, Bm)]
    return [a / FWD_DRAWS for a in acc]


def noise_map(collection, basis, Y_list, Bd, val, lam, Es, seed=0, rows=None):
    """E with C = E C_raw (E[b(Y) C_raw | X] = b(X) E C_raw), d E / d Lam_kl, route ('exact', 'forward-l2', 'none') and
    the closure residual."""
    from scipy.linalg import expm

    nb = Bd[0].shape[-1]
    lam = 0.5 * (lam + lam.T)
    if not np.any(lam):
        return np.eye(nb), [np.zeros((nb, nb)) for _ in Es], "none", 0.0
    L_of = None
    if int(getattr(basis, "pdepth", 0) or 0) == 0:
        try:
            L_of = _closure_map(basis, Y_list, val)
        except Exception:  # noqa: BLE001 -- no pointwise second derivatives (extras, interactions): forward map
            L_of = None
    if L_of is not None:
        Lm, clos = L_of(lam)
        if clos <= CLOSURE_TOL:
            E = expm(0.5 * Lm).T
            eps = 1e-6 * max(float(np.abs(lam).max()), 1e-12)
            dE = [(expm(0.5 * (Lm + eps * L_of(Ekl)[0])).T - E) / eps for Ekl in Es]
            return E, dE, "exact", clos
    else:
        clos = float("inf")
    w_, U_ = np.linalg.eigh(lam)
    Sp, Sm = U_ * np.sqrt(np.clip(w_, 0.0, None)), U_ * np.sqrt(np.clip(-w_, 0.0, None))
    E = np.eye(nb)

    def fwd(S, sd):
        if rows is not None and rows.lazy:
            return _oi._lazy_forward_rows(rows, collection, basis, S, _rank2_program(basis), M=FWD_DRAWS, seed=sd,
                                          tails=[B.shape[1:] for B in Bd], valid=val)
        return _forward_rows(collection, basis, Y_list, S, sd)

    if np.any(Sp):
        E = E @ _l2_map(Bd, fwd(Sp, seed), val)
    if np.any(Sm):
        E = E @ np.linalg.inv(_l2_map(Bd, fwd(Sm, seed + 7), val))
    # Lam enters the map through its scale only (first order): dC / d Lam_kl = log(E) C delta_kl / tr Lam
    lg = _oi._logm_real(E)
    trL = float(np.trace(lam))
    dE = [(lg @ E) * (float(np.trace(Ekl)) / trL if trL != 0.0 else 0.0) for Ekl in Es]
    return E, dE, "forward-l2", clos


# --------------------------------------------------------------------------- the two members and the combination

def _robust_member(fp, dest, pilot_C, E, dE):
    """Variant 'al' with the level fix: C_lf, its per-frame rows and the long-run window."""
    G, M, JL = fp.accumulate("al", pilot_C)
    Gi = np.linalg.pinv(G, rcond=RTOL)
    C_raw = Gi @ M
    C = E @ C_raw
    rws, bbar, ntot = fp.rows("al", pilot_C, C_raw)
    JLc = Gi @ JL
    dCdL = np.stack([dEk @ C_raw for dEk in dE], axis=1) + E @ JLc
    Lhat = np.einsum("ija,a->ij", bbar, C_raw)
    iu = fp.iu
    rows_C, rows_dl = [], []
    for ds, (psi, fr, nv) in enumerate(rws):
        Tn = psi.shape[0]
        Lr, Dr = dest["rowsL"][ds][:Tn], dest["rowsD"][ds][:Tn]
        Lv = np.stack([Lr[:, k, q] for k, q in iu], axis=1)
        rcr = psi @ Gi.T
        lrow = (fr - nv[:, None, None] * Lhat[None]) / max(ntot, 1) + np.einsum("ija,ta->tij", bbar, rcr + Lv @ JLc.T)
        dl = Dr - lrow
        rows_C.append(rcr @ E.T + Lv @ dCdL.T)
        rows_dl.append(np.stack([dl[:, k, q] for k, q in iu], axis=1))
    K = int(dest["K_window"])
    Om = _lrv([np.hstack([a, b]) for a, b in zip(rows_C, rows_dl)], K)
    nb = C.size
    SCD, VD = Om[:nb, nb:], Om[nb:, nb:]
    Delta = dest["D"] - Lhat
    dv = np.array([Delta[k, q] for k, q in iu])
    Ap = SCD @ np.linalg.pinv(VD, rcond=RTOL)
    return C - Ap @ dv, [rc - rd @ Ap.T for rc, rd in zip(rows_C, rows_dl)], K, ntot


def _clean_member(fp, pilot_C):
    """Same-frame clean field on the raw features (Lambda = 0 assumed): C_cl and its per-frame rows."""
    G, M, _ = fp.accumulate("clean", pilot_C)
    Gi = np.linalg.pinv(G, rcond=RTOL)
    C = Gi @ M
    rws, _, _ = fp.rows("clean", pilot_C, C)
    return C, [psi @ Gi.T for psi, _, _ in rws]


def _combine(C0, rows0, C1, rows1, Q, K):
    """The lambda = 0 rule from C0 (noise-robust) toward C1 (clean): C, covariance, diagnostics."""
    nb = C0.size
    m = [min(a.shape[0], b.shape[0]) for a, b in zip(rows0, rows1)]
    Om = _lrv([np.hstack([a[:n], b[:n] - a[:n]]) for a, b, n in zip(rows0, rows1, m)], K)
    cov0 = 0.5 * (Om[:nb, :nb] + Om[:nb, :nb].T)
    c, d, move, H, rank, phi0 = _oi.frame_t_rule(Om, nb, C1 - C0, Q)
    cov = cov0 + move
    return C0 + c * d, 0.5 * (cov + cov.T), dict(weight=float(c), hausman=H, rank=rank, overdispersion=float(phi0))


# --------------------------------------------------------------------------- entry point

def fit(collection, dbasis, force_basis, C_raw, **kwargs):
    """See :func:`_fit`; a singular linear system raises :class:`~SFI.inference._oli_instrument.Unsupported`."""
    try:
        return _fit(collection, dbasis, force_basis, C_raw, **kwargs)
    except np.linalg.LinAlgError as exc:
        raise _oi.Unsupported(f"the field fit's linear system is singular ({exc})") from exc


def _fit(collection, dbasis, force_basis, C_raw, *, seed=0, budget_bytes=None):
    """The diffusion field on ``dbasis`` from the residuals of the force ``force_basis`` . ``C_raw`` (coefficients of
    the
    features at the observed positions) on ``collection`` (prepared for both bases, as inside
    :meth:`~SFI.inference.base.BaseLangevinInference._structural_scope`).

    Returns a dict: ``C`` (combined coefficients), ``cov`` (their sampling covariance), ``C_robust`` / ``C_clean`` (the
    two members), ``Dbar`` / ``Lambda`` (the efficient constant pair), ``n_rows`` and ``info``."""
    frows = _oi._Rows(collection, force_basis, budget_bytes)
    h = frows.h
    res = _oi._resid(frows, np.asarray(C_raw, dtype=float), frows.B, _oi.TRAP)
    K = np.asarray(frows.mean(frows.prog_jj(np.asarray(C_raw, dtype=float))), float) if frows.pdepth == 0 else None
    est = dbar_lambda(res, h, K=K)
    lam, Dbar = est["Lam"], est["D"]
    dg = np.diag(Dbar)
    theta_I = float(np.mean([_oi._theta_rho(lam[m, m] / (dg[m] * h)) if dg[m] > 0 else 0.0
                             for m in range(lam.shape[0])]))
    Bd, vald = (frows._lazy_rows(_rank2_program(dbasis)) if frows.lazy
                else _basis_rows(collection, dbasis, frows.Y))
    val = [a & b for a, b in zip(vald, frows.valid)]
    fp = _Field(res, Bd, val, h, lam, Dbar, theta_I, chunk=frows.window if frows.lazy else CHUNK_FRAMES)
    E, dE, route, closure = noise_map(collection, dbasis, frows.Y, Bd, val, lam, fp.Es, seed=seed, rows=frows)
    G0, M0, _ = fp.accumulate("ag", None)
    pilot = E @ (np.linalg.pinv(G0, rcond=RTOL) @ M0)
    C_r, rows_r, Kw, n_rows = _robust_member(fp, est, pilot, E, dE)
    C_c, rows_c = _clean_member(fp, pilot)
    C, cov, comb = _combine(C_r, rows_r, C_c, rows_c, fp.feature_gram(), Kw)
    info = dict(noise_map=route, closure=float(closure), theta_instrument=theta_I, theta_residual=est["theta"],
                frame_t=comb, flags=list(frows.flags))
    return dict(C=C, cov=cov, C_robust=C_r, C_clean=C_c, Dbar=Dbar, Lambda=lam, n_rows=int(n_rows), info=info)
