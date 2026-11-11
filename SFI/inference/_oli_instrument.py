r"""Overdamped instrument fit with the frame-t combination: ``infer_force_linear(preset="instrument")``.

Private module behind :meth:`SFI.OverdampedLangevinInference.infer_force_linear` (``preset="instrument"``, the
default).

Prior work: the previous-frame instrument with the trapezoid right factor and its :math:`-\Delta t^2/12` bias are in
Wanner & Mezić, SIAM J. Appl. Dyn. Syst. 23(2), 1504–1539 (2024), doi:10.1137/23M1567011 (§8.2, Eq. 8.5; Eq. 6.7); the
trapezoid scheme was derived independently in Amri, Zhang, Gerardos, Sykes & Ronceray, Phys. Rev. Research 6, 043030
(2024) (supplement) and Gerardos & Ronceray, Phys. Rev. Lett. 135, 167401 (2025).  The optimal past-frame instrument is
in the line of Stoica, Söderström & Friedlander (IEEE Trans. Autom. Control, 1985); averaging an efficient and a
consistent estimator by a Hausman-type weight, of B. E. Hansen (Econometric Reviews, 2017) and Cheng, Liao & Shi
(J. Econometrics, 2019).

Instrument fit (valid under any white localisation noise)
    Moments :math:`\sum_t I_t^\top W(\Delta Y_t - h\,\bar g_t C) = 0` with the trapezoid right factor :math:`\bar g_t
    = [b(Y_t) + b(Y_{t+1})]/2` and an instrument built from frames :math:`\le t-1` only, :math:`I_t = \sum_{j\ge1}
    j\,\theta^{j-1} b(Y_{t-j})` (per output component; the closed-form optimal filter of a sampled OU with white
    noise, :math:`\theta = ((1+\rho) - \sqrt{1+2\rho})/\rho`, :math:`\rho = \Lambda/(\bar D h)`). Noise statistics:
    :math:`\hat\Lambda = 2R_2 - R_3 - R_1` and a lag-GLS :math:`\bar D` from the raw increments, or the same from the
    first fit's trapezoid residuals (with the :math:`\langle J\Lambda J^\top\rangle` pattern of the fitted force;
    single-particle bases): the residual pair is kept when its D-bar is positive
    definite and its fit identified.  Noise map: on a span closed
    under :math:`\Lambda:\nabla\nabla` the exact :math:`C = e^{L/2\,\top} C_{\rm raw}`; otherwise the forward-noise L2
    map (the features re-evaluated at :math:`Y + z`, :math:`z\sim\mathcal N(0,\hat\Lambda)`, antithetic pairs).  Error
    bars: long-run sandwich of the per-frame rows, the :math:`\hat\Lambda` scale influence, and residues of the
    approximate correction (the L2 map), each its squared size minus its own sampling
    variance.

Frame t (the λ = 0 rule)
    The same-frame clean fit :math:`C_{\rm cl}` (instrument :math:`b(Y_t)`: efficient without noise, biased with it)
    on the same rows; :math:`\Delta = C_{\rm cl} - C_{IV}`, :math:`S = {\rm Cov}(C_{IV},\Delta)`, :math:`V = {\rm
    Var}\,\Delta` from the long-run covariance of the stacked influence rows (V's non-positive directions dropped).
    The combination :math:`C = C_{IV} + c\,d`, :math:`d = -S V^+\Delta` (the GLS with an unbiased clean fit), with
    :math:`c = \min(1, 1/\varphi_0, {\rm tr}(QV_0)/d^\top Q d)`, :math:`V_0 = SV^+S^\top`, :math:`\varphi_0 = \max(1,
    H/{\rm rank}\,V)`, :math:`H = \Delta^\top V^+\Delta`: Mallows' minimum-risk weight capped by the Hausman
    overdispersion.  On clean data :math:`c` is about 1 on average (the clean fit's efficiency), lower in the fits where
    the difference fluctuates high (:math:`H \sim \chi^2_{\rm rank}` caps it at :math:`1/\varphi_0`); noise makes
    :math:`H` grow and :math:`c \to 0` (the instrument fit).  Covariance
    :math:`V_{IV} - (2c - c^2\varphi_0)V_0 + c^2\,(d d^\top - \varphi_0 V_0)_+` (the clean fit's bias lies along
    :math:`d`: the positive part has rank at most one); the preset floors it at the inverse Fisher information of the
    clean, continuously observed path.

Identification
    The instrument Gram must be significantly non-singular (``_identification``: its weakest direction chosen on
    one half of every record and measured on the other, both ways, a one-sided test at the 2.5 % level).  When it is
    not, the instrument fit cannot determine every coefficient (short records, many terms, a weak instrument): ``fit``
    returns the same-frame clean fit (``identified=False``), and the preset then runs the previous default and warns
    (the stencil diffusion estimate when none was computed, then ``'legacy-robust'`` when localisation noise is
    detected, else ``'legacy-clean'``).  So does input the module does not take (:class:`Unsupported`: dataset
    weights other than 1, non-uniform or differing frame intervals, collinear features).

Limits: uniform sampling, one frame interval, unit dataset weights (else :class:`Unsupported`); constant-D metric; at
:math:`\lambda\Delta t \approx 1` the instrument is weak and the rule closes only part of the gap to the clean fit.
Feature rows are held in memory when about three copies fit the memory budget, and evaluated in blocks of frames otherwise."""
from __future__ import annotations

import functools

import numpy as np

TRAP = ((0, 0.5), (1, 0.5))
GLS_L = 7                  # residual lags of the D-bar GLS
THETA_MAX = 0.995          # numerical guard on the filter root
CHUNK_BYTES = 32e6         # row arrays are contracted over frame chunks of about this size (memory only)
CLOSURE_TOL = 1e-6         # round-off tolerance of the closure identity (Lam:grad grad) b = L b on sampled frames
LAGS = 1 + 1 + 2           # long-run lag window of the moment rows (MA(1) residual x filtered instrument)
FWD_DRAWS = 8              # forward-noise draws (4 antithetic pairs) for the L2 map
RTOL = 1e-10               # round-off cut of the pseudo-inverses (relative to the largest eigenvalue)
Z_IDENT = 1.959963984540054   # identification: one-sided test at the 2.5 % level
PAD = 4                    # frames a lazy row window carries beyond its end (the right factors read up to t + 2)


class Unsupported(NotImplementedError):
    """Input the instrument estimators do not take; :meth:`~SFI.OverdampedLangevinInference.infer_force_linear` then
    runs the previous default (and :meth:`~SFI.OverdampedLangevinInference.infer_diffusion_linear` the legacy fit)."""


# --------------------------------------------------------------------------- rows on the frame grid


class _LazyRows:
    """The per-frame rows (T, P, ...) of one dataset, evaluated window by window instead of held in memory: indexed
    by a time slice (optionally followed by more indices) like the in-memory array, the last window cached.
    ``evaluate(lo, hi)`` returns the rows of frames ``lo <= t < hi``, zero where invalid."""

    def __init__(self, evaluate, T, tail, window):
        self._evaluate, self.T, self.W = evaluate, int(T), int(window)
        self.shape = (self.T,) + tuple(tail)
        self.ndim = len(self.shape)
        self._cache, self._c0, self._c1 = None, 0, 0

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("lazy rows are indexed by a time slice")
        a, b, _ = key.indices(self.T)
        b = max(a, b)
        if self._cache is None or a < self._c0 or b > self._c1:
            hi = min(self.T, max(b, a + self.W) + PAD)
            self._cache, self._c0, self._c1 = self._evaluate(a, hi), a, hi
        out = self._cache[a - self._c0:b - self._c0]
        return out[(slice(None),) + rest] if rest else out

    def __matmul__(self, C):
        out = None
        for a in range(0, self.T, self.W):
            blk = self[a:min(self.T, a + self.W)] @ C
            if out is None:
                out = np.zeros((self.T,) + blk.shape[1:])
            out[a:a + blk.shape[0]] = blk
        return out


class _Rows:
    """Positions, validity and per-frame feature rows of every dataset of a collection (inside a structural scope).

    With ``budget_bytes`` the feature rows are held in memory when about three copies of them fit in the budget, and
    evaluated window by window otherwise (:class:`_LazyRows`; one pass more, to find the valid rows), so the memory
    stays bounded on long records and many particles at the cost of re-evaluating the features at each pass."""

    def __init__(self, collection, basis, budget_bytes=None):
        self.collection = collection
        self.basis = basis
        self.pdepth = int(getattr(basis, "pdepth", 0) or 0)
        self.flags = []
        w = getattr(collection, "weights", None)
        if w is not None and not np.allclose(np.asarray(w, dtype=float), 1.0):
            raise Unsupported("dataset weights other than 1 are not supported")
        self.Y, hs, tols = [], [], []
        for i in range(len(collection.datasets)):
            t, x, mask = collection.to_arrays(dataset=i)
            Y = np.array(x, dtype=float)
            if Y.ndim == 2:
                Y = Y[:, None, :]
            if mask is not None:
                m = np.broadcast_to(np.asarray(mask, bool).reshape(Y.shape[0], -1), Y.shape[:2])
                Y[~m] = np.nan
            t = np.asarray(t)
            hh = np.diff(t.astype(float))
            # intervals equal within the rounding of the stored times (8 ulp of the largest timestamp in its dtype)
            tol = 8.0 * np.finfo(t.dtype).eps * float(np.max(np.abs(t))) if np.issubdtype(t.dtype, np.floating) else 0.0
            if hh.size and np.ptp(hh) > 2.0 * tol:
                raise Unsupported("non-uniform frame intervals are not supported")
            hs.append(float(np.mean(hh)) if hh.size else float("nan"))
            tols.append(tol)
            self.Y.append(Y)
        hs = np.asarray(hs)
        self.h = float(np.nanmean(hs))
        if np.nanmax(np.abs(hs - self.h)) > 2.0 * max(tols):
            raise Unsupported("datasets with different frame intervals are not supported")
        self.d = self.Y[0].shape[-1]
        nb = int(getattr(basis, "n_features", 0) or 0)
        P = self.Y[0].shape[1]
        self.chunk = max(256, int(CHUNK_BYTES // (8 * P * self.d * max(nb, 1))))
        per_frame = 8 * P * self.d * max(nb, 1)
        need = 3 * per_frame * sum(Y.shape[0] for Y in self.Y)
        self.lazy = budget_bytes is not None and nb > 0 and need > budget_bytes
        self.window = max(256, int(budget_bytes // (4 * per_frame))) if self.lazy else 0
        if self.lazy:
            self.chunk = min(self.chunk, self.window)
        self.B, self.valid = self.rows(self.prog_b())
        self.nb = self.B[0].shape[-1]
        self.instr = None

    # ---- SFI programs
    def _expr(self, e, alias):
        from SFI.integrate.integrand import ExprOperand
        from SFI.integrate.timeops import stream

        return ExprOperand(expr=e, x=stream("X"), alias=alias)

    def prog_b(self):
        from SFI.integrate.integrand import Integrand, Term

        return Integrand(exprs=[self._expr(self.basis, "B")], terms=[Term(eq="ima->ima", ops=("B",))])

    def prog_lap(self, lam):
        """(1/2) Lam : grad grad b per particle (all particles' coordinates for a pair basis)."""
        import jax.numpy as jnp

        from SFI.integrate.integrand import ConstOperand, Integrand, Term

        eq = "kl,iklma->ima" if self.pdepth == 0 else "kl,ijjklma->ima"
        return Integrand(exprs=[self._expr(self.basis.d_x().d_x(), "Gxx")],
                         consts=[ConstOperand(jnp.asarray(0.5 * lam), alias="L")],
                         terms=[Term(eq=eq, ops=("L", "Gxx"))])

    def prog_jj(self, C):
        """K[m, n, k, l] = <J_mk J_nl> with J = grad F-hat (per particle), so that <J Lam J^T> = K : Lam."""
        import jax.numpy as jnp

        from SFI.integrate.integrand import ConstOperand, Integrand, Term

        eq = "a,ikma,b,ilnb->imnkl" if self.pdepth == 0 else "a,ijkma,b,ijlnb->imnkl"
        return Integrand(exprs=[self._expr(self.basis.d_x(), "Gx")],
                         consts=[ConstOperand(jnp.asarray(C), alias="C")],
                         terms=[Term(eq=eq, ops=("C", "Gx", "C", "Gx"))])

    def window_rows(self, prog, ds, lo, hi, collection=None):
        """Rows and validity of frames ``lo <= t < hi`` of dataset ``ds`` (rows read their stencil frames from the
        whole dataset: the values are those of the full evaluation)."""
        from SFI.integrate.api import _row_window, integrate_rows

        with _row_window({ds: (lo, hi)}):
            res = integrate_rows(self.collection if collection is None else collection, prog,
                                 reduce_over_particles=False, weight_by_dt=False, return_weights=True)
        Y = self.Y[ds][lo:hi]
        if ds not in res or np.size(res[ds][0]) == 0:
            return None, np.zeros(Y.shape[:2], bool)
        t, v, w = res[ds]
        t = np.asarray(t) - lo
        A = np.zeros((hi - lo,) + tuple(np.shape(v)[1:]))
        A[t] = np.asarray(v, dtype=float)
        ok = np.zeros(Y.shape[:2], bool)
        ok[t] = np.asarray(w) > 0
        ok &= np.isfinite(Y).all(-1)
        A[~ok] = 0.0
        return A, ok

    def _lazy_rows(self, prog):
        """Lazy rows of ``prog`` on every dataset, and the validity (one pass over the windows)."""
        out, val = [], []
        for ds, Y in enumerate(self.Y):
            T = Y.shape[0]
            ok = np.zeros(Y.shape[:2], bool)
            tail = None
            for lo in range(0, T, self.window):
                A, ok_w = self.window_rows(prog, ds, lo, min(T, lo + self.window))
                ok[lo:lo + ok_w.shape[0]] = ok_w
                if A is not None and tail is None:
                    tail = A.shape[1:]
            if tail is None:
                raise Unsupported("no valid row in a dataset")

            def evaluate(lo, hi, ds=ds, tail=tail):
                A, _ = self.window_rows(prog, ds, lo, hi)
                return np.zeros((hi - lo,) + tuple(tail)) if A is None else A

            out.append(_LazyRows(evaluate, T, tail, self.window))
            val.append(ok)
        return out, val

    def rows(self, prog, collection=None):
        """Per-frame rows scattered on the full frame grid: (list of arrays (T, P, ...), list of validity (T, P));
        lazy rows (:class:`_LazyRows`) when the feature rows do not fit in the budget."""
        from SFI.integrate.api import integrate_rows

        if self.lazy and collection is None:
            return self._lazy_rows(prog)
        rows = integrate_rows(self.collection if collection is None else collection, prog, reduce_over_particles=False,
                              weight_by_dt=False, return_weights=True)
        out, val = [], []
        for k, Y in enumerate(self.Y):
            t, v, w = rows[k]
            t = np.asarray(t)
            A = np.zeros((Y.shape[0],) + tuple(v.shape[1:]))
            A[t] = np.asarray(v, dtype=float)
            ok = np.zeros(Y.shape[:2], bool)
            ok[t] = np.asarray(w) > 0
            ok &= np.isfinite(Y).all(-1)
            A[~ok] = 0.0
            out.append(A)
            val.append(ok)
        return out, val

    def mean(self, prog):
        from SFI.integrate.api import integrate

        s, meas = integrate(self.collection, prog, reduce="sum", reduce_over_particles=True, weight_by_dt=False,
                            return_measure=True)
        return np.asarray(s, float) / float(meas)


def _perturbed(collection, basis, Z):
    """The collection with positions X + Z (per dataset, shaped as its rows (T, P, d)): new datasets (no
    position-derived cache survives) whose structural arrays are rebuilt for the shifted positions."""
    from dataclasses import replace

    import jax.numpy as jnp

    from SFI.statefunc.nodes.interactions.prepare import prepare_collection_for_expr, purge_cache_extras
    from SFI.trajectory.collection import TrajectoryCollection

    out = []
    for ds, z in zip(collection.datasets, Z):
        X = np.asarray(ds.X)
        out.append(replace(ds, X=jnp.asarray(X + z.reshape(X.shape), dtype=X.dtype),
                           extras_global=purge_cache_extras(ds.extras_global)))
    return prepare_collection_for_expr(TrajectoryCollection(datasets=out, weights=collection.weights), basis)


def _window_collection(collection, ds, lo, hi):
    """Dataset ``ds`` restricted to frames ``lo <= t < hi + 1`` (one frame more: rows need the next frame)."""
    from SFI.trajectory.collection import TrajectoryCollection

    d = collection.datasets[ds]
    T = int(np.asarray(d.X).shape[0])
    import jax.numpy as jnp

    return TrajectoryCollection(datasets=[d._slice_frames(lo, min(T, hi + 1), role="window")],
                                weights=jnp.ones(1))


def _frame_normals(seed, ds, lo, n, shape, pairs):
    """Standard normals (pairs, n, *shape) for frames lo .. lo + n - 1 of dataset ``ds``, keyed by
    fold_in(fold_in(PRNGKey(seed), ds), frame) as the integrator's ``__key__`` stream: a function of (seed, dataset,
    frame) only, so block-wise and in-memory evaluations draw the same noise."""
    import jax
    import jax.numpy as jnp

    base = jax.random.fold_in(jax.random.PRNGKey(int(seed)), int(ds))
    keys = jax.vmap(lambda t: jax.random.fold_in(base, t))(jnp.arange(lo, lo + n, dtype=jnp.uint32))
    g = jax.vmap(lambda k: jax.random.normal(k, (pairs,) + tuple(shape)))(keys)
    return np.moveaxis(np.asarray(g, dtype=float), 1, 0)


def _lazy_forward_rows(rows, collection, basis, S, prog, M=FWD_DRAWS, seed=0, tails=None, valid=None):
    """Lazy rows of mean_m prog(Y + g_m S^T) (see :func:`_forward_rows`): the draws are those of the in-memory rows
    (:func:`_frame_normals`), so both evaluations agree to rounding."""
    out = []
    for ds, (Y, val) in enumerate(zip(rows.Y, rows.valid if valid is None else valid)):
        T, P, d = Y.shape

        def evaluate(lo, hi, ds=ds, val=val, P=P, d=d):
            sub = _window_collection(collection, ds, lo, hi)
            n = int(np.asarray(sub.datasets[0].X).shape[0])
            draws = _frame_normals(seed, ds, lo, n, (P, d), (M + 1) // 2)
            acc, g = None, None
            for m in range(M):
                g = draws[m // 2] @ S.T if m % 2 == 0 else -g
                res = rows_of(_perturbed(sub, basis, [g]), prog)
                acc = res if acc is None else acc + res
            A = np.zeros((hi - lo,) + acc.shape[1:])
            k = min(hi - lo, acc.shape[0])
            A[:k] = acc[:k] / M
            A[~val[lo:hi]] = 0.0
            return A

        def rows_of(coll, prog):
            from SFI.integrate.api import integrate_rows

            res = integrate_rows(coll, prog, reduce_over_particles=False, weight_by_dt=False)
            t, v = res[0]
            n = int(np.asarray(coll.datasets[0].X).shape[0])
            A = np.zeros((n,) + tuple(np.shape(v)[1:]))
            A[np.asarray(t)] = np.asarray(v, dtype=float)
            return A

        out.append(_LazyRows(evaluate, T, rows.B[ds].shape[1:] if tails is None else tails[ds], rows.window))
    return out


def _forward_rows(rows, collection, basis, S, M=FWD_DRAWS, seed=0):
    """Rows (T, P, d, nb) of mean_m b(Y + g_m S^T), g ~ N(0, 1) per frame, particle and coordinate, antithetic pairs."""
    if rows.lazy:
        return _lazy_forward_rows(rows, collection, basis, S, rows.prog_b(), M=M, seed=seed)
    draws = [_frame_normals(seed, ds, 0, Y.shape[0], Y.shape[1:], (M + 1) // 2) for ds, Y in enumerate(rows.Y)]
    acc = [np.zeros_like(B) for B in rows.B]
    g = None
    for m in range(M):
        if m % 2 == 0:
            g = [x[m // 2] @ S.T for x in draws]
        else:
            g = [-x for x in g]
        Bm, _ = rows.rows(rows.prog_b(), collection=_perturbed(collection, basis, g))
        for a, b in zip(acc, Bm):
            a += b
    for a, val in zip(acc, rows.valid):
        a /= M
        a[~val] = 0.0
    return acc


# --------------------------------------------------------------------------- row algebra


def _metric_rows(A, W):
    """(A W)[..., n, :] = sum_m A[..., m, :] W[m, n]."""
    d = W.shape[0]
    out = np.empty_like(A)
    for n in range(d):
        o = out[..., n, :]
        np.multiply(A[..., 0, :], W[0, n], out=o)
        for m in range(1, d):
            o += W[m, n] * A[..., m, :]
    return out


def _gram(A, B):
    return A.reshape(-1, A.shape[-1]).T @ B.reshape(-1, B.shape[-1])


def _rows_dot(A, r):
    return np.einsum("tina,tin->ta", A, r)


def _quad(B, right, a0, a1):
    (k0, w0), *rest = right
    out = w0 * B[a0 + k0:a1 + k0]
    for k, w in rest:
        out += w * B[a0 + k:a1 + k]
    return out


def _long_run(rows_list, lags=LAGS):
    """sum_{|l| <= lags} sum_t u_t u_{t+l}^T over the datasets (rows already centred)."""
    k = rows_list[0].shape[1]
    Om = np.zeros((k, k))
    for U in rows_list:
        Om += U.T @ U
        for lg in range(1, lags + 1):
            if U.shape[0] > lg:
                g = U[:-lg].T @ U[lg:]
                Om += g + g.T
    return Om


def _frame_rows(rows, offset, T, nb):
    F = np.zeros((T, nb))
    n = min(rows.shape[0], T - offset)
    F[offset:offset + n] = rows[:n]
    return F


def _sqrt_psd(A):
    w, U = np.linalg.eigh(0.5 * (A + A.T))
    return (U * np.sqrt(np.clip(w, 0.0, None))) @ U.T


def frame_t_rule(Om, nb, D, Q):
    """The lambda = 0 combination of a base fit with the same-frame clean fit.  ``Om``: long-run covariance of the
    stacked rows [base rows, clean rows - base rows] (2 nb square); ``D``: clean minus base coefficients; ``Q``: the
    loss metric.  Returns ``(c, d, move, H, rank, phi0)``: weight, shift d, covariance change of ``C_base + c d``
    (``cov_base + move``), Hausman statistic, its rank and the overdispersion."""
    S, V = Om[:nb, nb:], 0.5 * (Om[nb:, nb:] + Om[nb:, nb:].T)
    w, U = np.linalg.eigh(V)
    keep = w > RTOL * max(w.max(), 1e-300)
    R = U[:, keep] / np.sqrt(w[keep])
    Dw, Sw = R.T @ D, S @ R
    dmove = -Sw @ Dw
    V0 = Sw @ Sw.T
    H, rank = float(Dw @ Dw), int(keep.sum())
    phi0 = max(1.0, H / rank) if rank > 0 else float("inf")
    q = float(dmove @ Q @ dmove)
    Qh = _sqrt_psd(Q)
    trq = float(np.trace(Qh @ V0 @ Qh))
    c = min(float(np.clip(trq / q, 0.0, 1.0)) if q > 0 else 0.0, 1.0 / phi0)
    # covariance of C_base + c d: V_base - 2c V0 + c^2 Cov(d), with Cov(d) = phi0 V0 plus the clean fit's bias, which
    # lies along d only: the positive part of the rank-one d d^T - phi0 V0 (a per-axis diagonal would mis-shape
    # the likelihood that model selection projects with)
    ph = phi0 if np.isfinite(phi0) else 1.0
    wb, Ub = np.linalg.eigh(np.outer(dmove, dmove) - ph * V0)
    move = -(2.0 * c - c * c * ph) * V0 + c * c * (Ub * np.clip(wb, 0.0, None)) @ Ub.T
    return c, dmove, move, H, rank, phi0


def _logm_real(E):
    from scipy.linalg import logm
    try:
        L = logm(E)
        if np.iscomplexobj(L):
            if np.max(np.abs(L.imag)) > 1e-8 * max(np.max(np.abs(L.real)), 1e-300):
                raise ValueError("complex log")
            L = L.real
        return L
    except Exception:  # noqa: BLE001 -- first order
        return E - np.eye(E.shape[0])


# --------------------------------------------------------------------------- filter, noise statistics


def _theta_rho(rho):
    """Filter root theta = ((1 + rho) - sqrt(1 + 2 rho)) / rho (the u -> 0 limit of the exact OU root)."""
    if not np.isfinite(rho):
        rho = 1e300
    if rho <= 0.0:
        return 0.0
    c = 2.0 + 2.0 / rho
    return float(min(2.0 / (c + np.sqrt(max(c * c - 4.0, 0.0))), THETA_MAX))


def _filter_chunks(B, valid, theta, chunk):
    """Instrument rows over frame chunks: I_t = sum_j j theta^(j-1) b_{t-j} / (same over the observed frames)."""
    from scipy.signal import lfilter

    T, P, d, nb = B.shape
    vf = valid.astype(float)
    den = [np.array([1.0, -2.0 * float(t), float(t) ** 2]) for t in theta]
    zI = [np.zeros((2, P, nb)) for _ in range(d)]
    zN = [np.zeros((2, P)) for _ in range(d)]
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        Ins = np.empty((t1 - t0, P, d, nb))
        N = np.empty((t1 - t0, P, d))
        for m in range(d):
            Ins[:, :, m, :], zI[m] = lfilter([0.0, 1.0], den[m], B[t0:t1, :, m, :], axis=0, zi=zI[m])
            N[:, :, m], zN[m] = lfilter([0.0, 1.0], den[m], vf[t0:t1], axis=0, zi=zN[m])
        pos = N > 0
        np.divide(Ins, np.where(pos, N, 1.0)[..., None], out=Ins)
        Ins[~pos] = 0.0
        yield t0, t1, Ins, N


def _instr_chunks(src, chunk):
    Ins, N = src
    for t0 in range(0, Ins.shape[0], chunk):
        t1 = min(Ins.shape[0], t0 + chunk)
        yield t0, t1, Ins[t0:t1], N[t0:t1]


def _lrv_free(rho, L):
    """N Cov(R_m, R_m') of residual lag products (white thermal part + differenced white noise)."""
    c1 = -0.5 if np.isinf(rho) else -rho / (2.0 * (1.0 + rho))
    c = {0: 1.0, 1: c1, -1: c1}
    cf = lambda k: c.get(k, 0.0)  # noqa: E731
    V = np.zeros((L + 1, L + 1))
    for m in range(L + 1):
        for mp in range(L + 1):
            V[m, mp] = sum(cf(k) * cf(k + mp - m) + cf(k + mp) * cf(k - m) for k in range(-L - 3, L + 4))
    return V


@functools.lru_cache(maxsize=256)
def _gls_cached(rho_key, L):
    V = _lrv_free(rho_key, L)
    rows = np.array([np.eye(L + 1)[0], np.eye(L + 1)[1]])
    Vi = np.linalg.pinv(V)
    return Vi @ rows.T @ np.linalg.solve(rows @ Vi @ rows.T, np.array([1.0, 2.0]))


def _gls_weights(rho, L=GLS_L):
    """Lag weights of D-bar = (1/2h) sum_m w_m R_m: w0 = 1, w1 = 2 (noise-exact), w_m>=2 control variates."""
    rho = float(rho)
    return _gls_cached(rho if np.isinf(rho) else float(np.round(max(rho, 0.0), 3)), L)


def _resid(rows, C, Bm, right=TRAP):
    span = max(k for k, _ in right)
    out = []
    for Y, B, val in zip(rows.Y, Bm, rows.valid):
        T = Y.shape[0]
        r = np.full_like(Y, np.nan)
        n = T - span
        if n <= 0:
            out.append(r)
            continue
        F = B @ C
        r[:n] = (Y[1:n + 1] - Y[:n]) - rows.h * _quad(F, right, 0, n)
        ok = np.isfinite(Y[1:n + 1]).all(-1)
        for k, _ in right:
            ok &= val[k:k + n]
        r[:n][~ok] = np.nan
        out.append(r)
    return out


def _lag_cov(res, L):
    d = res[0].shape[-1]
    S = np.zeros((L + 1, d, d))
    n = np.zeros(L + 1)
    for r in res:
        ok = np.isfinite(r).all(-1)
        z = np.where(ok[..., None], r, 0.0)
        for m in range(L + 1):
            if r.shape[0] <= m:
                continue
            a, b = z[:r.shape[0] - m], z[m:]
            k = ok[:r.shape[0] - m] & ok[m:]
            S[m] += (a * k[..., None]).reshape(-1, d).T @ b.reshape(-1, d)
            n[m] += k.sum()
    S /= np.maximum(n, 1)[:, None, None]
    return 0.5 * (S + np.swapaxes(S, 1, 2)), n


def _nuisances_residual(rows, C, L=GLS_L, jpattern=True):
    """Lam-hat and D-bar from the trapezoid residuals of the fit C, with the noise pattern <J Lam J^T> of the fitted
    force."""
    h, d = rows.h, rows.d
    R, _ = _lag_cov(_resid(rows, C, rows.B, TRAP), L)
    K = rows.mean(rows.prog_jj(C)) if jpattern else np.zeros((d, d, d, d))
    Kmat = K.reshape(d * d, d * d)
    lam = np.linalg.solve(np.eye(d * d) - 0.25 * h * h * Kmat, -R[1].ravel()).reshape(d, d)
    lam = 0.5 * (lam + lam.T)
    jlj = np.einsum("mnkl,kl->mn", K, lam)
    D2 = (R[0] + 2.0 * R[1]) / (2.0 * h) - 0.5 * h * jlj
    trl, trd = float(np.trace(lam)), float(h * np.trace(D2))
    rho = 0.0 if trl <= 0.0 else (trl / trd if trd > 0.0 else float("inf"))
    Dbar = np.einsum("m,mij->ij", _gls_weights(rho, L), R) / (2.0 * h) - 0.5 * h * jlj
    return dict(Lam=lam, Dbar=0.5 * (Dbar + Dbar.T), rho=rho)


def drift_corrected_noise(collection, basis, C_raw, budget_bytes=None):
    """D-bar and Lam-hat from the trapezoid residuals of the force ``b(Y) C_raw`` on ``collection`` (prepared for
    ``basis``): lag-GLS weights, the <J Lam J^T> pattern of the force on single-particle bases (see
    :func:`_nuisances_residual`).  ``C_raw`` holds the coefficients of the features at the observed positions (for
    preset='instrument', E^-1 C)."""
    rows = _Rows(collection, basis, budget_bytes)
    rr = _nuisances_residual(rows, np.asarray(C_raw, dtype=float), jpattern=rows.pdepth == 0)
    return rr["Dbar"], 0.5 * (rr["Lam"] + rr["Lam"].T), rows.flags


def _nuisances_free(rows, order=3, L=GLS_L):
    """Lam-hat and D-bar from the raw increments (no fitted drift): Lam = 2 C2 - C3 - C1 (order 3), lag-GLS D-bar."""
    h = rows.h
    R, _ = _lag_cov(_resid(rows, np.zeros(rows.nb), rows.B, TRAP), max(L, 4))
    lam = {1: -R[1], 2: R[2] - R[1], 3: 2.0 * R[2] - R[3] - R[1], 4: 3.0 * R[2] - 3.0 * R[3] + R[4] - R[1]}[order]
    lam = 0.5 * (lam + lam.T)
    D2 = (R[0] + 2.0 * R[1]) / (2.0 * h)
    trl, trd = float(np.trace(lam)), float(h * np.trace(D2))
    rho = 0.0 if trl <= 0.0 else (trl / trd if trd > 0.0 else float("inf"))
    Dbar = np.einsum("m,mij->ij", _gls_weights(rho, L), R[:L + 1]) / (2.0 * h)
    return dict(Lam=lam, Dbar=0.5 * (Dbar + Dbar.T), rho=rho)


def _metric(nu, flags=None, tag=""):
    """W = (2 D-bar)^-1; the isotropic metric when D-bar is not positive definite (W only sets the variance)."""
    Db = nu["Dbar"]
    if np.all(np.isfinite(Db)) and np.linalg.eigvalsh(Db).min() > 0.0:
        return np.linalg.inv(2.0 * Db)
    if flags is not None:
        flags.append(f"isotropic metric ({tag}: D-bar not positive)")
    return np.eye(Db.shape[0])


def _thetas(nu, h):
    d = nu["Lam"].shape[0]
    return np.array([_theta_rho(nu["Lam"][m, m] / (nu["Dbar"][m, m] * h) if nu["Dbar"][m, m] > 0 else float("inf"))
                     for m in range(d)])


def _lam_influence(rows, order, trL):
    """Per-frame influence rows of s-hat = tr Lam-hat / tr Lam for the raw-increment Lam-hat of the given order."""
    out, parts = [], []
    for Y, val in zip(rows.Y, rows.valid):
        T = Y.shape[0]
        dY = np.diff(Y, axis=0)
        ok = np.isfinite(dY).all(-1) & val[:-1] & val[1:]
        z = np.where(ok[..., None], dY, 0.0)
        acc = {}
        for m in (1, 2, 3, 4):
            a, c = np.zeros(T), np.zeros(T)
            if dY.shape[0] > m:
                k = ok[:-m] & ok[m:]
                a[:dY.shape[0] - m] = np.einsum("tin,tin->t", z[:-m] * k[..., None], z[m:])
                c[:dY.shape[0] - m] = k.sum(1)
            acc[m] = (a, c)
        parts.append(acc)
    tot = {m: (sum(p[m][0].sum() for p in parts), max(sum(p[m][1].sum() for p in parts), 1.0)) for m in (1, 2, 3, 4)}
    w = {1: {1: -1.0}, 2: {1: -1.0, 2: 1.0}, 3: {1: -1.0, 2: 2.0, 3: -1.0},
         4: {1: -1.0, 2: 3.0, 3: -3.0, 4: 1.0}}[order]
    for p in parts:
        out.append(sum(wm * (p[m][0] - p[m][1] * tot[m][0] / tot[m][1]) / tot[m][1] for m, wm in w.items()) / trL)
    return out


# --------------------------------------------------------------------------- instrument fit


def _iv_rows(rows, theta, Bm, W, right, ds, burn):
    Y, B, Bd, val = rows.Y[ds], rows.B[ds], Bm[ds], rows.valid[ds]
    n = Y.shape[0] - max(k for k, _ in right)
    if n <= burn:
        return
    if rows.instr is not None:
        gen = _instr_chunks(rows.instr[ds], rows.chunk)
    else:
        gen = _filter_chunks(B, val, theta, rows.chunk)
    for t0, t1, Ins, N in gen:
        a0, a1 = max(t0, burn), min(t1, n)
        if a1 <= a0:
            continue
        s = slice(a0 - t0, a1 - t0)
        ok = (N[s] > 0).all(-1)
        for k, _ in right:
            ok &= val[a0 + k:a1 + k]
        ok &= np.isfinite(Y[a0 + 1:a1 + 1]).all(-1) & np.isfinite(Y[a0:a1]).all(-1)
        IWs = _metric_rows(Ins[s] * ok[..., None, None], W)
        dY = np.where(ok[..., None], Y[a0 + 1:a1 + 1] - Y[a0:a1], 0.0)
        yield a0, a1, IWs, _quad(Bd, right, a0, a1), dY


def _iv_solve(rows, theta, Bm, W, right, keep=True):
    """One instrument fit: C, G and (with ``keep``) the per-frame moment rows (ds, n, U) of each dataset."""
    h, nb = rows.h, rows.nb
    span = max(k for k, _ in right)
    burn = 1
    G, M = np.zeros((nb, nb)), np.zeros(nb)
    for ds in range(len(rows.Y)):
        for a0, a1, IWs, gb, dY in _iv_rows(rows, theta, Bm, W, right, ds, burn):
            G += _gram(IWs, gb)
            M += _gram(IWs, dY[..., None])[:, 0] / h
    C = np.linalg.solve(G, M)
    if not keep:
        return C, G, None
    psi = []
    for ds in range(len(rows.Y)):
        n = rows.Y[ds].shape[0] - span
        if n <= burn:
            continue
        U = np.zeros((n - burn, nb))
        for a0, a1, IWs, gb, dY in _iv_rows(rows, theta, Bm, W, right, ds, burn):
            U[a0 - burn:a1 - burn] = _rows_dot(IWs, dY / h - gb @ C)
        psi.append((ds, n, U))
    return C, G, psi


def _gram_rows(rows, theta, Bm, W, right, C):
    nb = rows.nb
    span = max(k for k, _ in right)
    burn = 1
    G = np.zeros((nb, nb))
    out = []
    for ds in range(len(rows.Y)):
        n = rows.Y[ds].shape[0] - span
        U = np.zeros((max(n - burn, 0), nb))
        for a0, a1, IWs, gb, dY in _iv_rows(rows, theta, Bm, W, right, ds, burn):
            G += _gram(IWs, gb)
            U[a0 - burn:a1 - burn] = _rows_dot(IWs, gb @ C)
        if n > burn:
            out.append(U)
    return G, out


def _feature_gram(rows):
    """sum over valid frames and particles of b b^T (the same-frame feature Gram, unnormalised)."""
    nb = rows.nb
    Q = np.zeros((nb, nb))
    for B_, v_ in zip(rows.B, rows.valid):
        for t0 in range(0, B_.shape[0], rows.chunk):
            b_ = B_[t0:t0 + rows.chunk] * v_[t0:t0 + rows.chunk][..., None, None]
            Q += np.einsum("tima,timc->ac", b_, b_)
    return Q


def _identification(rows, theta, W, Q0):
    """Is the instrument Gram G1 = sum_t I_t W gbar_t^T non-singular?  Cross-fitted: each half of every record (first
    and second half of its frames) gives the weakest singular pair (u, v) of Q^-1/2 G1_half Q^-1/2 (Q the feature
    Gram); the Gram of the OTHER half is measured along it, s = sum_t a^T I_t W gbar_t^T b (a = Q^-1/2 u, b =
    Q^-1/2 v), and z = (s_1 + s_2) / long-run standard error of the per-frame rows.  Choosing the direction on the same
    rows that measure it would bias z upward (on short records without bound); out of sample, a singular direction
    gives z ~ N(0, 1).  Features collinear to round-off give z = 0."""
    nb = rows.nb
    q, Uq = np.linalg.eigh(0.5 * (Q0 + Q0.T))
    if q.min() <= np.finfo(np.float64).eps * nb * max(q.max(), 0.0):
        return dict(z=0.0, sigma=0.0, collinear=True)
    Qmh = (Uq / np.sqrt(q)) @ Uq.T
    mids, Gh = [], [np.zeros((nb, nb)), np.zeros((nb, nb))]
    for ds in range(len(rows.Y)):
        n = rows.Y[ds].shape[0] - 1
        mid = 1 + max(n - 1, 0) // 2
        mids.append(mid)
        for a0, a1, IWs, gb, _ in _iv_rows(rows, theta, rows.B, W, TRAP, ds, 1):
            second = np.arange(a0, a1) >= mid
            for k, sel in ((0, ~second), (1, second)):
                if sel.any():
                    Gh[k] += _gram(IWs[sel], gb[sel])
    pairs = []
    for k in (0, 1):
        if not np.any(Gh[k]):
            return dict(z=0.0, sigma=0.0, collinear=False)
        u_, s_, vt_ = np.linalg.svd(Qmh @ Gh[k] @ Qmh)
        pairs.append((Qmh @ u_[:, -1], Qmh @ vt_[-1], float(s_[-1])))
    srows = []
    for ds in range(len(rows.Y)):
        n = rows.Y[ds].shape[0] - 1
        if n <= 1:
            continue
        r = np.zeros(n - 1)
        for a0, a1, IWs, gb, _ in _iv_rows(rows, theta, rows.B, W, TRAP, ds, 1):
            second = np.arange(a0, a1) >= mids[ds]
            seg = r[a0 - 1:a1 - 1]
            for k, sel in ((0, ~second), (1, second)):     # half k measured along the other half's direction
                a, b, _ = pairs[1 - k]
                if sel.any():
                    seg[sel] = np.einsum("tima,a,timc,c->t", IWs[sel], a, gb[sel], b)
        srows.append(r)
    cnt = sum(r.size for r in srows)
    tot = sum(r.sum() for r in srows)
    lrv = float(_long_run([(r - tot / max(cnt, 1))[:, None] for r in srows])[0, 0]) if srows else 0.0
    return dict(z=float(tot / np.sqrt(lrv)) if lrv > 0.0 else 0.0, sigma=float(tot), collinear=False,
                sigma_halves=[p_[2] for p_ in pairs])


def _lap_matrix(rows, lam, n_pts=None):
    """Matrix of Lam : grad grad on the span of a single-particle basis, (Lam:grad grad) b_a = sum_k L_ak b_k, fitted by
    least squares on observed positions, and its relative residual (round-off when the span is closed)."""
    nb = rows.nb
    n_pts = n_pts or max(8 * nb, 64)
    rows_b, rows_l = [], []
    prog = rows.prog_lap(lam)
    lap = [None] * len(rows.B) if rows.lazy else rows.rows(prog)[0]
    for ds, (B, Lr, val) in enumerate(zip(rows.B, lap, rows.valid)):
        if rows.lazy:                      # sampled frames from the first window (the identity holds on any frames)
            n = min(val.shape[0], rows.window)
            Lr, _ = rows.window_rows(prog, ds, 0, n)
            if Lr is None:
                continue
            B, val = B[0:n], val[:n]
        idx = np.flatnonzero(val.all(1))
        if idx.size == 0:
            continue
        take = idx[np.linspace(0, idx.size - 1, min(n_pts, idx.size)).astype(int)]
        rows_b.append(B[take].reshape(-1, nb))
        rows_l.append(2.0 * Lr[take].reshape(-1, nb))
        if sum(r.shape[0] for r in rows_b) >= n_pts * rows.d:
            break
    Bs, Ls = np.vstack(rows_b), np.vstack(rows_l)
    Lt, *_ = np.linalg.lstsq(Bs, Ls, rcond=None)
    return Lt.T, float(np.linalg.norm(Ls - Bs @ Lt) / max(np.linalg.norm(Ls), 1e-300))


def _l2_map(rows, Bf, W):
    """A = Q1^-1 Q2: least-squares map of the noisier features onto the raw ones over every observed frame."""
    nb = rows.nb
    Q1, Q2 = np.zeros((nb, nb)), np.zeros((nb, nb))
    for B, Bk, val in zip(rows.B, Bf, rows.valid):
        for t0 in range(0, B.shape[0], rows.chunk):
            b = np.where(val[t0:t0 + rows.chunk][..., None, None], B[t0:t0 + rows.chunk], 0.0)
            Wb = np.einsum("mn,tina->tima", W, b)
            Q1 += np.einsum("tima,timc->ac", Wb, b)
            Q2 += np.einsum("tima,timc->ac", Wb, Bk[t0:t0 + rows.chunk])
    return np.linalg.solve(Q1, Q2)


def _l2_map_rows(rows, Bf, W, A, v):
    """Per-frame influence rows (T, nb) of the L2 map on A v (its sampling and Monte Carlo noise)."""
    nb = rows.nb
    Q = np.zeros((nb, nb))
    out = []
    for B, Bk, val in zip(rows.B, Bf, rows.valid):
        T = B.shape[0]
        U = np.zeros((T, nb))
        for t0 in range(0, T, rows.chunk):
            b = np.where(val[t0:t0 + rows.chunk][..., None, None], B[t0:t0 + rows.chunk], 0.0)
            bf = Bk[t0:t0 + rows.chunk]
            Wb = np.einsum("mn,tina->tima", W, b)
            Q += np.einsum("tima,timc->ac", Wb, b)
            r = np.einsum("timc,c->tim", bf - np.einsum("timc,ce->time", b, A), v)
            U[t0:t0 + rows.chunk] = np.einsum("tima,tim->ta", Wb, r)
        out.append(U)
    Qi = np.linalg.inv(Q)
    return [U @ Qi.T for U in out]


def fit(collection, basis, **kwargs):
    """See :func:`_fit`; a singular linear system (collinear or vanishing features) raises :class:`Unsupported`."""
    try:
        return _fit(collection, basis, **kwargs)
    except np.linalg.LinAlgError as exc:
        raise Unsupported(f"the fit's linear system is singular ({exc}): collinear or vanishing features") from exc


def project_residues(bias, A, sigma):
    """Covariance that the residues of the approximate corrections add to the estimator ``A C``.

    Each residue is a bias estimate of the coefficients ``C``: ``delta``, with the covariance ``cov`` of its estimate
    (``None``: a deterministic correction term).  For the estimator ``A C`` (``A`` the identity for the full fit, the
    selection's projection ``F_SS^-1 F_S.`` for a selected model), of sampling covariance ``sigma``, the bias is
    ``d = A delta``, estimated with covariance ``V = A cov A^T``.  A deterministic term adds ``d d^T``.  An estimated
    one adds, along each direction of the joint eigenbasis of ``V`` and ``sigma`` (the directions in which both the
    estimator's errors and the bias estimate's are independent: ``V u = lambda sigma u``), its squared bias less the
    variance of its estimate, ``(u^T d)^2 - lambda``, floored at zero.  The result does not depend on how the
    coefficients are parametrized, and the noise of the bias estimate adds little where that estimate is more
    precise than the estimator (``lambda << 1``); a per-coefficient bound would not, on a collinear dictionary, and
    would carry that noise into combinations the data determine well."""
    A = np.atleast_2d(np.asarray(A, dtype=float))
    k = A.shape[0]
    out = np.zeros((k, k))
    sig = 0.5 * (np.asarray(sigma, dtype=float) + np.asarray(sigma, dtype=float).T)
    s_, Q = np.linalg.eigh(sig)
    keep = s_ > np.finfo(np.float64).eps * k * max(float(s_.max()), 0.0)
    Ls = Q[:, keep] * np.sqrt(s_[keep])          # sigma = Ls Ls^T on its range
    Wi = Q[:, keep] / np.sqrt(s_[keep])          # whitening: Wi^T sigma Wi = I
    for t in bias:
        d = A @ np.asarray(t["delta"], dtype=float)
        if t.get("cov") is None:
            out += np.outer(d, d)
            continue
        V = A @ np.asarray(t["cov"], dtype=float) @ A.T
        lam, R = np.linalg.eigh(Wi.T @ (0.5 * (V + V.T)) @ Wi)
        z = R.T @ (Wi.T @ d)
        b = np.clip(z ** 2 - lam, 0.0, None)
        M = Ls @ R
        out += (M * b) @ M.T
    return out


def _fit(collection, basis, *, seed=0, return_rows=False, budget_bytes=None):
    """The instrument fit and its frame-t combination on ``collection`` (prepared for ``basis``, as inside
    :meth:`~SFI.inference.base.BaseLangevinInference._structural_scope`).

    Returns a dict: ``C`` (combined coefficients), ``cov`` (their covariance), ``C_iv`` / ``cov_iv`` (instrument
    fit), ``cov_sampling`` (the same without the residues of the approximate corrections: the sampling covariance,
    whose inverse is the information the data carry), ``C_clean`` (same-frame clean fit), ``weight`` (c), ``map``
    (the noise map E, C = E C_raw: noisy features average to b E), ``Dbar`` / ``Lambda`` (the noise statistics the
    fit used: they set its variance only), ``Dbar_residual`` / ``Lambda_residual`` (drift-corrected, from the final
    fit's residuals: the ones to report), ``identified`` (False: the identification test failed and ``C`` is the
    clean fit, ``map`` the identity), ``bias`` (the residues as bias estimates of ``C``, for
    :func:`project_residues`), ``info`` (route, diagnostics) and ``h``; with ``return_rows`` also
    ``rows`` (per dataset, on the frame grid: the influence rows of C_IV and of C_clean - C_IV, stacked (T, 2 nb))."""
    from scipy.linalg import expm

    rows = _Rows(collection, basis, budget_bytes)
    nb, h = rows.nb, rows.h
    nu = _nuisances_free(rows, order=3)
    W = _metric(nu, rows.flags, "raw increments")
    theta = _thetas(nu, h)
    lam, Dbar = nu["Lam"], nu["Dbar"]
    choice = "drift-free"
    Q0 = _feature_gram(rows)
    q0 = np.linalg.eigvalsh(0.5 * (Q0 + Q0.T))
    if not q0.min() > np.finfo(np.float64).eps * nb * max(float(q0.max()), 0.0):
        raise Unsupported("collinear or vanishing features (a feature is a combination of the others on these data)")
    C1, G1, psi = _iv_solve(rows, theta, rows.B, W, TRAP)
    ident = _identification(rows, theta, W, Q0)
    if rows.pdepth == 0 and ident["z"] >= Z_IDENT:
        # second pass: the residual-based noise statistics (with the <J Lam J^T> pattern of the fitted force), kept
        # when their fit is identified; pair / many-body bases keep the drift-free statistics (no pattern), and so
        # does a first fit that is not identified (its residuals carry no information on the noise).
        nr = _nuisances_residual(rows, C1)
        if np.all(np.isfinite(nr["Dbar"])) and np.linalg.eigvalsh(0.5 * (nr["Dbar"] + nr["Dbar"].T)).min() > 0.0:
            W_r = _metric(dict(nu, Dbar=nr["Dbar"]))
            th_r = _thetas(dict(Lam=nr["Lam"], Dbar=nr["Dbar"]), h)
            C_r, G_r, psi_r = _iv_solve(rows, th_r, rows.B, W_r, TRAP)
            ident_r = _identification(rows, th_r, W_r, Q0)
            if ident_r["z"] >= Z_IDENT:
                theta, W, C1, G1, psi = th_r, W_r, C_r, G_r, psi_r
                lam, Dbar = 0.5 * (nr["Lam"] + nr["Lam"].T), nr["Dbar"]
                choice = "residual"
                ident = ident_r
    identified = ident["z"] >= Z_IDENT
    if not identified:
        rows.flags.append(
            f"the instrument fit is not identified: its Gram's weakest direction is {ident['z']:.2g} standard "
            f"errors from singular (a one-sided test at the 2.5 % level needs {Z_IDENT:.2f}), so it cannot determine "
            "every coefficient.  The previous default runs instead ('legacy-robust' when localisation noise is "
            "detected, else 'legacy-clean').  Reduce the basis or use more (or finer) data")
    G1i = np.linalg.inv(G1)
    E, route, map_rows, dlog, Bp_keep = np.eye(nb), "none", None, None, None
    if np.any(lam):
        closure = float("inf")
        if rows.pdepth == 0:
            try:
                Lm, closure = _lap_matrix(rows, lam)
            except Exception:  # noqa: BLE001 -- no second derivatives: the forward-noise map
                closure = float("inf")
        if closure <= CLOSURE_TOL:
            E, route, dlog = expm(0.5 * Lm).T, "exact", (0.5 * Lm).T
        else:
            w_, U_ = np.linalg.eigh(0.5 * (lam + lam.T))
            Sp, Sm = U_ * np.sqrt(np.clip(w_, 0.0, None)), U_ * np.sqrt(np.clip(-w_, 0.0, None))
            if np.any(Sp):
                Bp = _forward_rows(rows, collection, basis, Sp, seed=seed)
                E = E @ _l2_map(rows, Bp, W)
                map_rows, Bp_keep = _l2_map_rows(rows, Bp, W, E, C1), Bp
            if np.any(Sm):
                Bn = _forward_rows(rows, collection, basis, Sm, seed=seed + 7)
                E = E @ np.linalg.inv(_l2_map(rows, Bn, W))
            route = "forward-l2"
    C_iv = E @ C1
    infl = [U_ @ (E @ G1i).T for _, _, U_ in psi]
    trL = float(np.trace(lam))
    if trL != 0.0 and route != "none":
        dCds = (dlog if dlog is not None else _logm_real(E)) @ C_iv
        phis = _lam_influence(rows, 3, trL)
        infl = [U_ + np.outer(phis[ds][1:1 + U_.shape[0]], dCds) for U_, (ds, n, _) in zip(infl, psi)]
    full_rows = map_rows is not None
    if full_rows:
        infl2 = []
        for U_, (ds, n, _) in zip(infl, psi):
            F_ = map_rows[ds].copy()
            F_[1:1 + U_.shape[0]] += U_
            infl2.append(F_)
        infl = infl2
    cov_rows = _long_run(infl)
    cov = 0.5 * (cov_rows + cov_rows.T)
    cov_sampling_iv = cov.copy()          # sampling only: the residues below are bias estimates, not information
    residues, bias = {}, []
    if Bp_keep is not None:
        # first-order bias of the L2 map on a span that is not closed: the ratio map's correction, with the covariance
        # of its estimate
        G2, R2 = _gram_rows(rows, theta, Bp_keep, W, TRAP, C1)
        _, R1 = _gram_rows(rows, theta, rows.B, W, TRAP, E @ C1)
        delta = G1i @ (G2 @ C1 - G1 @ (E @ C1))
        bias.append(dict(kind="l2_map", delta=delta, cov=G1i @ _long_run([a - b for a, b in zip(R2, R1)]) @ G1i.T))
    for t in bias:
        add = project_residues([t], np.eye(nb), cov_sampling_iv)
        cov = cov + add
        residues[t["kind"]] = float(np.sqrt(np.trace(add)))
    cov_iv = 0.5 * (cov + cov.T)

    # ---- frame t: the same-frame clean fit on the same rows and the lambda = 0 combination
    rows.instr = [(b, np.broadcast_to(v[..., None], v.shape + (b.shape[2],)).astype(float))
                  for b, v in zip(rows.B, rows.valid)]
    C_cl, G_cl, psi_cl = _iv_solve(rows, theta, rows.B, W, TRAP)
    rows.instr = None
    Gci = np.linalg.inv(G_cl)
    cl = {ds: U for ds, n, U in psi_cl}
    stacked = []
    for U_iv, (ds, n, _) in zip(infl, psi):
        T = rows.Y[ds].shape[0]
        Fi = _frame_rows(U_iv, 0 if full_rows else 1, T, nb)
        Fc = _frame_rows(cl[ds] @ Gci.T, 1, T, nb) if ds in cl else np.zeros((T, nb))
        stacked.append(np.hstack([Fi, Fc - Fi]))
    stacked_out = stacked if return_rows else None
    if identified:
        Om = _long_run(stacked)
        n_neg = int(np.sum(np.linalg.eigvalsh(0.5 * (Om + Om.T)) < 0.0))
        Q = Q0 / max(np.trace(Q0), 1e-300)
        c, dmove, move, H, rank, phi0 = frame_t_rule(Om, nb, C_cl - C_iv, Q)
        C = C_iv + c * dmove
        cov_c = cov_iv + move
        cov_c = 0.5 * (cov_c + cov_c.T)
        cov_s = cov_sampling_iv + move        # the same without the residues: the information the data carry
        cov_s = 0.5 * (cov_s + cov_s.T)
        frame_t = dict(weight=float(c), hausman=H, rank=rank, overdispersion=float(phi0), negative_eigenvalues=n_neg)
        E_out, route_out = E, route
    else:
        # the instrument fit cannot determine every coefficient (identification test above): the same-frame clean fit,
        # with the long-run sandwich of its own rows (on the raw features: no noise map)
        Fc = [_frame_rows(U @ Gci.T, 1, rows.Y[ds].shape[0], nb) for ds, U in cl.items()]
        cov_c = _long_run(Fc)
        cov_c = cov_s = 0.5 * (cov_c + cov_c.T)
        C, c = C_cl, 1.0
        frame_t = dict(weight=1.0, fallback="same-frame clean fit (instrument fit not identified)")
        E_out, route_out = np.eye(nb), "none"
        bias = []
    info = dict(noise_statistics=choice, theta=np.asarray(theta).tolist(), noise_map=route_out, residues=residues,
                identification=ident, frame_t=frame_t, flags=list(rows.flags))
    # noise statistics to report: the drift-free metric D-bar is biased by about -1.5 lambda h, so the
    # reported pair comes from the trapezoid residuals of the final coefficients on the raw features, C_raw = E^-1 C
    # (with the <J Lam J^T> noise pattern of the fitted force on single-particle bases); a residual D-bar that is not
    # positive definite (noise-dominated short records) yields to the drift-free pair from the raw increments
    rep = dict(Dbar=nu["Dbar"], Lam=nu["Lam"], source="drift-free")
    rr = _nuisances_residual(rows, np.linalg.solve(E_out, C), jpattern=rows.pdepth == 0)
    if np.all(np.isfinite(rr["Dbar"])) and np.linalg.eigvalsh(rr["Dbar"]).min() > 0.0:
        rep = dict(rr, source="residual")
    else:
        info["flags"].append("the drift-corrected D-bar from the fit's residuals is not positive definite (noise-"
                             "dominated or short records): the drift-free lag estimate from the raw increments is "
                             "reported instead, biased by the drift at coarse sampling")
    info["reported_noise_statistics"] = rep["source"]
    return dict(C=C, cov=cov_c, cov_sampling=cov_s, C_iv=C_iv, cov_iv=cov_iv, C_clean=C_cl, weight=float(c),
                map=E_out, Dbar=np.asarray(Dbar), Lambda=np.asarray(lam), Dbar_residual=np.asarray(rep["Dbar"]),
                Lambda_residual=np.asarray(rep["Lam"]), identified=identified, info=info, h=h, bias=bias,
                **({"rows": stacked_out} if return_rows else {}))
