# SFI/inference/_uli_diffusion.py
r"""Underdamped diffusion fields of the model-free force design: ``infer_diffusion_linear()`` (the default,
``method="model-free"``) and ``infer_diffusion_linear(method="drift-corrected")``.

Both regress an 8-frame per-frame diffusion :math:`D_t` (frames t-3 .. t+4) on the diffusion basis at the
4-frame test point of ``infer_force_linear(preset="model-free")``, with the test point's localisation
noise removed by Gaussian deconvolution.

``"model-free"``: :math:`D_t` is the force design's own per-frame diffusion
(:func:`SFI.inference._uli_model_free._d_t`, the same stencil, not a copy), on the raw second
differences, and the Gram matrix is the plain deconvolved one.  No force is needed.  Exact in the
localisation noise and at first order in h for a constant D (its mean is free of the drift power
:math:`|F|^2`, the O(h) bias of the 3-frame stencils); a state-dependent D keeps a small O(h) term (relative
coefficient 0.20).  Its mean is the default constant D-bar of
:meth:`~SFI.inference.underdamped.UnderdampedLangevinInference.compute_diffusion_constant`.

``"drift-corrected"``: exact at first order in the frame interval h for a diffusion field
D(x, v) quadratic in the state, and exact in the localisation noise Λ; needs a fitted force.

Per-frame diffusion on frames t-3 .. t+4 from the six drift-corrected second differences

.. math::

   r_m = \Delta_m - h^2 \hat F(\hat z^{(3)}_m), \qquad
   \hat z^{(3)}_m = \Big(\tfrac13 (x_{m-1} + x_m + x_{m+1}),\ \tfrac{1}{2h}(x_{m+1} - x_{m-1})\Big),
   \qquad D_t = h^{-3} \sum_{jk} M_{jk}\, r_{t+j} r_{t+k}^\top,

with :math:`\hat F` the fitted force.  The stencil's lag weights :math:`(w_0, w_1, w_2) = (\tfrac12, 1, 1)`
cancel the noise pattern that the force's noisy argument puts on the differences, for any force; its
remaining freedom minimises the long-run variance at :math:`\Lambda = D h^3`.  The field
:math:`D(z) = \sum_a C_a B_a(z)` is regressed at the test point :math:`\hat z = (\hat x, \hat v)` of the
model-free force design (four frames, mid-interval), whose localisation noise
:math:`S = \mathrm{diag}(|p|^2\Lambda,\ |q|^2\Lambda/h^2)` is removed by Gaussian deconvolution:

.. math::

   M_a = \langle \tilde B_a(\hat z) : D_t\rangle - \text{leak}_a,\qquad
   G_{ab} = \langle (B_a : B_b)^\sim(\hat z)\rangle
            - c_7 h\,\langle D_t : \nabla_v^2 (B_a : B_b)^\sim\rangle,

:math:`\tilde B = B - \tfrac12 S : \nabla^2 B`,
:math:`(B_a : B_b)^\sim = \tilde B_a : \tilde B_b - \nabla B_a \cdot S \nabla B_b
+ \tfrac12 \operatorname{tr}(S H_a S H_b)` (exact for features at most quadratic in the reconstructed
state; position dependence beyond is corrected at the design order), :math:`c_7 = -143/300` the
smoothing constant of the test point.  In d > 1 a stencil designed coordinate by coordinate leaks across
coordinates: the moments carry
:math:`\text{leak}_a = c_7 h \langle [D_{kl}D_{mn} - \tfrac12(D_{km}D_{ln} + D_{kn}D_{lm})]\,
\partial_{v_m}\partial_{v_n} B_{a,kl}\rangle`, subtracted with the stencil's own constant average
:math:`\bar D` (pass 1), then with the pass-1 field at the test point (pass 2).  The model-free design
regresses on the plain Gram (no smoothing term, no leak: its stencil is built to match it).

Interacting systems: the force may be a (free-space) pair force; the diffusion basis may depend on the
particle's own state and on its neighbours' positions, not on their velocities (then each particle's
field is exact as written; the full N·d form is not implemented).
"""
from __future__ import annotations

import contextlib

import jax.numpy as jnp
import numpy as np

from SFI.integrate.api import _row_window, integrate, integrate_rows, required_frames, shared_rows
from SFI.integrate.integrand import PBC_REF_KEY, ConstOperand, ExprOperand, Integrand, Term, TimeOperand

from ._uli_model_free import _C7, _KEY, _P2, _Q2, _WINDOW_BYTES, _d_t, _h, _inv_h2, _lag_sum, _v_hat, _x_hat


def _chunk(chunk_target_bytes):
    """``chunk_target_bytes`` for the integrator, when given."""
    return {} if chunk_target_bytes is None else {"chunk_target_bytes": chunk_target_bytes}

# The drift-corrected stencil on the six interior second differences (centres t-2 .. t+3): exact through O(h) and
# in the noise for D quadratic in (x, v); minimum long-run variance at r = Λ/(D h³) = 1, then minimum O(h²)
# residual on a set of test systems.
_M = np.array([
    [1.319943836672789e-02, -3.981996061131823e-04, -1.174102600745341e-01, -8.002488017084118e-02,
     -2.105073919662093e-02, 1.362650664703907e-02],
    [-3.981996061131823e-04, 4.459489466415273e-02, -1.496593151292905e-01, 2.773522845043170e-01,
     1.155949529931643e-01, 1.330579338620513e-01],
    [-1.174102600745341e-01, -1.496593151292905e-01, 4.527843203011379e-01, 1.649546756193999e-01,
     1.510244274112326e-01, 2.805004256780613e-01],
    [-8.002488017084118e-02, 2.773522845043170e-01, 1.649546756193999e-01, -9.934858271157140e-02,
     3.942082433298993e-01, 1.890335481589837e-01],
    [-2.105073919662093e-02, 1.155949529931643e-01, 1.510244274112326e-01, 3.942082433298993e-01,
     2.091940086513383e-01, 9.089459578610352e-02],
    [1.362650664703907e-02, 1.330579338620513e-01, 2.805004256780613e-01, 1.890335481589837e-01,
     9.089459578610352e-02, -1.204240792717861e-01],
])


def _needs_extras(field) -> bool:
    return bool(tuple(getattr(field, "required_extras", ()) or ())
                or tuple(getattr(field, "structural_extras", ()) or ()))


def check_force(force, label: str = "method='drift-corrected'",
                why: str = "the fitted force is evaluated at six 3-frame points per row") -> None:
    """Refuse periodic pair features where a design reads the force (or the basis) over more frames than one periodic
    image reference covers: the drift-corrected diffusion field, and the lag passes of ``preset='constant-noise'``,
    of the drift-corrected D-bar and of its drift check (frames -4 .. 4 of every row)."""
    if PBC_REF_KEY in (getattr(force, "particle_extras", ()) or ()):
        raise NotImplementedError(
            f"{label} does not support periodic pair bases yet: {why}, which needs one image reference for every "
            "pair.  Use the default force preset 'model-free' and the default compute_diffusion_constant(), which "
            "read the basis on four frames and no basis at all")


def _dt_op(force):
    """Per-frame drift-corrected diffusion D_t (rows, N, d, d) on frames t-3 .. t+4.

    A stencil operator (:func:`SFI.inference.graph_diffusion._op`): a plain time operator receives only the
    streams it declares, so the row's particle masks would never reach the fitted force, and a pair force would
    then sum over unobserved neighbours (NaN positions, or ghost neighbours at a fill value).  The force gets the
    row's state mask, and the residuals of particles the row does not observe are zeroed (NaN-safe), as in the
    model-free design."""
    from SFI.inference.graph_diffusion import _op, _valid

    reqs = set(_KEY.values()) | {"dt"}
    if _needs_extras(force):
        reqs.add("extras")

    def fn(**s):
        X = {j: s[k] for j, k in _KEY.items()}
        h = s["dt"].reshape(s["dt"].shape + (1,) * (X[0].ndim - s["dt"].ndim))
        kw = {}
        mask = s.get("mask_state", s.get("mask_out"))
        if mask is not None:
            kw["mask"] = mask
        if _needs_extras(force):
            kw["extras"] = s["extras"]
        r = []
        for m in range(-2, 4):
            x3 = (X[m - 1] + X[m] + X[m + 1]) / 3.0
            v3 = (X[m + 1] - X[m - 1]) / (2.0 * h)
            F = jnp.asarray(force(x3, v=v3, **kw))
            r.append(_valid(s, X[m + 1] - 2.0 * X[m] + X[m - 1] - h * h * F))
        r = jnp.stack(r, axis=0)
        D = jnp.einsum("j...a,jk,k...b->...ab", r, jnp.asarray(_M), r)
        D = 0.5 * (D + jnp.swapaxes(D, -1, -2))
        return D / h[..., None] ** 3

    return _op(fn, reqs, "D_drift_corrected_uli")


class _Operands:
    """The diffusion basis and its derivatives at the test point, the per-frame D_t and the constants.

    ``force=None``: the model-free design (the force design's own D_t, plain Gram); otherwise the
    drift-corrected one (D_t on the second differences minus the force, smoothing-corrected Gram)."""

    def __init__(self, dbasis, force, Lam):
        pair = getattr(dbasis, "pdepth", 0) >= 1

        def d(e, var):
            return e.d_v(same_particle=pair) if var == "v" else e.d_x(same_particle=pair)

        def expr(e, alias):
            return ExprOperand(expr=e, x=_x_hat, v=_v_hat, alias=alias)

        self.has_v = bool(dbasis.needs_v)
        self.B = expr(dbasis, "B")
        self.Bx, self.Bxx = expr(d(dbasis, "x"), "Bx"), expr(d(d(dbasis, "x"), "x"), "Bxx")
        if self.has_v:
            self.Bv, self.Bvv = expr(d(dbasis, "v"), "Bv"), expr(d(d(dbasis, "v"), "v"), "Bvv")
            self.Bvx = expr(d(d(dbasis, "x"), "v"), "Bvx")          # (i, k_v, p_x, m, n, a)
        self.Lam = ConstOperand(jnp.asarray(Lam), alias="Lam")
        self.ih2 = TimeOperand(_inv_h2, alias="ih2")
        self.h = TimeOperand(_h, alias="h")
        self.smoothing = force is not None                  # pairing of stencil and Gram (see the module notes)
        self.Dt = TimeOperand(_d_t if force is None else _dt_op(force), alias="Dt")


# Row terms (einsum, operands, scale), drift index b; S_v = q2 Λ/h² ("ih2", "Lam"), S_x = p2 Λ ("Lam").
def _gram_terms(has_v, smoothing=True):
    """Deconvolved Gram rows; with ``smoothing`` also the -c7 h D_t : ∇_v²(B_a:B_b)~ rows (drift-corrected
    design only)."""
    t = [("imna,imnb->iab", ("B", "B"), 1.0),
         # -1/2 (S:∇²B_a):B_b - 1/2 B_a:(S:∇²B_b)
         ("kl,iklmna,imnb->iab", ("Lam", "Bxx", "B"), -0.5 * _P2),
         ("kl,imna,iklmnb->iab", ("Lam", "B", "Bxx"), -0.5 * _P2),
         # +1/4 (S:∇²B_a):(S:∇²B_b)
         ("kl,iklmna,pq,ipqmnb->iab", ("Lam", "Bxx", "Lam", "Bxx"), 0.25 * _P2 * _P2),
         # -∇B_a·S∇B_b
         ("kl,ikmna,ilmnb->iab", ("Lam", "Bx", "Bx"), -_P2),
         # +1/2 tr(S H_a S H_b)
         ("kl,ilpmna,pq,iqkmnb->iab", ("Lam", "Bxx", "Lam", "Bxx"), 0.5 * _P2 * _P2)]
    if has_v:
        t += [("i,kl,iklmna,imnb->iab", ("ih2", "Lam", "Bvv", "B"), -0.5 * _Q2),
              ("i,kl,imna,iklmnb->iab", ("ih2", "Lam", "B", "Bvv"), -0.5 * _Q2),
              ("i,i,kl,iklmna,pq,ipqmnb->iab", ("ih2", "ih2", "Lam", "Bvv", "Lam", "Bvv"), 0.25 * _Q2 * _Q2),
              ("i,kl,iklmna,pq,ipqmnb->iab", ("ih2", "Lam", "Bvv", "Lam", "Bxx"), 0.25 * _Q2 * _P2),
              ("i,kl,iklmna,pq,ipqmnb->iab", ("ih2", "Lam", "Bxx", "Lam", "Bvv"), 0.25 * _P2 * _Q2),
              ("i,kl,ikmna,ilmnb->iab", ("ih2", "Lam", "Bv", "Bv"), -_Q2),
              ("i,i,kl,ilpmna,pq,iqkmnb->iab", ("ih2", "ih2", "Lam", "Bvv", "Lam", "Bvv"), 0.5 * _Q2 * _Q2),
              # mixed blocks of tr(S H_a S H_b): S_v H^vx_a S_x H^xv_b and S_x H^xv_a S_v H^vx_b
              ("i,kl,ilpmna,pq,ikqmnb->iab", ("ih2", "Lam", "Bvx", "Lam", "Bvx"), 0.5 * _Q2 * _P2),
              ("i,pq,ikqmna,kl,ilpmnb->iab", ("ih2", "Lam", "Bvx", "Lam", "Bvx"), 0.5 * _P2 * _Q2)]
    if has_v and smoothing:
        t += [# smoothing: -c7 h D_t : ∇_v²(B_a:B_b)~
              ("i,ikl,iklmna,imnb->iab", ("h", "Dt", "Bvv", "B"), -_C7),
              ("i,ikl,imna,iklmnb->iab", ("h", "Dt", "B", "Bvv"), -_C7),
              ("i,ikl,iklmna,i,pq,ipqmnb->iab", ("h", "Dt", "Bvv", "ih2", "Lam", "Bvv"), 0.5 * _C7 * _Q2),
              ("i,ikl,iklmna,pq,ipqmnb->iab", ("h", "Dt", "Bvv", "Lam", "Bxx"), 0.5 * _C7 * _P2),
              ("i,ikl,i,pq,ipqmna,iklmnb->iab", ("h", "Dt", "ih2", "Lam", "Bvv", "Bvv"), 0.5 * _C7 * _Q2),
              ("i,ikl,pq,ipqmna,iklmnb->iab", ("h", "Dt", "Lam", "Bxx", "Bvv"), 0.5 * _C7 * _P2),
              ("i,ikl,ikmna,ilmnb->iab", ("h", "Dt", "Bv", "Bv"), -2.0 * _C7),
              ("i,ikl,i,pq,ikpmna,ilqmnb->iab", ("h", "Dt", "ih2", "Lam", "Bvv", "Bvv"), 2.0 * _C7 * _Q2),
              ("i,ikl,pq,ikpmna,ilqmnb->iab", ("h", "Dt", "Lam", "Bvx", "Bvx"), 2.0 * _C7 * _P2)]
    return t


def _moment_terms(has_v):
    t = [("imn,imna->ia", ("Dt", "B"), 1.0),
         ("kl,imn,iklmna->ia", ("Lam", "Dt", "Bxx"), -0.5 * _P2)]
    if has_v:
        t += [("i,kl,imn,iklmna->ia", ("ih2", "Lam", "Dt", "Bvv"), -0.5 * _Q2)]
    return t


def _leak_terms(model: str):
    """-c7 h [D_mn D_pq - (D_mp D_nq + D_mq D_np)/2] ∂_vp ∂_vq B_a,mn with D the constant "Dbar" or, for
    ``model="field"``, the field B·C1 at the test point."""
    if model == "constant":
        return [("i,mn,pq,ipqmna->ia", ("h", "Db", "Db", "Bvv"), -_C7),
                ("i,mp,nq,ipqmna->ia", ("h", "Db", "Db", "Bvv"), 0.5 * _C7),
                ("i,mq,np,ipqmna->ia", ("h", "Db", "Db", "Bvv"), 0.5 * _C7)]
    return [("i,imnc,c,ipqd,d,ipqmna->ia", ("h", "B", "C1", "B", "C1", "Bvv"), -_C7),
            ("i,impc,c,inqd,d,ipqmna->ia", ("h", "B", "C1", "B", "C1", "Bvv"), 0.5 * _C7),
            ("i,imqc,c,inpd,d,ipqmna->ia", ("h", "B", "C1", "B", "C1", "Bvv"), 0.5 * _C7)]


def _integrand(ops, terms, consts=()):
    names = {n for _, o, _ in terms for n in o}
    exprs = [getattr(ops, n) for n in ("B", "Bx", "Bxx", "Bv", "Bvv", "Bvx") if n in names]
    times = [getattr(ops, n) for n in ("ih2", "h", "Dt") if n in names]
    cs = [ops.Lam] if "Lam" in names else []
    cs += [c for c in consts if c.alias in names]
    return Integrand(exprs=exprs, times=times, consts=cs, terms=[Term(eq=eq, ops=o, scale=s) for eq, o, s in terms])


def programs(dbasis, force, Lam):
    """(operands, Gram program, moment program, D_t average program) of the D field (``force=None``: the
    model-free design)."""
    ops = _Operands(dbasis, force, Lam)
    dbar = Integrand(times=[ops.Dt], terms=[Term(eq="imn->imn", ops=("Dt",))])
    return (ops, _integrand(ops, _gram_terms(ops.has_v, ops.smoothing)), _integrand(ops, _moment_terms(ops.has_v)),
            dbar)


def fit(data, dbasis, force, Lam, *, chunk_target_bytes=None):
    """D field (``force=None``: model-free; else drift-corrected).  Returns ``(G, M, measure, info)``: Gram
    and moments as sums over the rows (per-point weights, as the other linear diffusion fits), the row
    measure, and the state of the fit (``info["state"]``, read by :func:`score_covariance`)."""
    ops, Gp, Mp, Dp = programs(dbasis, force, Lam)
    d = int(np.asarray(Lam).shape[-1])
    frames = required_frames(Gp, Mp, Dp)

    def run(prog):
        v, m = integrate(data, prog, reduce="sum", weight_by_dt=False, return_measure=True,
                         **_chunk(chunk_target_bytes))
        return np.asarray(v, dtype=float), float(m)

    with shared_rows(frames):
        G, meas = run(Gp)
        M, _ = run(Mp)
        Dsum, _ = run(Dp)
    if not meas > 0.0:
        design = "drift-corrected" if ops.smoothing else "model-free"
        raise ValueError(f"method={design!r}: no complete rows (needs 8 consecutive frames)")
    Dbar = 0.5 * (Dsum + Dsum.T) / meas
    info = dict(rows=meas, passes=1, Dbar=Dbar)
    state = dict(frames=frames, leak=None, C1=None, Dbar=Dbar)
    if d > 1 and ops.has_v and ops.smoothing:
        # pass 1: the leak with the stencil's own constant average; pass 2: with the pass-1 field
        L1 = ConstOperand(jnp.asarray(Dbar), alias="Db")
        with shared_rows(frames):
            leak1, _ = run(_integrand(ops, _leak_terms("constant"), (L1,)))
        C1 = np.linalg.lstsq(G, M + leak1, rcond=None)[0]
        C1op = ConstOperand(jnp.asarray(C1), alias="C1")
        with shared_rows(frames):
            leak2, _ = run(_integrand(ops, _leak_terms("field"), (C1op,)))
        M = M + leak2
        info["passes"] = 2
        state.update(leak="field", C1=C1)
    info["state"] = state
    return G, M, meas, info


def score_covariance(data, dbasis, force, Lam, state, coefficients, *, chunk_target_bytes=None):
    """Long-run covariance ``S`` of the estimating-function rows ``ψ_t = m_t - g_t C`` (sums, as G and M).

    The Gram rows are included (the localisation noise of the regressors, errors in variables).  Rows are
    lag-summed over |k| ≤ 7 frames (the span of the 8-frame rows), per particle and dataset for a
    single-particle basis, summed over particles first for a pair basis.
    """
    ops = _Operands(dbasis, force, Lam)
    C = ConstOperand(jnp.asarray(coefficients), alias="C")
    terms = list(_moment_terms(ops.has_v))
    consts = [C]
    if state.get("leak") == "field":
        consts.append(ConstOperand(jnp.asarray(state["C1"]), alias="C1"))
        terms += _leak_terms("field")                     # minus the leak, as in the fit's moments
    for eq, o, s in _gram_terms(ops.has_v, ops.smoothing):
        ins, _ = eq.split("->")
        terms.append((f"{ins},b->ia", o + ("C",), -s))
    prog = _integrand(ops, terms, consts)
    per_particle = getattr(dbasis, "pdepth", 0) < 1
    p = int(np.asarray(coefficients).shape[0])
    lo, hi = min(state["frames"] | {0}), max(state["frames"] | {0})
    pad = hi - lo

    def rows_of(window=None):
        scope = contextlib.nullcontext() if window is None else _row_window(window)
        with shared_rows(state["frames"]), scope:
            return integrate_rows(data, prog, reduce_over_particles=not per_particle, weight_by_dt=False,
                                  return_weights=per_particle, **_chunk(chunk_target_bytes))

    def grid_of(item, g0, g1):
        t_idx, Y = np.asarray(item[0]), np.asarray(item[1], dtype=float)
        Y = np.where(np.asarray(item[2])[..., None] > 0, Y, 0.0) if per_particle else Y[:, None, :]
        grid = np.zeros((g1 - g0,) + Y.shape[1:])
        grid[t_idx - g0] = Y
        return grid

    # Long records in windows of rows (each with the margin its lags read), so the rows held at once stay within
    # the budget whatever the record's length (the estimating functions are not centred: no first pass).
    n_max = 1 if not per_particle else max(int(ds.N) for ds in data.datasets)
    budget = _WINDOW_BYTES if chunk_target_bytes is None else int(chunk_target_bytes)
    n_win = max(4 * pad + 1, budget // (3 * 8 * n_max * p))
    lengths = [int(np.asarray(ds.X).shape[0]) for ds in data.datasets]
    S = np.zeros((p, p))
    if max(lengths) <= n_win:                      # every dataset in one window: all rows at once
        for item in rows_of().values():
            if len(item[0]):
                t = np.asarray(item[0])
                g = grid_of(item, int(t.min()), int(t.max()) + 1)
                S += _lag_sum(g, g, -pad, pad)
    else:
        for ds, T in enumerate(lengths):
            for a in range(0, T, n_win):
                b = min(T, a + n_win)
                w0, w1 = max(0, a - pad), min(T, b + pad)
                rows = rows_of({ds: (w0, w1)})
                if ds in rows and len(rows[ds][0]):
                    g = grid_of(rows[ds], w0, w1)
                    S += _lag_sum(g, g, -pad, pad, own=(a - w0, b - w0))
    return 0.5 * (S + S.T)
