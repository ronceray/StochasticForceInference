# SFI/inference/_uli_model_free.py
r"""Model-free underdamped force estimator (``infer_force_linear(preset="model-free")``).

Exact at first order in the frame interval h for any diffusion D(x, v), exact in the localisation noise Λ, with an
Itô term built from a per-frame diffusion estimate (no model of D).

Kinematics at mid-interval (reference time t + h/2, least-squares line through frames t-1 .. t+2):

.. math::

   \hat x = \tfrac14\sum_{j=-1}^{2} x_{t+j},\quad
   \hat v = \tfrac{1}{10h}\,(-3x_{t-1} - x_t + x_{t+1} + 3x_{t+2}),\quad
   \hat a = \tfrac{1}{2h^2}\,(x_{t-1} - x_t - x_{t+1} + x_{t+2}).

Per-frame diffusion on frames t-3 .. t+4, :math:`D_t = \sum_{jk} W_{jk}\,x_{t+j} x_{t+k}^\top / h^3`
(written on the six interior second differences).  W is normalised, noise-exact by structure
(:math:`\operatorname{tr} W = 0`, :math:`Wp = Wq = 0`: its noise is uncorrelated with the test
point's), free of the drift power (:math:`\sum w = 0`) and of the O(h) Gaussian and (x, v)-dependent
D terms; its three remaining weights minimise the O(h²) force error on damped linear oscillators.

Estimating equation (Itô weight 1):

.. math::

   M_a = \langle \hat a\cdot A^{-1} b_a\rangle - \langle D_t A^{-1} : \partial_v b_a\rangle
         - 2M_x h\,\langle D_t A^{-1} : \partial_x b_a\rangle,

   G_{ab} = \langle b_a\cdot A^{-1} b_b\rangle
            - \langle S : (\partial b_a\, A^{-1}\, \partial b_b
              + \tfrac12\, b_a\cdot A^{-1}\,\partial^2 b_b)\rangle_{v,x}
            - 2c_7 h\,\langle D_t : (\partial_v b_a\, A^{-1}\, \partial_v b_b
              + \tfrac12\, b_a\cdot A^{-1}\,\partial_v^2 b_b)\rangle,

with :math:`M_x = 13/24`, :math:`c_7 = -143/300`, :math:`S_v = |q|^2\Lambda/h^2 = \Lambda/(5h^2)`,
:math:`S_x = |p|^2\Lambda = \Lambda/4`, all evaluated at :math:`\hat z = (\hat x, \hat v)`.  The terms
with :math:`D_t` are averaged over rows where frames t-3 .. t+4 are observed, the others over rows
where t-1 .. t+2 are ("split rows"; unbiased when frames are missing independently of the motion).

Gyroscopic correction (on by default in the preset), for velocity couplings with a rotating part (magnetic or Coriolis
forces, odd friction, chiral active particles): one explicit step
:math:`C = C_0 - G^{-1} G_\Omega C_0` with
:math:`(G_\Omega)_{ab} = c_\Omega h\,\langle (J_b D_t - D_t J_b^\top) A^{-1} : J_a\rangle`,
:math:`J_b = \partial_v b_b`, :math:`c_\Omega = 103/120`.  It vanishes in expectation when D is
isotropic and the force's velocity Jacobian is symmetric.

Coefficient covariance (:func:`longrun_covariance`): the sandwich
:math:`\operatorname{Cov}(\hat C) = \sum_t\sum_k u_t u_{t+k}^\top`, with :math:`u_t` the influence row of
frame t: the row's estimating function :math:`\psi_t = m_t - g_t \hat C_0` (moment and Gram rows, so the
localisation noise of the regressors is included), centred within its row set, projected by
:math:`(1 - G^{-1}G_\Omega)\,G^{-1}`, plus the linearised gyroscopic step.  Rows that share no frame are
correlated only through the conditional mean of the later row given the state at its first frame, an
:math:`O((\lambda h)^2)` remainder on linear systems; each pair of row sets is therefore summed over the
lags at which its rows share a frame, read off the stencils (no bandwidth).  The clean-Fisher formula
:math:`G^{-1}` misses the per-frame diffusion's fluctuations, the regressors' noise and the overlap of
the stencils, and under localisation noise it is far too narrow.

Interacting bases (``pdepth >= 1``: pairs, neighbour lists of any size, many-body interactors, grid
stencils): N particles in d dimensions are one underdamped system in N·d dimensions, so the estimating
equation holds as written with every derivative and contraction running over all particles; the basis is only differentiated along directions of the whole configuration, whatever its graph.
:math:`D_t = h^{-3}\sum_k \lambda_k u_k u_k^\top` over the whole configuration, with :math:`u_k` the
eigen-combinations of the interior second differences of the stencil above (four directions); the Itô,
positional and smoothing terms are forward-mode derivatives of the basis along the :math:`u_k` (first and
second order: no Jacobian blocks, and shared noise between particles included).
The localisation-noise corrections sum over every neighbour a feature depends on, each with its own
independent noise: :math:`\sum_j S : (\partial_j b_a A^{-1} \partial_j b_b + \tfrac12 b_a\cdot A^{-1}
\partial_j^2 b_b)`, estimated without bias by structured sign probes: a random sign :math:`\xi_j = \pm 1`
per particle (from :func:`~SFI.integrate.integrate`'s per-row keys, :data:`_N_SETS` sets per row) applied
along each coordinate in turn, :math:`t_k = \xi \otimes e_k`, giving :math:`\sum_{kl} S_{kl}\,[(J t_k)_a
\cdot A^{-1} (J t_l)_b + \tfrac12 b_a\cdot A^{-1} J^2[t_k, t_l]_b]`.  As :math:`\xi_i^2 = 1`, every
same-particle product is exact and the probes carry only the cross-particle blocks: one particle gives the
single-particle fit exactly.  The gyroscopic term uses the constant :math:`\bar D = A/2` on every particle,
with a second sign probe :math:`z`: :math:`\operatorname{tr}(J_b \bar D A^{-1} J_a) = \sum_{kn} E[(t_k\cdot
J_b z_n)(A^{-1}\bar D z_n\cdot J_a t_k)]`, :math:`\operatorname{tr}(\bar D J_b^\top A^{-1} J_a) =
\sum_{kn} \bar D_{nk} E[(J_b t_n)\cdot A^{-1} J_a t_k]` (force rows).  Error bars: the influence rows are
summed over the particles of a frame (particles are correlated through shared neighbours and noise) before
the lag sums.
"""
from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
import numpy as np

from SFI.integrate.api import _row_window, integrate, integrate_rows, required_frames, shared_rows
from SFI.integrate.integrand import ConstOperand, ExprOperand, Integrand, Term, TimeOperand
from SFI.integrate.timeops import timeop
from SFI.utils.maths import _stable_pinv64


def _chunk(chunk_target_bytes):
    """``chunk_target_bytes`` for the integrator, when given."""
    return {} if chunk_target_bytes is None else {"chunk_target_bytes": chunk_target_bytes}

# Design constants (derived; see the module docstring).
_P = {-1: 0.25, 0: 0.25, 1: 0.25, 2: 0.25}            # test-point position weights
_Q = {-1: -0.3, 0: -0.1, 1: 0.1, 2: 0.3}              # velocity weights (times 1/h)
_A = {-1: 0.5, 0: -0.5, 1: -0.5, 2: 0.5}              # acceleration weights (times 1/h^2)
_Q2, _P2 = 0.2, 0.25                                  # |q|^2, |p|^2: localisation-noise variances / Lambda
_C7 = -143.0 / 300.0                                  # smoothing (cusp) constant of the test point
_MX = 13.0 / 24.0                                     # positional defect
_C_OMEGA = 103.0 / 120.0                              # gyroscopic constant
_W = np.array([                                       # per-frame diffusion stencil on frames t-3 .. t+4
    [0.03329910737547596, -0.02164152398427739, -0.15396595683367997, 0.030896631595003776,
     0.40010460731103253, -0.2770352820723558, -0.10324460772266858, 0.09158702433146948],
    [-0.02164152398427739, 0.004044311487505087, 0.12488400683463691, 0.07549815467565194,
     -0.5256483298552141, 0.3252661683449257, 0.12722479896491018, -0.10962758646813822],
    [-0.15396595683367997, 0.12488400683463691, 0.7380998323879132, -0.6852459746904822,
     -0.8438075477827764, 0.7909536900853438, 0.32845765682794203, -0.2993757068288976],
    [0.030896631595003776, 0.07549815467565194, -0.6852459746904822, 0.1054078081394352,
     1.8449223077925767, -1.2650841412415297, -0.6692653492189385, 0.562870562948283],
    [0.40010460731103253, -0.5256483298552141, -0.8438075477827764, 1.8449223077925767,
     -1.1584219722368228, 0.157307212227023, 0.3531577279540549, -0.2276140054098738],
    [-0.2770352820723558, 0.3252661683449257, 0.7909536900853438, -1.2650841412415297,
     0.157307212227023, 0.3168232389291617, -0.012350035563055483, -0.03588085070951295],
    [-0.10324460772266858, 0.12722479896491018, 0.32845765682794203, -0.6692653492189385,
     0.3531577279540549, -0.012350035563055483, -0.040636539730790774, 0.016656348488546264],
    [0.09158702433146948, -0.10962758646813822, -0.2993757068288976, 0.562870562948283,
     -0.2276140054098738, -0.03588085070951295, 0.016656348488546264, 0.0013842136481238328],
])
_KEY = {-3: "X_m3", -2: "X_minusminus", -1: "X_minus", 0: "X", 1: "X_plus", 2: "X_plusplus", 3: "X_p3",
        4: "X_p4"}
_N_SETS = 1                                           # sign-probe sets per row (pair bases; unbiased for any count)


def _interior_stencil(W: np.ndarray) -> np.ndarray:
    """W on frames -3..4 as M on the six interior second differences: W = Dd^T M Dd (W kills 1 and t)."""
    offs = list(range(-3, 5))
    cents = offs[1:-1]
    Dd = np.zeros((len(cents), len(offs)))
    for i, m in enumerate(cents):
        j = offs.index(m)
        Dd[i, j - 1], Dd[i, j], Dd[i, j + 1] = 1.0, -2.0, 1.0
    P = np.linalg.pinv(Dd.T)
    M = P @ W @ P.T
    if not np.allclose(Dd.T @ M @ Dd, W, atol=1e-10):
        raise AssertionError("model-free stencil does not annihilate constants and linear trends")
    return 0.5 * (M + M.T)


_M_INTERIOR = _interior_stencil(_W)


def _stencil_directions(M: np.ndarray):
    """(λ_k, e_k) with M = Σ_k λ_k e_k e_kᵀ over its numerically nonzero eigenvalues."""
    lam, E = np.linalg.eigh(M)
    keep = np.abs(lam) > 1e-12 * np.abs(lam).max()
    return lam[keep], E[:, keep]


_LAM_DIRS, _E_DIRS = _stencil_directions(_M_INTERIOR)  # four directions (W has rank 4)


def _dt(s, ref):
    """Frame interval broadcast against ``ref`` (rows, N, d, ...)."""
    return s["dt"].reshape(s["dt"].shape + (1,) * (ref.ndim - s["dt"].ndim))


@timeop(name="X_model_free_uli", batch_safe=True, requires=frozenset({_KEY[j] for j in _P}))
def _x_hat(**s):
    return sum(c * s[_KEY[j]] for j, c in _P.items())


@timeop(name="V_model_free_uli", batch_safe=True, requires=frozenset({_KEY[j] for j in _Q} | {"dt"}))
def _v_hat(**s):
    acc = sum(c * s[_KEY[j]] for j, c in _Q.items())
    return acc / _dt(s, acc)


@timeop(name="A_model_free_uli", batch_safe=True, requires=frozenset({_KEY[j] for j in _A} | {"dt"}))
def _a_hat(**s):
    acc = sum(c * s[_KEY[j]] for j, c in _A.items())
    return acc / _dt(s, acc) ** 2


@timeop(name="D_model_free_uli", batch_safe=True, requires=frozenset(set(_KEY.values()) | {"dt"}))
def _d_t(**s):
    """Per-frame diffusion (rows, N, d, d) from the six interior second differences."""
    lap = jnp.stack([s[_KEY[m + 1]] - 2.0 * s[_KEY[m]] + s[_KEY[m - 1]] for m in range(-2, 4)], axis=0)
    D = jnp.einsum("j...a,jk,k...b->...ab", lap, jnp.asarray(_M_INTERIOR), lap)
    D = 0.5 * (D + jnp.swapaxes(D, -1, -2))
    return D / _dt(s, D) ** 3


@timeop(name="h_model_free_uli", batch_safe=True, requires=frozenset({"X", "dt"}))
def _h(**s):
    """Frame interval per particle row, shape (rows, N)."""
    return jnp.broadcast_to(_dt(s, s["X"][..., 0]), s["X"].shape[:-1])


@timeop(name="inv_h2_model_free_uli", batch_safe=True, requires=frozenset({"X", "dt"}))
def _inv_h2(**s):
    return 1.0 / _h(**s) ** 2


@timeop(name="inv_h3_model_free_uli", batch_safe=True, requires=frozenset({"X", "dt"}))
def _inv_h3(**s):
    return 1.0 / _h(**s) ** 3


def _masked_op(fn, requires, name):
    """Time operator zeroed on the particles a row does not observe (see ``graph_diffusion._valid``)."""
    from SFI.inference.graph_diffusion import _op, _valid

    return _op(lambda **s: _valid(s, fn(**s)), requires, name)


def _direction(k: int):
    """u_k = Σ_m e_km Δ_m over all particles (the interior second differences centred -2 .. 3)."""
    e = _E_DIRS[:, k]

    def fn(**s):
        return sum(float(e[m + 2]) * (s[_KEY[m + 1]] - 2.0 * s[_KEY[m]] + s[_KEY[m - 1]]) for m in range(-2, 4))

    return _masked_op(fn, set(_KEY.values()), f"u{k}_model_free_uli")


def _sign_tangent(index, k, d):
    """Structured probe t_k = xi ⊗ e_k: a random sign per particle (row key ``index``) along coordinate k,
    zero on the particles the row does not observe."""
    e = np.eye(d)[k]

    def draw(key, shape, dtype):
        return jax.random.rademacher(jax.random.fold_in(key, index), shape, dtype)

    def fn(**s):
        key, X = s["__key__"], s["X"]
        if key.ndim == 1:
            sign = draw(key, X.shape[:-1], X.dtype)
        else:                                           # batched rows
            sign = jax.vmap(lambda kk: draw(kk, X.shape[1:-1], X.dtype))(key)
        return sign[..., None] * jnp.asarray(e, X.dtype)

    return _masked_op(fn, {"__key__", "X"}, f"sign{index}_e{k}_uli")


class _Operands:
    """The operands of the model-free programs, evaluated at the test point ẑ = (x̂, v̂)."""

    def __init__(self, basis, A_inv, Lam):
        def expr(e, alias):
            return ExprOperand(expr=e, x=_x_hat, v=_v_hat, alias=alias)

        self.B = expr(basis, "B")
        if bool(getattr(basis, "needs_v", True)):           # a position-only basis has no velocity derivatives
            self.Gv, self.Gvv = expr(basis.d_v(), "Gv"), expr(basis.d_v().d_v(), "Gvv")
        self.Gx, self.Gxx = expr(basis.d_x(), "Gx"), expr(basis.d_x().d_x(), "Gxx")
        self.A = ConstOperand(jnp.asarray(A_inv), alias="A")
        self.Lam = ConstOperand(jnp.asarray(Lam), alias="Lam")
        self.ahat = TimeOperand(_a_hat, alias="ahat")
        self.ih2 = TimeOperand(_inv_h2, alias="ih2")
        self.Dt = TimeOperand(_d_t, alias="Dt")
        self.h = TimeOperand(_h, alias="h")


# Row terms as (einsum, operands, scale): vectors end in "->ia", matrices in "->iab" (b: the drift index,
# contracted with the coefficients).  Force rows read frames t-1 .. t+2, D rows t-3 .. t+4.
_PHI = [("im,mn,ina->ia", ("ahat", "A", "B"), 1.0)]
_G0 = [("ipa,pq,iqb->iab", ("B", "A", "B"), 1.0),
       ("i,kl,ikpa,pq,ilqb->iab", ("ih2", "Lam", "Gv", "A", "Gv"), -_Q2),
       ("i,kl,ipa,pq,iklqb->iab", ("ih2", "Lam", "B", "A", "Gvv"), -0.5 * _Q2),
       ("kl,ikpa,pq,ilqb->iab", ("Lam", "Gx", "A", "Gx"), -_P2),
       ("kl,ipa,pq,iklqb->iab", ("Lam", "B", "A", "Gxx"), -0.5 * _P2)]
_ITO = [("imn,no,imoa->ia", ("Dt", "A", "Gv"), 1.0)]
_POS = [("i,imn,no,imoa->ia", ("h", "Dt", "A", "Gx"), 1.0)]
_CUSP = [("i,ikl,ikpa,pq,ilqb->iab", ("h", "Dt", "Gv", "A", "Gv"), -2.0 * _C7),
         ("i,ikl,ipa,pq,iklqb->iab", ("h", "Dt", "B", "A", "Gvv"), -_C7)]
_GYRO = [("i,imkb,iml,kp,ilpa->iab", ("h", "Gv", "Dt", "A", "Gv"), -_C_OMEGA),
         ("i,ikm,imlb,kp,ilpa->iab", ("h", "Dt", "Gv", "A", "Gv"), _C_OMEGA)]


def _integrand(ops, terms, consts=()):
    """Integrand over the operands that ``terms`` name (attributes of ``ops``), plus extra constants."""
    extra = {c.alias for c in consts}
    names = sorted({n for _, o, _ in terms for n in o} - extra)
    picked = [getattr(ops, n) for n in names]
    return Integrand(exprs=[o for o in picked if isinstance(o, ExprOperand)],
                     times=[o for o in picked if isinstance(o, TimeOperand)],
                     consts=[o for o in picked if isinstance(o, ConstOperand)] + list(consts),
                     terms=[Term(eq=eq, ops=o, scale=s) for eq, o, s in terms])


class _PairOperands:
    """Operands of the model-free programs on an interacting basis: tangent operands at the test point (stencil
    directions u_k; sign probes t_k = xi ⊗ e_k and, for the gyroscopic term, z_k)."""

    def __init__(self, basis, A_inv, Lam):
        def expr(alias, **tangents):
            setattr(self, alias, ExprOperand(expr=basis, x=_x_hat, v=_v_hat, alias=alias, **tangents))

        def time(alias, op):
            setattr(self, alias, TimeOperand(op, alias=alias))

        A_inv = np.asarray(A_inv, dtype=float)
        Dbar = 0.5 * np.linalg.inv(A_inv)
        d = basis.dim
        needs_v = bool(getattr(basis, "needs_v", True))
        expr("B")
        self.A = ConstOperand(jnp.asarray(A_inv), alias="A")
        self.AD = ConstOperand(jnp.asarray(A_inv @ Dbar), alias="AD")
        self.Db = ConstOperand(jnp.asarray(Dbar), alias="Db")
        self.Lam = ConstOperand(jnp.asarray(Lam), alias="Lam")
        for k in range(d):
            setattr(self, f"e{k}", ConstOperand(jnp.asarray(np.eye(d)[k]), alias=f"e{k}"))
        time("ahat", _a_hat)
        for alias, op in (("ih2", _inv_h2), ("ih3", _inv_h3), ("h", _h)):
            time(alias, op)
        for k in range(len(_LAM_DIRS)):
            u = _direction(k)
            time(f"U{k}", u)
            expr(f"JxU{k}", tx=u)
            expr(f"JvU{k}", tv=u)
            expr(f"HvU{k}", tv=u, tv2=u)
        for r in range(_N_SETS):
            t = [_sign_tangent(2 * r, k, d) for k in range(d)]
            z = [_sign_tangent(2 * r + 1, k, d) for k in range(d)]
            for k in range(d):
                time(f"t{r}_{k}", t[k])
                expr(f"Jxt{r}_{k}", tx=t[k])
                for m in range(k, d):
                    expr(f"Hxt{r}_{k}{m}", tx=t[k], tx2=t[m])
                if needs_v:
                    time(f"z{r}_{k}", z[k])
                    expr(f"Jvt{r}_{k}", tv=t[k])
                    expr(f"Jvz{r}_{k}", tv=z[k])
                    for m in range(k, d):
                        expr(f"Hvt{r}_{k}{m}", tv=t[k], tv2=t[m])


def _pair_terms(d: int, needs_v: bool):
    """Row terms on an interacting basis (same conventions as the single-particle lists; no index "c", "e")."""
    K = float(_N_SETS)
    dirs = list(enumerate(_LAM_DIRS))
    g0 = [("ipa,pq,iqb->iab", ("B", "A", "B"), 1.0)]
    gyro = []
    for r in range(_N_SETS):
        for k in range(d):
            for n in range(d):
                H, sel = f"{min(k, n)}{max(k, n)}", (f"e{k}", f"e{n}")
                g0 += [("kl,k,l,ipa,pq,iqb->iab", ("Lam",) + sel + (f"Jxt{r}_{k}", "A", f"Jxt{r}_{n}"), -_P2 / K),
                       ("kl,k,l,ipa,pq,iqb->iab", ("Lam",) + sel + ("B", "A", f"Hxt{r}_{H}"), -0.5 * _P2 / K)]
                if needs_v:
                    g0 += [("i,kl,k,l,ipa,pq,iqb->iab", ("ih2", "Lam") + sel + (f"Jvt{r}_{k}", "A", f"Jvt{r}_{n}"),
                            -_Q2 / K),
                           ("i,kl,k,l,ipa,pq,iqb->iab", ("ih2", "Lam") + sel + ("B", "A", f"Hvt{r}_{H}"),
                            -0.5 * _Q2 / K)]
                    # tr(J_b D A J_a) = E[(t_k . J_b z_n)((A D z_n) . J_a t_k)], tr(D J_b^T A J_a) = E[D_nk (J_b t_n)
                    # . A (J_a t_k)] (sums over k, n; D t_k = sum_n D_nk t_n)
                    gyro += [("i,pr,ir,ipa,wq,wqb->iab", ("h", "AD", f"z{r}_{n}", f"Jvt{r}_{k}", f"t{r}_{k}",
                                                          f"Jvz{r}_{n}"), _C_OMEGA / K),
                             ("nm,n,m,i,ipb,pq,iqa->iab", ("Db", f"e{n}", f"e{k}", "h", f"Jvt{r}_{n}", "A",
                                                           f"Jvt{r}_{k}"), -_C_OMEGA / K)]
    pos = [("i,in,no,ioa->ia", ("ih2", f"U{k}", "A", f"JxU{k}"), float(lam)) for k, lam in dirs]
    if not needs_v:
        return dict(phi=_PHI, G0=g0, ito=[], pos=pos, cusp=[], gyro=[])
    ito = [("i,in,no,ioa->ia", ("ih3", f"U{k}", "A", f"JvU{k}"), float(lam)) for k, lam in dirs]
    cusp = []
    for k, lam in dirs:
        cusp += [("i,ipa,pq,iqb->iab", ("ih2", f"JvU{k}", "A", f"JvU{k}"), -2.0 * _C7 * float(lam)),
                 ("i,ipa,pq,iqb->iab", ("ih2", "B", "A", f"HvU{k}"), -_C7 * float(lam))]
    return dict(phi=_PHI, G0=g0, ito=ito, pos=pos, cusp=cusp, gyro=gyro)


def _design(basis, A_inv, Lam, *, pairs=None):
    """(operands, row terms, row set of the gyroscopic term) of the model-free estimator on ``basis``."""
    if pairs is None:
        pairs = getattr(basis, "pdepth", 0) >= 1
    if not pairs:
        if bool(getattr(basis, "needs_v", True)):
            terms = dict(phi=_PHI, G0=_G0, ito=_ITO, pos=_POS, cusp=_CUSP, gyro=_GYRO)
        else:   # position-only basis: the Itô, smoothing and gyroscopic terms (all in d_v b) vanish, as on pairs
            terms = dict(phi=_PHI, G0=[t for t in _G0 if not {"Gv", "Gvv"} & set(t[1])], ito=[], pos=_POS,
                         cusp=[], gyro=[])
        return _Operands(basis, A_inv, Lam), terms, "d"
    ops = _PairOperands(basis, A_inv, Lam)
    return ops, _pair_terms(basis.dim, bool(getattr(basis, "needs_v", True))), "f"


def programs(basis, A_inv, Lam, *, gyroscopic: bool = False, pairs=None):
    """Integrands of the model-free estimator: (force-row programs, D-row programs).  The gyroscopic program is a
    D-row program on a single-particle basis (per-frame D_t), a force-row one on an interacting basis (D-bar)."""
    ops, T, gyro_rows = _design(basis, A_inv, Lam, pairs=pairs)
    force = {"phi": _integrand(ops, T["phi"]), "G0": _integrand(ops, T["G0"])}
    d_rows = {name: _integrand(ops, T[name]) for name in ("ito", "pos", "cusp") if T[name]}
    if gyroscopic and T["gyro"]:
        (force if gyro_rows == "f" else d_rows)["gyro"] = _integrand(ops, T["gyro"])
    return force, d_rows


def fit(data, basis, A_inv, Lam, *, gyroscopic: bool = False, chunk_target_bytes=None, pairs=None):
    """Model-free force fit (single-particle or interacting basis; ``pairs`` forces the interacting form).

    Returns ``(G_full, M_full, measure, info)``: the Gram and moments as sums over the force rows (Fisher
    normalisation of the linear engine, so ``G_full^-1 M_full`` are the coefficients, the gyroscopic step
    included), the force rows' particle-time measure, and diagnostics (``info["state"]`` holds what
    :func:`longrun_covariance` needs).
    """
    pairs = getattr(basis, "pdepth", 0) >= 1 if pairs is None else bool(pairs)
    force, d_rows = programs(basis, A_inv, Lam, gyroscopic=gyroscopic, pairs=pairs)

    def run(progs):
        out, meas = {}, None
        with shared_rows(required_frames(*progs.values())):
            for k, p in progs.items():
                v, m = integrate(data, p, reduce="sum", return_measure=True, **_chunk(chunk_target_bytes))
                out[k] = np.asarray(v, dtype=float)
                meas = float(m)
        return out, meas

    fv, meas_f = run(force)
    dv, meas_d = run(d_rows)
    if not (meas_f > 0.0 and meas_d > 0.0):
        raise ValueError("model-free preset: no complete rows (needs 4 consecutive frames for the force terms and "
                         "8 for the diffusion terms)")
    # G is not symmetric: the corrections act on the drift side (index b) only, as the moments sample the
    # drift at the true state and the test function at the reconstructed one.
    zero_v, zero_g = np.zeros_like(fv["phi"]), np.zeros_like(fv["G0"])
    M = fv["phi"] / meas_f - dv.get("ito", zero_v) / meas_d - 2.0 * _MX * dv["pos"] / meas_d
    G = fv["G0"] / meas_f + dv.get("cusp", zero_g) / meas_d
    C0 = np.linalg.lstsq(G, M, rcond=None)[0]
    gyroscopic = bool(gyroscopic) and ("gyro" in fv or "gyro" in dv)
    G_om = (fv["gyro"] / meas_f if "gyro" in fv else dv["gyro"] / meas_d) if gyroscopic else zero_g
    info = {"rows_force": meas_f, "rows_diffusion": meas_d}
    if gyroscopic:
        M = M - G_om @ C0                              # C = G^-1 (M - G_om C0) = C0 - G^-1 G_om C0
    info["state"] = dict(G=G, G_om=G_om, C0=C0, C=np.linalg.lstsq(G, M, rcond=None)[0], meas_f=meas_f,
                         meas_d=meas_d, gyroscopic=gyroscopic, pairs=pairs)
    return jnp.asarray(G * meas_f), jnp.asarray(M * meas_f), meas_f, info


# ----------------------------------------------------------------------------------------------- covariance
def _projected(terms, P, vec=None, sign=1.0):
    """Terms contracted to (i, c): with ``vec`` (alias) a matrix term's drift index b, then the row index a
    with the projection ``P`` (alias, (q, p)); vector terms ("->ia") with ``P`` only."""
    out = []
    for eq, ops, s in terms:
        ins, res = eq.split("->")
        if res == "ia":
            out.append((f"ca,{ins}->ic", (P,) + ops, sign * s))
        else:
            out.append((f"ca,b,{ins}->ic", (P, vec) + ops, sign * s))
    return out


def _quadratic(terms, e, unit):
    """Matrix terms contracted to e_az g_ab e_bz, one per direction z (the columns of ``e``, alias, (p, k)),
    written into the columns ``unit`` (alias, (q, k))."""
    out = []
    for eq, ops, s in terms:
        ins, _ = eq.split("->")
        assert "z" not in ins, f"index z is reserved for the identification directions: {eq}"
        out.append((f"cz,az,bz,{ins}->ic", (unit, e, e) + ops, s))
    return out


#: Level of the underdamped stack's significance tests: the stride scan's agreement and selection tests, the
#: path-resolution check of the error analysis and the drift check of the default constant (the diagnostics
#: report's default level).
ALPHA = 0.01
#: One-sided level of the identification test of a noise-corrected Gram or a constant diffusion estimate.
IDENT_LEVEL = 0.025


def z_upper(level: float) -> float:
    """Upper-tail standard-normal quantile: the critical value of a one-sided z-test at ``level``."""
    from scipy.stats import norm

    return float(norm.ppf(1.0 - level))


def identification(lam, se) -> dict:
    r"""The noise-corrected Gram's identification statistic from its eigenvalues ``lam`` (ascending) and the long-run
    standard errors ``se`` of the eigen-directions' quadratic forms :math:`e_j^\top G e_j`.

    Every eigen-direction is tested, :math:`z_j = \lambda_j / \mathrm{se}_j`: the localisation-noise corrections
    act on some directions (velocity features) and not others, so the smallest eigenvalue's direction (often a
    precisely measured position feature) need not be the least identified one.  The Gram is identified when every
    direction is, at the reported ``z = min_j z_j`` (an intersection-union test: no multiplicity correction).  A
    zero standard error counts as identified only for a positive eigenvalue.
    """
    lam, se = np.asarray(lam, dtype=float), np.asarray(se, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        zs = np.where(se > 0, lam / np.where(se > 0, se, 1.0), np.where(lam > 0, np.inf, -np.inf))
    j = int(np.argmin(zs))
    return dict(z=float(zs[j]), direction=j, eigenvalue=float(lam[j]), se=float(se[j]), lambda_min=float(lam[0]),
                eigenvalues=lam.tolist(), z_directions=zs.tolist())



def constant_identification(D, cov) -> dict:
    r""":func:`identification` of a constant diffusion estimate ``D`` (d, d) from the long-run covariance ``cov`` of
    its upper triangle (``numpy.triu_indices`` order).  Along every eigen-direction :math:`u_j`,
    :math:`\lambda_j = u_j^\top \hat D u_j = a_j^\top \mathrm{vech}\,\hat D` with :math:`a_j = (u_{ja} u_{jb})`,
    twice off the diagonal, and :math:`\mathrm{se}_j^2 = a_j^\top\,\mathrm{cov}\,a_j` (first order in the
    estimate's error)."""
    D = np.asarray(D, dtype=float)
    lam, U = np.linalg.eigh(0.5 * (D + D.T))
    iu = np.triu_indices(D.shape[0])
    A = U[iu[0], :] * U[iu[1], :] * np.where(iu[0] == iu[1], 1.0, 2.0)[:, None]          # (k, d)
    se = np.sqrt(np.clip(np.einsum("kj,kl,lj->j", A, np.asarray(cov, dtype=float), A), 0.0, None))
    return identification(lam, se)

def _lag_sum(Ua, Ub, kmin, kmax, own=None):
    """sum_t sum_i sum_{k = kmin..kmax} Ua[t, i] Ub[t + k, i]^T on one frame grid (T, N, q); with ``own = (a, b)``
    only the rows t in [a, b) of ``Ua`` (their partners t + k anywhere on the grid)."""
    T, q = Ua.shape[0], Ua.shape[-1]
    a, b = (0, T) if own is None else own
    S = np.zeros((q, q))
    for k in range(kmin, kmax + 1):
        t0, t1 = max(a, -k), min(b, T - k)
        if t1 > t0:
            S += Ua[t0:t1].reshape(-1, q).T @ Ub[t0 + k:t1 + k].reshape(-1, q)
    return S


#: Memory budget of one window of influence rows in the long-run covariance (bytes), when the caller gives none.
_WINDOW_BYTES = 256 * 1024 ** 2


def longrun_covariance(data, basis, A_inv, Lam, state, *, chunk_target_bytes=None):
    """Long-run (sandwich) covariance of the model-free coefficients, and the Gram identification statistic.

    ``state`` is ``fit(...)[3]["state"]``.  Every row set (force rows, D rows) is re-evaluated row by row on
    the fit's own rows: its estimating functions are projected to coefficient space, centred on the row
    set's mean, and the lagged products are summed per particle and dataset, each pair of row sets over the
    lags at which its rows share a frame.  Long records are processed in windows of rows (each with the margin
    its lags read), so the rows held at once stay within a budget (``chunk_target_bytes``) whatever the
    record's length; the row sets' means then come first, from one summed pass.

    Returns ``(cov, ident)``: the coefficient covariance (p, p), and ``ident``, the identification statistic of
    the symmetrised (noise-corrected) Gram over its eigen-directions (:func:`identification`).
    """
    G = np.asarray(state["G"], dtype=float)
    p = G.shape[0]
    lam, vec = np.linalg.eigh(0.5 * (G + G.T))
    sets, pairs = _influence_sets(basis, A_inv, Lam, state, np.eye(p), e=vec)
    q = 2 * p
    S = _longrun_sum(data, sets, pairs, q, chunk_target_bytes)
    cov = S[:p, :p]
    return cov, identification(lam, np.sqrt(np.clip(np.diag(S)[p:], 0.0, None)))


def _longrun_sum(data, sets, pairs, q, chunk_target_bytes=None):
    """Long-run covariance (q, q) of the row sets' means: every set's rows re-evaluated row by row on its own row
    scope, centred on the set's mean and divided by its measure, the lagged products summed per particle (per
    frame on interacting rows) and dataset over the lags at which two sets' rows share a frame.  Long records are
    processed in windows of rows (each with the margin its lags read), within ``chunk_target_bytes``."""
    names = list(sets)
    lags = {(a, b): (sets[a]["window"][0] - sets[b]["window"][1], sets[a]["window"][1] - sets[b]["window"][0])
            for i, a in enumerate(names) for b in names[i:]}
    pad = max(max(abs(k0), abs(k1)) for k0, k1 in lags.values())
    n_max = max(int(ds.N) for ds in data.datasets)
    budget = _WINDOW_BYTES if chunk_target_bytes is None else int(chunk_target_bytes)
    # rows + centred grid of every set, float64: about 4 copies of (frames, particles, q) per set
    n_win = max(4 * pad + 1, budget // (4 * len(names) * 8 * n_max * q))
    lengths = [int(np.asarray(ds.X).shape[0]) for ds in data.datasets]
    S = np.zeros((q, q))

    def accumulate(g, own):
        nonlocal S
        for (a, b), (k0, k1) in lags.items():
            if a in g and b in g:
                L = _lag_sum(g[a], g[b], k0, k1, own=own)
                S += L if a == b else L + L.T

    if max(lengths) <= n_win:                      # every dataset in one window: the rows once, means from them
        rows = {name: _set_rows(data, s, chunk_target_bytes) for name, s in sets.items()}
        means = {name: _set_mean(rows[name], sets[name]["meas"]) for name in names}
        for ds in rows[names[0]]:
            span = _span(rows, ds)
            if span is None:
                continue
            g = {name: _centred_grid(rows[name][ds], means[name], sets[name]["meas"], *span, pairs)
                 for name in names if ds in rows[name]}
            accumulate(g, None)
    else:                                          # windows of n_win rows, each with the margin its lags read
        means = {}
        for name, s in sets.items():
            with shared_rows(s["frames"]):
                tot = integrate(data, s["prog"], reduce="sum", **_chunk(chunk_target_bytes))
            means[name] = np.asarray(tot, dtype=float) / s["meas"]
        for ds, T in enumerate(lengths):
            for a in range(0, T, n_win):
                b = min(T, a + n_win)
                lo, hi = max(0, a - pad), min(T, b + pad)
                g = {}
                for name, s in sets.items():
                    r = _set_rows(data, s, chunk_target_bytes, window={ds: (lo, hi)})
                    if ds in r:
                        g[name] = _centred_grid(r[ds], means[name], s["meas"], lo, hi, pairs)
                accumulate(g, (a - lo, b - lo))
    S = 0.5 * (S + S.T)
    return S


def constant_longrun(data, D_op, *, chunk_target_bytes=None) -> dict:
    """A per-frame diffusion estimator's mean, the constant D-bar, with the long-run covariance of its upper
    triangle on the estimator's own rows (the particles taken as independent: lagged products per particle).

    ``D_op`` is the estimator's time operand (rows (N, d, d)).  Returns ``dict(D, cov, measure, span)``: ``D``
    (d, d), ``cov`` (k, k) over the ``k = d(d+1)/2`` entries in ``numpy.triu_indices`` order, the rows'
    particle-time ``measure``, and ``span``, the frames a row reads minus one (two rows share a frame at lags up to
    ``span``).
    """
    from SFI.trajectory.dataset import TrajectoryDataset

    d = int(np.asarray(data.datasets[0].X).shape[-1])
    iu = np.triu_indices(d)
    k = len(iu[0])
    sel = np.zeros((d, d, k))
    sel[iu[0], iu[1], np.arange(k)] = 1.0
    prog = Integrand(times=[D_op], consts=[ConstOperand(jnp.asarray(sel), alias="sel")],
                     terms=[Term(eq="imn,mnk->ik", ops=(D_op.alias, "sel"))])
    frames = required_frames(prog)
    lo, hi = TrajectoryDataset._required_offsets(set(prog.require()))
    with shared_rows(frames):
        tot, meas = integrate(data, prog, reduce="sum", return_measure=True, **_chunk(chunk_target_bytes))
    meas = float(meas)
    if not meas > 0.0:
        raise ValueError("no complete rows of the diffusion stencil")
    D = np.zeros((d, d))
    D[iu] = np.asarray(tot, dtype=float) / meas
    D = D + np.triu(D, 1).T
    rows = {"d": dict(prog=prog, frames=frames, meas=meas, window=(int(lo), int(hi)))}
    return dict(D=D, cov=_longrun_sum(data, rows, False, k, chunk_target_bytes), measure=meas, span=int(hi - lo))

def influence_series(data, basis, A_inv, Lam, state, proj, *, chunk_target_bytes=None):
    """Per-frame coefficient influence of the model-free fit, projected: ``proj @ u_t`` summed over the particles
    and row sets of each frame (``proj`` of shape (q, p); u_t as in :func:`longrun_covariance`, the rows of frame
    t: their sum over frames is the fit's linearised error).  Returns ``{dataset: (frames, values (n, q))}``."""
    sets, pairs = _influence_sets(basis, A_inv, Lam, state, np.atleast_2d(proj))
    rows = {name: _set_rows(data, s, chunk_target_bytes) for name, s in sets.items()}
    out = {}
    for ds in rows[next(iter(rows))]:
        span = _span(rows, ds)
        if span is None:
            continue
        tot = sum(_centred_grid(rows[name][ds], _set_mean(rows[name], s["meas"]), s["meas"], *span, pairs).sum(axis=1)
                  for name, s in sets.items() if ds in rows[name])
        out[ds] = (np.arange(span[0], span[1]), tot)
    return out


def _influence_sets(basis, A_inv, Lam, state, proj, *, e=None):
    """The force and D row sets' influence programs, projected by ``proj`` (q, p) (with ``e`` (p, k), k last
    columns with e_j^T g e_j for the identification statistic): ``({name: dict(prog, frames, meas, window)},
    pairs)``, the frames being the fit's own row scope and ``window`` the frame offsets its stencils read."""
    from SFI.trajectory.dataset import TrajectoryDataset

    G, G_om, C0, C = (np.asarray(state[k], dtype=float) for k in ("G", "G_om", "C0", "C"))
    p = G.shape[0]
    proj = np.asarray(proj, dtype=float)
    Gi = _stable_pinv64(G)                                 # a rank-deficient (collinear) basis: minimum norm
    P_psi = (np.eye(p) - Gi @ G_om) @ Gi                    # projection of psi = m - g C0
    Pp, Px = proj @ P_psi, proj @ Gi
    if e is not None:
        e = np.asarray(e, dtype=float).reshape(p, -1)          # identification directions, as columns
        pad = np.zeros((e.shape[1], p))
        Pp, Px = np.vstack([Pp, pad]), np.vstack([Px, pad])
    q = Pp.shape[0]
    consts = [ConstOperand(jnp.asarray(Pp), alias="Pp"),
              ConstOperand(jnp.asarray(Px), alias="Px"),
              ConstOperand(jnp.asarray(C0), alias="C0"),
              ConstOperand(jnp.asarray(C0 - C), alias="dC")]
    if e is not None:
        consts += [ConstOperand(jnp.asarray(e), alias="e"), ConstOperand(jnp.asarray(np.eye(q)[:, p:]), alias="u")]
    pairs = bool(state.get("pairs", False))
    ops, T, gyro_rows = _design(basis, A_inv, Lam, pairs=pairs)
    # psi = m - g C0;  x = g (C0 - C) - omega C0 (the linearised gyroscopic step);  u_t = P_psi psi + G^-1 x.
    force_terms = _projected(T["phi"], "Pp") + _projected(T["G0"], "Pp", "C0", -1.0)
    d_terms = (_projected(T["ito"], "Pp", sign=-1.0) + _projected(T["pos"], "Pp", sign=-2.0 * _MX)
               + _projected(T["cusp"], "Pp", "C0", -1.0))
    if e is not None:
        force_terms += _quadratic(T["G0"], "e", "u")
        d_terms += _quadratic(T["cusp"], "e", "u")
    if state["gyroscopic"]:
        force_terms += _projected(T["G0"], "Px", "dC")
        d_terms += _projected(T["cusp"], "Px", "dC")
        gyro = _projected(T["gyro"], "Px", "C0", -1.0)
        if gyro_rows == "f":
            force_terms += gyro
        else:
            d_terms += gyro
    sets = {}
    fit_force, fit_d = programs(basis, A_inv, Lam, gyroscopic=state["gyroscopic"], pairs=pairs)
    for name, terms, fit_progs, meas in (("f", force_terms, fit_force, state["meas_f"]),
                                         ("d", d_terms, fit_d, state["meas_d"])):
        if not fit_progs:
            continue
        lo, hi = TrajectoryDataset._required_offsets(set().union(*(set(pr.require()) for pr in fit_progs.values())))
        sets[name] = dict(prog=_integrand(ops, terms, consts), frames=required_frames(*fit_progs.values()),
                          meas=meas, window=(int(lo), int(hi)))
    return sets, pairs


def _set_rows(data, s, chunk_target_bytes, window=None):
    """Per-particle rows of a row set on its fit's rows (``window``: only those of :func:`_row_window`), the rows of
    masked particles zeroed (the integrator does not mask per-particle rows; their weight is zero):
    ``{dataset: (frames, rows (n, N, q), weights (n, N))}``."""
    scope = contextlib.nullcontext() if window is None else _row_window(window)
    with shared_rows(s["frames"]), scope:
        rows = integrate_rows(data, s["prog"], reduce_over_particles=False, return_weights=True,
                              **_chunk(chunk_target_bytes))
    return {ds: (np.asarray(t), np.where(np.asarray(W)[..., None] > 0, np.asarray(Y, dtype=float), 0.0),
                 np.asarray(W, dtype=float)) for ds, (t, Y, W) in rows.items()}


def _set_mean(rows, meas):
    """The row set's (weighted) mean row, from all its rows."""
    return sum(Y.sum(axis=(0, 1)) for _, Y, _ in rows.values()) / meas


def _span(rows, ds):
    """Frames [T0, T1) covered by the rows of dataset ``ds`` in any row set, or None."""
    ts = [r[ds][0] for r in rows.values() if ds in r and len(r[ds][0])]
    if not ts:
        return None
    return int(min(np.min(t) for t in ts)), int(max(np.max(t) for t in ts)) + 1


def _centred_grid(rows_ds, mean, meas, lo, hi, pairs):
    """A dataset's rows centred on the set's mean and normalised by its measure, laid on the frames [lo, hi)
    (zero where the set has no row); on interacting bases summed over the particles of each frame (they are
    correlated through shared neighbours and noise)."""
    t, Y, W = rows_ds
    grid = np.zeros((hi - lo,) + Y.shape[1:])
    grid[np.asarray(t) - lo] = (Y - W[..., None] * mean) / meas
    return grid.sum(axis=1, keepdims=True) if pairs else grid
