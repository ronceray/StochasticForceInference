# SFI/inference/_uli_constant_noise.py
r"""Constant-noise underdamped force estimator (``infer_force_linear(preset="constant-noise")``).

For noise that is one constant matrix per particle, independent between particles.  The Itô term uses a constant
:math:`\bar D` instead of a per-frame estimate, which removes the per-frame noise from the moments (lower
variance than ``"model-free"`` when the assumption holds), and :math:`\bar D` itself is estimated without
the drift's bias:

1. *Lag-GLS pilot.*  Symmetrised lag moments :math:`S_m = \langle \Delta_t \Delta_{t+m}^\top\rangle`
   (m = 0 .. 6) of the second differences; the minimum-variance combination exact for D, Λ, the drift's
   curvature and the cubic drift term gives :math:`(\bar D_0, \hat\Lambda_0)`.
2. *Drift-corrected passes.*  A force fit with the four-frame kinematics of ``"model-free"`` and the constant
   :math:`\bar D`; the lag moments of the residuals
   :math:`r_t = \Delta_t - h^2 \hat F(\hat z^{(3)}_t)` on lags 0 .. 6, with the noise pattern that the force's
   noisy argument adds, give :math:`(\bar D, \hat\Lambda)` (exact for D, Λ and a common misfit);
   three alternations.
3. *Final fit* with the symmetric three-frame kinematics: Gram corrected for the localisation noise and the
   smoothing, :math:`S_v = \Lambda/(2h^2) - \tfrac23 h\bar D`, :math:`S_x = \Lambda/3`, positional defect
   :math:`M_x = 7/18`, gyroscopic step (on by default) with :math:`c_\Omega = 7/12`.

Every average the alternation needs is a row term "constants x data" whose constants (:math:`A = (2\bar D)^{-1}`,
:math:`\bar D`, :math:`\hat\Lambda`, the drift's coefficients) are all that changes between its steps, so the data
enter once, as moment tensors that keep free the indices they share with the constants (:class:`_Moments`): one
pass over the rows of each design (the drift fits' four-frame design with the gyroscopic term, the final
three-frame design with the drift's noise pattern) and of the lag moments, and every step is a contraction of
those tensors — the same sums as direct passes, in another order.  The lag moments take one pass for all lags on
complete data (every lag on the rows that observe frames -4 .. 4, a few rows fewer at each dataset's end), one
pass per lag when frames are missing (each lag on the rows that observe its own frames, so no lag loses data to
the others).  The coefficient covariance is the long-run sandwich of the final fit's influence rows plus those of
the plug-in :math:`(\bar D, \hat\Lambda)` and of the drift fit they come from, at the fixed point of the
alternation (without them the error bars are too narrow at strong noise); its Jacobians come from
the same moment tensors at fixed :math:`A` (a weight: it moves the estimate only at second order), and only the
influence rows take passes of their own.

Interacting bases (``pdepth >= 1``: pairs, neighbour lists, many-body interactors, grid stencils), noise
independent between particles with the same :math:`\bar D` and Λ on each: N particles in d dimensions are
one system in N·d dimensions with block-diagonal noise, so the design holds with every contraction over all
particles.  The Itô and positional terms keep each particle's own block (independent noise):
the same-particle Jacobians, or on bases that do not provide them (pair depth above :data:`_OWN_DEPTH`) the
probe form below.  The Gram corrections (localisation noise and smoothing of the neighbours' test points),
the gyroscopic term and the drift's noise pattern sum over every particle a feature depends on, estimated
without bias from forward-mode derivatives along structured probes: a random sign :math:`\xi_j = \pm 1` per
particle along each coordinate, :math:`t_k = \xi \otimes e_k` (:data:`_N_SETS` sets per row, from
:func:`~SFI.integrate.integrate`'s per-row keys), with :math:`\sum_j \partial_j b\, S\, \partial_j b
\approx \sum_{kl} S_{kl}\, (J t_k)(J t_l)`, :math:`\sum_j \partial_j^2 b : S \approx \sum_{kl} S_{kl}\,
J^2[t_k, t_l]` (own block: :math:`\partial_i b_i\, e_k \approx \xi_i\, (J t_k)_i`), and the two traces of
the gyroscopic term with a second probe :math:`z` (as in ``"model-free"``).  The signs make every
same-particle product exact (:math:`\xi_i^2 = 1`): the probes only carry the cross-particle blocks, so one
particle reproduces the single-particle design exactly.  Every θ dependence stays in constants, so the
sandwich's Jacobians use the fit's own operands.  Error bars: the influence rows are summed over the
particles of a frame before the lag sums.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from SFI.integrate.api import _accumulate_moments, integrate_rows, required_frames, shared_rows
from SFI.integrate.integrand import ConstOperand, ExprOperand, Integrand, Term, TimeOperand, _MomentIntegrand
from SFI.integrate.timeops import timeop
from SFI.utils.maths import _stable_pinv64

from ._uli_model_free import (
    _C7,
    _C_OMEGA,
    _KEY,
    _MX,
    _N_SETS,
    _P2,
    _Q2,
    _a_hat,
    _lag_sum,
    _sign_tangent,
    _v_hat,
    _x_hat,
    identification,
)


def _chunk(chunk_target_bytes):
    """``chunk_target_bytes`` for the integrator, when given."""
    return {} if chunk_target_bytes is None else {"chunk_target_bytes": chunk_target_bytes}

_L = 6                                   # lags of the drift-corrected pass (inside the +-4-frame streams)
_ITERS = 3                               # alternations of (D-bar, Lambda-hat) and the drift fit
_C0 = -3                                 # centre of the first second difference of a lag pair
_MX3, _CO3 = 7.0 / 18.0, 7.0 / 12.0      # three-frame design: positional defect, gyroscopic constant
_OWN_DEPTH = 1                           # bases up to this pair depth give same-particle Jacobians (own blocks exact)

# ----------------------------------------------------------------------------------------------- lag table


def _sig(m):
    return {0: 4.0 / 3.0, 1: 1.0 / 3.0}.get(abs(m), 0.0)


def _nu(m):
    return {0: 6.0, 1: -4.0, 2: 1.0}.get(abs(m), 0.0)


def _iota3(m):
    m = abs(m)
    return {0: -14.0 / 5.0, 1: -61.0 / 10.0}.get(m, -6.0 * m)


_ROWS = {"D": _sig, "Lam": _nu, "B": lambda m: 1.0, "c3": _iota3}


def _lrv(L, p):
    """Gaussian long-run covariance per frame of the lag products (m = 0..L) of second differences with
    autocovariance (1-p) sig_k + p nu_k (units (D h³ + Λ)²); p = Λ / (Λ + D h³) is the noise fraction."""
    g = lambda k: (1.0 - p) * _sig(k) + p * _nu(k)  # noqa: E731
    K = L + 4
    V = np.zeros((L + 1, L + 1))
    for m in range(L + 1):
        for mp in range(L + 1):
            V[m, mp] = sum(g(k) * g(k + mp - m) + g(k + mp) * g(k - m) for k in range(-K, K + 1))
    return V


def _gls(L, which, target, p, corr=None):
    """Minimum-variance weights on S_0..S_L, exact for the parameters in ``which`` (``corr`` adds the drift's
    noise pattern to the Λ row)."""
    Vi = np.linalg.pinv(_lrv(L, p))
    A = np.array([[_ROWS[q](m) + (corr[m] if (q == "Lam" and corr is not None) else 0.0) for m in range(L + 1)]
                  for q in which])
    e = np.array([1.0 if q == target else 0.0 for q in which])
    return Vi @ A.T @ np.linalg.solve(A @ Vi @ A.T, e)


def _gls_dcorr(L, which, target, p, corr, dcorr):
    """Derivative of :func:`_gls`'s weights along ``dcorr``, the change of the correction added to the Λ row (the
    weights w = V^-1 A^T (A V^-1 A^T)^-1 e depend on it through A only, linearly)."""
    Vi = np.linalg.pinv(_lrv(L, p))
    A = np.array([[_ROWS[q](m) + (corr[m] if q == "Lam" else 0.0) for m in range(L + 1)] for q in which])
    dA = np.array([[dcorr[m] if q == "Lam" else 0.0 for m in range(L + 1)] for q in which])
    e = np.array([1.0 if q == target else 0.0 for q in which])
    M = A @ Vi @ A.T
    u = np.linalg.solve(M, e)
    return Vi @ dA.T @ u - Vi @ A.T @ np.linalg.solve(M, (dA @ Vi @ A.T + A @ Vi @ dA.T) @ u)


def _pilot_p(S, h):
    """Noise fraction for the GLS weights (efficiency only): two-lag noise-exact pair, then one refinement on
    lags 0..4 (variances projected on D, Λ >= 0)."""
    d = S.shape[1]
    t = np.array([np.trace(S[m]) / d for m in range(S.shape[0])])

    def frac(Dv, Lv):
        a, b = max(Dv, 0.0) * h ** 3, max(Lv, 0.0)
        return b / (a + b) if a + b > 0 else 0.0

    p0 = frac(float(_gls(1, ("D", "Lam"), "D", 0.5) @ t[:2]) / h ** 3, float(_gls(1, ("D", "Lam"), "Lam", 0.5) @ t[:2]))
    return frac(float(_gls(4, ("D", "Lam"), "D", p0) @ t[:5]) / h ** 3, float(_gls(4, ("D", "Lam"), "Lam", p0) @ t[:5]))


def _sym(M):
    return 0.5 * (M + np.swapaxes(M, -1, -2))


# ----------------------------------------------------------------------------------------- time operators


def _dt(s, ref):
    return s["dt"].reshape(s["dt"].shape + (1,) * (ref.ndim - s["dt"].ndim))


@timeop(name="X3_constant_noise_uli", batch_safe=True, requires=frozenset({_KEY[-1], _KEY[0], _KEY[1]}))
def _x3(**s):
    return (s[_KEY[-1]] + s[_KEY[0]] + s[_KEY[1]]) / 3.0


@timeop(name="V3_constant_noise_uli", batch_safe=True, requires=frozenset({_KEY[-1], _KEY[1], "dt"}))
def _v3(**s):
    return (s[_KEY[1]] - s[_KEY[-1]]) / (2.0 * _dt(s, s[_KEY[1]]))


@timeop(name="A3_constant_noise_uli", batch_safe=True, requires=frozenset({_KEY[-1], _KEY[0], _KEY[1], "dt"}))
def _a3(**s):
    return (s[_KEY[1]] - 2.0 * s[_KEY[0]] + s[_KEY[-1]]) / _dt(s, s[_KEY[0]]) ** 2


_XK = {-4: "X_m4", **_KEY}              # position streams, offsets -4 .. 4
_CENTRE_OPS = {}


def _centre_ops(c):
    """(second difference, 3-frame position, 3-frame velocity) centred at frame offset c."""
    if c not in _CENTRE_OPS:
        req = frozenset({_XK[c - 1], _XK[c], _XK[c + 1]})

        @timeop(name=f"Dl_c{c}_uli", batch_safe=True, requires=req)
        def dl(**s):
            return s[_XK[c + 1]] - 2.0 * s[_XK[c]] + s[_XK[c - 1]]

        @timeop(name=f"X3_c{c}_uli", batch_safe=True, requires=req)
        def x3(**s):
            return (s[_XK[c - 1]] + s[_XK[c]] + s[_XK[c + 1]]) / 3.0

        @timeop(name=f"V3_c{c}_uli", batch_safe=True, requires=req | {"dt"})
        def v3(**s):
            return (s[_XK[c + 1]] - s[_XK[c - 1]]) / (2.0 * _dt(s, s[_XK[c]]))

        _CENTRE_OPS[c] = (dl, x3, v3)
    return _CENTRE_OPS[c]


# ----------------------------------------------------------------------------------------- designs and lag passes


class _Ops:
    """Operands of a constant-D design at its test point: kind "LS4m" (model-free kinematics) or "A3" (3 frames).
    Single-particle bases: the basis and its derivative tensors; interacting bases: derivatives of the basis along
    the structured probes (set r: t_k = xi ⊗ e_k and, for the gyroscopic term, z_k)."""

    def __init__(self, basis, kind, pairs):
        x, v = (_x_hat, _v_hat) if kind == "LS4m" else (_x3, _v3)
        self.needs_v = bool(getattr(basis, "needs_v", True))
        depth = getattr(basis, "pdepth", 0)
        # own blocks d b_i / d z_i exactly when the basis provides them, else by the probes
        self.own = depth <= _OWN_DEPTH

        def expr(alias, e=basis, **tangents):
            setattr(self, alias, ExprOperand(expr=e, x=x, v=v, alias=alias, **tangents))

        def time(alias, op):
            setattr(self, alias, TimeOperand(op, alias=alias))

        expr("B")
        time("ahat", _a_hat if kind == "LS4m" else _a3)
        time("h", _h_op)
        if not pairs:
            expr("Gx", basis.d_x())
            expr("Gxx", basis.d_x().d_x())
            if self.needs_v:
                expr("Gv", basis.d_v())
                expr("Gvv", basis.d_v().d_v())
            return
        if self.own:
            expr("Gxs", basis.d_x(same_particle=depth == 1))
            if self.needs_v:
                expr("Gvs", basis.d_v(same_particle=depth == 1))
        d = basis.dim
        for r in range(_N_SETS):
            t = [_sign_tangent(2 * r, k, d) for k in range(d)]
            z = [_sign_tangent(2 * r + 1, k, d) for k in range(d)]
            for k in range(d):
                time(f"t{r}_{k}", t[k])
                expr(f"Jxt{r}_{k}", tx=t[k])
                for m in range(k, d):
                    expr(f"Hxt{r}_{k}{m}", tx=t[k], tx2=t[m])
                if self.needs_v:
                    time(f"z{r}_{k}", z[k])
                    expr(f"Jvt{r}_{k}", tv=t[k])
                    expr(f"Jvz{r}_{k}", tv=z[k])
                    for m in range(k, d):
                        expr(f"Hvt{r}_{k}{m}", tv=t[k], tv2=t[m])


def _parts(kind, needs_v=True):
    """(moment, Gram, gyroscopic) row terms of a constant-D design: "LS4m" (drift fits) or "A3" (final)."""
    if kind == "A3":
        Sv, Sx, mx, cO = "SvA", "SxA", _MX3, _CO3
    else:
        Sv, Sx, mx, cO = "SvL", "SxL", _MX, _C_OMEGA
    m = [("im,mn,ina->ia", ("ahat", "A", "B"), 1.0),
         ("mn,no,imoa->ia", ("Db", "A", "Gv"), -1.0),
         ("i,mn,no,imoa->ia", ("h", "Db", "A", "Gx"), -2.0 * mx)]
    g = [("ipa,pq,iqb->iab", ("B", "A", "B"), 1.0),
         ("kl,ikpa,pq,ilqb->iab", (Sv, "Gv", "A", "Gv"), -1.0),
         ("kl,ipa,pq,iklqb->iab", (Sv, "B", "A", "Gvv"), -0.5),
         ("kl,ikpa,pq,ilqb->iab", (Sx, "Gx", "A", "Gx"), -1.0),
         ("kl,ipa,pq,iklqb->iab", (Sx, "B", "A", "Gxx"), -0.5)]
    om = [("i,imkb,ml,kp,ilpa->iab", ("h", "Gv", "Db", "A", "Gv"), -cO),
          ("i,km,imlb,kp,ilpa->iab", ("h", "Db", "Gv", "A", "Gv"), cO)]
    if not needs_v:
        return [m[0], m[2]], [g[0]] + g[3:], []
    return m, g, om


def _pair_parts(kind, d, needs_v, own):
    """The terms of :func:`_parts` on an interacting basis (module docstring): own blocks exactly (``own``: the
    same-particle Jacobians) or as xi_i (J t_k)_i, neighbour sums S_kl (J t_k)(J t_l) and J^2[t_k, t_l],
    gyroscopic traces with the second probe z."""
    if kind == "A3":
        Sv, Sx, mx, cO = "SvA", "SxA", _MX3, _CO3
    else:
        Sv, Sx, mx, cO = "SvL", "SxL", _MX, _C_OMEGA
    K = float(_N_SETS)
    m = [("im,mn,ina->ia", ("ahat", "A", "B"), 1.0)]
    if own:
        m += [("i,mn,no,imoa->ia", ("h", "Db", "A", "Gxs"), -2.0 * mx)]
        m += [("mn,no,imoa->ia", ("Db", "A", "Gvs"), -1.0)] if needs_v else []
    g = [("ipa,pq,iqb->iab", ("B", "A", "B"), 1.0)]
    om = []
    wrt = (("x", Sx), ("v", Sv)) if needs_v else (("x", Sx),)
    for r in range(_N_SETS):
        for k in range(d):
            t = f"t{r}_{k}"
            if needs_v and not own:
                m.append(("im,mn,no,ioa->ia", (t, "Db", "A", f"Jvt{r}_{k}"), -1.0 / K))
            if not own:
                m.append(("i,im,mn,no,ioa->ia", ("h", t, "Db", "A", f"Jxt{r}_{k}"), -2.0 * mx / K))
            for n in range(d):
                H = f"{min(k, n)}{max(k, n)}"
                for w, S in wrt:
                    g += [("kl,k,l,ipa,pq,iqb->iab", (S, f"e{k}", f"e{n}", f"J{w}t{r}_{k}", "A", f"J{w}t{r}_{n}"),
                           -1.0 / K),
                          ("kl,k,l,ipa,pq,iqb->iab", (S, f"e{k}", f"e{n}", "B", "A", f"H{w}t{r}_{H}"), -0.5 / K)]
                if needs_v:
                    # tr(J_b D A J_a) = E[(t_k . J_b z_n)((A D z_n) . J_a t_k)], tr(D J_b^T A J_a) = E[D_nk (J_b t_n)
                    # . A (J_a t_k)] (sums over k, n; D t_k = sum_n D_nk t_n)
                    om += [("i,pr,ir,ipa,wq,wqb->iab", ("h", "AD", f"z{r}_{n}", f"Jvt{r}_{k}", t, f"Jvz{r}_{n}"),
                            cO / K),
                           ("nm,n,m,i,ipb,pq,iqa->iab", ("Db", f"e{n}", f"e{k}", "h", f"Jvt{r}_{n}", "A",
                                                         f"Jvt{r}_{k}"), -cO / K)]
    return m, g, om


def _design(basis, kind, pairs):
    """(operands, (moment, Gram, gyroscopic) terms) of a constant-D design on ``basis``."""
    ops = _Ops(basis, kind, pairs)
    if pairs:
        return ops, _pair_parts(kind, basis.dim, ops.needs_v, ops.own)
    return ops, _parts(kind, ops.needs_v)


def _is_pairs(basis, pairs=None):
    return getattr(basis, "pdepth", 0) >= 1 if pairs is None else bool(pairs)


def _consts(Dbar, Lam, h):
    """Constants of both designs at (D-bar, Lambda-hat), A = (2 D-bar)^-1 (with A D-bar and the coordinate
    selectors e_k of the interacting form)."""
    A = np.linalg.inv(2.0 * Dbar)
    return [ConstOperand(jnp.asarray(A), alias="A"),
            ConstOperand(jnp.asarray(Dbar), alias="Db"),
            ConstOperand(jnp.asarray(Lam / (2.0 * h ** 2) - (2.0 / 3.0) * h * Dbar), alias="SvA"),
            ConstOperand(jnp.asarray(Lam / 3.0), alias="SxA"),
            ConstOperand(jnp.asarray(_Q2 * Lam / h ** 2 + 2.0 * _C7 * h * Dbar), alias="SvL"),
            ConstOperand(jnp.asarray(_P2 * Lam), alias="SxL"),
            ConstOperand(jnp.asarray(A @ Dbar), alias="AD")] + _selectors(Dbar.shape[0])


def _selectors(d):
    return [ConstOperand(jnp.asarray(np.eye(d)[k]), alias=f"e{k}") for k in range(d)]


def _program(ops, terms, consts):
    """Integrand of row terms over the operands they name (attributes of ``ops``) and the given constants."""
    names = {n for _, o, _ in terms for n in o}
    picked = [getattr(ops, n) for n in sorted(names - {c.alias for c in consts})]
    return Integrand(exprs=[o for o in picked if isinstance(o, ExprOperand)],
                     times=[o for o in picked if isinstance(o, TimeOperand)],
                     consts=[c for c in consts if c.alias in names],
                     terms=[Term(eq=eq, ops=o, scale=s) for eq, o, s in terms])


def _stack(groups):
    """Row terms of same-shape outputs stacked on a selector axis s after the particle axis, and the selectors."""
    terms = []
    for k, group in enumerate(groups):
        for eq, o, s in group:
            ins, out = eq.split("->")
            terms.append((f"s,{ins}->is{out[1:]}", (f"sel{k}",) + o, s))
    return terms, [ConstOperand(jnp.asarray(np.eye(len(groups))[k]), alias=f"sel{k}") for k in range(len(groups))]


def _frames(basis, kind, pairs=False):
    """The frames a design's rows read (its fit and its influence rows share them)."""
    ops, (m, g, om) = _design(basis, kind, pairs)
    one = _consts(np.eye(basis.dim), np.zeros((basis.dim, basis.dim)), 1.0)
    return required_frames(_program(ops, m + g + om, one))


# constants of the row terms (everything else is data): see _consts, the design Jacobians and the lag terms
_CONSTS = frozenset({"A", "Db", "SvA", "SxA", "SvL", "SxL", "AD", "Cd", "Ip", "dDb", "dAD", "dSv", "dSx", "C0", "u2"})


def _is_const(name):
    return name in _CONSTS or (name[:1] == "e" and name[1:].isdigit()) or name.startswith("sel")


def _split(terms):
    """Row terms (eq, ops, scale) as (data eq, data ops, constant eq, constant ops, scale): the data part keeps every
    index it shares with a constant or with the output, after the particle axis i; the constant part contracts them."""
    out = []
    for eq, ops, scale in terms:
        ins, res = eq.split("->")
        specs = ins.split(",")
        data = [(sp, o) for sp, o in zip(specs, ops) if not _is_const(o)]
        const = [(sp, o) for sp, o in zip(specs, ops) if _is_const(o)]
        if res[:1] != "i" or any(sp.find("i") > 0 for sp, _ in data):
            raise ValueError(f"row term {eq!r}: the particle axis i must lead the output and the data operands")
        kept = "".join(sorted((set("".join(sp for sp, _ in data)) & (set("".join(sp for sp, _ in const)) |
                                                                      set(res[1:]))) - {"i"}))
        out.append((",".join(sp for sp, _ in data) + "->i" + kept, tuple(o for _, o in data),
                    ",".join([sp for sp, _ in const] + [kept]) + "->" + res[1:], tuple(o for _, o in const),
                    float(scale)))
    return out


class _Moments:
    """Moment tensors of named groups of row terms, accumulated in one pass over the rows that read ``frames``.

    Every average the fit needs is a row term "constants x data operands", and only the constants change from one
    step of the alternation to the next; with the indices the data part shares with a constant (or with the output)
    kept free, its average is a fixed tensor, and the group's mean at given constants is a contraction of the
    constants with those tensors (:meth:`value`) — the same sums in another order.
    """

    def __init__(self, data, operands, groups, frames, chunk_target_bytes=None):
        self.groups, self.index, uniq = {}, {}, []
        for name, terms in groups.items():
            self.groups[name] = self._parts(terms, uniq)
        names = sorted({o for _, ops in uniq for o in ops})
        picked = [operands[n] for n in names]
        program = _MomentIntegrand(exprs=[o for o in picked if isinstance(o, ExprOperand)],
                                   times=[o for o in picked if isinstance(o, TimeOperand)], data_terms=uniq)
        with shared_rows(frames):
            sums, meas = _accumulate_moments(data, program, **_chunk(chunk_target_bytes))
        if not meas > 0.0:
            raise ValueError("preset='constant-noise': no complete rows")
        self.T = [t / meas for t in sums]
        self.measure = meas

    def _parts(self, terms, uniq=None):
        parts = []
        for data_eq, data_ops, const_eq, const_ops, scale in _split(terms):
            key = (data_eq, data_ops)
            if key not in self.index:
                if uniq is None:
                    raise KeyError(f"no tensor {key} in this pass")
                self.index[key] = len(uniq)
                uniq.append(key)
            parts.append((self.index[key], const_eq, const_ops, scale))
        return parts

    def add_group(self, name, terms):
        """A group whose data parts are tensors of this pass (no data pass)."""
        self.groups[name] = self._parts(terms)

    def value(self, name, consts):
        """The group's mean at the constants ``consts`` (alias -> array)."""
        out = None
        for k, const_eq, const_ops, scale in self.groups[name]:
            v = scale * np.einsum(const_eq, *[consts[c] for c in const_ops], self.T[k])
            out = v if out is None else out + v
        return out


def _const_values(Dbar, Lam, h):
    return {c.alias: np.asarray(c.value, dtype=float) for c in _consts(Dbar, Lam, h)}


def _noise_terms(ops, d, pairs):
    """Row terms of the drift's noise pattern at the 3-frame points (:func:`drift_corrected`): tr(dF/dx) = trx . C and
    |dF/dv|^2 = C^T Q C (sums over coordinates; :meth:`_DesignMoments.noise` divides by d).  Interacting bases: the
    trace over each particle's own block (its noise is independent of its neighbours'), |dF_i/dv|^2 over every
    particle's velocity (structured probes)."""
    if pairs:
        K = float(_N_SETS)
        idx = [(r, k) for r in range(_N_SETS) for k in range(d)]
        trx = ([("ikka->ia", ("Gxs",), 1.0)] if ops.own else
               [("im,ima->ia", (f"t{r}_{k}", f"Jxt{r}_{k}"), 1.0 / K) for r, k in idx])
        Q = [("ipa,ipb->iab", (f"Jvt{r}_{k}", f"Jvt{r}_{k}"), 1.0 / K) for r, k in idx]
    else:
        trx, Q = [("ikka->ia", ("Gx",), 1.0)], [("ijka,ijkb->iab", ("Gv", "Gv"), 1.0)]
    return dict(trx=trx, Q=Q) if ops.needs_v else dict(trx=trx)


class _DesignMoments:
    """Moment tensors of a constant-D design on its rows: "LS4m" (the drift fits) or "A3" (the final fit), with the
    moment, Gram and gyroscopic terms (``design``) and, on the A3 rows, the drift's noise pattern (``noise``).  A fit
    at any (D-bar, Lambda-hat) and its Jacobian are contractions of these tensors (one data pass)."""

    def __init__(self, data, basis, kind, pairs, *, design=True, noise=False, gyroscopic=True,
                 chunk_target_bytes=None):
        ops, (m, g, om) = _design(basis, kind, pairs)
        self.kind, self.d, self.needs_v = kind, basis.dim, ops.needs_v
        self.terms = (m, g, om if gyroscopic else [])
        groups = dict(m=m, g=g, **({"om": om} if gyroscopic and om else {})) if design else {}
        if noise:
            groups.update(_noise_terms(ops, basis.dim, pairs))
        operands = {k: v for k, v in vars(ops).items() if isinstance(v, (ExprOperand, TimeOperand))}
        self.t = _Moments(data, operands, groups, _frames(basis, kind, pairs), chunk_target_bytes)

    def solve(self, Dbar, Lam, h, gyroscopic):
        """(C, C0, M, G, G_Om, measure) of the design at (D-bar, Lambda-hat).  G_Om is zero without the gyroscopic
        step (or on a position-only basis)."""
        c = _const_values(Dbar, Lam, h)
        G, M = self.t.value("g", c), self.t.value("m", c)
        gyroscopic = bool(gyroscopic) and "om" in self.t.groups
        Gom = self.t.value("om", c) if gyroscopic else np.zeros_like(G)
        Gi = _stable_pinv64(G)                         # a rank-deficient (collinear) basis: minimum norm
        C0 = Gi @ M
        C = C0 - Gi @ (Gom @ C0) if gyroscopic else C0
        return C, C0, M, G, Gom, self.t.measure

    def jacobian(self, Dbar, Lam, h, gyroscopic, fitted):
        """dC/dθ (p, nθ) of the design at fixed A = (2 D-bar)^-1, θ = (upper(D-bar), upper(Lambda-hat)): the
        θ-derivatives of the moments, and those of the Gram (and G_Om) applied to the fitted vectors C0 and
        G^-1 G_Om C0.  ``fitted`` = (C0, M, G, G_Om) of the design."""
        C0, M, G, Gom = fitted
        m, g, om = self.terms
        Gi = _stable_pinv64(G)
        E = _sym_units(Dbar.shape[0])
        z = np.zeros_like(E)
        if self.kind == "A3":
            dSv, dSx = np.concatenate([-(2.0 / 3.0) * h * E, E / (2.0 * h ** 2)]), np.concatenate([z, E / 3.0])
        else:
            dSv, dSx = np.concatenate([2.0 * _C7 * h * E, _Q2 * E / h ** 2]), np.concatenate([z, _P2 * E])
        A, dDb = np.linalg.inv(2.0 * Dbar), np.concatenate([E, z])
        c = dict(A=A, dSv=dSv, dSx=dSx, dDb=dDb, dAD=np.einsum("pq,jqr->jpr", A, dDb),
                 C0=np.asarray(C0, dtype=float), u2=Gi @ (Gom @ C0),
                 **{f"e{k}": np.eye(self.d)[k] for k in range(self.d)})
        gyroscopic = bool(gyroscopic) and "om" in self.t.groups
        groups = [_theta_derivative(m), _theta_derivative(g, "C0")]
        if gyroscopic:
            groups += [_theta_derivative(g, "u2"), _theta_derivative(om, "C0")]
        v = []
        for k, terms in enumerate(groups):
            name = f"dtheta{k}"
            if name not in self.t.groups:
                self.t.add_group(name, terms)
            v.append(self.t.value(name, c))
        dC0 = Gi @ (v[0] - v[1]).T
        if not gyroscopic:
            return dC0
        return dC0 - Gi @ (Gom @ dC0) + Gi @ v[2].T - Gi @ v[3].T

    def noise(self):
        """Averages of the drift's noise pattern per coordinate: dict(trx (p,), Q (p, p))."""
        trx = self.t.value("trx", {}) / self.d
        return dict(trx=trx, Q=self.t.value("Q", {}) / self.d if self.needs_v else np.zeros((trx.shape[-1],) * 2))


def _sym_units(d):
    """Unit symmetric matrices of the upper-triangle parametrisation of D-bar and Lambda-hat (θ components)."""
    iu = np.triu_indices(d)
    E = np.zeros((len(iu[0]), d, d))
    for j, (a, b) in enumerate(zip(*iu)):
        E[j, a, b] = E[j, b, a] = 1.0
    return E


# θ constants of the design terms (each term is linear in exactly one) and their derivative stacks
_THETA = {"Db": "dDb", "AD": "dAD", "SvA": "dSv", "SvL": "dSv", "SxA": "dSx", "SxL": "dSx"}


def _theta_derivative(terms, u=None):
    """d/dθ of row terms linear in θ at fixed A, on a θ axis j after the row axis (terms free of θ drop out);
    matrix terms ("->iab") applied to the vector ``u`` (alias) on their drift index b."""
    out = []
    for eq, ops, s in terms:
        hit = [n for n, o in enumerate(ops) if o in _THETA]
        if not hit:
            continue
        assert len(hit) == 1, (eq, ops)
        ins, res = eq.split("->")
        specs = ins.split(",")
        specs[hit[0]] = "j" + specs[hit[0]]
        ops = tuple(_THETA[o] if n == hit[0] else o for n, o in enumerate(ops))
        out.append((",".join(specs) + "->ija", ops, s) if res == "ia" else
                   (",".join(specs) + ",b->ija", ops + (u,), s))
    return out


# r_c r_{c+m}^T with r = Delta - h^2 B C (second differences and 3-frame basis values at centres c and c + m)
_RR = [("im,in->imn", ("D0", "Dm"), 1.0),
       ("i,i,im,inb,b->imn", ("h", "h", "D0", "Bm", "Cd"), -1.0),
       ("i,i,ima,a,in->imn", ("h", "h", "B0", "Cd", "Dm"), -1.0),
       ("i,i,i,i,ima,a,inb,b->imn", ("h", "h", "h", "h", "B0", "Cd", "Bm", "Cd"), 1.0)]


def _lags_program(basis, terms, consts, lags):
    """Integrand of the lag row terms (written on D0, Dm, B0, Bm: the second differences and, when the terms read
    them, the basis at the 3-frame points of the centres c = -3 and c + m) for the lags ``lags`` together, stacked on
    a lag axis after the particle axis; it reads frames -4 .. max(lags) - 2."""
    groups = []
    for m in lags:
        ren = {"Dm": f"D{m}", "Bm": f"B{m}"}
        groups.append([(eq, tuple(ren.get(o, o) for o in ops), s) for eq, ops, s in terms])
    st, sel = _stack(groups)
    names = {n for _, o, _ in st for n in o}
    exprs, times = [], []
    for j in range(max(lags) + 1):
        dl, x3, v3 = _centre_ops(_C0 + j)
        if f"D{j}" in names:
            times.append(TimeOperand(dl, alias=f"D{j}"))
        if f"B{j}" in names:
            exprs.append(ExprOperand(expr=basis, x=x3, v=v3, alias=f"B{j}"))
    if "h" in names:
        times.append(TimeOperand(_h_op, alias="h"))
    return Integrand(exprs=exprs, times=times, consts=[c for c in list(consts) + sel if c.alias in names],
                     terms=[Term(eq=eq, ops=o, scale=s) for eq, o, s in st])


def _lag_groups(data, L):
    """The lag passes: one for every lag on complete data (every lag then uses the rows where frames -4 .. L - 2 are
    observed, the per-lag rows less at most L - m at each dataset's end); with missing frames one pass per lag, each
    on the rows where its own frames are observed, so no lag loses rows to the others' frames."""
    complete = all(bool(np.all(np.asarray(ds._M2d()))) for ds in data.datasets)
    return [list(range(L + 1))] if complete else [[m] for m in range(L + 1)]


# dS_m/dC_c of the residual moments on the tensors of _RR: d(r_c r_{c+m}^T)/dC, a coefficient axis c last
_RR_DC = [("i,i,im,inb,cb->imnc", ("h", "h", "D0", "Bm", "Ip"), -1.0),
          ("i,i,ima,ca,in->imnc", ("h", "h", "B0", "Ip", "Dm"), -1.0),
          ("i,i,i,i,ima,ca,inb,b->imnc", ("h", "h", "h", "h", "B0", "Ip", "Bm", "Cd"), 1.0),
          ("i,i,i,i,ima,a,inb,cb->imnc", ("h", "h", "h", "h", "B0", "Cd", "Bm", "Ip"), 1.0)]


class _LagMoments:
    """Lag tensors of the second differences and of the basis at the 3-frame points of the lag centres (m = 0..L),
    one data pass per lag group (:func:`_lag_groups`): the raw lag moments S_m, the residual moments S_m(C) of
    r = Delta - h^2 B C, quadratic in C, and their Jacobian are contractions of them."""

    def __init__(self, data, basis, L=_L, chunk_target_bytes=None):
        self.L, self.parts = L, []
        cop = [ConstOperand(jnp.zeros(basis.n_features), alias="Cd")]
        for lags in _lag_groups(data, L):
            proxy = _lags_program(basis, _RR, cop, lags)
            operands = {o.alias: o for o in list(proxy._exprs.values()) + list(proxy._times.values())}
            groups = {}
            for m in lags:
                ren = {"Dm": f"D{m}", "Bm": f"B{m}"}
                groups[f"S{m}"] = [(eq, tuple(ren.get(o, o) for o in ops), sc) for eq, ops, sc in _RR]
            self.parts.append((lags, _Moments(data, operands, groups, required_frames(proxy), chunk_target_bytes)))
            for m in lags:
                ren = {"Dm": f"D{m}", "Bm": f"B{m}"}
                self.parts[-1][1].add_group(f"R{m}", [(eq, tuple(ren.get(o, o) for o in ops), sc)
                                                      for eq, ops, sc in _RR[:1]])
                self.parts[-1][1].add_group(f"dS{m}", [(eq, tuple(ren.get(o, o) for o in ops), sc)
                                                       for eq, ops, sc in _RR_DC])
        self.p = basis.n_features

    def S(self, C=None):
        """(L+1, d, d) symmetrised lag moments: raw (``C`` None) or of the residuals at drift coefficients ``C``."""
        out = [None] * (self.L + 1)
        for lags, t in self.parts:
            for m in lags:
                out[m] = (t.value(f"R{m}", {}) if C is None else
                          t.value(f"S{m}", {"Cd": np.asarray(C, dtype=float)}))
        return _sym(np.array(out))

    def dS(self, C):
        """dS_m/dC (L+1, d, d, p) of the residual moments at ``C``, symmetrised."""
        c = {"Cd": np.asarray(C, dtype=float), "Ip": np.eye(self.p)}
        out = [None] * (self.L + 1)
        for lags, t in self.parts:
            for m in lags:
                out[m] = t.value(f"dS{m}", c)
        dS = np.array(out)
        return 0.5 * (dS + np.swapaxes(dS, 1, 2))


def _corr(noise, C, h, L):
    a, b = float(noise["trx"] @ C), float(C @ noise["Q"] @ C)
    return _corr_ab(a, b, h, L)


def _corr_ab(a, b, h, L):
    corr = np.zeros(L + 1)
    corr[1] += 2.0 / 3.0 * a
    corr[2] -= 2.0 / 3.0 * a
    corr[0] += 0.5 * b
    corr[2] -= 0.25 * b
    return h * h * corr


def drift_corrected(S, noise, C, h, p):
    """(D-bar, Lambda-hat, wD, wL) of the drift-corrected lag GLS (exact for D, Lambda and a common misfit) from
    residual moments S at drift C."""
    L = S.shape[0] - 1
    corr = _corr(noise, C, h, L)
    wD, wL = _gls(L, ("D", "Lam", "B"), "D", p, corr), _gls(L, ("D", "Lam", "B"), "Lam", p, corr)
    return _sym(np.einsum("m,mij->ij", wD, S) / h ** 3), _sym(np.einsum("m,mij->ij", wL, S)), wD, wL


def _lag_constant(S, h):
    """Model-free constant (D-bar, Lambda-hat, p) from the raw lag moments S (lags 0..L): exact for D,
    Λ, the drift's curvature and its cubic term, minimum variance at the pilot noise fraction p."""
    L = S.shape[0] - 1
    p = _pilot_p(S, h)
    which = ("D", "Lam", "B", "c3")
    Dbar = _sym(np.einsum("m,mij->ij", _gls(L, which, "D", p), S) / h ** 3)
    Lam = _sym(np.einsum("m,mij->ij", _gls(L, which, "Lam", p), S))
    return Dbar, Lam, p


def drift_corrected_constant(data, basis, C, h, *, L=_L, chunk_target_bytes=None):
    """(D-bar, Lambda-hat, p) of one drift-corrected pass with a fitted force (``compute_diffusion_constant(
    method="drift-corrected")``): residual lag moments of r = Delta - h^2 F(z3) on lags 0..L at the coefficients
    ``C`` of ``basis``, GLS weights (exact for D, Lambda and a common misfit, the force's noise pattern included) at
    the residuals' own noise fraction p."""
    S = _LagMoments(data, basis, L=L, chunk_target_bytes=chunk_target_bytes).S(C)
    p = _pilot_p(S, h)
    noise = _DesignMoments(data, basis, "A3", _is_pairs(basis), design=False, noise=True,
                           chunk_target_bytes=chunk_target_bytes).noise()
    Dbar, Lam, _, _ = drift_corrected(S, noise, C, h, p)
    return Dbar, Lam, p


def fit(data, basis, h, *, gyroscopic=False, chunk_target_bytes=None, pairs=None):
    """Constant-noise force fit (single-particle or interacting basis; ``pairs`` forces the interacting form).
    Returns ``(G_full, M_full, measure, info)`` (Gram and moments as sums over the final fit's rows, as the other
    linear presets) with ``info["state"]`` read by :func:`longrun_covariance`.

    One data pass per row set: the lag moments (one pass on complete data, one per lag with missing frames), the
    drift fits' design ("LS4m") and the final design ("A3", with the drift's noise pattern); the alternation then
    runs on their moment tensors."""
    pairs = _is_pairs(basis, pairs)
    lags = _LagMoments(data, basis, chunk_target_bytes=chunk_target_bytes)
    ls4m = _DesignMoments(data, basis, "LS4m", pairs, chunk_target_bytes=chunk_target_bytes)
    a3 = _DesignMoments(data, basis, "A3", pairs, noise=True, gyroscopic=gyroscopic,
                        chunk_target_bytes=chunk_target_bytes)
    Dbar, Lam, p = _lag_constant(lags.S(), h)
    noise = a3.noise()
    hist = [(Dbar, Lam)]
    drift = ls4m.solve(Dbar, Lam, h, True)
    for _ in range(_ITERS):
        Cd = drift[0]
        S = lags.S(Cd)
        Dbar, Lam, wD, wL = drift_corrected(S, noise, Cd, h, p)
        hist.append((Dbar, Lam))
        drift = ls4m.solve(Dbar, Lam, h, True)
    if not np.all(np.linalg.eigvalsh(Dbar) > 0.0):
        raise ValueError(f"preset='constant-noise': the drift-corrected D-bar is not positive definite "
                         f"({np.linalg.eigvalsh(Dbar)}); the data do not resolve the noise")
    C, C0, M, G, Gom, meas = a3.solve(Dbar, Lam, h, gyroscopic)
    state = dict(h=h, p=p, noise=noise, S=S, Dbar=Dbar, Lam=Lam, wD=wD, wL=wL, Cd=Cd, drift=drift[:5], C=C, C0=C0,
                 M=M, G=G, Gom=Gom, gyroscopic=bool(gyroscopic), pairs=pairs,
                 moments=dict(lags=lags, ls4m=ls4m, a3=a3))
    info = dict(state=state, Dbar=Dbar, Lam=Lam, history=hist, p_pilot=p, rows=meas)
    return jnp.asarray(G * meas), jnp.asarray((G @ C) * meas), meas, info


# ----------------------------------------------------------------------------------------- covariance


def _theta_vec(D, L):
    iu = np.triu_indices(D.shape[0])
    return np.concatenate([D[iu], L[iu]])


def _design_terms(parts, gyroscopic, scalar):
    """Influence-row terms of a constant-D design: Pp psi + Px x (psi = m - g C0, x = g (C0 - C) - om C0), plus
    e^T g e in the column "u" when ``scalar``."""
    m, g, om = parts
    terms = [(f"ca,{eq.split('->')[0]}->ic", ("Pp",) + o, s) for eq, o, s in m]
    terms += [(f"ca,b,{eq.split('->')[0]}->ic", ("Pp", "C0") + o, -s) for eq, o, s in g]
    if scalar:
        assert not any("z" in eq.split("->")[0] for eq, _, _ in g), "index z is reserved for the directions"
        terms += [(f"cz,az,bz,{eq.split('->')[0]}->ic", ("u", "e", "e") + o, s) for eq, o, s in g]
    if gyroscopic and om:
        terms += [(f"ca,b,{eq.split('->')[0]}->ic", ("Px", "dC") + o, s) for eq, o, s in g]
        terms += [(f"ca,b,{eq.split('->')[0]}->ic", ("Px", "C0") + o, -s) for eq, o, s in om]
    return terms


def _design_rows(data, basis, kind, consts, gyroscopic, chunk_target_bytes, *, scalar, pairs=False):
    """Per-particle influence rows of one design (frame grid per dataset), centred on the row set's mean."""
    ops, parts = _design(basis, kind, pairs)
    prog = _program(ops, _design_terms(parts, gyroscopic, scalar), consts)
    with shared_rows(_frames(basis, kind, pairs)):
        rows = integrate_rows(data, prog, reduce_over_particles=False, return_weights=True,
                              **_chunk(chunk_target_bytes))
    return _centred(rows)


def _centred(rows):
    """Zero the rows of masked particles and centre every row on the set's weighted mean, divided by the
    measure: (t_idx, (rows, N, q)) per dataset, as influence rows."""
    rows = {ds: (t, np.asarray(W, dtype=float), np.where(np.asarray(W)[..., None] > 0, np.asarray(Y, dtype=float), 0.0))
            for ds, (t, Y, W) in rows.items()}
    meas = sum(W.sum() for _, W, _ in rows.values())
    mean = sum(Y.sum(axis=(0, 1)) for _, _, Y in rows.values()) / meas
    return {ds: (t, (Y - W[..., None] * mean) / meas) for ds, (t, W, Y) in rows.items()}


@timeop(name="h_constant_noise_uli", batch_safe=True, requires=frozenset({"X", "dt"}))
def _h_op(**s):
    return jnp.broadcast_to(_dt(s, s["X"][..., 0]), s["X"].shape[:-1])


def _lag_rows(data, basis, Cd, h, S, wD, wL, d, chunk_target_bytes):
    """Influence rows (θ-space: upper triangles of D-bar then Lambda-hat) of the drift-corrected lag GLS:
    sum_m w_m (sym(r_c r_{c+m}^T) - S_m) / cnt, anchored at the row's frame (one pass for every lag)."""
    iu = np.triu_indices(d)
    cop = [ConstOperand(jnp.asarray(Cd), alias="Cd")]
    out = {}
    for lags in _lag_groups(data, len(wD) - 1):
        prog = _lags_program(basis, _RR, cop, lags)
        with shared_rows(required_frames(prog)):
            rows = integrate_rows(data, prog, reduce_over_particles=False, return_weights=True,
                                  **_chunk(chunk_target_bytes))
        cnt = sum(float(np.asarray(W).sum()) for _, _, W in rows.values())
        for ds, (t, Y, W) in rows.items():
            W = np.asarray(W, dtype=float)
            P = _sym(np.asarray(Y, dtype=float)) - W[..., None, None, None] * S[lags]     # (rows, N, lag, d, d)
            P = np.where(W[..., None, None, None] > 0, P, 0.0)[..., iu[0], iu[1]] / cnt
            th = np.concatenate([np.einsum("m,tnmk->tnk", wD[lags] / h ** 3, P),
                                 np.einsum("m,tnmk->tnk", wL[lags], P)], axis=-1)
            out[ds] = _merge(out.get(ds, (None, None)), (np.asarray(t), th))
    return out


def _merge(a, b):
    """Add row sets given as (t_idx, rows) on a common frame index."""
    ta, ya = a
    tb, yb = b
    if ta is None:
        return tb, yb
    lo, hi = min(ta.min(), tb.min()), max(ta.max(), tb.max())
    grid = np.zeros((hi - lo + 1,) + ya.shape[1:])
    grid[ta - lo] += ya
    grid[tb - lo] += yb
    keep = np.flatnonzero(np.any(grid.reshape(grid.shape[0], -1) != 0.0, axis=1))
    return keep + lo, grid[keep]


def _drift_jacobian(state):
    """dθ/dC of the drift-corrected (D-bar, Lambda-hat) at the drift C the last pass used: the residual moments'
    derivative at fixed GLS weights, plus the weights' dependence on C through the noise pattern (a, b)."""
    S, noise, Cd, h, p = state["S"], state["noise"], state["Cd"], state["h"], state["p"]
    L = S.shape[0] - 1
    iu = np.triu_indices(state["Dbar"].shape[0])

    def theta(wD, wL, Sx):
        return np.concatenate([(np.einsum("m,mij->ij", wD, Sx) / h ** 3)[iu], np.einsum("m,mij->ij", wL, Sx)[iu]])

    dS = state["moments"]["lags"].dS(Cd)
    J = np.stack([theta(state["wD"], state["wL"], dS[..., a]) for a in range(len(Cd))], axis=1)
    a0, b0 = float(noise["trx"] @ Cd), float(Cd @ noise["Q"] @ Cd)
    corr = _corr_ab(a0, b0, h, L)

    def dtheta(dcorr):                       # the correction is linear in (a, b): exact directional derivatives
        which = ("D", "Lam", "B")
        return theta(_gls_dcorr(L, which, "D", p, corr, dcorr), _gls_dcorr(L, which, "Lam", p, corr, dcorr), S)

    dth_da, dth_db = dtheta(_corr_ab(1.0, 0.0, h, L)), dtheta(_corr_ab(0.0, 1.0, h, L))
    return J + np.outer(dth_da, noise["trx"]) + np.outer(dth_db, 2.0 * noise["Q"] @ Cd)


def longrun_covariance(data, basis, state, *, chunk_target_bytes=None):
    """Long-run covariance of the constant-noise coefficients (final fit + plug-in (D-bar, Lambda-hat) at the fixed
    point of the alternation), and the identification statistic of the final Gram (as in the model-free preset)."""
    nb = len(state["C"])
    lam, vec = np.linalg.eigh(_sym(state["G"]))
    grids, (lo_A, hi_A) = _influence_grids(data, basis, state, np.eye(nb), e=vec,
                                           chunk_target_bytes=chunk_target_bytes)
    q = 2 * nb
    S = np.zeros((q, q))
    for _, gA, gP in grids.values():
        S += _lag_sum(gA, gA, lo_A - hi_A, hi_A - lo_A)
        X_ = _lag_sum(gA, gP, lo_A - 4, hi_A + 4)
        S += X_ + X_.T
        S += _lag_sum(gP, gP, -8, 8)
    S = _sym(S)
    return S[:nb, :nb], identification(lam, np.sqrt(np.clip(np.diag(S)[nb:], 0.0, None)))


def influence_series(data, basis, state, proj, *, chunk_target_bytes=None):
    """Per-frame coefficient influence of the constant-noise fit (final fit and plug-in (D-bar, Lambda-hat)),
    projected: ``proj @ u_t`` summed over the particles of each frame (``proj`` of shape (q, p)).  Returns
    ``{dataset: (frames, values (n, q))}``."""
    grids, _ = _influence_grids(data, basis, state, np.atleast_2d(proj), chunk_target_bytes=chunk_target_bytes)
    return {ds: (np.arange(t0, t0 + gA.shape[0]), (gA + gP).sum(axis=1)) for ds, (t0, gA, gP) in grids.items()}


def _influence_grids(data, basis, state, proj, *, e=None, chunk_target_bytes=None):
    """Influence rows u = U_A + Mfix (U_lag + Jd U_4), projected by ``proj`` (q, p), on one frame grid per
    dataset: ``({ds: (first frame, final-fit grid, plug-in grid)}, final fit's frame window)``, grids (T, N, q[+k])
    with the particle axis summed on interacting bases; with ``e`` (p, k), k last columns e_j^T g e_j
    (identification)."""
    h, gyro, pairs = state["h"], state["gyroscopic"], bool(state.get("pairs", False))
    Dbar, Lam, Cd, C, C0, M, G, Gom = (state[k] for k in ("Dbar", "Lam", "Cd", "C", "C0", "M", "G", "Gom"))
    d, nb = Dbar.shape[0], len(C)
    proj = np.asarray(proj, dtype=float)
    # Jacobians of the alternation at its fixed point: drift fit dCd/dθ, final fit dC/dθ (both at fixed A), dθ/dCd;
    # the drift fit at the final (D-bar, Lambda-hat) is the fit's last one
    Cd4, Cd40, M4, G4, Gom4 = state["drift"]
    mom = state["moments"]
    Jc = mom["ls4m"].jacobian(Dbar, Lam, h, True, (Cd40, M4, G4, Gom4))
    Jf = mom["a3"].jacobian(Dbar, Lam, h, gyro, (C0, M, G, Gom))
    Jd = _drift_jacobian(state)
    Mfix = proj @ Jf @ np.linalg.inv(np.eye(Jc.shape[1]) - Jd @ Jc)
    # final fit: projected psi and gyroscopic rows (+ e^T g e for the identification statistic)
    Gi = _stable_pinv64(G)
    P_psi = (np.eye(nb) - Gi @ Gom) @ Gi if gyro else Gi
    Pp, Px = proj @ P_psi, proj @ Gi
    if e is not None:
        e = np.asarray(e, dtype=float).reshape(nb, -1)        # identification directions, as columns
        pad = np.zeros((e.shape[1], nb))
        Pp, Px = np.vstack([Pp, pad]), np.vstack([Px, pad])
    q = Pp.shape[0]

    def consts(Pp_, Px_, C0_, dC):
        out = _consts(Dbar, Lam, h) + [
            ConstOperand(jnp.asarray(Pp_), alias="Pp"), ConstOperand(jnp.asarray(Px_), alias="Px"),
            ConstOperand(jnp.asarray(C0_), alias="C0"), ConstOperand(jnp.asarray(dC), alias="dC")]
        if e is not None:
            out += [ConstOperand(jnp.asarray(e), alias="e"), ConstOperand(jnp.asarray(np.eye(q)[:, nb:]), alias="u")]
        return out

    UA = _design_rows(data, basis, "A3", consts(Pp, Px, C0, C0 - C), gyro, chunk_target_bytes,
                      scalar=e is not None, pairs=pairs)
    # drift fit (LS4m, gyroscopic) at the final (D-bar, Lambda-hat), projected by Jd into θ-space
    G4i = _stable_pinv64(G4)
    U4 = _design_rows(data, basis, "LS4m", consts(Jd @ (np.eye(nb) - G4i @ Gom4) @ G4i, Jd @ G4i, Cd40, Cd40 - Cd4),
                      True, chunk_target_bytes, scalar=False, pairs=pairs)
    Ulag = _lag_rows(data, basis, Cd, h, state["S"], state["wD"], state["wL"], d, chunk_target_bytes)
    # assemble per dataset: u = U_A + Mfix (U_lag + Jd U_4), on the frame grid; windows A (-1, 1), plug-in (-4, 4)
    fA = set(_frames(basis, "A3", pairs)) | {0}
    grids = {}
    for ds in UA:
        tA, yA = UA[ds]
        parts = [r[ds] for r in (U4, Ulag) if ds in r]
        N = yA.shape[1]
        tmin = min([int(np.min(tA))] + [int(np.min(t)) for t, _ in parts if len(t)])
        tmax = max([int(np.max(tA))] + [int(np.max(t)) for t, _ in parts if len(t)])
        gA = np.zeros((tmax - tmin + 1, N, q))
        gA[np.asarray(tA) - tmin] = yA
        gP = np.zeros((tmax - tmin + 1, N, q))
        for t, y in parts:
            gP[np.asarray(t) - tmin, :, :Mfix.shape[0]] += y @ Mfix.T
        if pairs:                     # the particles of a frame are correlated through shared neighbours
            gA, gP = gA.sum(axis=1, keepdims=True), gP.sum(axis=1, keepdims=True)
        grids[ds] = (tmin, gA, gP)
    return grids, (min(fA), max(fA))
