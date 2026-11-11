r"""Path resolution of an underdamped force basis: does the sampling resolve how each feature changes along the
motion between frames?

Every linear underdamped preset compares the data's finite-difference acceleration with the basis evaluated at one
kinematic point :math:`\hat z = (\hat x, \hat v)`.  The acceleration averages the force along the path over the
frames of the stencil, with the stencil's kernel :math:`K` (``'model-free'``: the trapezoid of
:math:`\tfrac12(x_{t-1} - x_t - x_{t+1} + x_{t+2})/h^2` on :math:`[t-1, t+2]`; three-frame designs: the hat of
:math:`(x_{t+1} - 2x_t + x_{t-1})/h^2` on :math:`[t-1, t+1]`).  A feature that varies along the path within the
stencil (a covariate mapped on a raster that the particle crosses in a frame or two, a short-ranged landscape) is
seen through that average, so its coefficient is attenuated by

.. math::

   \kappa_a = \frac{\langle (\bar b_a - \partial_x b_a(\hat z)\,[\bar x - \hat x])\cdot A^{-1} b_a(\hat z)
                   \rangle}{\langle b_a(\hat z)\cdot A^{-1} b_a(\hat z)\rangle},
   \qquad \bar b_a = \int K(\tau)\, b_a(x(\tau), \hat v)\, d\tau ,
   \quad \bar x = \int K(\tau)\, x(\tau)\, d\tau ,

the path between frames taken piecewise linear (Gauss–Legendre nodes on each frame interval) and the velocity held
at the stencil's :math:`\hat v`, so that only the motion through position-dependent features counts (the velocity
dependence is the Itô terms' business).  The first-order term removes the offset of the kinematic position from the
kernel's mean position (an :math:`O(h^2 a)` path-curvature effect of every finite-difference design, not a resolution
issue), so features that are constant or linear along the motion have :math:`\kappa_a = 1` exactly and
:math:`1 - \kappa_a` measures the nonlinear variation of the feature over one stencil.  On the four-frame design
:math:`\kappa_a` predicts the estimated coefficient's ratio to the truth (to leading order, own feature); the
three-frame designs' biases can have either sign, :math:`\kappa_a` still measures how unresolved the feature is.

The caller turns :math:`\kappa_a` into a predicted bias, :math:`|1 - \kappa_a|/\kappa_a\,|\hat C_a|` (the
de-attenuated coefficient), and compares it with the coefficient's error bar.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from SFI.integrate.api import _row_window, integrate
from SFI.integrate.integrand import ConstOperand, ExprOperand, Integrand, Term
from SFI.integrate.timeops import timeop

_KEY = {-1: "X_minus", 0: "X", 1: "X_plus", 2: "X_plusplus"}
_NODES = 3                                   # Gauss-Legendre nodes per frame interval

#: Kinematic designs: frames of the stencil, kinematic point (position and velocity weights; velocity weights times
#: 1/h) and acceleration kernel K(tau) on tau in [first frame, last frame] (frames counted from t, integral 1).
DESIGNS = {
    "K4": dict(frames=(-1, 0, 1, 2), x={-1: 0.25, 0: 0.25, 1: 0.25, 2: 0.25},
               v={-1: -0.3, 0: -0.1, 1: 0.1, 2: 0.3},
               K=lambda tau: np.where(tau < 0.0, 0.5 * (tau + 1.0), np.where(tau < 1.0, 0.5, 0.5 * (2.0 - tau)))),
    "3-frame": dict(frames=(-1, 0, 1), x={-1: 1.0 / 3.0, 0: 1.0 / 3.0, 1: 1.0 / 3.0}, v={-1: -0.5, 1: 0.5},
                    K=lambda tau: 1.0 - np.abs(tau)),
}


def _dt(s, ref):
    return s["dt"].reshape(s["dt"].shape + (1,) * (ref.ndim - s["dt"].ndim))


def _combo(name, weights, *, per_dt=False):
    """A timeop ``sum_j w_j X_{t+j}`` (divided by dt when ``per_dt``)."""
    req = frozenset({_KEY[j] for j in weights} | ({"dt"} if per_dt else set()))

    def fn(**s):
        acc = sum(c * s[_KEY[j]] for j, c in weights.items())
        return acc / _dt(s, acc) if per_dt else acc

    return timeop(fn, name=name, batch_safe=True, requires=req)


def _nodes(design: str):
    """Quadrature of the stencil's kernel along the piecewise-linear path: ``[(weights {frame: w}, c)]``, the node
    position being ``sum_j w_j x_{t+j}`` and ``c`` its quadrature weight times ``K``."""
    spec = DESIGNS[design]
    u, w = np.polynomial.legendre.leggauss(_NODES)
    s, w = 0.5 * (u + 1.0), 0.5 * w                     # nodes and weights on [0, 1]
    out = []
    frames = spec["frames"]
    for j0, j1 in zip(frames[:-1], frames[1:]):
        for sk, wk in zip(s, w):
            out.append(({j0: 1.0 - sk, j1: sk}, float(wk * spec["K"](j0 + sk))))
    return out


def program(basis, A_inv, design: str) -> Integrand:
    """Per-feature sums ``(<b_bar . A^-1 b(z_hat)>, <b(z_hat) . A^-1 b(z_hat)>)``, output ``(particle, 2, feature)``."""
    spec = DESIGNS[design]
    x_hat = _combo(f"X_path_{design}", spec["x"])
    v_hat = _combo(f"V_path_{design}", spec["v"], per_dt=True)
    b0 = ExprOperand(expr=basis, x=x_hat, v=v_hat, alias="B0")
    nodes = _nodes(design)
    offset = {j: -w for j, w in spec["x"].items()}           # x_bar - x_hat, as frame weights
    for weights, c in nodes:
        for j, w in weights.items():
            offset[j] = offset.get(j, 0.0) + c * w
    lin = ExprOperand(expr=basis, x=x_hat, v=v_hat, tx=_combo(f"X_path_{design}_offset", offset), alias="L")
    exprs = [b0, lin]
    terms = [Term(eq="ima,mn,ina,k->ika", ops=("L", "A", "B0", "num"), scale=-1.0)]
    consts = [ConstOperand(jnp.asarray(A_inv), alias="A"),
              ConstOperand(jnp.asarray([1.0, 0.0]), alias="num"), ConstOperand(jnp.asarray([0.0, 1.0]), alias="den")]
    for n, (weights, c) in enumerate(nodes):
        op = ExprOperand(expr=basis, x=_combo(f"X_path_{design}_node{n}", weights), v=v_hat, alias=f"N{n}")
        exprs.append(op)
        terms.append(Term(eq="ima,mn,ina,k->ika", ops=(f"N{n}", "A", "B0", "num"), scale=c))
    terms.append(Term(eq="ima,mn,ina,k->ika", ops=("B0", "A", "B0", "den"), scale=1.0))
    return Integrand(exprs=exprs, consts=consts, terms=terms)


def path_resolution(data, basis, A_inv, design: str, *, max_rows: int = 200_000, n_blocks: int = 8,
                    chunk_target_bytes=None) -> dict:
    """``kappa`` (per feature; 1 where the feature does not change along the motion) on the data.

    At most ``max_rows`` rows are used, in ``n_blocks`` evenly spaced blocks of every dataset (``kappa`` is a ratio
    of averages; the blocks follow the whole record).  Returns ``dict(design, kappa, num, den, rows)``.
    """
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {sorted(DESIGNS)}, got {design!r}")
    prog = program(basis, A_inv, design)
    kw = {} if chunk_target_bytes is None else {"chunk_target_bytes": chunk_target_bytes}
    lengths = [int(np.asarray(ds.X).shape[0]) for ds in data.datasets]
    total = sum(lengths)
    if total <= max_rows:
        blocks = [None]
        rows = total
    else:
        per = [max(1, int(max_rows * T / total) // n_blocks) for T in lengths]
        blocks = []
        for k in range(n_blocks):
            win = {}
            for ds, (T, L) in enumerate(zip(lengths, per)):
                a = int(round(k * (T - L) / max(n_blocks - 1, 1)))
                win[ds] = (a, min(T, a + L))
            blocks.append(win)
        rows = sum(n_blocks * L for L in per)
    tot = 0.0
    for win in blocks:
        if win is None:
            tot = tot + np.asarray(integrate(data, prog, reduce="sum", weight_by_dt=False, **kw), dtype=float)
        else:
            with _row_window(win):
                tot = tot + np.asarray(integrate(data, prog, reduce="sum", weight_by_dt=False, **kw), dtype=float)
    num, den = np.asarray(tot[0], dtype=float), np.asarray(tot[1], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(den > 0, num / den, 1.0)
    return dict(design=design, kappa=kappa, num=num, den=den, rows=int(rows))
