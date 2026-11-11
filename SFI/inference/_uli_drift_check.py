# SFI/inference/_uli_drift_check.py
r"""Is the default diffusion constant biased by the drift?  The underdamped default
(``compute_diffusion_constant()``, the mean of the model-free force design's 8-frame per-frame diffusion)
against the drift-corrected one (``method="drift-corrected"``, the residual lag moments of the second
differences minus the fitted force), on the same data.

The default is exact in the localisation noise and at first order in the frame interval h, but keeps a
second-order drift remainder: for a stationary process the mean of the stencil is exactly
:math:`-\tfrac{1}{2h^3}\sum_{jk} W_{jk}\, S(|j-k|h)`, with :math:`S(t) = \langle (x(t) - x(0))^2\rangle` the
position structure function, so its leading bias is :math:`-\tfrac12 \mu_5 h^2 s_5` with
:math:`\mu_5 = \sum W_{jk}|j-k|^5 = -137.2` and :math:`s_5` the :math:`|t|^5` coefficient of S (in one
dimension, constant D: :math:`60\, s_5 = -D(\langle(\partial_v F)^2\rangle + 2\langle \partial_x F\rangle)`).  The
series in h converges slowly on limit cycles (the window spans 7 intervals), so the bias is not predicted
from the fitted force: it is measured, by the difference with the drift-corrected estimate, which has no
drift remainder and a lower variance at every noise level once the force fit is reliable.

The difference's covariance is the long-run covariance of the two estimators' joint influence rows (the
default's per-frame stencil, the drift-corrected pass's lag products), summed over the lags at which two rows
share a frame (|k| <= 8): both use the same data, so their common noise cancels.  The fitted force's own
sampling error is left out: the drift-corrected weights are blind to a force error common to all lags, and
the remainder is second order.  Under the null (no resolvable bias) the Wald statistic is chi-squared with
d(d+1)/2 degrees of freedom.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from SFI.integrate.api import integrate_rows, required_frames, shared_rows
from SFI.integrate.integrand import Integrand, Term, TimeOperand

from . import _uli_constant_noise as _cn
from ._uli_model_free import _d_t, _lag_sum

_SPAN = 8          # rows at t and t + k share a frame for |k| <= 8 (default rows t-3..t+4, lag rows t-4..t+4)


def drift_check(data, basis, C, h, *, chunk_target_bytes=None) -> dict:
    """The default constant D-bar against the drift-corrected one at the force coefficients ``C`` of
    ``basis`` (frame interval ``h``).

    Returns a dict: ``Dbar_default``, ``Dbar_drift_corrected``, ``Lambda`` and ``noise_fraction`` (of the
    drift-corrected pass), ``difference`` (default minus drift-corrected), ``rel_difference`` (of the
    trace), ``z`` (of the trace difference), ``wald``, ``dof``, ``pvalue`` (chi-squared test of the whole
    difference) and ``covariance`` (of the upper triangle of the difference).
    """
    pairs = _cn._is_pairs(basis)
    chunk = _cn._chunk(chunk_target_bytes)
    C = np.asarray(C, dtype=float)
    # the drift-corrected pass (as compute_diffusion_constant(method="drift-corrected"))
    S = _cn._LagMoments(data, basis, L=_cn._L, chunk_target_bytes=chunk_target_bytes).S(C)
    p = _cn._pilot_p(S, h)
    noise = _cn._DesignMoments(data, basis, "A3", pairs, design=False, noise=True,
                               chunk_target_bytes=chunk_target_bytes).noise()
    D_dc, Lam, wD, wL = _cn.drift_corrected(S, noise, C, h, p)
    d = D_dc.shape[0]
    iu = np.triu_indices(d)
    k = len(iu[0])
    U_dc = _cn._lag_rows(data, basis, C, h, S, wD, wL, d, chunk_target_bytes)      # D-bar part: first k columns
    # the default: the model-free design's per-frame diffusion, row by row
    prog = Integrand(times=[TimeOperand(_d_t, alias="Dt")], terms=[Term(eq="imn->imn", ops=("Dt",))])
    with shared_rows(required_frames(prog)):
        rows = integrate_rows(data, prog, reduce_over_particles=False, return_weights=True, **chunk)
    rows = {ds: (t, np.asarray(Y, dtype=float), np.asarray(W, dtype=float)) for ds, (t, Y, W) in rows.items()}
    meas = sum(W.sum() for _, _, W in rows.values())
    if not meas > 0.0:
        raise ValueError("drift check: no complete rows of the default stencil (8 consecutive frames)")
    D_def = _cn._sym(sum(np.where(W[..., None, None] > 0, Y, 0.0).sum(axis=(0, 1)) for _, Y, W in rows.values())
                     / meas)
    U_def = _cn._centred({ds: (t, Y[..., iu[0], iu[1]], W) for ds, (t, Y, W) in rows.items()})
    # influence of the difference on one frame grid per dataset, lag-summed over the rows sharing a frame
    V = np.zeros((k, k))
    for ds in set(U_def) | set(U_dc):
        parts = [(np.asarray(U_def[ds][0]), U_def[ds][1])] if ds in U_def else []
        if ds in U_dc:
            parts.append((np.asarray(U_dc[ds][0]), -U_dc[ds][1][..., :k]))
        parts = [(t, y) for t, y in parts if len(t)]
        if not parts:
            continue
        t0 = min(int(t.min()) for t, _ in parts)
        g = np.zeros((max(int(t.max()) for t, _ in parts) - t0 + 1, parts[0][1].shape[1], k))
        for t, y in parts:
            g[t - t0] += y
        if pairs:                     # the particles of a frame are correlated through shared neighbours
            g = g.sum(axis=1, keepdims=True)
        V += _lag_sum(g, g, -_SPAN, _SPAN)
    V = 0.5 * (V + V.T)
    delta = (D_def - D_dc)[iu]
    wald = float(delta @ np.linalg.pinv(V) @ delta)
    e = np.array([1.0 if a == b else 0.0 for a, b in zip(*iu)])
    var_tr = float(e @ V @ e)
    return dict(Dbar_default=D_def, Dbar_drift_corrected=D_dc, Lambda=Lam, noise_fraction=float(p),
                difference=D_def - D_dc, rel_difference=float(np.trace(D_def - D_dc) / np.trace(D_dc)),
                z=float(e @ delta / np.sqrt(var_tr)) if var_tr > 0.0 else float("nan"),
                wald=wald, dof=int(k), pvalue=float(chi2.sf(wald, k)), covariance=V)


def summary(check: dict) -> dict:
    """JSON-friendly digest of :func:`drift_check` for ``metadata`` and the diagnostics report."""
    return {"Dbar_default": np.asarray(check["Dbar_default"]).tolist(),
            "Dbar_drift_corrected": np.asarray(check["Dbar_drift_corrected"]).tolist(),
            "rel_difference": float(check["rel_difference"]), "z": float(check["z"]),
            "wald": float(check["wald"]), "dof": int(check["dof"]), "pvalue": float(check["pvalue"])}
