r"""Frame-stride selection of the underdamped estimators: ``stride='auto'`` of
:meth:`~SFI.inference.UnderdampedLangevinInference.compute_diffusion_constant`,
:meth:`~SFI.inference.UnderdampedLangevinInference.infer_force_linear` and
:meth:`~SFI.inference.UnderdampedLangevinInference.infer_diffusion_linear`.

At fine sampling under strong localisation noise the noise dominates the kinematics: its share of a position second
difference, :math:`\rho = 9\,\mathrm{tr}\,\Lambda / (2\,\mathrm{tr}\,\bar D\,h^3)`, grows as :math:`h^{-3}`, so an
estimate from every frame can be far less precise than one from every :math:`s`-th frame, while the finite-:math:`h`
bias grows only as :math:`(s h)^p`.  :func:`scan` visits :math:`s = 1, 2, 4, \dots`; each stride gives an estimate
:math:`x_s` with its long-run covariance :math:`V_s`, and its predicted error is the variance in a metric common to all
strides plus a squared bias extrapolated from its neighbours (Richardson, leading order :math:`p`).

- Stride :math:`s` is a *candidate* when :math:`x_s` agrees with every finer candidate whose kinematics the noise does
  not dominate: :math:`Q = \Delta^\top (V_s + V_t)^+ \Delta`, :math:`\Delta = x_s - x_t`, below the :math:`\chi^2`
  quantile at level ``alpha`` / (number of such candidates).  The two estimates share frames, so their difference
  varies less than :math:`V_s + V_t`: the test is conservative.  Noise-dominated strides (:math:`\rho_s \ge 1`) are
  no reference: their error bars are those of a noise-dominated ratio estimator, too narrow near identification.
- The squared bias of a candidate is estimated from the step to the previous candidate and from the step to the next
  fitted stride, each weighted by the inverse of its variance in the absence of bias: next to a noise-dominated
  neighbour the step measures that neighbour's noise, not the bias, and the precise neighbour takes over.
- The selected stride is the finest candidate whose predicted error is indistinguishable from the smallest one: a
  one-sided test at level ``alpha`` on the relative sampling error of a long-run variance over :math:`n` rows with a
  lag window of :math:`L` frames, :math:`\sqrt{(2L+1)/(2n)}`.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from ._uli_model_free import ALPHA, z_upper  # ALPHA: level of the agreement (Bonferroni) and selection tests


def long_enough(data, span: int, lag: int) -> bool:
    """Every dataset holds a full stencil (``span + 1`` frames) and some dataset more rows than the long-run lag
    window (``2 lag + 1``)."""
    frames = [int(np.asarray(ds.X).shape[0]) for ds in data.datasets]
    return min(frames) >= span + 1 and max(frames) - span > 2 * lag + 1


def ladder_length(data, span: int, lag: int) -> int:
    r"""Number of strides :math:`1, 2, 4, \dots` :func:`scan` can visit on ``data``: stride 1, then every stride whose
    strided collection (frames :math:`\lceil T / s \rceil` of a :math:`T`-frame dataset) is :func:`long_enough`."""
    frames = np.array([int(np.asarray(ds.X).shape[0]) for ds in data.datasets])
    k, s = 1, 2
    while True:
        f = -(-frames // s)
        if not (f.min() >= span + 1 and f.max() - span > 2 * lag + 1):
            return k
        k, s = k + 1, 2 * s

def series_rows(data, span: int, *, pairs: bool) -> int:
    """Length of the long-run series: rows per particle (independent particles), per frame on interacting rows (the
    particles of a frame summed)."""
    n = 0
    for ds in data.datasets:
        rows = max(int(np.asarray(ds.X).shape[0]) - span, 0)
        n += rows if pairs else rows * int(ds.N)
    return n


def rel_se(n: int, lag: int) -> float:
    """Relative sampling error of a long-run variance over ``n`` rows with a lag window of ``lag`` frames."""
    return float(np.sqrt((2 * lag + 1) / (2.0 * max(int(n), 1))))


def agreement_pvalue(x, V, finer) -> float:
    """Smallest :math:`\\chi^2` p-value of the agreement of ``x`` (covariance ``V``) with each finer ``(x_t, V_t)``."""
    x, V = np.asarray(x, dtype=float), np.asarray(V, dtype=float)
    p_min = 1.0
    for xt, Vt in finer:
        d = x - np.asarray(xt, dtype=float)
        Vsum = V + np.asarray(Vt, dtype=float)
        Q = float(d @ np.linalg.pinv(Vsum, hermitian=True) @ d)
        dof = max(int(np.linalg.matrix_rank(Vsum, hermitian=True)), 1)
        p_min = min(p_min, float(chi2.sf(Q, dof)))
    return p_min


def selection_warning(call: str, what: str, recs, best: int, *, scan_key: str, frame_interval=None, frames=None,
                      consequences: str = "") -> str:
    """The warning of a scan that selected a stride ``best`` > 1: which frames the estimate
    reads, why (the noise ratio and the predicted error at every frame and at the selected stride, the bias share of
    the latter), what follows (``consequences``) and how to estimate on every frame.  ``frames``: (every frame,
    selected stride)."""
    by = {int(r["stride"]): r for r in recs}
    r1, rb = by.get(1, {}), by[int(best)]

    def finite(v):
        return v is not None and bool(np.isfinite(v))

    def times(r):
        return f"{r:.3g}" if r < 1e3 else f"{r:.0f}"

    where = []
    if finite(frame_interval):
        where.append(f"interval {best * frame_interval:.3g} instead of {frame_interval:.3g}")
    if frames is not None:
        where.append(f"{frames[1]} of {frames[0]} frames")
    msg = f"{call} selected stride {best}: {what} is estimated on one frame in {best}"
    msg += f" ({'; '.join(where)})." if where else "."
    rho1, rhob = r1.get("noise_ratio"), rb.get("noise_ratio")
    if rho1 is not None and not finite(rho1) and finite(rhob):
        rho1 = rhob * float(best) ** 3            # no scale at every frame yet: the selected stride's, rho ~ h^-3
    fine, coarse = [], []
    if rho1 is not None and (not finite(rho1) or rho1 >= 1.0):
        fine.append("the localisation noise dominates the kinematics"
                    + (f" (noise ratio 9 tr Lambda / (2 tr D h^3) = {rho1:.3g})" if finite(rho1) else ""))
    elif finite(rho1):
        fine.append(f"the noise ratio 9 tr Lambda / (2 tr D h^3) is {rho1:.3g}")
    e1, eb, b2 = r1.get("predicted_error"), rb.get("predicted_error"), rb.get("predicted_bias2")
    if r1.get("status") == "candidate" and finite(e1) and finite(eb) and eb > 0:
        fine.append(f"the predicted error is {times(e1 / eb)} times that at stride {best}")
    elif r1.get("status") not in (None, "candidate"):
        fine.append(f"the estimate is {r1['status']}")
    if finite(rhob):
        coarse.append(f"the noise ratio is {rhob:.3g}")
    if finite(b2) and finite(eb) and eb > 0 and b2 > 0:
        coarse.append(f"the extrapolated finite-dt bias makes {100.0 * b2 / eb:.2g} % of the predicted error")
    elif finite(b2):
        coarse.append("the neighbouring strides resolve no finite-dt bias")
    if fine:
        msg += " At every frame " + " and ".join(fine) + "."
    if coarse:
        msg += f" At stride {best} " + " and ".join(coarse) + "."
    if consequences:
        msg += f" {consequences}"
    return msg + f" Pass stride=1 to estimate on every frame; the scan is in metadata[{scan_key!r}]."


def select(cands, alpha: float = ALPHA) -> int:
    """The finest candidate (``cands`` ordered from fine to coarse, each a dict with ``stride``,
    ``predicted_error`` and ``predicted_error_rel_se``) whose predicted error is as small as the best one's."""
    rmin = min(cands, key=lambda r: r["predicted_error"])
    z = z_upper(alpha)
    e0 = float(rmin["predicted_error"])
    return next(int(r["stride"]) for r in cands
                if r["predicted_error"] <= e0 + abs(e0) * z * np.hypot(
                    r["predicted_error_rel_se"], rmin["predicted_error_rel_se"]))


def _psd(G):
    G = np.asarray(G, dtype=float)
    w, V = np.linalg.eigh(0.5 * (G + G.T))
    return (V * np.clip(w, 0.0, None)) @ V.T


def richardson_bias2(x, V, x_ref, V_ref, ratio: float, order: int, G):
    r"""Squared bias of the estimate ``x`` (covariance ``V``) at stride :math:`s` from a neighbour ``x_ref`` at stride
    ``ratio`` :math:`\cdot s` (finer below 1, coarser above): at leading order :math:`b_s \simeq (x - x_{\rm ref})
    / (1 - r^p)`, so :math:`\hat b_s^2 = (\Delta^\top G \Delta - \mathrm{tr}\,G\Sigma) / (1 - r^p)^2` with
    :math:`\Sigma = V + V_{\rm ref}` (unbiased).  Returns the estimate and its variance in the absence of bias,
    :math:`2\,\mathrm{tr}((G\Sigma)^2) / (1 - r^p)^4`."""
    d = np.asarray(x, dtype=float) - np.asarray(x_ref, dtype=float)
    GS = G @ (np.asarray(V, dtype=float) + np.asarray(V_ref, dtype=float))
    c = 1.0 / (1.0 - float(ratio) ** order) ** 2
    return c * (float(d @ G @ d) - float(np.trace(GS))), 2.0 * c * c * float(np.sum(GS * GS.T))


def _combine(ests) -> float:
    """Inverse-variance mean of unbiased squared-bias estimates, clipped at zero."""
    if not ests:
        return 0.0
    b, s2 = np.array([e[0] for e in ests]), np.array([e[1] for e in ests])
    if np.any(s2 <= 0.0):                          # an exact estimate (no noise on either side)
        return max(0.0, float(np.mean(b[s2 <= 0.0])))
    w = 1.0 / s2
    return max(0.0, float(np.dot(w, b) / w.sum()))


def scan(step, data_of, *, span: int, lag: int, order: int, alpha: float = ALPHA, metric=None):
    r"""Scan the strides :math:`s = 1, 2, 4, \dots` and select one.

    ``step(stride, data)`` fits at one stride and returns a dict: ``x`` (the estimate, flattened), ``V`` (its
    long-run covariance), ``Gs`` (the Gram per unit measure, for the metric; unused with ``metric``),
    ``identified`` (bool), ``rho`` (the noise ratio at this stride, or None), ``n`` (rows of the long-run series),
    ``record`` (fields kept in the scan's record) and ``payload`` (kept for the caller); it raises when the fit
    fails.  ``data_of(stride)`` gives the strided collection.  ``order`` is the leading order :math:`p` of the
    estimator's finite-:math:`h` bias.

    Predicted error: :math:`v_s + \hat b_s^2`, the variance :math:`v_s = \mathrm{tr}(\bar G V_s)` in the metric
    :math:`\bar G` (``metric``, else the PSD part of the finest identified fit's ``Gs``; :math:`V_s` is taken PSD),
    plus the squared bias :func:`richardson_bias2` from the previous candidate and from the next fitted stride
    (candidate or not), combined by :func:`_combine`.  A stride where the noise dominates the kinematics
    (``rho >= 1``) neither ends the scan (an unidentified fit there is skipped; a rise of the predicted error there
    does not stop the scan) nor serves as a reference of the agreement test.  The scan stops at an unidentified
    stride where the noise does not dominate, at the first disagreement (:func:`agreement_pvalue` against the
    non-noise-dominated finer candidates, level ``alpha`` / their number), at a rise of the predicted error, at a
    failed or non-finite fit, and before a record too short for the lag window.  The selection is :func:`select` on
    the predicted errors; with no candidate, stride 1.

    Returns ``(selected stride, scan records, payloads by stride)``.
    """
    recs, payloads, keep, Gbar, stride = [], {}, {}, metric, 1

    def settle(rec):
        b2 = _combine(rec["_ests"])
        rec.update(predicted_error=rec["predicted_variance"] + b2, predicted_bias2=b2)

    while True:
        data = data_of(stride)
        if stride > 1 and not long_enough(data, span, lag):
            break
        rec = {"stride": stride}
        try:
            out = step(stride, data)
            x = np.ravel(np.asarray(out["x"], dtype=float))
            V = np.atleast_2d(np.asarray(out["V"], dtype=float))
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(V))):
                raise FloatingPointError("non-finite estimate or covariance")
        except Exception as exc:                   # too few rows for the stencils, a singular solve, ...
            if stride == 1:
                raise
            rec["status"] = f"fit failed ({type(exc).__name__})"
            recs.append(rec)
            break
        payloads[stride] = out.get("payload")
        V = _psd(V)                                # a truncated long-run sum need not be PSD
        rho = out.get("rho")
        noisy = rho is not None and rho >= 1.0     # nan (unknown): not noise-dominated
        rec.update(out.get("record", {}), stderr=np.sqrt(np.diag(V)).tolist(),
                   noise_ratio=None if rho is None else float(rho))
        cands = [r for r in recs if r.get("status") == "candidate"]
        if not out.get("identified", True):
            rec["status"] = "not identified"
            recs.append(rec)
            if noisy:
                stride *= 2                        # the noise hides it: a coarser stride can identify it
                continue
            break                                  # too few rows: coarsening only makes it worse
        if Gbar is None:
            Gbar = _psd(out["Gs"])
        rec.update(predicted_variance=float(np.trace(Gbar @ V)), _ests=[],
                   predicted_error_rel_se=rel_se(out["n"], lag), _noisy=noisy)
        if cands:                                  # the step to the previous candidate t, seen from both ends
            t = cands[-1]
            xt, Vt = keep[t["stride"]]
            rec["_ests"].append(richardson_bias2(x, V, xt, Vt, t["stride"] / stride, order, Gbar))
            t["_ests"].append(richardson_bias2(xt, Vt, x, V, stride / t["stride"], order, Gbar))
            settle(t)
        settle(rec)
        refs = [keep[r["stride"]] for r in cands if not r["_noisy"]]
        rec["p_min"] = agreement_pvalue(x, V, refs)
        if refs and rec["p_min"] <= alpha / len(refs):
            rec["status"] = "disagrees with a finer stride"
            recs.append(rec)
            break
        rec["status"] = "candidate"
        recs.append(rec)
        keep[stride] = (x, V)
        if cands and rec["predicted_error"] > cands[-1]["predicted_error"] and not noisy:
            break                                  # past the minimum of the predicted error
        stride *= 2
    cands = [r for r in recs if r.get("status") == "candidate"]
    best = select(cands, alpha) if cands else 1
    for r in recs:
        r.pop("_noisy", None)
        r.pop("_ests", None)
    return best, recs, payloads
