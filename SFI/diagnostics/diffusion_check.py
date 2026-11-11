"""Drift check of the default underdamped diffusion constant (a section of :func:`SFI.diagnostics.assess`).

The underdamped default ``compute_diffusion_constant()`` (the model-free force design's per-frame diffusion,
averaged) is exact at first order in the frame interval but keeps a second-order drift remainder.  After a
linear force fit, one pass with the fitted force gives the drift-corrected constant and the difference
between the two with its standard error, from the joint influence rows of both estimators: a significant
difference says the remainder is resolved by these data, and the drift-corrected estimators
(``compute_diffusion_constant(method="drift-corrected")``, ``infer_diffusion_linear(method="drift-corrected")``)
are worth running.
"""

from __future__ import annotations

import numpy as np


def diffusion_drift_check(inferer) -> dict:
    """The default constant D-bar against the drift-corrected one, for an underdamped linear fit.

    Returns ``{"available": False, "reason": ...}`` when the check does not apply (overdamped engine, no
    linear force fit, a constant from another estimator, several frame intervals).  Otherwise
    ``available``, ``source`` (``"computed"`` on the fit's data, or ``"stored"`` when
    ``compute_diffusion_constant(method="drift-corrected")`` already ran it), ``field_method`` (the
    diffusion field's method, if one was fitted), ``Dbar_default``, ``Dbar_drift_corrected``,
    ``rel_difference`` (of the trace), ``z`` (of the trace difference), ``wald``, ``dof`` and ``pvalue``
    (chi-squared test of the whole difference).
    """
    from SFI.inference.underdamped import UnderdampedLangevinInference

    if not isinstance(inferer, UnderdampedLangevinInference):
        return {"available": False, "reason": "underdamped engine only"}
    md = getattr(inferer, "metadata", None) or {}
    method = md.get("diffusion_constant_method")
    field_method = md.get("diffusion_M_mode")
    if method == "drift-corrected":
        stored = (md.get("diffusion_constant_drift_corrected") or {}).get("check")
        if stored:
            return {"available": True, "source": "stored", "field_method": field_method, **stored}
        return {"available": False,
                "reason": "the drift-corrected constant replaced an estimate other than the default 'model-free'"}
    if method != "model-free":
        return {"available": False, "reason": f"constant diffusion from {method!r}; the check tests the default "
                                              "'model-free' estimate"}
    if md.get("diffusion_constant_stride", 1) != 1:
        return {"available": False, "reason": f"constant estimated at stride {md['diffusion_constant_stride']}; the "
                                              "check tests the default estimate on every frame"}
    if md.get("force_method") != "linear" or not hasattr(inferer, "force_coefficients_full"):
        return {"available": False, "reason": "needs a linear force fit (the drift correction subtracts it)"}
    from SFI.inference import _uli_drift_check
    from SFI.inference._uli_diffusion import check_force

    basis = inferer.force_basis
    try:
        h = inferer._frame_interval("the drift check")
        check_force(basis, "the drift check", "its lag passes read frames -4 .. 4 of every row")
    except (NotImplementedError, ValueError) as exc:
        return {"available": False, "reason": str(exc)}
    with inferer._structural_scope(basis):
        check = _uli_drift_check.drift_check(inferer.data, basis, np.asarray(inferer.force_coefficients_full,
                                                                             dtype=float),
                                             h, chunk_target_bytes=inferer._chunk_target_bytes)
    return {"available": True, "source": "computed", "field_method": field_method,
            **_uli_drift_check.summary(check)}
