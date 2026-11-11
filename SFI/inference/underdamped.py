# SFI/inference/underdamped.py
from __future__ import annotations

import logging
import warnings

import jax.numpy as jnp
import numpy as np

from SFI.inference.base import BaseLangevinInference
from SFI.integrate.api import integrate, integrate_rows, required_frames, shared_rows
from SFI.integrate.integrand import (
    ConstOperand,
    ExprOperand,
    Integrand,
    Term,
    TimeOperand,
)
from SFI.integrate.timeops import TimeOp, scale, stream, timeop, velocity
from SFI.statefunc import PSF, SF, Basis
from SFI.utils.maths import _floored_covariance, stable_pinv

from ._uli_model_free import ALPHA, IDENT_LEVEL, z_upper
from .result import InferenceResultSF
from .sparse import SparseScorer

logger = logging.getLogger(__name__)


def _contract_features(prog: Integrand, vecs, *, scale: float = 1.0) -> Integrand:
    """``prog`` with the feature axes of every term's output (after the particle axis) contracted, in order, with
    the constant vectors ``vecs``: a per-particle scalar program."""
    consts = list(prog._consts.values()) + [ConstOperand(jnp.asarray(v), alias=f"_contract{k}")
                                            for k, v in enumerate(vecs)]
    terms = []
    for t in prog._terms:
        ins, out = t.eq.split("->")
        if len(out) != len(vecs) + 1:
            raise ValueError(f"cannot contract {t.eq!r} with {len(vecs)} vectors")
        terms.append(Term(eq=",".join([ins] + list(out[1:])) + "->" + out[0],
                          ops=tuple(t.ops) + tuple(f"_contract{k}" for k in range(len(vecs))), scale=scale * t.scale))
    return Integrand(exprs=list(prog._exprs.values()), times=list(prog._times.values()), consts=consts, terms=terms)


# Positional defect M_x of the symmetric ULI position x̂ = (x_{t-1}+x_t+x_{t+1})/3:
# the â–x̂ noise cross-covariance, in units of D h, entering the moments as
# -2 M_x h <D̄A⁻¹ : ∂ₓb>.  Derived (Itô–Taylor two-point expansion), not fitted.
_ULI_POSITIONAL_DEFECT = 7.0 / 18.0


# ---------------------------------------------------------------------------- #
# ULI linear force-inference presets
# ---------------------------------------------------------------------------- #
# The default is 'model-free' (four-frame kinematics, per-frame diffusion in the
# Itô term; SFI.inference._uli_model_free), with 'constant-noise' as the option
# for constant noise (SFI.inference._uli_constant_noise).  The three-frame
# designs below (O(Δt) coefficient bias) stay available under 'legacy-' names;
# their (M_mode, G_mode, diffusion_method) surface can be overridden axis by axis.
# Of that surface the choice that matters is the diffusion estimator (``noisy``
# vs ``WeakNoise``), keyed on measurement noise; the kinematics/Gram settings are
# ``M_mode='symmetric'`` and ``G_mode='trapeze'`` (the ULI Gram is returned
# transposed: the better-conditioned of the two regressors).
_FORCE_LINEAR_PRESETS: dict[str, tuple[str, str, str]] = {
    # three-frame design for noisy data — flat across measurement noise in its band
    "legacy-robust": ("symmetric", "trapeze", "noisy"),
    # three-frame design for verified noise-free data (coarse-dt, low-noise)
    "legacy-clean":  ("symmetric", "trapeze", "WeakNoise"),
    # SFI v1.0 reproductions
    "legacy-clean-v1.0": ("early", "rectangle", "MSD"),
    "legacy-noisy-v1.0": ("symmetric", "rectangle", "noisy"),
}
_DEFAULT_FORCE_PRESET = "model-free"
# Retired names, accepted for one release with a FutureWarning: 'robust' and
# 'clean' are the three-frame designs under their old names; 'auto' (the old
# default) runs the default (with explicit modes it raises: name the legacy preset).
_RENAMED_FORCE_PRESETS = {"robust": "legacy-robust", "clean": "legacy-clean"}
# The object's constants a linear force fit and the entropy-production functional read.
_FIT_CONSTANTS = ("diffusion_average", "diffusion_inferred", "A", "A_inv", "sqrtA", "sqrtA_inv", "Lambda",
                  "Lambda_trace")


def _resolve_force_linear_preset(
    preset: str,
    *,
    M_mode: str | None = None,
    G_mode: str | None = None,
    diffusion_method: str | None = None,
    noise_detected: bool | None = None,
) -> tuple[tuple[str, str, str], str]:
    """Resolve a three-frame (legacy) ``preset`` to a concrete mode triple.

    Parameters
    ----------
    preset : {'legacy-robust', 'legacy-clean', 'legacy-clean-v1.0', 'legacy-noisy-v1.0', 'auto'}
        A key of ``_FORCE_LINEAR_PRESETS`` maps directly to its mode triple;
        the retired names ``'robust'`` and ``'clean'`` map to their
        ``'legacy-'`` presets.  ``'auto'`` (retired) selects
        ``'legacy-robust'`` (the ``noisy`` diffusion estimator) when
        measurement noise is present and ``'legacy-clean'`` (``WeakNoise``)
        otherwise.
    M_mode, G_mode, diffusion_method : str, optional
        Power-user overrides.  Any non-``None`` value replaces the preset's
        choice on that axis (so explicit callers are unaffected by the preset).
    noise_detected : bool, optional
        Measurement-noise indicator for ``preset='auto'`` (``Lambda_trace > 0``).
        ``True`` -> ``legacy-robust``/``noisy``; ``False`` ->
        ``legacy-clean``/``WeakNoise``.  ``None`` (indicator unavailable)
        falls back to ``legacy-robust``.

    Returns
    -------
    (M_mode, G_mode, diffusion_method) : tuple of str
        The resolved mode triple.
    resolved_preset : str
        The concrete base preset used (a key of ``_FORCE_LINEAR_PRESETS``).
    """
    preset = _RENAMED_FORCE_PRESETS.get(preset, preset)
    if preset == "auto":
        base = "legacy-clean" if noise_detected is False else "legacy-robust"
    elif preset in _FORCE_LINEAR_PRESETS:
        base = preset
    else:
        choices = ", ".join(repr(p) for p in ("model-free", "constant-noise", *_FORCE_LINEAR_PRESETS))
        raise ValueError(f"unknown preset {preset!r}; choose from {choices}")

    M0, G0, D0 = _FORCE_LINEAR_PRESETS[base]
    resolved = (
        M0 if M_mode is None else M_mode,
        G0 if G_mode is None else G_mode,
        D0 if diffusion_method is None else diffusion_method,
    )
    return resolved, base


class UnderdampedLangevinInference(BaseLangevinInference):
    r"""
    Stochastic Force Inference concrete class for underdamped systems (velocities unobserved).

    Core equations (Ito convention):
        dx/dt = v
        dv/dt = F(x, v) + sqrt(2 D(x, v)) dW_t

    Only x(t) is observed; v(t) is reconstructed from finite differences ("secant velocities").

    .. physics:: Underdamped Langevin SDE
       :label: underdamped-langevin-sde
       :category: Dynamical equations

       .. math::

          \frac{\mathrm{d}x}{\mathrm{d}t} = v, \qquad
          \frac{\mathrm{d}v}{\mathrm{d}t}
          = F(x,v) + \sqrt{2\,D(x,v)}\;\mathrm{d}W_t

       Only positions :math:`x(t)` are observed; velocities are
       reconstructed from finite differences.
    """

    # Measurement-noise treatment (see BaseLangevinInference._noise_consistency_issue): the new presets correct the
    # force for the localisation noise; the drift-corrected D-bar estimates it jointly.
    _NOISE_CORRECTED_FORCE_PRESETS = ("legacy-robust", "model-free", "constant-noise")
    _NOISE_CORRECTED_DIFFUSION = ("model-free", "noisy", "drift-corrected",
                                  "drift-corrected (preset='constant-noise')")
    _NOISE_CORRECTED_DIFFUSION_HINT = "compute_diffusion_constant() (the default 'model-free')"
    _NOISE_CORRECTED_FORCE_HINT = "the default preset 'model-free'"

    # ------------------------------ public API ------------------------------ #

    def infer_force_linear(
        self,
        basis: Basis,
        *,
        preset: str | None = None,
        M_mode: str | None = None,
        G_mode: str | None = None,
        diffusion_method: str | None = None,
        cross_particle: str = "all-pairs",
        gyroscopic: bool | None = None,
        stride: int | str = 1,
    ) -> None:
        r"""
        Infer F(x, v) as a linear combination of basis functions.

        The default design is ``'model-free'``.  ``'constant-noise'`` is the
        choice when the noise is one constant matrix per particle, above all
        under strong localisation noise.  The three-frame designs that
        preceded them stay available as ``'legacy-'`` presets, whose
        ``(M_mode, G_mode, diffusion_method)`` surface power users can
        override axis by axis.

        Parameters
        ----------
        preset : str, optional
            ``'model-free'``, ``'constant-noise'``, ``'legacy-robust'``,
            ``'legacy-clean'``, ``'legacy-clean-v1.0'`` or
            ``'legacy-noisy-v1.0'``.  ``None`` (the default) means
            ``'model-free'``; with explicit
            ``M_mode`` / ``G_mode`` / ``diffusion_method`` /
            ``cross_particle='same-particle'`` and no preset, the retired
            ``'auto'`` fill (see below) with a ``FutureWarning``.

            * ``'model-free'`` (default) — mid-interval kinematics on four
              frames, an Itô term built from an 8-frame per-frame diffusion
              estimate (no model of D), and a Gram matrix corrected for the
              localisation noise and the smoothing of the reconstructed
              velocity.  Exact at first order in the frame interval for any
              D(x, v) and exact in the localisation noise (uses the Λ of
              :meth:`compute_diffusion_constant`).  Interacting bases too
              (pairs, neighbour lists, grid stencils: any basis whose features
              depend on other particles): every correction runs over all
              particles (forward-mode derivatives along the stencil's
              increments, so noise shared between particles is included;
              neighbour sums of the localisation-noise corrections by random
              sign probes).  See ``SFI.inference._uli_model_free``.
              Coefficient covariance: the long-run sandwich of the fit's rows
              (selection and error analysis in its metric).  Each row needs 8
              consecutive frames.
            * ``'constant-noise'`` — for noise that is one constant matrix per
              particle, independent between particles: symmetric three-frame
              kinematics with a constant D̄ in the Itô term, D̄ and Λ estimated
              by the preset itself (lag-GLS pilot, then three drift-corrected
              passes on the lag moments of the second differences minus the
              fitted force).  Exact at first order in the frame interval and
              in the localisation noise when its assumption holds; lower
              variance than ``'model-free'`` then, by large factors under
              strong localisation noise.  Interacting bases too (pairs,
              neighbour lists, grid stencils), with the same D̄ and Λ on every
              particle: the Itô term keeps each particle's own block, the Gram
              and gyroscopic corrections sum over every neighbour (random sign
              probes).  Noise shared between particles needs ``'model-free'``.
              Coefficient covariance: the long-run sandwich of the fit's rows
              and of the plug-in D̄, Λ̂, floored at the inverse of the fit's
              Gram (the Fisher information of the clean continuous path,
              which localisation noise and finite Δt only lower; the lagged
              sums are noisy under strong localisation noise and can fall
              below it).  One data pass per design and for
              the lag moments (moment tensors; the alternation then runs on
              small arrays): about the cost of a ``'model-free'`` fit.  See
              ``SFI.inference._uli_constant_noise``.
            * ``'legacy-robust'`` — ``symmetric`` / ``trapeze`` / ``noisy``:
              the three-frame design for noisy data (the ``'robust'`` preset
              of SFI ≤ 2.0).  Flat across measurement noise within its band;
              O(Δt) coefficient bias.
            * ``'legacy-clean'`` — ``symmetric`` / ``trapeze`` / ``WeakNoise``:
              the three-frame design for verified noise-free data (the
              ``'clean'`` preset of SFI ≤ 2.0); fragile under measurement
              noise; O(Δt) coefficient bias.
            * ``'legacy-clean-v1.0'`` — ``early`` / ``rectangle`` / ``MSD``.
              Reproduces the published SFI v1.0 clean-data convention.
            * ``'legacy-noisy-v1.0'`` — ``symmetric`` / ``rectangle`` /
              ``noisy``.  Reproduces the SFI v1.0 noisy-data convention.

            Retired names, accepted with a ``FutureWarning`` and to be removed:
            ``'robust'`` and ``'clean'`` (now ``'legacy-robust'`` and
            ``'legacy-clean'``), and ``'auto'`` (the old default), which runs
            ``'model-free'``; ``'auto'`` with explicit ``M_mode`` /
            ``G_mode`` / ``diffusion_method`` / ``cross_particle`` raises a
            ``ValueError``: name the legacy preset the modes override.
        basis : Basis
            Rank-1 basis producing per-particle vectors.
            Must accept v=... keyword in evaluation.
        M_mode : str, optional
            Legacy presets only.  Override the preset's kinematics / moments
            convention: 'symmetric' | 'early' | 'anticipated'.  ``None`` uses
            the preset.
        G_mode : str, optional
            Legacy presets only.  Override the preset's Gram construction mode:
            'rectangle' | 'trapeze' | 'shift' | 'doubleshift' (each returned
            transposed).  ``None`` uses the preset.
        diffusion_method : str, optional
            Legacy presets only.  Override the preset's instantaneous diffusion
            estimator used in the ULI correction term: 'noisy' | 'WeakNoise' |
            'MSD'.  ``None`` uses the preset.
        cross_particle : {'all-pairs', 'same-particle'}, default 'all-pairs'
            Interacting bases only.  The ULI correction
            :math:`\langle D_t : A^{-1} \partial_v b \rangle` uses the
            instantaneous diffusion estimator on every pair of particles,
            :math:`\sum_j D_{t,ij} : A^{-1} \partial_{v_j} b_i` (``'all-pairs'``):
            exact when particles share noise (e.g. neighbouring cell centroids
            driven through common vertices) and consistent at :math:`O(\Delta t)`
            without.  Model-free (forward-mode derivatives along the
            increments).  ``'same-particle'`` keeps each particle's own block
            only (the pre-2.0.4 behaviour), valid for noise independent between
            particles; legacy presets only.
        gyroscopic : bool, optional
            ``preset='model-free'`` and ``'constant-noise'`` only, where it is
            on by default (``None``); ``False`` skips it.  The O(Δt) gyroscopic
            correction of the Gram matrix, needed when the force's velocity
            coupling has a rotating part (magnetic or Coriolis forces, odd
            friction, chiral active particles): without it a rotation rate Ω
            is estimated as Ω(1 − 2c_Ω γΔt), c_Ω = 103/120 (7/12 for
            'constant-noise').  Zero in expectation for isotropic D and a
            symmetric velocity Jacobian, identically zero for one particle in
            one dimension; costs one contraction quadratic in the number of
            features.  On interacting bases it runs over all particles with
            the constant D̄ (random probes).
        stride : int or 'auto', default 1
            ``preset='model-free'`` and ``'constant-noise'`` only.  Fit every
            ``stride``-th frame (frames 0, s, 2s, ...; masks, extras and the
            time axis follow).  Under strong localisation noise at fine
            sampling the noise dominates the kinematics: its share of a
            position second difference, :math:`\rho = 9\,\mathrm{tr}\,\Lambda /
            (2\,\mathrm{tr}\,\bar D\,\Delta t^3)`, falls as ``stride**-3``, so a
            coarser stride can be far more precise while the finite-Δt bias
            grows only with ``stride Δt`` (formally at second order; the
            scan extrapolates it at first order, the conservative choice).  ``'auto'`` fits strides 1, 2,
            4, ... (each with its long-run covariance) and keeps the one with
            the finest stride whose predicted force error (its variance plus
            the finite-Δt bias extrapolated from the neighbouring strides) is
            as small as the smallest, among those whose coefficients agree
            with every finer stride (a conservative χ² test at the 1 % level,
            Bonferroni); the scan stops at the first disagreement or a rise of
            the predicted error.  A stride whose noise-corrected Gram
            is not identified is skipped while the noise dominates there
            (:math:`\rho \ge 1`; it drowns the fine strides) and ends the
            scan otherwise.  Stride 1 is a candidate
            whenever its Gram is identified, so the choice is never predicted
            worse than fitting every frame; with no identified stride, the
            stride-1 fit is installed, with its warnings.  Under such noise,
            estimate the diffusion constant with
            ``compute_diffusion_constant(stride="auto")`` first (the
            model-free fit's metric; at stride 1 its sign is random once
            :math:`\rho \gtrsim \sqrt{n}`).  The scan is in
            ``metadata["force_stride_scan"]`` and the stride used in
            ``metadata["force_stride"]``; a selected stride > 1 is warned (why,
            and what it implies).  Costs about two to ten stride-1 fits.

        Notes
        -----
        The ULI stencils assume equal frame intervals.  On irregularly
        sampled data (a per-step ``dt`` or a ``t`` vector) this method warns
        and records ``metadata["dt_mismatch_rms"]``; fit such data with the
        parametric :meth:`infer_force`, which integrates each interval.
        """
        # Legacy alias: M_mode='auto' historically meant 'symmetric'.
        if M_mode == "auto":
            M_mode = "symmetric"
        modes = [k for k, v in (("M_mode", M_mode), ("G_mode", G_mode), ("diffusion_method", diffusion_method))
                 if v is not None] + (["cross_particle"] if cross_particle != "all-pairs" else [])
        if preset is None:
            if modes:
                warnings.warn(
                    f"{', '.join(modes)} without a preset: the modes belong to the legacy three-frame presets, "
                    "and the rest is filled as the retired preset='auto' did (by the sign of Lambda_trace).  "
                    "Name the preset ('legacy-robust' or 'legacy-clean'); without one this will raise an error.",
                    FutureWarning, stacklevel=2)
                preset = "auto"
            else:
                preset = _DEFAULT_FORCE_PRESET
        elif preset in _RENAMED_FORCE_PRESETS:
            warnings.warn(
                f"preset={preset!r} is renamed {_RENAMED_FORCE_PRESETS[preset]!r} (the three-frame design; the "
                "default is now 'model-free'); the old name will be removed.", FutureWarning, stacklevel=2)
            preset = _RENAMED_FORCE_PRESETS[preset]
        elif preset == "auto":
            if modes:
                raise ValueError(
                    f"preset='auto' is retired; with {', '.join(modes)} name the legacy three-frame preset the modes "
                    "override: 'legacy-robust', 'legacy-clean', 'legacy-clean-v1.0' or 'legacy-noisy-v1.0'")
            warnings.warn(
                "preset='auto' is retired and will be removed: it now runs the default 'model-free'.  Name the preset.",
                FutureWarning, stacklevel=2)
            preset = _DEFAULT_FORCE_PRESET
        self._check_uniform_sampling()
        # The constants this fit reads (A_inv, Lambda, ...): a later replacement of D-bar (method='drift-corrected')
        # must not change what a refit of the same estimator uses (the entropy-production jackknife's halves).
        self._force_fit_constants = {k: getattr(self, k) for k in _FIT_CONSTANTS if getattr(self, k, None) is not None}
        if preset in ("model-free", "constant-noise"):
            if modes:
                raise ValueError(f"preset={preset!r} has fixed kinematics, Gram and diffusion estimate: "
                                 f"{', '.join(modes)} apply to the legacy presets only")
            gyro = gyroscopic is None or bool(gyroscopic)
            if stride == "auto":
                return self._infer_force_auto_stride(basis, preset, gyroscopic=gyro)
            run = self._infer_force_model_free if preset == "model-free" else self._infer_force_constant_noise
            return run(basis, gyroscopic=gyro, stride=self._validate_stride(stride))
        if gyroscopic:
            raise ValueError("gyroscopic=True applies to preset='model-free' and 'constant-noise' only")
        if stride != 1:
            raise ValueError("stride applies to preset='model-free' and 'constant-noise' (the presets with long-run "
                             "error bars); for a legacy preset fit a subsampled collection, "
                             "coll.degrade(downsample=s)")

        # Resolve the mode triple from the preset.  The retired 'auto' fill picks
        # the diffusion estimator on the sign of Lambda_trace, which is set by the
        # required prior compute_diffusion_constant() call (the force inference
        # also needs its A_inv normalization).  If absent, it falls back to
        # 'legacy-robust'; the missing-diffusion error surfaces downstream.
        noise_detected: bool | None = None
        if preset == "auto" and diffusion_method is None:
            lam = getattr(self, "Lambda_trace", None)
            noise_detected = None if lam is None else (lam > 0)
        (M_mode, G_mode, diffusion_method), resolved_preset = _resolve_force_linear_preset(
            preset,
            M_mode=M_mode,
            G_mode=G_mode,
            diffusion_method=diffusion_method,
            noise_detected=noise_detected,
        )
        self.metadata["force_preset"] = resolved_preset
        if preset == "auto":
            logger.info(
                "Retired 'auto' fill -> %s (M_mode=%s, G_mode=%s, diffusion_method=%s; "
                "Lambda_trace sign: %s)",
                resolved_preset, M_mode, G_mode, diffusion_method,
                None if noise_detected is None else ("+" if noise_detected else "-"),
            )

        self._validate_basis(basis, expected_rank=1, label="force basis")
        if cross_particle not in ("all-pairs", "same-particle"):
            raise ValueError("cross_particle must be 'all-pairs' or 'same-particle'")

        # Refuse before touching any fit attribute (the previous fit stays intact).
        if hasattr(self, "force_G_full"):
            raise RuntimeError("Force has already been inferred on this object - create a new instance to re-infer.")
        self._reset_fit_state("force")  # e.g. after a parametric PSF fit

        self.force_basis = basis
        self.__force_cross_particle__ = cross_particle
        self.__force_M_mode__ = M_mode
        self.__force_G_mode__ = G_mode
        self.__force_diffusion_method__ = diffusion_method
        self.metadata["force_M_mode"] = M_mode
        self.metadata["force_G_mode"] = G_mode
        self.metadata["force_diffusion_method"] = diffusion_method

        # Structural arrays are exposed only for this evaluation and never
        # persisted on the dataset (see ``_structural_scope``).
        with self._structural_scope(self.force_basis):
            # Gram, moments and the velocity-gradient correction read different
            # frames; with missing frames they must still sum over the same
            # rows, or C = G^-1 M is biased by the ratio of row counts.
            with shared_rows(self._force_linear_frames()):
                # The Gram's row measure (particle-time) normalizes rates and model selection.
                self.force_G_full, self._force_row_measure = self._force_G_matrix(return_measure=True)
                self.force_moments = self._force_moments()

        self._check_gram_conditioning(self.force_G_full, label="force")
        # Solve and expose a scorer for further model selection.
        self.force_scorer = SparseScorer(M=self.force_moments, G=self.force_G_full)
        self._update_force_coefficients(self.force_scorer.total_C)
        self.metadata["force_method"] = "linear"

    def _check_path_resolution(self) -> None:
        r"""Warn when the sampling does not resolve how basis features change along the motion.

        Each feature's path attenuation :math:`\kappa_a` (:mod:`SFI.inference._uli_path_resolution`: the stencil's
        acceleration averages the force along the path, the basis is evaluated at one kinematic point) predicts a
        coefficient bias of :math:`|1 - \kappa_a|/\kappa_a\,|\hat C_a|`; the fit warns when that bias exceeds the
        coefficient's error bar at level ``ALPHA`` (two-sided, Bonferroni over the support's features that
        change along the motion), or when :math:`\kappa_a \le 0` (the feature is averaged out).  Run by
        :meth:`compute_force_error` on the current support (the four-frame stencil after ``preset='model-free'``, the
        three-frame one otherwise).  Records ``metadata["force_path_resolution"]``; a diagnostic, it never fails.
        """
        from SFI.inference import _uli_path_resolution

        design = "K4" if self.metadata.get("force_preset") == "model-free" else "3-frame"
        try:
            with self._structural_scope(self.force_basis):
                res = _uli_path_resolution.path_resolution(self._force_fit_data(), self.force_basis, self.A_inv,
                                                           design, chunk_target_bytes=self._chunk_target_bytes)
        except Exception as exc:                       # an unsupported basis or data layout: report, do not fail
            self.metadata["force_path_resolution"] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
            logger.debug("path-resolution check unavailable: %s", exc)
            return
        support = np.asarray(self.force_support, dtype=int).ravel()
        kappa = np.asarray(res["kappa"], dtype=float)[support]
        C = np.asarray(self.force_coefficients_full, dtype=float).ravel()[support]
        se = np.asarray(self.force_coefficients_stderr, dtype=float).ravel()
        # features constant or linear along the motion have kappa = 1 up to the accumulation's rounding
        moving = np.abs(kappa - 1.0) > 64.0 * np.finfo(np.asarray(self.force_G_full).dtype).eps
        with np.errstate(divide="ignore", invalid="ignore"):
            bias_z = np.where(kappa > 0, np.abs(1.0 - kappa) / kappa * np.abs(C) / se, np.inf)
        bias_z = np.where(moving, bias_z, 0.0)
        n_moving = int(moving.sum())
        z_crit = z_upper(ALPHA / (2.0 * max(n_moving, 1)))
        flagged = np.flatnonzero(moving & ((kappa <= 0) | (bias_z > z_crit)))
        all_labels = list(getattr(self.force_basis, "labels", None)
                          or [f"feature {a}" for a in range(np.asarray(self.force_coefficients_full).size)])
        labels = [all_labels[a] for a in support]
        self.metadata["force_path_resolution"] = {
            "available": True, "design": res["design"], "rows": res["rows"], "labels": labels,
            "kappa": kappa.tolist(), "bias_z": bias_z.tolist(), "z_critical": z_crit, "alpha": ALPHA,
            "unresolved": [labels[a] for a in flagged]}
        if flagged.size:
            worst = sorted(flagged, key=lambda a: -bias_z[a])[:6]
            items = ", ".join(f"{labels[a]} (kappa = {kappa[a]:.2f}"
                              + ("" if not np.isfinite(bias_z[a]) else f", predicted bias {bias_z[a]:.1f} error bars")
                              + ")" for a in worst)
            more = "" if flagged.size <= len(worst) else f" and {flagged.size - len(worst)} more"
            warnings.warn(
                "compute_force_error: the sampling does not resolve how these basis features change along the motion "
                f"between frames: {items}{more}.  The stencil's acceleration averages the force along the path while "
                "the basis is evaluated at one point, so these coefficients are predicted to be biased beyond their "
                "error bars (preset='model-free' attenuates them by about kappa; the three-frame presets can over- or "
                "undershoot).  Smooth the covariates behind them on a scale larger than the displacement over a "
                "few frames, or sample more finely.  Details: metadata['force_path_resolution'].",
                UserWarning, stacklevel=2)

    def _infer_force_model_free(self, basis: Basis, *, gyroscopic: bool, stride: int = 1, precomputed=None) -> None:
        """``infer_force_linear(preset="model-free")``; see :mod:`SFI.inference._uli_model_free`.  ``stride``: fit every
        ``stride``-th frame; ``precomputed``: the ``(G, M, measure, info, cov, ident)`` of that fit (from
        ``stride='auto'``)."""
        from SFI.inference import _uli_model_free

        self._validate_basis(basis, expected_rank=1, label="force basis")
        if not hasattr(self, "A_inv"):
            raise RuntimeError("A_inv not available. Compute diffusion first.")
        if hasattr(self, "force_G_full"):
            raise RuntimeError("Force has already been inferred on this object - create a new instance to re-infer.")
        if getattr(self, "Lambda", None) is None:
            self._estimate_lambda_trace()
        self._reset_fit_state("force")
        self.force_basis = basis
        # Downstream read-outs that rebuild kinematics (entropy production, residual diagnostics, held-out
        # scores) use the symmetric 3-frame kinematics of the 'legacy-robust' preset on these coefficients.
        self.__force_cross_particle__ = "all-pairs"
        self.__force_M_mode__ = "symmetric"
        self.__force_G_mode__ = "trapeze"
        self.__force_diffusion_method__ = "noisy"
        self.metadata["force_preset"] = "model-free"
        self.metadata["force_design"] = "mid-interval 4-frame kinematics, 8-frame per-frame diffusion"
        self.metadata["force_gyroscopic"] = bool(gyroscopic)
        self.metadata["force_noise_correction"] = "per-frame diffusion (model-free)"
        data = self._set_force_stride(stride)
        if precomputed is None:
            with self._structural_scope(basis):
                G_full, M_full, measure, info = _uli_model_free.fit(
                    data, basis, self.A_inv, self.Lambda, gyroscopic=gyroscopic,
                    chunk_target_bytes=self._chunk_target_bytes)
                cov, ident = _uli_model_free.longrun_covariance(
                    data, basis, self.A_inv, self.Lambda, info["state"], chunk_target_bytes=self._chunk_target_bytes)
        else:
            G_full, M_full, measure, info, cov, ident = precomputed
        self.force_G_full, self._force_row_measure, self.force_moments = G_full, measure, M_full
        # what the coefficients' influence rows need later (entropy production error bar)
        self._force_longrun_state = dict(preset="model-free", state=info["state"],
                                         A_inv=np.asarray(self.A_inv, dtype=float),
                                         Lam=np.asarray(self.Lambda, dtype=float))
        self.metadata["force_rows_model_free"] = {k: float(v) for k, v in info.items() if k.startswith("rows")}
        self._check_gram_conditioning(self.force_G_full, label="force")
        self._set_longrun_force_metric(cov, ident, coefficients=info["state"]["C"])
        self.metadata["force_method"] = "linear"

    def _infer_force_constant_noise(self, basis: Basis, *, gyroscopic: bool, stride: int = 1,
                                    precomputed=None) -> None:
        """``infer_force_linear(preset="constant-noise")``; see :mod:`SFI.inference._uli_constant_noise`.  ``stride``
        and ``precomputed`` as for :meth:`_infer_force_model_free`."""
        from SFI.inference import _uli_constant_noise

        self._validate_basis(basis, expected_rank=1, label="force basis")
        if hasattr(self, "force_G_full"):
            raise RuntimeError("Force has already been inferred on this object - create a new instance to re-infer.")
        h = self._frame_interval("preset='constant-noise'", self._strided_data(stride))
        from SFI.inference._uli_diffusion import check_force

        check_force(basis, "preset='constant-noise'", "its lag passes read frames -4 .. 4 of every row")
        self._reset_fit_state("force")
        self.force_basis = basis
        self.__force_cross_particle__ = "all-pairs"
        self.__force_M_mode__ = "symmetric"
        self.__force_G_mode__ = "trapeze"
        self.__force_diffusion_method__ = "noisy"
        self.metadata["force_preset"] = "constant-noise"
        self.metadata["force_design"] = ("3-frame kinematics, constant D-bar from the lag-GLS pilot and "
                                         "three drift-corrected passes")
        self.metadata["force_gyroscopic"] = bool(gyroscopic)
        self.metadata["force_noise_correction"] = "constant D-bar (drift-corrected lag GLS)"
        data = self._set_force_stride(stride)
        if precomputed is None:
            with self._structural_scope(basis):
                G_full, M_full, measure, info = _uli_constant_noise.fit(
                    data, basis, h, gyroscopic=gyroscopic, chunk_target_bytes=self._chunk_target_bytes)
                cov, ident = _uli_constant_noise.longrun_covariance(
                    data, basis, info["state"], chunk_target_bytes=self._chunk_target_bytes)
        else:
            G_full, M_full, measure, info, cov, ident = precomputed
        Dbar, Lam = jnp.asarray(info["Dbar"]), jnp.asarray(info["Lam"])
        self.metadata["force_constant_noise"] = {
            "Dbar": np.asarray(Dbar).tolist(), "Lambda": np.asarray(Lam).tolist(), "p_pilot": float(info["p_pilot"]),
            "Dbar_history": [float(np.trace(D)) / D.shape[0] for D, _ in info["history"]]}
        # The preset estimates D-bar and Lambda itself; without a prior compute_diffusion_constant() they become
        # the object's constant diffusion and noise (A = 2 D-bar normalises the read-outs).
        if not hasattr(self, "diffusion_average"):
            self._install_constant_diffusion(Dbar, Lam)
            self.metadata["diffusion_constant_method"] = "drift-corrected (preset='constant-noise')"
        self.force_G_full, self._force_row_measure, self.force_moments = G_full, measure, M_full
        self._force_longrun_state = dict(preset="constant-noise", state=info["state"])
        self._check_gram_conditioning(self.force_G_full, label="force")
        # floor: the clean-path Fisher information of the constant-noise model, its extensive Gram
        self._set_longrun_force_metric(cov, ident, coefficients=info["state"]["C"],
                                       information=np.asarray(self.force_G_full, dtype=float))
        self.metadata["force_method"] = "linear"

    @staticmethod
    def _validate_stride(stride) -> int:
        """A positive integer frame stride."""
        if isinstance(stride, (bool, np.bool_)) or not isinstance(stride, (int, np.integer)) or int(stride) < 1:
            raise ValueError(f"stride must be a positive integer or 'auto', got {stride!r}")
        return int(stride)

    def _strided_data(self, stride: int):
        """Every ``stride``-th frame of every dataset (frames 0, s, 2s, ...): masks, extras and the time axis follow
        (:meth:`~SFI.trajectory.TrajectoryCollection.degrade`); the dataset weights are kept."""
        if stride == 1:
            return self.data
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Very short trajectory")
            return self.data.degrade(downsample=int(stride), reweight="keep")

    def _warn_stride_selection(self, key: str, call: str, what: str, best: int, recs, *, consequences: str = "",
                               stacklevel: int = 4) -> None:
        """After a ``stride='auto'`` scan that selected a stride > 1: warn (:func:`SFI.inference._uli_stride.
        selection_warning`)."""
        from SFI.inference import _uli_stride

        if int(best) <= 1:
            return
        try:
            h = self._frame_interval("stride='auto'")
        except Exception:                                     # differing frame intervals
            h = None
        frames = [int(np.asarray(ds.X).shape[0]) for ds in self.data.datasets]
        msg = _uli_stride.selection_warning(
            call, what, recs, int(best), scan_key=f"{key}_stride_scan", frame_interval=h,
            frames=(sum(frames), sum(-(-f // int(best)) for f in frames)), consequences=consequences)
        warnings.warn(msg, stacklevel=stacklevel)

    def _set_force_stride(self, stride: int):
        """The data a stride-``stride`` force fit reads, recorded for the read-outs that re-read the fit's rows."""
        data = self._strided_data(stride)
        self._force_stride = int(stride)
        self._force_data = None if stride == 1 else data
        self.metadata["force_stride"] = int(stride)
        return data

    def _force_fit_data(self):
        """The collection the last linear force fit read (strided when ``stride > 1``)."""
        data = getattr(self, "_force_data", None)
        return self.data if data is None else data

    def _infer_force_auto_stride(self, basis: Basis, preset: str, *, gyroscopic: bool) -> None:
        r"""``infer_force_linear(..., stride='auto')``.

        Fits strides :math:`s = 1, 2, 4, \dots` (each with its long-run covariance :math:`\Sigma_s`, floored as the fit
        floors it) and predicts each one's force error :math:`v_s = \mathrm{tr}(\bar G\,\Sigma_s)`, with
        :math:`\bar G` the Gram per unit particle-time of the finest identified fit (projected on the positive
        cone).  Candidates (coefficients that agree with every finer candidate's), stops and the selection follow
        :mod:`SFI.inference._uli_stride`.

        A stride whose noise-corrected Gram is not identified is skipped when the noise dominates the kinematics at
        that stride, :math:`\rho_s = 9\,\mathrm{tr}\,\Lambda/(2\,\mathrm{tr}\,\bar D\,(s h)^3) \ge 1` (the scale of
        the noise-ratio diagnostic): :math:`\rho_s` falls as :math:`s^{-3}`, so coarsening identifies a Gram that the
        noise hides, while a Gram that too few rows hide only gets worse: it ends the scan otherwise.  With no
        candidate at all, the stride-1 fit is installed (with its warnings).  No stride is scanned on a diffusion
        constant that is not positive definite (it flips the sign of every Gram).  A selected stride > 1 is warned.
        """
        from SFI.inference import _uli_constant_noise, _uli_model_free, _uli_stride
        from SFI.utils.maths import _floored_covariance

        self._validate_basis(basis, expected_rank=1, label="force basis")
        if hasattr(self, "force_G_full"):
            raise RuntimeError("Force has already been inferred on this object - create a new instance to re-infer.")
        if preset == "model-free":
            if not hasattr(self, "A_inv"):
                raise RuntimeError("A_inv not available. Compute diffusion first.")
            if getattr(self, "Lambda", None) is None:
                self._estimate_lambda_trace()
            A_inv = np.asarray(self.A_inv, dtype=float)
            if not np.all(np.linalg.eigvalsh(0.5 * (A_inv + A_inv.T)) > 0.0):
                # the metric flips the sign of every Gram: no stride can be identified, so none is scanned
                warnings.warn(
                    "stride='auto': the diffusion constant is not positive definite, so the noise-corrected Gram "
                    "can be identified at no stride; every frame is fitted.  Estimate the constant at its own "
                    "stride first: compute_diffusion_constant(stride='auto').", stacklevel=3)
                self._infer_force_model_free(basis, gyroscopic=gyroscopic, stride=1)
                self.metadata["force_stride_scan"] = {"selected": 1, "alpha": ALPHA, "strides": [],
                                                      "skipped": "diffusion constant not positive definite"}
                return
        z_ident = z_upper(IDENT_LEVEL)                 # the fit's own identification test
        span = 7 if preset == "model-free" else 8      # frames t-3 .. t+4 (model-free), lags -4 .. 4: a row's span

        def step(stride, data):
            with self._structural_scope(basis), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if preset == "model-free":
                    G, M, meas, info = _uli_model_free.fit(
                        data, basis, self.A_inv, self.Lambda, gyroscopic=gyroscopic,
                        chunk_target_bytes=self._chunk_target_bytes)
                    cov, ident = _uli_model_free.longrun_covariance(
                        data, basis, self.A_inv, self.Lambda, info["state"],
                        chunk_target_bytes=self._chunk_target_bytes)
                    information = None
                    lam_tr, d_tr = (float(np.trace(np.atleast_2d(np.asarray(a, dtype=float))))
                                    for a in (self.Lambda, self.diffusion_average))
                else:
                    h = self._frame_interval("stride='auto'", data)
                    G, M, meas, info = _uli_constant_noise.fit(
                        data, basis, h, gyroscopic=gyroscopic, chunk_target_bytes=self._chunk_target_bytes)
                    cov, ident = _uli_constant_noise.longrun_covariance(
                        data, basis, info["state"], chunk_target_bytes=self._chunk_target_bytes)
                    information = np.asarray(G, dtype=float)
                    lam_tr, d_tr = (float(np.trace(np.atleast_2d(np.asarray(info[k], dtype=float))))
                                    for k in ("Lam", "Dbar"))         # the preset's own constants at this stride
            h = self._frame_interval("stride='auto'", data)
            C = np.asarray(info["state"]["C"], dtype=float)
            return dict(x=C, V=np.asarray(_floored_covariance(cov, information)[0], dtype=float),
                        Gs=np.asarray(G, dtype=float) / float(meas), identified=bool(ident["z"] >= z_ident),
                        rho=4.5 * lam_tr / (d_tr * h ** 3) if d_tr > 0 else float("inf"),
                        n=_uli_stride.series_rows(data, span, pairs=bool(info["state"].get("pairs", False))),
                        record=dict(coefficients=C.tolist(), identification_z=float(ident["z"])),
                        payload=(G, M, meas, info, cov, ident))

        # bias order 1 for both designs (as in SFI.diagnostics.finite_dt).  Both cancel the first-order term of the
        # expansion, but at the strides where the scan resolves the bias it grows at a local order between one and
        # two, and the second-order extrapolation from the coarser neighbour understates it; the first-order
        # estimate is the larger (conservative) one
        best, scan, payloads = _uli_stride.scan(step, self._strided_data, span=span, lag=span, order=1,
                                                alpha=ALPHA)
        run = self._infer_force_model_free if preset == "model-free" else self._infer_force_constant_noise
        run(basis, gyroscopic=gyroscopic, stride=best, precomputed=payloads[best])
        self.metadata["force_stride_scan"] = {"selected": int(best), "alpha": ALPHA, "strides": scan}
        self._warn_stride_selection(
            "force", "infer_force_linear(stride='auto')", "the force", best, scan,
            consequences="Its error bars and diagnostics read the same frames, and compute_entropy_production() "
                         "refuses a strided fit.")

    def _set_longrun_force_metric(self, cov, ident, *, coefficients, information=None) -> None:
        """Coefficient covariance from the long-run sandwich; selection and error analysis in its metric.

        The information matrix of the coefficients is ``F = Cov⁻¹`` (Godambe: ``Gᵀ S⁻¹ G``), not the
        Gram: ``force_fisher_full = F`` and the scorer is ``(M = F Ĉ, G = F)``, as for the parametric
        errors-in-variables fit.  PASTIS then scores the efficient restricted estimator and
        :meth:`compute_force_error` returns ``F_SS⁻¹`` on a support ``S`` (exact, float64); the Gram
        ``force_G`` and the moments keep their physical meaning (predicted error, information).  ``ident``
        is the identification statistic of the noise-corrected Gram (see
        :func:`SFI.inference._uli_model_free.longrun_covariance`).

        The estimated covariance is a small difference of large lagged sums under localisation noise: unbiased,
        but it can fall below what any estimator attains.  With ``information`` (the extensive Fisher
        information of the clean, continuously observed path under the fit's own model: the noise-corrected
        Gram for ``'constant-noise'``) it is floored at its inverse, the Cramér–Rao bound; otherwise (the
        ``'model-free'`` preset, whose state-dependent diffusion has no such bound at D̄) negative eigenvalues
        are set to zero, with a warning.  See :func:`SFI.utils.maths._floored_covariance`.
        """
        cov, F, report = _floored_covariance(cov, information)
        n_neg = report["n_negative"]
        if n_neg and not report["floored"]:
            warnings.warn(
                f"the long-run coefficient covariance has {n_neg} negative eigenvalue(s) (sampling noise of the "
                "lagged sums, typical of strong localisation noise); they are set to zero and the error bars "
                "along those directions are not reliable", stacklevel=3)
        self.metadata["force_covariance"] = "long-run sandwich"
        # the shared helper's report, as on the overdamped engine: floored (bool), n_raised (directions raised to
        # the floor), n_negative (negative eigenvalues: clipped to zero when not floored), n_uninformed
        self.metadata["force_covariance_floor"] = dict(report)
        self.metadata["force_gram_identification"] = dict(ident)
        z_crit = z_upper(IDENT_LEVEL)                  # one-sided identification test
        if not ident["z"] >= z_crit:
            warnings.warn(
                f"the noise-corrected Gram is not identified: along its least identified eigen-direction (eigenvalue "
                f"{ident['eigenvalue']:.3g}) it is {ident['z']:.2g} standard errors from zero (every direction is "
                f"tested, one-sided at the {100 * IDENT_LEVEL:g} % level: {z_crit:.2f} needed).  The "
                "localisation-noise corrections are as large as the Gram along that direction; error bars, PASTIS "
                "scores and the predicted MSE are not meaningful.  Reduce the basis, use less noisy data or, when the "
                "localisation noise dominates the kinematics, fit a coarser stride (stride='auto').", stacklevel=3)
        st = getattr(self, "_force_longrun_state", None)
        if isinstance(st, dict):
            st["fisher64"] = F                          # read by _update_force_coefficients (exact F_SS^-1)
        self.force_fisher_full = jnp.asarray(F)
        C = jnp.asarray(coefficients)
        self.force_scorer = SparseScorer(M=self.force_fisher_full @ C, G=self.force_fisher_full)
        self._update_force_coefficients(C)

    def infer_diffusion_linear(
        self,
        basis: Basis,
        *,
        M_mode: str | None = None,
        G_mode: str | None = None,
        method: str | None = None,
        stride: int | str = 1,
    ) -> None:
        """
        Fit D(x, v) as a linear combination of basis functions.

        Assumes uniform sampling (warns otherwise, see :meth:`infer_force_linear`).

        Parameters
        ----------
        basis : Basis
            Rank-2 (matrix-valued) basis, e.g. ``monomials_up_to(..., rank="symmetric_matrix")``.
        M_mode, G_mode : str, optional
            The legacy fit: local diffusion estimator ('noisy' | 'MSD' | 'WeakNoise') and Gram mode
            ('rectangle' default).  Giving either selects it (it does not combine with ``method``).
            ``M_mode='auto'`` is retired (``FutureWarning``): it runs 'noisy', as in 2.0.
        method : {None, 'model-free', 'drift-corrected', 'noisy', 'WeakNoise', 'MSD'}, default None
            A legacy stencil's name selects the legacy fit with that stencil (as ``M_mode=``), the names
            :meth:`compute_diffusion_constant` takes.
            ``None`` (no legacy mode given) or ``'model-free'`` — the default: the 8-frame
            per-frame diffusion of ``infer_force_linear(preset="model-free")`` (the same stencil),
            regressed at its 4-frame test point with the test point's localisation noise removed by
            Gaussian deconvolution (uses the Λ of :meth:`compute_diffusion_constant`).  Needs no force.
            Exact in the localisation noise and at first order in the frame interval for a constant D
            (free of the drift power that biases the 3-frame stencils); a state-dependent D keeps a small
            first-order term.  Rows need 8 consecutive frames.

            ``'drift-corrected'`` — opt-in, after a force fit: the same construction on second
            differences from which the fitted force is subtracted, with the test point's smoothing
            corrected in the Gram matrix.  Exact at first order in the frame interval for a diffusion
            field quadratic in (x, v), and exact in the localisation noise.  Needs a fitted force (any
            preset, or the parametric :meth:`infer_force`); lower variance than ``'model-free'`` under
            localisation noise, but follows the force's errors.

            Interacting systems (both designs): the force may be a free-space pair force; the diffusion
            basis may depend on each particle's own state and on its neighbours' positions, not on their
            velocities.  See ``SFI.inference._uli_diffusion``.
        stride : int or "auto", default 1
            ``method='model-free'`` and ``'drift-corrected'`` only.  Fit every ``stride``-th frame, as in
            :meth:`infer_force_linear` (the localisation noise Λ stays the every-frame estimate).  ``'auto'``
            scans strides 1, 2, 4, ... (each fit with its long-run covariance) and keeps the finest one whose
            predicted error, variance plus an extrapolated squared bias, is as small as the best
            (:func:`SFI.inference._uli_stride.scan`; first-order bias, as for a state-dependent D).  The scan
            is in ``metadata["diffusion_stride_scan"]``, the stride used in ``metadata["diffusion_stride"]``;
            a selected stride > 1 is warned.
        """
        legacy_stencils = ("noisy", "WeakNoise", "MSD")
        if method in legacy_stencils:                  # the legacy fit by its stencil's name, as in compute_diffusion_constant
            if M_mode is not None and M_mode != method:
                raise ValueError(f"method={method!r} names the legacy stencil; it conflicts with M_mode={M_mode!r}")
            M_mode, method = method, None
        legacy = M_mode is not None or G_mode is not None
        if method is None and not legacy:
            method = "model-free"
        if method is not None:
            if method not in ("model-free", "drift-corrected"):
                raise ValueError(f"unknown method {method!r}; choose None ('model-free'), 'drift-corrected', or a "
                                 "legacy stencil 'noisy', 'WeakNoise' or 'MSD'")
            if legacy:
                raise ValueError(f"method={method!r} has its own stencil and Gram: M_mode and G_mode do not "
                                 "apply (they select the legacy fit)")
            if isinstance(stride, str) and stride == "auto":
                return self._infer_diffusion_auto_stride(basis, method)
            return self._infer_diffusion_uli(basis, method, stride=self._validate_stride(stride))
        if not (isinstance(stride, int) and not isinstance(stride, bool) and stride == 1):
            raise ValueError("stride applies to method='model-free' and 'drift-corrected'; degrade the collection "
                             "(TrajectoryCollection.degrade(downsample=...)) for a legacy stencil")
        if M_mode == "auto":
            warnings.warn("M_mode='auto' is retired and will be removed: it runs the legacy 'noisy' stencil, as in "
                          "2.0.  Name the stencil (method='noisy').", FutureWarning, stacklevel=2)
        M_mode = "noisy" if M_mode in (None, "auto") else M_mode
        if M_mode not in legacy_stencils:              # refuse before touching any fit attribute
            raise ValueError(f"unknown M_mode {M_mode!r} for the legacy diffusion fit; choose 'noisy', 'WeakNoise' "
                             "or 'MSD' (method='model-free' / 'drift-corrected' are the default designs)")
        G_mode = "rectangle" if G_mode is None else G_mode
        self._check_uniform_sampling()

        # Refuse before touching any fit attribute (the previous fit stays intact).
        if hasattr(self, "diffusion_moments"):
            raise RuntimeError(
                "Diffusion has already been inferred on this object - create a new instance to re-infer."
            )
        self._reset_fit_state("diffusion")  # e.g. after a parametric infer_diffusion

        self.diffusion_basis = basis
        self.__diffusion_M_mode__ = M_mode
        self.__diffusion_G_mode__ = G_mode
        self.metadata["diffusion_M_mode"] = M_mode
        self.metadata["diffusion_G_mode"] = G_mode

        with self._structural_scope(self.diffusion_basis):
            # Gram and moments over one common row set (see infer_force_linear).
            frames = required_frames(self._diffusion_G_matrix(program_only=True),
                                     self._diffusion_moments(program_only=True))
            self._diffusion_row_frames = frames  # reused by compute_diffusion_error
            with shared_rows(frames):
                self.diffusion_G_full, self._diffusion_row_measure = self._diffusion_G_matrix(return_measure=True)
                self.diffusion_moments = self._diffusion_moments()

        self.diffusion_scorer = SparseScorer(M=self.diffusion_moments, G=self.diffusion_G_full)
        self._update_diffusion_coefficients(self.diffusion_scorer.total_C)
        self.metadata["diffusion_method"] = "linear"

    def _infer_diffusion_uli(self, basis: Basis, method: str, *, stride: int = 1, precomputed=None) -> None:
        """``infer_diffusion_linear(method="model-free" | "drift-corrected")`` on every ``stride``-th frame; see
        :mod:`SFI.inference._uli_diffusion`.  ``precomputed``: the ``(G, M, measure, info)`` of that fit."""
        from SFI.inference import _uli_diffusion

        self._check_diffusion_field_fit(basis, method)
        force = self._diffusion_field_force(method)
        if getattr(self, "Lambda", None) is None:
            self._estimate_lambda_trace()
        self._reset_fit_state("diffusion")
        data = self._strided_data(stride)
        self._diffusion_data = None if stride == 1 else data
        self.metadata["diffusion_stride"] = int(stride)
        self.diffusion_basis = basis
        self.__diffusion_M_mode__ = method
        self.__diffusion_G_mode__ = method
        self.metadata["diffusion_M_mode"] = method
        self.metadata["diffusion_G_mode"] = method
        self.metadata["diffusion_design"] = (
            "the model-free force design's 8-frame per-frame diffusion, 4-frame test point"
            if force is None else "8-frame drift-corrected per-frame diffusion, 4-frame test point")
        Lam = jnp.asarray(self.Lambda)
        if precomputed is None:
            with self._structural_scope(basis, *(() if force is None else (force,))):
                precomputed = _uli_diffusion.fit(data, basis, force, Lam, chunk_target_bytes=self._chunk_target_bytes)
        G, M, measure, info = precomputed
        self._dfield_state = dict(info["state"], force=force, Lam=Lam)
        self._diffusion_row_frames = info["state"]["frames"]
        self.metadata["diffusion_" + method.replace("-", "_")] = {
            "rows": float(info["rows"]), "passes": int(info["passes"]), "Dbar": np.asarray(info["Dbar"]).tolist()}
        self.diffusion_G_full, self._diffusion_row_measure = jnp.asarray(G), measure
        self.diffusion_moments = jnp.asarray(M)
        self.diffusion_scorer = SparseScorer(M=self.diffusion_moments, G=self.diffusion_G_full)
        self._update_diffusion_coefficients(self.diffusion_scorer.total_C)
        self.metadata["diffusion_method"] = "linear"

    def _infer_diffusion_auto_stride(self, basis: Basis, method: str) -> None:
        r"""``infer_diffusion_linear(..., stride='auto')``: each stride's field fit with its sandwich covariance
        :math:`G^{-1} S G^{-1}`, the predicted error in the metric of the Gram per row, the noise ratio from the
        installed constant (else the stencil's own mean); first-order bias (a state-dependent D keeps a first-order
        term).  Rules: :func:`SFI.inference._uli_stride.scan`."""
        from SFI.inference import _uli_diffusion, _uli_stride
        from SFI.utils.maths import _stable_pinv64

        self._check_diffusion_field_fit(basis, method)
        force = self._diffusion_field_force(method)
        if getattr(self, "Lambda", None) is None:
            self._estimate_lambda_trace()
        Lam = jnp.asarray(self.Lambda)
        lam_tr = float(np.trace(np.atleast_2d(np.asarray(Lam, dtype=float))))
        d_const = (float(np.trace(np.atleast_2d(np.asarray(self.diffusion_average, dtype=float))))
                   if getattr(self, "diffusion_average", None) is not None else None)
        pairs = getattr(basis, "pdepth", 0) >= 1
        span = 7                                              # rows of 8 consecutive frames

        def step(stride, data):
            with self._structural_scope(basis, *(() if force is None else (force,))), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                G, M, meas, info = _uli_diffusion.fit(data, basis, force, Lam,
                                                      chunk_target_bytes=self._chunk_target_bytes)
                G, M = np.asarray(G, dtype=float), np.asarray(M, dtype=float)
                C = np.linalg.lstsq(G, M, rcond=None)[0]
                S = np.asarray(_uli_diffusion.score_covariance(data, basis, force, Lam, info["state"], C,
                                                               chunk_target_bytes=self._chunk_target_bytes),
                               dtype=float)
            Gp = np.asarray(_stable_pinv64(G), dtype=float)
            d_ref = d_const if d_const is not None else float(np.trace(np.atleast_2d(info["Dbar"])))
            h = self._frame_interval("stride='auto'", data)
            return dict(x=C, V=Gp @ S @ Gp.T, Gs=G / float(meas),
                        rho=4.5 * lam_tr / (d_ref * h ** 3) if d_ref > 0 else float("inf"),
                        n=_uli_stride.series_rows(data, span, pairs=pairs), record=dict(coefficients=C.tolist()),
                        payload=(G, M, meas, info))

        best, scan, payloads = _uli_stride.scan(step, self._strided_data, span=span, lag=span, order=1,
                                                alpha=ALPHA)
        self._infer_diffusion_uli(basis, method, stride=best, precomputed=payloads[best])
        self.metadata["diffusion_stride_scan"] = {"selected": int(best), "alpha": ALPHA, "strides": scan}
        self._warn_stride_selection("diffusion", "infer_diffusion_linear(stride='auto')", "the diffusion field",
                                    best, scan, consequences="Its error bars read the same frames.")

    def _check_diffusion_field_fit(self, basis: Basis, method: str) -> None:
        """The checks of a model-free / drift-corrected diffusion field fit, before any fit attribute changes."""
        self._check_uniform_sampling()
        self._validate_basis(basis, expected_rank=2, label="diffusion basis")
        if hasattr(self, "diffusion_moments"):
            raise RuntimeError(
                "Diffusion has already been inferred on this object - create a new instance to re-infer."
            )
        self._diffusion_field_force(method)
        if getattr(basis, "pdepth", 0) >= 1 and basis.needs_v:
            raise NotImplementedError(
                f"method={method!r} on a pair diffusion basis that depends on velocities: a feature of a "
                "neighbour's velocity needs the neighbour's test point deconvolved and an extra O(dt) term (not "
                "implemented).  Use features of each particle's own state and of its neighbours' positions, or "
                "the legacy fit (M_mode='noisy').")

    def _diffusion_field_force(self, method: str):
        """The fitted force a drift-corrected field subtracts (None for the model-free field)."""
        from SFI.inference import _uli_diffusion

        if method != "drift-corrected":
            return None
        force = getattr(self, "force_inferred", None)
        if force is None or not hasattr(force, "pdepth"):
            raise RuntimeError("method='drift-corrected' subtracts the fitted force: run infer_force_linear() "
                               "(any preset) or infer_force() first")
        _uli_diffusion.check_force(force)
        return force

    def _diffusion_fit_data(self):
        """The collection the last linear diffusion-field fit read (strided when ``stride > 1``)."""
        data = getattr(self, "_diffusion_data", None)
        return self.data if data is None else data

    def _diffusion_score_covariance(self, coefficients=None) -> np.ndarray:
        """Long-run covariance of the diffusion-fit scores; the fit's own rows (Gram rows included) for
        ``method="model-free"`` / ``"drift-corrected"``, else see the base class."""
        if getattr(self, "__diffusion_M_mode__", None) not in ("model-free", "drift-corrected"):
            return super()._diffusion_score_covariance(coefficients)
        from SFI.inference import _uli_diffusion

        st = self._dfield_state
        if coefficients is None:
            coefficients = self.diffusion_coefficients_full
        with self._structural_scope(self.diffusion_basis, *(() if st["force"] is None else (st["force"],))):
            return _uli_diffusion.score_covariance(self._diffusion_fit_data(), self.diffusion_basis, st["force"],
                                                   st["Lam"], st,
                                                   np.asarray(coefficients, dtype=float),
                                                   chunk_target_bytes=self._chunk_target_bytes)

    def _frame_interval(self, label: str, data=None) -> float:
        """The one frame interval h of designs that take a single h (``preset='constant-noise'``, the drift-corrected
        D-bar and its check): each dataset's mean step, read as the runtime streams read it (``t`` before ``dt``, so
        datasets given by a time vector work), equal across datasets within the rounding of the stored times.
        Non-uniform steps within a dataset are flagged by :meth:`_check_uniform_sampling`."""
        from SFI.inference.parametric_core.solve import _dt_steps

        means = []
        for ds in (self.data if data is None else data).datasets:
            steps = np.asarray(_dt_steps(ds), dtype=np.float64)
            if steps.size:
                means.append(float(steps.mean()))
        if not means:
            raise ValueError(f"{label}: no dataset has two frames")
        h = means[0]
        if any(abs(m - h) > 1e-9 * abs(h) for m in means):
            raise NotImplementedError(f"{label}: one frame interval for all datasets (found {min(means):.6g} to "
                                      f"{max(means):.6g})")
        return h

    def _check_uniform_sampling(self) -> None:
        """Warn, once per object, when the frame intervals are not uniform.

        The ULI kinematics, Gram and diffusion stencils assume equal adjacent
        intervals.  At a frame whose intervals differ by the relative mismatch
        ε = (Δt − Δt⁻)/Δt, the reconstructed acceleration picks up ε·v/Δt and
        the velocity a relative error −ε/2, so the force error grows as the
        sampling gets finer.  Each dataset is checked on its own (datasets with
        different but uniform intervals are fine).  Differences within the
        rounding of the stored times (8 ulp of the largest timestamp in its
        dtype, or of the largest interval for a per-step ``dt``) count as
        equal.  Records the RMS of ε over the mismatched frames as
        ``metadata["dt_mismatch_rms"]`` (0.0 when uniform).
        """
        if "dt_mismatch_rms" in self.metadata:
            return
        from SFI.inference.parametric_core.solve import _dt_steps

        def ulp(a):
            a = np.asarray(a)
            return np.finfo(a.dtype).eps * np.max(np.abs(a)) if np.issubdtype(a.dtype, np.floating) else 0.0

        eps, n_frames = [], 0
        for ds in self.data.datasets:
            steps = np.asarray(_dt_steps(ds), dtype=np.float64)
            if steps.size < 2:
                continue
            stored = ulp(ds.t) if ds.t is not None else ulp(ds.dt)
            diff = np.diff(steps)
            off = np.abs(diff) > 8.0 * max(stored, ulp(steps))
            eps.append(diff[off] / steps[1:][off])
            n_frames += diff.size
        eps = np.concatenate(eps) if eps else np.zeros(0)
        rms = float(np.sqrt(np.mean(eps**2))) if eps.size else 0.0
        self.metadata["dt_mismatch_rms"] = rms
        if eps.size:
            warnings.warn(
                f"frame intervals are not uniform: adjacent intervals differ at {eps.size} of {n_frames} "
                f"frames (relative mismatch RMS {rms:.2g}).  The linear underdamped estimators assume a "
                "uniform interval: a relative mismatch eps adds eps*v/dt to the reconstructed "
                "acceleration, which biases the force and diffusion estimates, more so at fine sampling.  "
                "Fit irregularly sampled data with the parametric infer_force / infer_diffusion.",
                stacklevel=3,
            )

    def _estimate_lambda_trace(self) -> float:
        """Estimate the localization (measurement) noise Λ and cache its trace.

        Sets ``self.Lambda`` (the ULI 'Lambda' instantaneous estimator,
        time-averaged) and ``self.Lambda_trace = tr(Λ)`` and returns the trace.
        ``Lambda_trace > 0`` indicates measurement noise dominates the
        velocity-increment autocorrelation; ``< 0`` indicates force persistence
        dominates (clean dynamics).  Shared by :meth:`compute_diffusion_constant`
        and the retired ``preset='auto'`` fill in :meth:`infer_force_linear`.
        """
        L_op = self.get_diffusion_timeop("Lambda")
        L_prog = Integrand(times=[L_op], terms=[Term(eq="imn->imn", ops=(L_op.alias,))])
        # Diffusion/noise are per-point quantities: combine per-point, not dt-weighted.
        self.Lambda = integrate(
            self.data, L_prog, reduce="mean", weight_by_dt=False,
            chunk_target_bytes=self._chunk_target_bytes,
        )
        self.Lambda_trace = float(jnp.trace(self.Lambda))
        logger.info("Measurement noise trace: %s", self.Lambda_trace)
        return self.Lambda_trace

    def compute_diffusion_constant(self, method: str | None = None, stride: int | str = 1) -> None:
        """
        Underdamped constant diffusion inference (ULI estimators).

          1) Estimate measurement noise Λ with method "Lambda".
          2) Average the chosen per-frame estimator to obtain D̄.
          3) Set A = 2 D̄ and derive A_inv, sqrtA, sqrtA_inv.

        ``method=None`` or ``"model-free"`` (the default): the
        mean of the 8-frame per-frame diffusion of
        ``infer_force_linear(preset="model-free")`` (the same stencil).  Exact
        in the localisation noise and at first order in Δt, free of the drift
        power ``|F|²`` that biases the 3-frame stencils (the ``noisy`` stencil
        reads D̄ several times too high on strongly nonlinear systems at
        coarse sampling); its leading bias is of order (λΔt)² and its
        variance is larger than that of ``noisy`` under localisation
        noise.  Rows need 8
        consecutive frames.  The legacy 3-frame stencils stay available by
        name: ``"noisy"`` (noise-corrected), ``"WeakNoise"``, ``"MSD"``.  The
        retired ``"auto"`` (``"noisy"`` when Tr Λ > 0, else ``"WeakNoise"``)
        runs the default with a ``FutureWarning``.

        ``method="drift-corrected"`` (experimental; after a linear force fit,
        noise independent between particles) replaces D̄ and Λ by one drift-corrected
        pass: the lag moments S_m = <r_t r_{t+m}ᵀ> (lags 0 .. 6) of the
        second differences minus the fitted force, r = Δ - Δt² F̂, combined
        with the minimum-variance weights exact for D, Λ and a constant
        misfit (the noise of the force's reconstructed argument included).
        Free of the drift's bias of the stencil estimators (it grows with
        Δt|∂_v F|; ``noisy`` and ``MSD`` carry more of it than
        ``WeakNoise``), which matters for the
        residual diagnostics, the entropy production and simulations.  The
        force fit is not redone: its coefficients and error bars keep the
        constant they were computed with (refit to carry a changed Λ into
        the noise corrections).  When it replaces the default constant it
        also tests it: their difference, its long-run standard error (joint
        influence rows of both estimators on the same data) and a χ² test
        in ``metadata["diffusion_constant_drift_corrected"]["check"]``, with
        a warning when significant at the 1 % level (the default's
        second-order drift remainder is then resolved by the data, and a
        diffusion field fitted with the default method carries it too).
        :meth:`diagnose` reports the same check.

        ``stride`` (an integer, or ``"auto"``; the stencil methods): estimate the
        constant on every ``stride``-th frame (frames 0, s, 2s, ...; Λ is
        still estimated on every frame).  The stencils cancel the
        localisation noise in the mean but not in the variance: when the
        noise dominates the kinematics (ρ = 9 tr Λ / (2 tr D̄ Δt³) ≫ 1) the
        constant's relative error is about ρ/√n over n rows, and its sign is
        random once ρ ≳ √n, while ρ falls as ``stride**-3``.  ``"auto"`` scans
        strides 1, 2, 4, ... (each constant with the long-run covariance of
        its rows) and keeps the finest stride whose predicted error (the
        expected squared Frobenius error) is as small as the best one's,
        among the strides whose constant agrees with every finer stride's
        (see :mod:`SFI.inference._uli_stride`); on clean data it keeps every
        frame.  The scan is in ``metadata["diffusion_constant_stride_scan"]``
        and the stride used in ``metadata["diffusion_constant_stride"]``; a
        selected stride > 1 is warned (why, and what it implies).

        Assumes uniform sampling (warns otherwise, see :meth:`infer_force_linear`).
        """
        auto = isinstance(stride, str) and stride == "auto"
        if not auto:
            stride = self._validate_stride(stride)
        if method == "drift-corrected":
            if auto or stride != 1:
                raise ValueError("stride applies to the stencil estimators; method='drift-corrected' reads every "
                                 "frame (it subtracts the fitted force)")
            return self._diffusion_constant_drift_corrected()
        if method == "auto":
            warnings.warn(
                "compute_diffusion_constant(method='auto') is retired: it now runs the default 'model-free' "
                "estimator (the mean of the model-free force design's 8-frame per-frame diffusion).  The former "
                "choice ('noisy' when Tr Lambda > 0, else 'WeakNoise') is available by name.",
                FutureWarning, stacklevel=2)
            method = None
        method = "model-free" if method is None else method
        if method not in ("model-free", "noisy", "WeakNoise", "MSD"):
            raise ValueError(f"unknown method {method!r}; choose None ('model-free'), 'noisy', 'WeakNoise', 'MSD' "
                             "or 'drift-corrected'")
        if hasattr(self, "diffusion_average"):
            raise RuntimeError("Diffusion already computed; create a new inference object to recompute.")
        self._check_uniform_sampling()

        # 1) measurement noise Λ (per frame: estimated on every frame)
        self._estimate_lambda_trace()
        if auto:
            stride = self._diffusion_auto_stride(method)
        data = self._strided_data(stride)

        # 2) time-average the per-frame diffusion (per point: each row counts equally).  Nothing that marks the
        # constant as computed is set before the average exists: a failure leaves the object reusable.
        D_op = self.get_diffusion_timeop(method)
        D_prog = Integrand(times=[D_op], terms=[Term(eq="imn->imn", ops=(D_op.alias,))])
        try:
            D_avg, n_rows = integrate(
                data, D_prog, reduce="mean", weight_by_dt=False, return_measure=True,
                chunk_target_bytes=self._chunk_target_bytes,
            )
        except ValueError as exc:                       # no complete row anywhere
            n_rows, cause = 0.0, exc
        else:
            cause = None
        if not float(n_rows) > 0.0:
            span = "8 consecutive frames" if method == "model-free" else "a complete stencil"
            raise ValueError(f"compute_diffusion_constant(method={method!r}): no rows with {span}; use shorter "
                             "stencils (method='noisy') on very short tracks") from cause
        self.diffusion_average = D_avg
        self.metadata["diffusion_constant_method"] = method
        self.metadata["diffusion_constant_stride"] = int(stride)
        D = np.asarray(self.diffusion_average, dtype=float)
        eig = np.linalg.eigvalsh(0.5 * (D + D.T))
        if not np.all(eig > 0.0):
            # the stencils cancel the localisation noise in the mean, not in the variance: at fine sampling its
            # share of a second difference grows as dt^-3, and the estimate's sign becomes random
            hint = (f"even at the selected stride {stride} (metadata['diffusion_constant_stride_scan'])" if auto
                    else "use compute_diffusion_constant(stride='auto')")
            warnings.warn(
                f"compute_diffusion_constant(method={method!r}): the estimate is not positive definite (eigenvalues "
                f"{np.array2string(eig, precision=3)}, Tr Lambda = {self.Lambda_trace:.3g}).  The localisation "
                "noise dominates the stencil at this sampling; the force fits' metric and their identification "
                f"tests need a positive definite constant: {hint}.", stacklevel=2)
        # 3) the constant and its normalization matrices (a fitted diffusion field is kept)
        self._install_constant_diffusion(self.diffusion_average)

    def _diffusion_auto_stride(self, method: str) -> int:
        r"""``compute_diffusion_constant(..., stride='auto')``: the frame stride of the constant (returned; the scan in
        ``metadata["diffusion_constant_stride_scan"]``).

        Every stride :math:`s = 1, 2, 4, \dots` gives the stencil's constant :math:`\hat D_s` and the long-run
        covariance :math:`V_s` of its entries (:func:`SFI.inference._uli_model_free.constant_longrun`).  The predicted
        error is the expected squared Frobenius error, :math:`v_s = \sum_{ij} \mathrm{Var}(\hat D_{s,ij})`: one
        metric for every stride, D being a property of the process.  A stride is identified when every eigen-direction
        of :math:`\hat D_s` is significantly positive (:func:`SFI.inference._uli_model_free.constant_identification`,
        one-sided at 2.5 %).  The noise ratio takes its :math:`\bar D` from the best-identified stride so far, tested
        as the best of the :math:`K` strides of the ladder (one-sided at 2.5 % / :math:`K`; none yet: noise-dominated):
        a chance identification among noise-dominated strides would set a scale that is orders of magnitude off.
        Candidates, stops and the selection follow :mod:`SFI.inference._uli_stride`.  Under strong noise :math:`v_s`
        falls about as :math:`s^{-5}` (the noise's share of the stencil as :math:`s^{-6}`, the rows as :math:`s^{-1}`)
        until the noise stops dominating, so the scan settles where the noise ratio is of order one; on clean data
        stride 1 is kept.  A selected stride > 1 is warned.
        """
        from SFI.inference import _uli_model_free, _uli_stride
        from SFI.trajectory.dataset import TrajectoryDataset

        D_op = self.get_diffusion_timeop(method)
        lo, hi = TrajectoryDataset._required_offsets(set(D_op.requires))
        span = int(hi - lo)
        lam_tr = float(np.trace(np.atleast_2d(np.asarray(self.Lambda, dtype=float))))
        d = int(np.asarray(self.data.datasets[0].X).shape[-1])
        iu = np.triu_indices(d)
        W = np.diag(np.where(iu[0] == iu[1], 1.0, 2.0))      # Frobenius: an off-diagonal entry counts twice
        z_ident = z_upper(IDENT_LEVEL)                        # the fits' identification test
        # the noise scale: the best-identified constant so far, tested as the best of the ladder's strides
        n_ladder = _uli_stride.ladder_length(self.data, span, span)
        z_ref = z_upper(IDENT_LEVEL / n_ladder)
        ref = {"z": -np.inf, "trD": None, "stride": None}

        def step(stride, data):
            res = _uli_model_free.constant_longrun(data, D_op, chunk_target_bytes=self._chunk_target_bytes)
            D, V = res["D"], res["cov"]
            ident = _uli_model_free.constant_identification(D, V)
            identified = bool(ident["z"] >= z_ident)
            if ident["z"] >= z_ref and ident["z"] > ref["z"]:
                ref.update(z=float(ident["z"]), trD=float(np.trace(D)), stride=int(stride))
            try:
                h = self._frame_interval("stride='auto'", data)
                # no reference yet: the noise hides D (noise-dominated)
                rho = float("inf") if ref["trD"] is None else 4.5 * lam_tr / (ref["trD"] * h ** 3)
            except Exception:                                 # differing frame intervals
                rho = None
            return dict(x=D[iu], V=V, rho=rho, identified=identified,
                        n=_uli_stride.series_rows(data, span, pairs=False),
                        record=dict(D=D.tolist(), identification_z=float(ident["z"]),
                                    noise_reference_stride=ref["stride"]), payload=None)

        # bias order: the model-free stencil is exact at first order in h, the legacy ones are not
        best, scan, _ = _uli_stride.scan(step, self._strided_data, span=span, lag=span,
                                         order=2 if method == "model-free" else 1, alpha=ALPHA,
                                         metric=W)
        self.metadata["diffusion_constant_stride_scan"] = {"selected": int(best), "alpha": ALPHA,
                                                           "noise_reference_z": z_ref, "strides": scan}
        self._warn_stride_selection(
            "diffusion_constant", "compute_diffusion_constant(stride='auto')", "the diffusion constant", best, scan,
            consequences="The localisation noise Lambda is estimated on every frame; the drift check of "
                         "SFI.diagnostics.assess is not available for a strided constant.")
        return best

    def _diffusion_constant_drift_corrected(self) -> None:
        """``compute_diffusion_constant(method="drift-corrected")``; see
        :func:`SFI.inference._uli_constant_noise.drift_corrected_constant`."""
        from SFI.inference import _uli_constant_noise

        if self.metadata.get("force_method") != "linear" or not hasattr(self, "force_coefficients_full"):
            raise RuntimeError("method='drift-corrected' subtracts the fitted force: call infer_force_linear() first")
        basis = self.force_basis
        h = self._frame_interval("method='drift-corrected'")
        from SFI.inference._uli_diffusion import check_force

        check_force(basis, "compute_diffusion_constant(method='drift-corrected')",
                    "its lag passes read frames -4 .. 4 of every row")
        self._check_uniform_sampling()
        replaces_default = (hasattr(self, "diffusion_average")      # the check compares the default on every frame
                            and self.metadata.get("diffusion_constant_method") == "model-free"
                            and self.metadata.get("diffusion_constant_stride", 1) == 1)
        C, check = np.asarray(self.force_coefficients_full, dtype=float), None
        with self._structural_scope(basis):
            if replaces_default:           # the same pass, plus the default's rows: the drift check
                from SFI.inference import _uli_drift_check

                check = _uli_drift_check.drift_check(self.data, basis, C, h, chunk_target_bytes=self._chunk_target_bytes)
                Dbar, Lam, p = check["Dbar_drift_corrected"], check["Lambda"], check["noise_fraction"]
            else:
                Dbar, Lam, p = _uli_constant_noise.drift_corrected_constant(
                    self.data, basis, C, h, chunk_target_bytes=self._chunk_target_bytes)
        if not np.all(np.linalg.eigvalsh(Dbar) > 0.0):
            raise ValueError(f"method='drift-corrected': D-bar is not positive definite ({np.linalg.eigvalsh(Dbar)}); "
                             "the residuals of this fit do not resolve the noise")
        previous = None
        if hasattr(self, "diffusion_average"):
            previous = {"method": self.metadata.get("diffusion_constant_method"),
                        "Dbar": np.asarray(self.diffusion_average).tolist(),
                        "Lambda": None if getattr(self, "Lambda", None) is None else np.asarray(self.Lambda).tolist()}
        self.metadata["diffusion_constant_method"] = "drift-corrected"
        summary = None
        if check is not None:
            from SFI.inference import _uli_drift_check

            summary = _uli_drift_check.summary(check)
        self.metadata["diffusion_constant_drift_corrected"] = {"noise_fraction": float(p), "previous": previous,
                                                               "check": summary}
        if summary is not None and summary["pvalue"] < ALPHA:
            warnings.warn(
                f"the default constant diffusion differed from the drift-corrected one by "
                f"{100 * summary['rel_difference']:+.1f} % (z = {summary['z']:+.1f}, p = {summary['pvalue']:.1g}): "
                "the default stencil's second-order drift remainder is resolved by these data.  The drift-corrected "
                "D-bar replaces it; a diffusion field fitted with the default method carries the same offset - use "
                "infer_diffusion_linear(method='drift-corrected') (metadata['diffusion_constant_drift_corrected']"
                "['check'])", stacklevel=3)
        self._install_constant_diffusion(Dbar, Lam)     # replaces the constant; a fitted diffusion field is kept

    def compute_entropy_production(
        self, *, support: str = "current", coefficients=None, jackknife: bool = False
    ) -> dict:
        r"""Estimate the entropy production of the observed dynamics.

        Plug-in Stratonovich log path-probability ratio of the fitted
        acceleration field, split into its time-reversal even/odd parts in
        the (unobserved, reconstructed) velocity — :math:`x` even,
        :math:`v` odd, :math:`\hat F^{\pm}(x,v) = \tfrac12[\hat F(x,v) \pm
        \hat F(x,-v)]`:

        .. physics:: Entropy production estimator (underdamped, linear basis)
           :label: entropy-production-inference-underdamped
           :category: Observable

           .. math::

              \Delta\hat S
              \;=\; \sum_t \bigl(\mathrm{d}\hat v_t \circ
                    - \hat F^{+}\,\mathrm{d}t\bigr)^\top
                    \bar D^{-1}\, \hat F^{-}
              \;=\; 2\,C^\top \varphi^{-} \;-\; 2\,C^\top G^{+-} C ,

           .. math::

              \varphi^{-}_a = \sum_t \mathrm{d}t\;
                 \hat a_t \cdot A^{-1} b^{-}_a(\hat x_t, \hat v_t),
              \qquad
              G^{+-}_{ab} = \sum_t \mathrm{d}t\;
                 b^{+}_a \cdot A^{-1} b^{-}_b ,
              \qquad A = 2\bar D,

           with :math:`b^{\pm}(x,v) = \tfrac12[b(x,v) \pm b(x,-v)]`, the ULI
           symmetric kinematics :math:`(\hat x, \hat v, \hat a)`, and
           :math:`C` the coefficients.  In a steady state the
           expectation equals the entropy production rate whenever
           :math:`\nabla_v \cdot F^{+} = 0` (standard mechanical even
           forces).

           **Finite** :math:`\Delta t`.  The moment objects carry
           :math:`O(h)` kinematic biases (:math:`h = \Delta t`), removed by
           the counterterm :math:`\Delta S_{\Delta t} = C^\top K C + l^\top
           C` of :meth:`_entropy_dt_programs`, valid for any :math:`C`.  The
           coefficients are the force fit's, with its own finite-:math:`\Delta
           t` and noise properties; their first-order kinematic bias is
           *reported* as ``Sdot_dt_bias`` (see Notes).  The fluctuation scale
           is set by the odd
           quadratic
           :math:`Q^{-} = 2\,C^\top G^{--} C
           \approx \int \hat F^{-}\!\cdot \bar D^{-1} \hat F^{-}\,\mathrm{d}t`
           — the log ratio's two large contributions fluctuate even where
           their means cancel:

           .. math::

              \delta \Delta S = \max\Bigl[
              \sqrt{2\,Q^{-} + (2 N^{-}_{\rm eff})^2},\;
              \delta\Delta S_{\mathrm{block}}\Bigr],
              \qquad
              \dot S_{\mathrm{bias}} = \frac{2 N^{-}_{\rm eff}}{\tau_N},
              \qquad
              N^{-}_{\rm eff} = \operatorname{tr}(G^{--}\,\mathrm{Cov}\,\hat C),

           where :math:`\mathrm{Cov}\,\hat C` is the fit's coefficient
           covariance (the long-run sandwich after ``'model-free'`` and
           ``'constant-noise'``, the inverse Gram otherwise) and
           :math:`\delta\Delta S_{\mathrm{block}}` is an empirical
           block variance (16 blocks in time) of the per-frame terms
           :math:`w_t = r_t + g^\top u_t`: the plug-in's frame contributions
           :math:`r_t`, which carry the slowly-correlated fluctuations of the
           :math:`F^{+}\!\cdot\bar D^{-1} F^{-}` current term, plus the fitted
           coefficients' own fluctuation to first order (delta method), the
           gradient :math:`g = \partial\Delta\hat S/\partial C` times the
           fit's influence rows :math:`u_t` (whose sum over frames is the
           linearised :math:`\hat C - C`: the rows of the long-run sandwich
           after ``'model-free'`` and ``'constant-noise'``, :math:`G^{-1}(m_t -
           G_t\hat C)` otherwise).  With ``coefficients=`` (fitted elsewhere)
           the bar holds them fixed.
           :math:`N^{-}_{\rm eff}` is the static term of the plug-in's bias;
           for Fisher error bars and a parity-block-diagonal Gram it reduces
           to :math:`N^{-} = \operatorname{rank} G^{--}`, the number of
           odd-sector degrees of freedom (the overdamped formula, where the
           odd sector is everything; reported as ``Nminus``).  It is a partial
           count of the :math:`O(1/\tau_N)` bias, closer to it than the rank:
           the rest, the response of later rows to the noise of earlier ones,
           grows with the basis.  The delete-half jackknife
           (``jackknife=True``) removes all of it.

        Parameters
        ----------
        support : {"current", "full"}
            ``"current"`` (default) uses the active (possibly sparsified)
            support.  Because off-support coefficients are zero, the
            plug-in value :math:`\Delta\hat S` is fixed by the fit —
            ``support`` only changes the reported :math:`N^{-}` / bias
            (unlike the overdamped projection estimator).
        coefficients : array, optional
            Full-basis coefficient vector to plug in instead of this
            object's fit — the **cross-fitting** hook.  Evaluating with
            coefficients fitted on *independent* data removes the
            correlation part of the plug-in bias (see Notes): split the
            trajectory in two, fit each half, and average the two cross
            evaluations.
        jackknife : bool, default False
            Also return the delete-half jackknife estimate
            ``Sdot_jackknife`` :math:`= (2\Delta\hat S - \Delta\hat S_1 -
            \Delta\hat S_2) / (2\tau_N - \tau_1 - \tau_2)`, free of the
            whole :math:`O(1/\tau_N)` plug-in bias: every dataset is split in
            two halves in time (:meth:`~SFI.trajectory.TrajectoryCollection.split_time`),
            the force is refitted on each half with this fit's basis,
            support, settings and constant :math:`\bar D, \Lambda`, and
            :math:`\Delta\hat S_k` is the half's own plug-in.  Costs about one
            more force fit.  Its error bar is ``Sdot_error``: the two
            estimates share their first-order fluctuations (the jackknife's
            spread is slightly larger on short records).  Not with
            ``coefficients``.

        Returns
        -------
        dict
            ``{"Sdot", "Sdot_error", "Sdot_bias", "Sdot_debiased", "DeltaS",
            "error_DeltaS", "DeltaS_debiased", "tauN", "Nminus", "Nminus_eff",
            "DeltaS_phi", "DeltaS_G", "DeltaS_dt", "Q_odd",
            "entropy_odd_ratio", "Sdot_dt_bias"}`` — plain floats, units of
            :math:`k_B` (nats).  ``DeltaS = DeltaS_phi - DeltaS_G +
            DeltaS_dt``.  ``Sdot_dt_bias`` is the first-order estimate of
            the rate bias due to the coefficients' finite-:math:`\Delta t`
            error (not subtracted; ``None`` for interacting bases and for
            fits with the ``noisy`` measurement-noise correction).
            ``Sdot_debiased = Sdot - Sdot_bias`` subtracts the static part
            of the plug-in bias (:math:`2N^-_{\rm eff}/\tau_N`, the AIC-style
            :math:`+\tfrac12` per odd degree of freedom on the plug-in
            information for Fisher error bars; see Notes).
            ``entropy_odd_ratio = DeltaS / Q_odd`` is the dimensionless
            irreversible fraction of the odd sector (:math:`\approx 0` at
            equilibrium).  With ``jackknife=True`` also ``"Sdot_jackknife"``
            (the halves' plug-ins in ``metadata["entropy_production"]``).

        Notes
        -----
        - **Finite-:math:`\Delta t` bias.**  With exact coefficients the
          counterterm leaves an :math:`O(h^2)` residual.  The dominant
          finite-:math:`\Delta t` bias, however, is in the coefficients:
          the default ULI fit (trapezoid Gram on secant velocities) has
          :math:`O(h)` errors (on a driven trap the curl comes out too
          strong at first order in :math:`\gamma\Delta t`), which the
          functional amplifies: a relative bias of :math:`\dot S` of a few
          times :math:`\gamma\Delta t`.  ``Sdot_dt_bias`` estimates it to
          first order: the
          residual of a kinematically consistent normal system
          (:meth:`_entropy_force_system`, clean kinematics) at the fit's
          coefficients, propagated through the gradient of
          :math:`\Delta\hat S`.  It is an order-of-magnitude flag, not a
          correction, linearised at the biased coefficients: accurate at
          small :math:`\gamma\Delta t` only, less far with nonlinear
          friction.  A bias comparable to
          ``Sdot`` flags sampling too coarse for the fit.  A
          ``preset='model-free'`` or ``'constant-noise'`` fit has no
          first-order coefficient bias: ``Sdot_dt_bias`` is 0 there.
        - **Error theory.**  The bias formulas above mirror the overdamped
          derivation with the odd-sector fluctuation scale.  The error bar
          is first order in the coefficients' error (delta method); the
          second-order (curvature) term is small next to the first-order
          one, as its Gaussian formula predicts.  On short recordings the
          coefficient-induced error is skewed to the right, and the runs in
          its tail are those with the widest bars (the functional is steep
          there); the one-bar coverage of the true rate then falls below
          its nominal level, partly through the plug-in bias.  Holding the
          coefficients fixed (``coefficients=``) narrows the bar and lowers
          the coverage further.
        - **Plug-in bias of the fitted coefficients.**  :math:`\Delta\hat S`
          is quadratic in :math:`C`, so the coefficients' own error biases
          it upward by an :math:`O(1)` amount (:math:`O(1/\tau_N)` on the
          rate); ``Sdot_bias`` (subtracted in ``Sdot_debiased``) is its
          static part, :math:`2N^-_{\rm eff}` in :math:`\Delta S` units: a
          partial count (see above) that falls further short of the measured
          bias as the basis grows.  **Cross-fitting** via the
          ``coefficients`` argument removes only the part due to the
          correlation between the fit and the moments of the same rows
          (often small), not the curvature and coefficient-bias terms;
          the delete-half jackknife (``jackknife=True``) removes all of it.
        - **Resolution prerequisite.**  Velocity reconstruction requires
          :math:`\Delta t \lesssim \tau_v` (velocity correlation time); a
          warning is emitted when :math:`\hat\gamma\,\Delta t > 0.5` with
          :math:`\hat\gamma = \mathrm{Tr}\,\bar D / \langle|\hat
          v|^2\rangle`.
        - The contraction uses the constant average :math:`\bar D`;
          measurement noise adds an :math:`O(\Lambda/\Delta t^2)` bias to
          the reconstructed kinematics (warning when
          :math:`\mathrm{Tr}\,\Lambda` is non-negligible relative to
          :math:`\mathrm{Tr}\,\bar D\,\Delta t^3`).
        - Parametric fits (:meth:`infer_force`) are not supported yet.
        """
        if getattr(self, "_force_stride", 1) > 1:
            raise NotImplementedError(
                "compute_entropy_production after a strided force fit (stride > 1) is not supported yet: "
                "fit at stride=1, or fit a subsampled collection (coll.degrade(downsample=s)) and compute the "
                "entropy production on it")
        if self.metadata.get("force_method") != "linear":
            raise RuntimeError(
                "compute_entropy_production() requires a prior infer_force_linear() "
                "fit; parametric fits (infer_force) are not supported yet."
            )

        dt_val = float(self.data.peek_row(require={"dt"})["dt"])
        trD = float(jnp.trace(self.diffusion_average))
        lam = float(getattr(self, "Lambda_trace", 0.0))
        if lam > 0.01 * trD * dt_val**3:
            logger.warning(
                "Measurement noise detected (Tr Lambda = %.3g vs Tr(D) dt^3 = %.3g): "
                "reconstructed velocities carry an O(Lambda/dt^2) bias that is NOT "
                "included in the reported error bar.",
                lam, trD * dt_val**3,
            )
        v2 = self._mean_v2_trace()
        g_hat = trD / max(v2, 1e-300)
        if g_hat * dt_val > 0.5:
            logger.warning(
                "Sampling interval is coarse (estimated gamma*dt = %.2g > 0.5): "
                "velocities are underresolved and the reconstruction-based "
                "entropy estimate is biased.  Use finer sampling (dt << tau_v).",
                g_hat * dt_val,
            )

        if support == "current":
            S = self.force_support
        elif support == "full":
            S = jnp.arange(self.force_coefficients_full.shape[0])
        else:
            raise ValueError(f"support must be 'current' or 'full', got {support!r}")
        if coefficients is not None:
            if jackknife:
                raise ValueError("jackknife=True refits the coefficients on each half; it does not take coefficients=")
            coefficients = jnp.asarray(coefficients)
            if coefficients.shape != self.force_coefficients_full.shape:
                raise ValueError(
                    "coefficients must match the full basis size "
                    f"{self.force_coefficients_full.shape}, got {coefficients.shape}."
                )

        # Finite-dt (see Notes): the moment objects on the symmetric kinematics
        # with their O(h) counterterm.  The counterterm needs the single-site
        # v- and x-derivatives of the basis; interacting (pair) bases keep the
        # uncorrected objects on the fit's kinematics.
        fit_mode = getattr(self, "__force_M_mode__", "symmetric")
        single_site = getattr(self.force_basis, "pdepth", 0) == 0
        if not single_site:
            logger.warning(
                "compute_entropy_production: the finite-dt counterterm is not available "
                "for interacting bases."
            )
        mode = "symmetric" if single_site else fit_mode
        h = dt_val if single_site else None
        # The coefficient-bias diagnostic models clean kinematics: skipped when
        # the force fit declared measurement noise (``noisy`` correction).  A
        # preset='model-free' fit has no first-order Δt coefficient bias.
        model_free = self.metadata.get("force_preset") in ("model-free", "constant-noise")
        diagnose = (single_site and not model_free
                    and getattr(self, "__force_diffusion_method__", None) != "noisy")

        # All moment objects, the block sums and tau_N over one row set (see
        # ``shared_rows``): the per-row plug-in program reads every operand.
        frames = required_frames(
            self._entropy_scalar_program(self.force_coefficients_full, mode=mode, dt_correction=h)
        )
        with self._structural_scope(self.force_basis), shared_rows(frames):
            phi_minus, G_pm, G_mm = self._entropy_parity_moments(mode=mode)
            if single_site:
                K_dt, l_dt = (
                    integrate(self.data, prog, reduce="sum", chunk_target_bytes=self._chunk_target_bytes)
                    for prog in self._entropy_dt_programs(h)
                )
            if diagnose:
                G_c, G_om, M_c = self._entropy_force_system(h)

        C = coefficients[S] if coefficients is not None else self.force_coefficients_full[S]
        DeltaS_phi = 2.0 * float(C @ phi_minus[S])
        DeltaS_G = 2.0 * float(C @ (G_pm[jnp.ix_(S, S)] @ C))
        DeltaS_dt = (
            float(C @ (K_dt[jnp.ix_(S, S)] @ C) + l_dt[S] @ C) if single_site else 0.0
        )
        DeltaS = DeltaS_phi - DeltaS_G + DeltaS_dt
        Q_odd = 2.0 * float(C @ (G_mm[jnp.ix_(S, S)] @ C))

        # First-order coefficient bias: the residual of the kinematically
        # consistent normal equations at C, dC = G_c^-1 (G_c C + G_om C - M_c),
        # propagated through the gradient of DeltaS.  Reported, not subtracted.
        DeltaS_coef_bias = 0.0 if model_free else None
        if diagnose:
            SS = jnp.ix_(S, S)
            dC = stable_pinv(G_c[SS]) @ (G_c[SS] @ C + G_om[SS] @ C - M_c[S])
            grad = (2.0 * phi_minus[S] - 2.0 * (G_pm[SS] + G_pm[SS].T) @ C
                    + (K_dt[SS] + K_dt[SS].T) @ C + l_dt[S])
            DeltaS_coef_bias = float(grad @ dC)

        # Odd-sector degrees of freedom: numerical rank of the PSD odd Gram, and
        # tr(G-- Cov C) with the fit's coefficient covariance (the static term
        # of the plug-in bias), the count used when a covariance is available.
        Nminus = self._psd_rank(G_mm[jnp.ix_(S, S)])
        cov = self._entropy_coefficient_covariance(support)
        Nminus_eff = float(jnp.trace(G_mm[jnp.ix_(S, S)] @ cov)) if cov is not None else float(Nminus)
        N_bias = Nminus_eff
        tauN = self._entropy_row_measure

        # Error bar: the analytic (martingale) scale sqrt(2 Q_odd + (2 N-)^2)
        # misses the slowly-correlated current fluctuations of the F+·D̄⁻¹·F−
        # term; the empirical block variance includes them, and the fitted
        # coefficients' own fluctuation (delta method: the gradient of DeltaS
        # times the fit's influence rows, frame by frame).  Report the max.
        err_analytic = float((2.0 * max(Q_odd, 0.0) + (2.0 * N_bias) ** 2) ** 0.5)
        C_full = jnp.zeros_like(self.force_coefficients_full).at[S].set(C)
        influence = None
        if coefficients is None:
            # the fitted coefficients vary on the active support only (whatever ``support`` reports)
            grad = 2.0 * phi_minus - 2.0 * (G_pm + G_pm.T) @ C_full
            if single_site:
                grad = grad + (K_dt + K_dt.T) @ C_full + l_dt
            active = np.asarray(self.force_support)
            influence = self._force_influence_series(np.asarray(grad)[active], active)
        with self._structural_scope(self.force_basis), shared_rows(frames):
            err_block = self._entropy_block_error(C_full, mode=mode, dt_correction=h, influence=influence)

        self.DeltaS = DeltaS
        self.error_DeltaS = max(err_analytic, err_block or 0.0)
        self.DeltaS_debiased = DeltaS - 2.0 * N_bias
        self.Sdot = DeltaS / tauN
        self.Sdot_bias = 2.0 * N_bias / tauN
        self.Sdot_debiased = self.DeltaS_debiased / tauN
        self.Sdot_error = self.error_DeltaS / tauN
        self.entropy_odd_ratio = DeltaS / max(Q_odd, 1e-300)
        self.metadata["entropy_production"] = {
            "support": support,
            "Nminus": Nminus,
            "Nminus_eff": Nminus_eff,
            "bias_count": "tr(G-- Cov)" if cov is not None else "rank G--",
            "tauN": tauN,
            "DeltaS_phi": DeltaS_phi,
            "DeltaS_G": DeltaS_G,
            "DeltaS_dt": DeltaS_dt,
            "DeltaS_coef_bias": DeltaS_coef_bias,
            "Q_odd": Q_odd,
            "error_analytic": err_analytic,
            "error_block": err_block,
            "error_includes_coefficients": influence is not None,
            "dt_corrected": single_site,
        }
        logger.info(
            "Entropy production (UD): DeltaS = %.4g +- %.4g "
            "(rate %.4g +- %.4g, bias %.4g, odd ratio %.3g)",
            DeltaS, self.error_DeltaS, self.Sdot, self.Sdot_error,
            self.Sdot_bias, self.entropy_odd_ratio,
        )
        out = {
            "Sdot": self.Sdot,
            "Sdot_error": self.Sdot_error,
            "Sdot_bias": self.Sdot_bias,
            "Sdot_debiased": self.Sdot_debiased,
            "DeltaS": self.DeltaS,
            "error_DeltaS": self.error_DeltaS,
            "DeltaS_debiased": self.DeltaS_debiased,
            "tauN": tauN,
            "Nminus": Nminus,
            "Nminus_eff": Nminus_eff,
            "DeltaS_phi": DeltaS_phi,
            "DeltaS_G": DeltaS_G,
            "DeltaS_dt": DeltaS_dt,
            "Q_odd": Q_odd,
            "entropy_odd_ratio": self.entropy_odd_ratio,
            "Sdot_dt_bias": None if DeltaS_coef_bias is None else DeltaS_coef_bias / tauN,
        }
        if jackknife:
            out["Sdot_jackknife"] = self._entropy_jackknife(support, DeltaS, tauN)
        return out

    def _entropy_jackknife(self, support: str, DeltaS: float, tauN: float) -> float:
        """Delete-half jackknife of the entropy production plug-in (``jackknife=True`` of
        :meth:`compute_entropy_production`).

        Every dataset is split in two halves in time; on each half the force is refitted with this fit's basis,
        settings and support, and the half's own plug-in ΔŜ_k over τ_k is computed.  Each half repeats both steps of
        the full-data value with the same constants: the force fit with the constants that fit read (D̄, Λ: they
        enter the Itô and noise corrections, so a later drift-corrected D̄ must not change the estimator), the
        functional with the object's current ones (as the full-data value).  The selected support is kept whatever
        ``support`` says (with ``support="full"`` after a selection the full-data value uses the selected
        coefficients, zeros elsewhere).  The plug-in bias of the coefficients is a constant b in ΔS units at
        leading order (G⁻⁻ grows like τ, the covariance falls like 1/τ), so E[2ΔŜ − ΔŜ_1 − ΔŜ_2] =
        σ (2τ_N − τ_1 − τ_2) exactly at that order; rate biases (the coefficients' finite-Δt bias) stay.  Costs
        two fits on half the data, each with its error analysis and entropy production.
        """
        preset = self.metadata.get("force_preset")
        if preset in ("model-free", "constant-noise"):
            settings = {"preset": preset, "gyroscopic": bool(self.metadata.get("force_gyroscopic", True))}
        else:
            settings = {"preset": preset, "M_mode": self.__force_M_mode__, "G_mode": self.__force_G_mode__,
                        "diffusion_method": self.__force_diffusion_method__,
                        "cross_particle": self.__force_cross_particle__}
        S = np.asarray(self.force_support, dtype=int)
        restrict = S.size < np.asarray(self.force_coefficients_full).size
        now = {k: getattr(self, k) for k in _FIT_CONSTANTS if getattr(self, k, None) is not None}
        at_fit = getattr(self, "_force_fit_constants", None)
        at_fit = now if at_fit is None else at_fit
        halves = []
        for coll in self.data.split_time(0.5, reweight="keep"):
            inf = type(self)(coll, max_memory_gb=self.max_memory_gb)
            for attr, val in at_fit.items():                 # the fit's own constants
                setattr(inf, attr, val)
            inf.metadata["diffusion_constant_method"] = self.metadata.get("diffusion_constant_method")
            inf.infer_force_linear(self.force_basis, **settings)
            if restrict:
                _, C_S = inf.force_scorer.info_and_coeffs(jnp.asarray(S))
                inf._update_force_coefficients(C_S, jnp.asarray(S))
            for attr, val in now.items():                    # the functional's, as for the full data
                setattr(inf, attr, val)
            halves.append(inf.compute_entropy_production(support=support))
        dS = [h["DeltaS"] for h in halves]
        tau = [h["tauN"] for h in halves]
        Sdot_jk = (2.0 * DeltaS - sum(dS)) / (2.0 * tauN - sum(tau))
        self.Sdot_jackknife = Sdot_jk
        self.metadata["entropy_production"]["jackknife"] = {
            "Sdot": Sdot_jk, "DeltaS_halves": dS, "tauN_halves": tau, "Sdot_halves": [h["Sdot"] for h in halves]}
        logger.info("Entropy production (UD), delete-half jackknife: rate %.4g (halves %.4g, %.4g)",
                    Sdot_jk, *(h["Sdot"] for h in halves))
        return Sdot_jk

    def time_reversal_split(self):
        r"""Split the fitted acceleration field by time-reversal parity.

        Returns
        -------
        (F_even, F_odd) : pair of callables ``f(x, v) -> array``
            :math:`\hat F^{\pm}(x,v) = \tfrac12[\hat F(x,v) \pm \hat
            F(x,-v)]` — the reversible (conservative + confining) and
            irreversible (friction + velocity-odd driving) parts of the
            dynamics.  Both close over :attr:`force_inferred` and are
            jit-safe.
        """
        if not hasattr(self, "force_inferred"):
            raise RuntimeError("time_reversal_split() requires a fitted force.")
        F = self.force_inferred

        def F_even(x, v):
            return 0.5 * (F(x, v=v) + F(x, v=-v))

        def F_odd(x, v):
            return 0.5 * (F(x, v=v) - F(x, v=-v))

        return F_even, F_odd

    def simulate_bootstrapped_trajectory(self, key, oversampling: int = 1, simulate: bool = True, dataset: int = 0):
        """
        Simulate an underdamped Langevin trajectory using the inferred force and diffusion.

        Args:
            key: JAX random key.
            oversampling: number of integration substeps between saved frames.
            simulate: if True, runs a simulation initialized from the first row of data;
                      if False, returns an uninitialized process object.
            dataset: which experiment of a pooled fit to reproduce. The inferred model is
                collapsed to this condition via :meth:`~SFI.statefunc.StateExpr.specialize`
                (per-dataset parameters folded at ``dataset``); the resulting process is a
                standalone single-condition model that does not read ``dataset_index``.
                Defaults to 0.

        Returns:
            If simulate=True: (TrajectoryCollection, UnderdampedProcess)
            Else: UnderdampedProcess
        """
        self._check_noise_consistency()
        from SFI.langevin import UnderdampedProcess

        if not hasattr(self, "force_inferred"):
            raise RuntimeError("Force not inferred. Call infer_force_linear() (or nonlinear later) first.")

        # Collapse a (possibly pooled) fit to the chosen experiment: per-dataset
        # parameters are folded at ``dataset`` and the reserved ``dataset_index``
        # disappears, so the simulated model is standalone (no dataset concept).
        force_k = self.force_inferred.specialize(dataset=int(dataset))
        diff_k = self.diffusion_inferred.specialize(dataset=int(dataset))
        self._check_diffusion_psd(diff_k, dataset=int(dataset))
        bootstrapped_process = UnderdampedProcess(force_k._psf, diff_k._psf)
        bootstrapped_process.set_params(theta_F=force_k.params, theta_D=diff_k.params)

        if not simulate:
            # Just return the process, leave extras and state uninitialized
            return bootstrapped_process

        ds = self.data.datasets[int(dataset)]
        bootstrapped_process.set_extras(extras_global=ds.extras_global, extras_local=ds.extras_local)
        # Only the particle count is framework-supplied; the specialized
        # force does not read ``dataset_index``.
        bootstrapped_process._reserved_overrides = {
            "particle_index": jnp.arange(int(ds.N)),
        }
        # Initialize from first available row; velocity from dX/dt as requested.
        from SFI.trajectory import TrajectoryCollection

        start_config = TrajectoryCollection.from_dataset(ds).peek_row(require={"X", "dX", "dt"})
        x0 = start_config["X"]
        v0 = start_config["dX"] / start_config["dt"]

        bootstrapped_process.initialize(x0, v0=v0)

        data_bootstrap = bootstrapped_process.simulate(
            dt=start_config["dt"],
            Nsteps=ds.T,
            key=key,
            prerun=0,
            oversampling=oversampling,
        )
        return data_bootstrap, bootstrapped_process

    # ------------------------------------------------------------------ #
    # Parametric — underdamped exact-core inference
    # ------------------------------------------------------------------ #

    def infer_force(
        self,
        F,
        theta0=None,
        *,
        D=None,
        Lambda=None,
        integrator: str = "rk4",
        n_substeps: int = 1,
        inner: str = "auto",
        eiv="auto",
        max_outer: int = 5,
        inner_maxiter: int = 80,
    ) -> None:
        r"""Infer force F(x,v) with the exact parametric estimator.

        Built on ``SFI.inference.parametric_core``: the unobserved velocity
        is resolved by shooting through an RK4 phase-space step, the
        pentadiagonal (bandwidth-2) 3-point residual covariance is whitened
        *exactly* by a reverse-time block-LDLᵀ innovations recursion, and
        the parameters are found by direct Gauss–Newton (linear-in-θ
        ``Basis``, with the skip-trick errors-in-variables instrument; the
        nonlinear-in-θ ``PSF`` path uses damped Gauss–Newton).  ``(D, Λ)``
        are profiled natively: moment-estimator init, then an exact
        banded-NLL refinement at the fitted θ on cached fixed-θ tensors.
        Non-uniform sampling (``t`` vector or per-step ``dt``) is fitted
        directly with per-interval shooting steps and Lyapunov-exact
        process covariances.

        .. physics:: Parametric force inference (underdamped)
           :label: parametric-force-underdamped
           :category: Inference

           The phase-space dynamics
           :math:`\dot{x}=v,\;\mathrm{d}v = F(x,v)\mathrm{d}t
           + \sqrt{2D}\,\mathrm{d}W` are factored into deterministic
           flow + noise.  Three-point shooting residuals follow a
           pentadiagonal Gaussian that is whitened exactly
           (reverse-time innovations) before entering the
           Gauss–Newton normal equations; the process noise enters at
           :math:`\Delta t^3`.  Under measurement noise the left factor
           is the η-clean *skip* instrument built from the lagged clean
           position pair (``eiv=True``) — consistent where the naive
           MLE is velocity-EIV-biased.

        Parameters
        ----------
        F : PSF (``needs_v=True``) or Basis
            Parametric force model.  A ``Basis`` is converted to a PSF
            internally (coefficients initialised to zero) and PASTIS
            sparsification is enabled; it runs the fast direct-GN path.
        theta0 : dict, array, or None
            Initial force parameters (default: zeros).
        D : array (d, d), optional
            Fixed diffusion matrix.  If both ``D`` and ``Lambda``
            are given, noise profiling is skipped entirely (fast path);
            one given alone is held while the other is profiled.
        Lambda : array ``(d, d)``, optional
            Fixed measurement-noise covariance.
        integrator : {"rk4", "euler"}
            Flow predictor (default ``"rk4"``, a single 4th-order step).
            A single ``"euler"`` step cannot carry the force into the
            position update, so the skip-trick is auto-disabled (with a
            warning) for ``integrator="euler", n_substeps=1``.
        n_substeps : int
            Integrator micro-steps per observation interval (default 1 —
            the single-step minimal estimator).
        inner : {"auto", "gn", "lbfgs"}
            Inner solver.  ``"auto"`` → Gauss–Newton (direct for a
            linear ``Basis``, damped for a nonlinear ``PSF``).
            ``"lbfgs"`` is unavailable on the underdamped exact core
            (the frozen-precision quadratic is unbounded under exact
            whitening) and redirects to Gauss–Newton with a warning.
        eiv : {"auto", True, False, float}
            Measurement-noise errors-in-variables instrument.  ``"auto"``
            (default) → ``True`` for all models (interacting models use
            the same N-body flow for the instrument as for the residual);
            ``True`` forces the η-clean skip instrument; ``False`` is the
            plain MLE; a float in ``[0, 1]`` blends.  ``"auto"`` does
            *not* inspect the noise level: for (near-)clean data at
            coarse effective sampling pass ``eiv=False`` (see
            :ref:`parametric-algorithm`).
        max_outer : int
            Outer Gauss–Newton / IRLS iterations (default 5).
        inner_maxiter : int
            Inner L-BFGS iterations per outer step on the PSF path
            (default 80; raise for large nonlinear families, e.g. NNs).

        Updates
        -------
        Sets standard ``force_*`` attributes: ``force_psf``,
        ``force_G``, ``force_G_pinv``, ``force_coefficients_full``,
        ``force_coefficients``, ``force_support``, ``force_moments``,
        ``force_inferred``, ``diffusion_average``, ``A``, ``A_inv``,
        ``Lambda``.

        When ``F`` is a ``Basis``, additionally sets
        ``force_basis``, ``force_G_full``, and ``force_scorer``
        so that ``sparsify_force()`` can be called afterwards.

        See Also
        --------
        :ref:`parametric-concept` : Mathematical foundations.
        :ref:`parametric-algorithm` : Detailed algorithm description.
        """
        import time as _time

        from SFI.inference.parametric_core.solve import _as_psf, solve_force_ud
        from SFI.statefunc import SF
        from SFI.statefunc.basis import Basis

        from .result import InferenceResultSF

        if hasattr(self, "force_inferred"):
            raise RuntimeError("Force inference has already been run on this object.")

        if integrator not in ("rk4", "euler"):
            raise ValueError(f"integrator must be 'rk4' or 'euler', got {integrator!r}")

        # ── Accept Basis → convert to PSF, enable PASTIS ──
        basis_mode = isinstance(F, Basis)
        if basis_mode:
            self.force_basis = F
            self.force_basis_labels = getattr(F, "labels", None)
        elif not (hasattr(F, "flatten_params") and hasattr(F, "unflatten_params")):
            raise TypeError("F must be a PSF or a Basis.  Got %s." % type(F).__name__)
        F_psf = _as_psf(F)

        # Structural arrays (interaction lists, etc.) are exposed only for this
        # parametric solve and never persisted (see ``_structural_scope``).
        with self._structural_scope(F_psf):
            import numpy as _np

            from SFI.inference.parametric_core.solve import _dt_steps

            # representative Δt for logging and the reported β — the median
            # step (identical to the single step at uniform sampling)
            dt_val = float(_np.median(_np.concatenate(
                [_dt_steps(ds) for ds in self.data.datasets])))

            logger.info(
                "[uli_parametric] UD minimal parametric solve (n_params=%d, dt=%.4g, %s·n%d, basis_mode=%s)...",
                int(F_psf.template.size), dt_val, integrator, n_substeps, basis_mode,
            )
            t0 = _time.perf_counter()

            res = solve_force_ud(
                self.data, F, theta0=theta0, D=D, Lambda=Lambda,
                integrator=integrator, n_substeps=n_substeps,
                inner=inner, eiv=eiv, max_outer=max_outer,
                inner_maxiter=inner_maxiter,
                chunk_target_bytes=self._chunk_target_bytes,
            )
            t_elapsed = _time.perf_counter() - t0

        # ── Standard force attributes ──
        theta_flat = res.theta
        G = res.G
        self._warn_if_null_parametric_force(theta_flat, res.info, label="infer_force")

        self.force_psf = F_psf
        # The profiled constant D and Lambda become the object's (a callable constant-D field, so the full result
        # surface, incl. simulate_bootstrapped_trajectory, works without a separate compute_diffusion_constant()
        # call; a later infer_diffusion() replaces it with the state-dependent fit, and an earlier one is kept).
        self._install_constant_diffusion(res.D, res.Lambda)

        self.force_G = G
        # Parameter covariance from the solver: the sandwich G⁻¹HG⁻ᵀ on the
        # IV (eiv) path, the inverse information on the symmetric path.
        G_inv = None
        if bool(jnp.all(jnp.isfinite(res.theta_cov))):
            G_inv = res.theta_cov
        self.force_G_pinv = G_inv

        self.force_coefficients_full = theta_flat
        self.force_coefficients = theta_flat
        self.force_support = jnp.arange(theta_flat.size)
        self.force_moments = G @ theta_flat

        # ── PASTIS plumbing (Basis mode only) ──
        if basis_mode:
            from SFI.inference.parametric_core.solve import force_selection_metric
            from SFI.inference.sparse import SparseScorer

            self.force_G_full = G
            # Select in the inverse-covariance metric (the GN Gram itself on
            # the symmetric path), so a kept support's coefficients and
            # covariance are those of the efficient restricted estimator.
            self.force_fisher_full = force_selection_metric(res)
            F_sel = G if self.force_fisher_full is None else self.force_fisher_full
            self.force_scorer = SparseScorer(M=F_sel @ theta_flat, G=F_sel)

        sf_F = SF(F_psf, F_psf.unflatten_params(theta_flat))
        beta = float(jnp.trace(res.Lambda) / (jnp.trace(res.D) * dt_val + 1e-30))

        meta_F = dict(
            kind="force",
            inference="parametric",
            n_params=int(theta_flat.size),
            beta=beta,
            A_inv=jnp.asarray(self.A_inv),
        )
        self.force_inferred = InferenceResultSF(
            sf_F,
            param_cov=G_inv,
            meta=meta_F,
        )

        self.metadata["force_method"] = "parametric"
        self.metadata["force_parametric_info"] = {
            **res.info,
            "integrator": integrator,
            "beta": beta,
            "D_matrix": res.D,
            "Lambda": res.Lambda,
        }

        logger.info(
            "[uli_parametric] Done in %.1f s.  Λ=%s, D=%s, β=%.3f",
            t_elapsed,
            jnp.diag(res.Lambda),
            jnp.diag(res.D),
            beta,
        )

    # ── State-dependent diffusion regression ──

    def infer_diffusion(
        self,
        basis=None,
        *,
        theta_D0=None,
        integrator: str = "rk4",
        n_substeps: int = 1,
        maxiter: int = 100,
        _support=None,
    ) -> None:
        r"""Infer state- and velocity-dependent diffusion D(x, v).

        Requires a prior parametric :meth:`infer_force` call.  Holds the
        fitted force fixed and minimises the exact banded NLL over the
        diffusion parameters on cached fixed-θ tensors (zero force or
        basis evaluations per L-BFGS iteration), with ``D(x, v; θ_D)``
        evaluated at the shooting velocity.

        .. physics:: State-dependent diffusion inference (underdamped)
           :label: parametric-diffusion-underdamped
           :category: Inference

           With the force :math:`\hat F(x,v)` held fixed, the
           state-dependent diffusion :math:`D(x,v;\theta_D)` is optimised
           by minimising the exact banded NLL of the pentadiagonal
           (bandwidth-2) residual covariance; :math:`\Lambda` from the
           force inference is held fixed.

        Parameters
        ----------
        basis : Basis (rank 2), PSF, or None
            Diffusion model.  A rank-2 ``Basis`` gives the linear
            parameterisation ``D = Σ_j θ_j d_j``; a ``PSF`` (optionally
            ``needs_v=True``) is used directly.  When ``None`` (default),
            ``symmetric_matrix_basis(d)`` — all constant symmetric
            ``d×d`` diffusion matrices.
        theta_D0 : dict, array, or None
            Initial diffusion parameters (default zeros).
        integrator : {"rk4", "euler"}
            Flow predictor (default ``"rk4"``, matching :meth:`infer_force`).
        n_substeps : int
            Integrator micro-steps per Δt (default 1).
        maxiter : int
            L-BFGS maximum iterations (default 100).

        Updates
        -------
        Sets ``diffusion_inferred``, ``diffusion_coefficients`` (and
        ``diffusion_basis`` when ``basis`` is a ``Basis``), plus metadata.
        ``diffusion_inferred.param_cov`` is the inverse observed Fisher
        information (inverse NLL Hessian at :math:`\hat\theta_D`, force and
        :math:`\Lambda` held fixed); :meth:`compute_diffusion_error` gives the
        standard errors, :meth:`sparsify_diffusion` selects terms.

        See Also
        --------
        :ref:`parametric-algorithm` : Full algorithm description.
        """
        from SFI.bases import symmetric_matrix_basis
        from SFI.inference.parametric_core.solve import _as_psf, solve_diffusion_ud

        if not hasattr(self, "force_inferred"):
            raise RuntimeError("infer_diffusion() requires a prior infer_force() call.")
        if self.metadata.get("force_method") not in ("parametric", "parametric_core"):
            raise RuntimeError(
                "infer_diffusion() requires parametric force inference (call infer_force(), not infer_force_linear)."
            )

        from SFI.statefunc.basis import Basis

        d = self.data.datasets[0].X.shape[-1]
        if basis is None:
            basis = symmetric_matrix_basis(d)
        if isinstance(basis, Basis):
            self._validate_basis(basis, expected_rank=2, label="diffusion basis")
            self.diffusion_basis = basis
        D_psf = _as_psf(basis)
        Lambda = getattr(self, "Lambda", None)
        if Lambda is None:
            Lambda = jnp.zeros((d, d))

        res = solve_diffusion_ud(
            self.data, self.force_psf, self.force_coefficients_full, D_psf,
            Lambda=Lambda, theta_D0=theta_D0,
            n_substeps=n_substeps, integrator=integrator, maxiter=maxiter,
            chunk_target_bytes=self._chunk_target_bytes, support=_support,
        )
        spec = dict(basis=basis, integrator=integrator, n_substeps=n_substeps, maxiter=maxiter)
        self._store_parametric_diffusion(res, D_psf, spec, support=_support)

    def _force_G_matrix(self, *, program_only: bool = False, return_measure: bool = False) -> jnp.ndarray:
        if not hasattr(self, "A_inv"):
            raise RuntimeError("A_inv not available. Compute diffusion first.")
        b_left = self.force_basis
        b_right = self.force_basis @ self.A_inv
        return self.__G_matrix__(b_left, b_right, self.__force_G_mode__, "ima,imb->iab",
                                 program_only=program_only, return_measure=return_measure)

    def _force_linear_frames(self) -> frozenset:
        """Frame offsets read by the linear force fit (Gram + moments + correction)."""
        progs = [self._force_G_matrix(program_only=True)]
        moments = self._force_moments(program_only=True)
        progs += list(moments) if isinstance(moments, (list, tuple)) else [moments]
        return required_frames(*progs)

    def _force_moments(self, *, mode=None, A_inv=None, D_op=None, program_only: bool = False) -> jnp.ndarray:
        r"""
        ULI force moments expressed via Integrand.

        With reconstructed kinematics (x̂, v̂, â):

            M_a = < â · A_inv · b_a(x̂, v̂) >  +  w * < - D_inst : (A_inv · ∂_v b_a) >

        where:
            - b_a is the vector basis (i, dim, a)
            - ∂_v b_a is the velocity-gradient basis (i, dim, dim, a)
            - w = (1 + 2 l)/3 with l=1 (symmetric), l=0 (early), l=-1/2 (anticipated)
              and the anticipated mode uses w=0 (no gradient correction).

        .. physics:: Underdamped force moments (ULI)
           :label: force-moments-underdamped
           :category: Inference

           .. math::

              M_a = \bigl\langle \hat a_t \cdot A^{-1} \cdot b_a(\hat x_t, \hat v_t)
              \bigr\rangle
              \;-\; w \,\bigl\langle (D_{\text{inst}}\,A^{-1})_{kl}\,
              \partial_{v_k} (b_a)_l \bigr\rangle

           where :math:`k` is the velocity-derivative index and :math:`l` the
           output (force) index of :math:`\partial_v b_a`.  The matrix acting
           on the Jacobian is :math:`D_{\text{inst}}\,A^{-1}` in this order:
           contracting :math:`D_{\text{inst}}` with the output index instead
           would give :math:`A^{-1} D_{\text{inst}}`, which differs whenever
           :math:`[A^{-1}, D_{\text{inst}}] \neq 0` (this is the overdamped
           gradient-correction convention, mirrored here).  The weight is
           :math:`w = (1+2\ell)/3`, with :math:`\ell=1` (symmetric),
           :math:`\ell=0` (early), :math:`\ell=-\tfrac{1}{2}` (anticipated).

        Contractions
        ------------
        - phi term:
            eq='im,mn,ina->ia' with ops (â, A_inv, b)

        - correction term:
            eq='imn,no,imoa->ia' with ops (D_inst, A_inv, ∂_v b)
            (∂_v b has axes (i, m, o, a): m is the velocity-DERIVATIVE index
            — contracted with D_inst — and o is the OUTPUT/force index —
            contracted with A_inv; a is the feature.  This yields
            (D_inst · A_inv) : ∂_v b.  Per stateexpr.py, d_v inserts the
            derivative axis immediately before the rank block, so it is the
            second axis, not the third.)
        """
        default_call = mode is None and A_inv is None and D_op is None and not program_only
        if A_inv is None:
            if not hasattr(self, "A_inv"):
                raise RuntimeError("A_inv not available. Compute diffusion first.")
            A_inv = self.A_inv
        A_inv = jnp.asarray(A_inv)
        if mode is None:
            mode = getattr(self, "__force_M_mode__", "symmetric")
        if mode not in ("symmetric", "early", "anticipated"):
            raise KeyError(f"Unknown __force_M_mode__: {mode}")

        if program_only:
            progs = [self._uli_v_moments(A_inv=A_inv, mode=mode, program_only=True)]
            if mode != "anticipated":
                progs.append(self._uli_grad_moments(A_inv=A_inv, D_op=D_op, mode=mode, program_only=True))
            return progs

        phi_moments = self._uli_v_moments(A_inv=A_inv, mode=mode)
        if default_call:
            self._phi_moments = phi_moments
        # Determine w prefactor
        if mode == "symmetric":
            lam = 1.0
        elif mode == "early":
            lam = 0.0
        else:  # anticipated
            lam = -0.5
        w_pref = (1.0 + 2.0 * lam) / 3.0

        # In anticipated mode, w_pref==0 and we skip the correction term.
        if w_pref == 0.0:
            return phi_moments

        logger.debug("Computing ULI correction term (D_inst × grad_v basis).")
        w_moments = self._uli_grad_moments(A_inv=A_inv, D_op=D_op, mode=mode, scale=-float(w_pref))
        if default_call:
            self._w_moments = w_moments

        return phi_moments + w_moments

    def _uli_v_moments(self, *, A_inv=None, mode=None, program_only: bool = False) -> jnp.ndarray:
        r"""Acceleration projection :math:`\sum_t \hat a_t \cdot A^{-1} b_a(\hat x_t, \hat v_t)`.

        Extensive, dt-weighted, mask-aware sum on the kinematics of ``mode``
        (default: the fit's ``__force_M_mode__``).  ``A_inv`` defaults to
        ``self.A_inv``; with the identity this is the plain projection
        :math:`\langle b_a \cdot \Delta\hat v_t\rangle/\Delta t` — on the
        symmetric stencil the mid-point (Stratonovich) projection in
        velocity space.
        """
        if A_inv is None:
            A_inv = self.A_inv
        if mode is None:
            mode = getattr(self, "__force_M_mode__", "symmetric")
        x_hat = self._get_x_hat(M_mode=mode)
        v_hat = self._get_v_hat(M_mode=mode)
        a_hat = self._get_a_hat(M_mode=mode)
        A = ConstOperand(jnp.asarray(A_inv), alias="A")
        a_op = TimeOperand(a_hat, alias="a")
        B = ExprOperand(expr=self.force_basis, x=x_hat, v=v_hat, alias="B")
        prog_phi = Integrand(
            exprs=[B],
            times=[a_op],
            consts=[A],
            terms=[Term(eq="im,mn,ina->ia", ops=("a", "A", "B"))],
        )
        if program_only:
            return prog_phi
        return integrate(self.data, prog_phi, reduce="sum", chunk_target_bytes=self._chunk_target_bytes)

    def _uli_grad_moments(
        self, *, A_inv=None, D_op=None, mode=None, scale: float = 1.0, program_only: bool = False
    ) -> jnp.ndarray:
        r"""Velocity-gradient term :math:`\mathrm{scale}\sum_t (D_{\rm inst}(t) A^{-1})_{kl}\,\partial_{v_k}(b_a)_l`.

        The Itô-conversion term of the ULI moments without its
        :math:`-w` prefactor (passed as ``scale`` by :meth:`_force_moments`).
        ``D_op`` defaults to the fit's diffusion stencil; ``A_inv`` to
        ``self.A_inv``.  With the identity and ``scale=1`` this is
        :math:`\langle \partial_v b_a : D_t\rangle`, the quadratic-variation
        estimate of the Itô–Stratonovich difference in velocity space.
        """
        if A_inv is None:
            A_inv = self.A_inv
        if mode is None:
            mode = getattr(self, "__force_M_mode__", "symmetric")
        x_hat = self._get_x_hat(M_mode=mode)
        v_hat = self._get_v_hat(M_mode=mode)
        A = ConstOperand(jnp.asarray(A_inv), alias="A")
        method = getattr(self, "__force_diffusion_method__", "noisy")
        _interacting = getattr(self.force_basis, "pdepth", 0) >= 1
        all_pairs = _interacting and getattr(self, "__force_cross_particle__", "all-pairs") == "all-pairs"
        # The force fit's own correction (custom D_op: same-particle blocks below).
        # Its metadata and warning are recorded on evaluation only: program_only
        # (row-scope planning) has no side effects.
        own = D_op is None
        if own:
            if all_pairs:
                # Every particle pair: sum_j D_t,ij : A^-1 d b_i / d v_j, the same instantaneous
                # stencil on i != j, as one forward-mode derivative of the basis along each
                # increment direction of the stencil (no Jacobian block, no diffusion model).
                from SFI.inference.graph_diffusion import stencil_correction_program, stencil_directions

                prog_w = stencil_correction_program(self.force_basis, A_inv, stencil_directions(method, "ud"),
                                                    x=x_hat, v=v_hat, wrt="v", scale=float(scale))
                if program_only:
                    return prog_w
                self.metadata["force_noise_correction"] = "all-pairs"
                return integrate(self.data, prog_w, reduce="sum", chunk_target_bytes=self._chunk_target_bytes)
            D_op = self.get_diffusion_timeop(method)
        # For pair-dispatched bases (pdepth>=1), the Ito correction needs
        # the same-particle velocity Jacobian  ∂f_i/∂v_i  (not cross ∂f_i/∂v_j).
        _same = getattr(self.force_basis, "pdepth", 0) >= 1
        if _same and not program_only:
            self._check_same_site_correction(self.force_basis, label="ULI velocity correction")
        Gv = ExprOperand(
            expr=self.force_basis.d_v(same_particle=_same),
            x=x_hat,
            v=v_hat,
            alias="Gv",
        )

        # Contraction correctness relies on D_inst being SYMMETRIC: D_inst (m,n)
        # pairs with the velocity-derivative axis (m) of Gv and A_inv (n,o) with
        # the output axis (o), giving (D_inst . A_inv) : grad_v b.  Correct only
        # because D ("noisy") is symmetric; a non-symmetric instantaneous-D
        # estimator would need the D/A_inv index roles swapped (they differ
        # whenever [A_inv, D] != 0).  Mirrors overdamped._force_moments.
        prog_w = Integrand(
            exprs=[Gv],
            times=[D_op],
            consts=[A],
            terms=[
                Term(
                    eq="imn,no,imoa->ia",
                    ops=(D_op.alias, "A", "Gv"),
                    scale=float(scale),
                )
            ],
        )
        if program_only:
            return prog_w
        if own:
            self.metadata["force_noise_correction"] = "same-particle"
        return integrate(self.data, prog_w, reduce="sum", chunk_target_bytes=self._chunk_target_bytes)

    def _entropy_parity_moments(self, mode=None):
        r"""Parity-resolved moment objects for :meth:`compute_entropy_production`.

        Builds, at the kinematic evaluation points :math:`(\hat x, \hat v)`
        of ``mode`` (default: the fit's) and with the v-parity flip realised
        by negating the velocity operand (``scale(v_hat, -1)``):

        - ``phi_minus[a]`` = :math:`\sum \mathrm{d}t\,\hat a\cdot A^{-1}
          b^-_a` (extensive; :math:`\equiv \sum \mathrm{d}\hat v \cdot
          A^{-1} b^-_a` since :math:`\hat a\,\mathrm{d}t = \mathrm{d}\hat
          v`),
        - ``G_pm[a,b]`` = :math:`\sum \mathrm{d}t\, b^+_a \cdot A^{-1}
          b^-_b`,
        - ``G_mm[a,b]`` = :math:`\sum \mathrm{d}t\, b^-_a \cdot A^{-1}
          b^-_b` (PSD; its rank counts odd-sector degrees of freedom).

        All three share the same evaluation measure by construction — do
        not mix with ``__G_matrix__`` outputs (different kinematics, and
        those are returned transposed).
        """
        if mode is None:
            mode = getattr(self, "__force_M_mode__", "symmetric")
        x_hat = self._get_x_hat(M_mode=mode)
        v_hat = self._get_v_hat(M_mode=mode)
        a_hat = self._get_a_hat(M_mode=mode)

        A = ConstOperand(self.A_inv, alias="A")
        a_op = TimeOperand(a_hat, alias="a")
        Bp = ExprOperand(expr=self.force_basis, x=x_hat, v=v_hat, alias="Bp")
        Bm = ExprOperand(expr=self.force_basis, x=x_hat, v=scale(v_hat, -1.0), alias="Bm")

        # phi^- : two-term (+1/2, -1/2) combination realising b^-.
        prog_phi = Integrand(
            exprs=[Bp, Bm],
            times=[a_op],
            consts=[A],
            terms=[
                Term(eq="im,mn,ina->ia", ops=("a", "A", "Bp"), scale=0.5),
                Term(eq="im,mn,ina->ia", ops=("a", "A", "Bm"), scale=-0.5),
            ],
        )
        # Its row measure (particle-time) is the estimator's tau_N.
        phi_minus, self._entropy_row_measure = integrate(
            self.data, prog_phi, reduce="sum", chunk_target_bytes=self._chunk_target_bytes,
            return_measure=True,
        )

        def _parity_gram(s_pp, s_pm, s_mp, s_mm):
            prog = Integrand(
                exprs=[Bp, Bm],
                consts=[A],
                terms=[
                    Term(eq="ima,mn,inb->iab", ops=("Bp", "A", "Bp"), scale=s_pp),
                    Term(eq="ima,mn,inb->iab", ops=("Bp", "A", "Bm"), scale=s_pm),
                    Term(eq="ima,mn,inb->iab", ops=("Bm", "A", "Bp"), scale=s_mp),
                    Term(eq="ima,mn,inb->iab", ops=("Bm", "A", "Bm"), scale=s_mm),
                ],
            )
            return integrate(
                self.data, prog, reduce="sum", chunk_target_bytes=self._chunk_target_bytes
            )

        # b^+ A^-1 b^- = 1/4 [BpABp - BpABm + BmABp - BmABm]
        G_pm = _parity_gram(0.25, -0.25, 0.25, -0.25)
        # b^- A^-1 b^- = 1/4 [BpABp - BpABm - BmABp + BmABm]
        G_mm = _parity_gram(0.25, -0.25, -0.25, 0.25)

        self._phi_minus, self._G_pm, self._G_mm = phi_minus, G_pm, G_mm
        return phi_minus, G_pm, G_mm

    def _entropy_scalar_program(self, C, *, mode=None, dt_correction=None) -> Integrand:
        r"""Per-row scalar integrand of the entropy plug-in functional.

        Row value (before the engine's dt-weighting):

            s_t = 2 [ â·A⁻¹ F̂⁻(x̂,v̂) ]  −  2 [ F̂⁺·A⁻¹·F̂⁻ ](x̂,v̂)

        with F̂(±v̂) = Σ_a C_a b_a(x̂, ±v̂), so that
        ``integrate(..., reduce="sum")`` over any time window returns that
        window's ΔŜ contribution.  Used for the block-variance error bar.
        With ``dt_correction=h`` the rows also carry the O(h) kinematic
        counterterms of :meth:`_entropy_dt_programs` (symmetric kinematics).
        """
        if mode is None:
            mode = getattr(self, "__force_M_mode__", "symmetric")
        if dt_correction is not None:
            return self._entropy_scalar_program(C, mode=mode) + self._entropy_dt_programs(
                dt_correction, C=C
            )
        x_hat = self._get_x_hat(M_mode=mode)
        v_hat = self._get_v_hat(M_mode=mode)
        a_hat = self._get_a_hat(M_mode=mode)

        A = ConstOperand(self.A_inv, alias="A")
        Cc = ConstOperand(jnp.asarray(C), alias="C")
        a_op = TimeOperand(a_hat, alias="a")
        Bp = ExprOperand(expr=self.force_basis, x=x_hat, v=v_hat, alias="Bp")
        Bm = ExprOperand(expr=self.force_basis, x=x_hat, v=scale(v_hat, -1.0), alias="Bm")

        # 2 Cᵀφ⁻ rows: +1·(a A Bp C) − 1·(a A Bm C)
        # −2 F̂⁺A⁻¹F̂⁻ rows: −0.5·[pp − pm + mp − mm]
        return Integrand(
            exprs=[Bp, Bm],
            times=[a_op],
            consts=[A, Cc],
            terms=[
                Term(eq="im,mn,ina,a->i", ops=("a", "A", "Bp", "C"), scale=1.0),
                Term(eq="im,mn,ina,a->i", ops=("a", "A", "Bm", "C"), scale=-1.0),
                Term(eq="ima,mn,inb,a,b->i", ops=("Bp", "A", "Bp", "C", "C"), scale=-0.5),
                Term(eq="ima,mn,inb,a,b->i", ops=("Bp", "A", "Bm", "C", "C"), scale=0.5),
                Term(eq="ima,mn,inb,a,b->i", ops=("Bm", "A", "Bp", "C", "C"), scale=-0.5),
                Term(eq="ima,mn,inb,a,b->i", ops=("Bm", "A", "Bm", "C", "C"), scale=0.5),
            ],
        )

    # Parity-resolved operand names of the O(h) entropy programs: name ->
    # (raw operand, s), the operand being 1/2 [raw(x̂, v̂) + s raw(x̂, -v̂)], or
    # raw(x̂, v̂) itself when s is None.  A v-derivative flips the parity of the
    # minus-v evaluation: (∂ᵥb)⁻ = 1/2 [∂ᵥb(v) + (∂ᵥb)(-v)].
    _ENTROPY_PARITY = {
        "b": ("B", None), "b+": ("B", 1.0), "b-": ("B", -1.0),
        "Dvb": ("V", None), "Dvb+": ("V", -1.0), "Dvb-": ("V", 1.0),
        "Dvvb": ("VV", None), "Dvvb+": ("VV", 1.0), "Dvvb-": ("VV", -1.0),
        "Dvvvb-": ("VVV", 1.0),
        "Dxb": ("X", None), "Dxb-": ("X", -1.0),
    }

    def _entropy_kinematic_integrand(self, terms, *, contract=None) -> Integrand:
        r"""Integrand of parity-resolved basis products on the symmetric ULI kinematics.

        ``terms`` is a list of ``(eq, ops, scale)`` with ``eq`` an einsum
        without output (row index ``i``, feature indices ``a``/``b``) and
        ``ops`` drawn from :attr:`_ENTROPY_PARITY` (basis ``b`` and its
        derivatives ``∂ᵥb``, ``∂ᵥ²b``, ``∂ᵥ³b``, ``∂ₓb`` with axes ``(i, k[, l, m], o,
        a)``), the kinematics ``"a"`` (:math:`\hat a`) and the constants
        ``"A"`` (:math:`A^{-1}`), ``"D"`` (:math:`\bar D`), ``"DA"``
        (:math:`\bar D A^{-1}`).  The output is ``"ia"`` / ``"iab"`` (by the
        feature indices present) or, with ``contract=C``, the per-row scalar
        with every feature index contracted with ``C``.
        """
        from itertools import product

        x_hat, v_hat = _X_sym_uli, _V_sym_uli
        b = self.force_basis
        raw = {"B": lambda: b, "V": b.d_v, "VV": lambda: b.d_v().d_v(),
               "VVV": lambda: b.d_v().d_v().d_v(), "X": b.d_x}
        rename = {"a": "ea", "A": "eA", "D": "eD", "DA": "eDA"}
        exprs, out_terms = {}, []
        for eq, ops, sc in terms:
            choices = []
            for op in ops:
                if op not in self._ENTROPY_PARITY:
                    choices.append([(rename[op], 1.0)])
                    continue
                base, s = self._ENTROPY_PARITY[op]
                for side in ("p",) if s is None else ("p", "m"):
                    alias = f"e{base}{side}"
                    if alias not in exprs:
                        v_op = v_hat if side == "p" else scale(v_hat, -1.0)
                        exprs[alias] = ExprOperand(expr=raw[base](), x=x_hat, v=v_op, alias=alias)
                choices.append([(f"e{base}p", 1.0)] if s is None
                               else [(f"e{base}p", 0.5), (f"e{base}m", 0.5 * s)])
            feats = "".join(c for c in "ab" if c in eq)
            if contract is not None:
                eq_full = eq + "".join("," + c for c in feats) + "->i"
                extra = ("eC",) * len(feats)
            else:
                eq_full, extra = eq + "->i" + feats, ()
            for combo in product(*choices):
                w = float(np.prod([c[1] for c in combo]))
                out_terms.append(Term(eq=eq_full, ops=tuple(c[0] for c in combo) + extra, scale=sc * w))
        D = jnp.asarray(self.diffusion_average)
        consts = [ConstOperand(self.A_inv, alias="eA"), ConstOperand(D, alias="eD"),
                  ConstOperand(D @ self.A_inv, alias="eDA")]
        if contract is not None:
            consts.append(ConstOperand(jnp.asarray(contract), alias="eC"))
        return Integrand(exprs=list(exprs.values()), times=[TimeOperand(_A_sym_uli, alias="ea")],
                         consts=consts, terms=out_terms)

    def _entropy_force_system(self, h):
        r"""Kinematically consistent linear force system, for the coefficient-bias diagnostic.

        The default ULI fit (trapezoid Gram on secant velocities, symmetric
        moments) carries an :math:`O(h)` coefficient bias that the entropy
        functional amplifies; the residual of this system at the fit's
        coefficients estimates it.  Gram and moments share the symmetric
        evaluation point :math:`(\hat x, \hat v)` and carry the derived
        :math:`O(h)` counterterms (row :math:`a` = test function, constant
        :math:`\bar D`, :math:`h = \Delta t`):

        .. math::

           G_{ab} = \bigl\langle b_a\!\cdot\! A^{-1} b_b
             + \tfrac{h}{3}\,\bar D_{kl}\bigl(2\,\partial_{v_k} b_a\!\cdot\!
               A^{-1}\partial_{v_l} b_b + b_a\!\cdot\! A^{-1}
               \partial_{v_k}\partial_{v_l} b_b\bigr)
             - \tfrac{7h}{12}\,\Omega^{\bar D}[b_b] : A^{-1}\partial_v b_a
             \bigr\rangle,

           M_a = \bigl\langle \hat a\cdot A^{-1} b_a
             - \bar D A^{-1} : \partial_v b_a
             - 2 M_x h\, \bar D A^{-1} : \partial_x b_a \bigr\rangle,

        with :math:`\Omega^{\bar D}[f] = J\bar D - \bar D J^\top`,
        :math:`J_{kl} = \partial_{v_l} f_k`, and :math:`M_x = 7/18` the
        positional defect of :math:`\hat x = (x_{t-1}+x_t+x_{t+1})/3`.  The
        :math:`h/3` terms are the cusp of the velocity autocorrelation
        (:math:`\langle f(\hat v)\rangle = \langle f\rangle - \tfrac h3
        \bar D:\langle\partial_v^2 f\rangle`); the :math:`\Omega` term is the
        antisymmetric (gyroscopic) velocity-Jacobian part of the
        :math:`\hat a`–:math:`\hat v` noise cross-covariance.  The residual
        coefficient bias is :math:`O(h^2)` (verified on exact Gaussian
        moments of linear systems, anisotropic :math:`\bar D` included).

        Returns ``(G, G_omega, M)`` with the :math:`\Omega` part of the Gram
        separate, to be applied explicitly (evaluated at given coefficients):
        solving with :math:`G + G_\Omega` has a spurious pole where
        :math:`\tfrac{7h}{6}\bar D` reaches :math:`\langle\hat v\hat
        v^\top\rangle` (:math:`\gamma\Delta t` of order one on a damped
        trap), an artefact of truncating the expansion.
        """
        G_terms = [
            ("ipa,pq,iqb", ("b", "A", "b"), 1.0),
            ("kl,ikpa,pq,ilqb", ("D", "Dvb", "A", "Dvb"), 2.0 * h / 3.0),
            ("kl,ipa,pq,iklqb", ("D", "b", "A", "Dvvb"), h / 3.0),
        ]
        Om_terms = [
            ("imkb,ml,kp,ilpa", ("Dvb", "D", "A", "Dvb"), -7.0 * h / 12.0),
            ("km,imlb,kp,ilpa", ("D", "Dvb", "A", "Dvb"), 7.0 * h / 12.0),
        ]
        M_terms = [
            ("im,mn,ina", ("a", "A", "b"), 1.0),
            ("mn,no,imoa", ("D", "A", "Dvb"), -1.0),
            ("mn,no,imoa", ("D", "A", "Dxb"), -2.0 * _ULI_POSITIONAL_DEFECT * h),
        ]
        G, G_om, M = (
            integrate(self.data, self._entropy_kinematic_integrand(terms), reduce="sum",
                      chunk_target_bytes=self._chunk_target_bytes)
            for terms in (G_terms, Om_terms, M_terms)
        )
        return G, G_om, M

    def _entropy_dt_programs(self, h, *, C=None):
        r"""O(h) kinematic counterterms of the entropy functional.

        On the symmetric kinematics the plug-in objects carry, to first order
        in :math:`h`, :math:`\mathbb E\,\varphi^-_a/\tau = \langle F\cdot
        A^{-1} b^-_a\rangle + \langle\bar D A^{-1}:\partial_v b^-_a\rangle +
        h\,T_a` and :math:`\mathbb E\,G^{+-}_{ab}/\tau = \langle b^+_a\cdot
        A^{-1} b^-_b\rangle - \tfrac h3 \bar D:\langle\partial_v^2(b^+_a\cdot
        A^{-1} b^-_b)\rangle`, with :math:`T_a` the moment defect of
        :meth:`_entropy_force_system`.  Subtracting both from
        :math:`2C^\top\varphi^- - 2C^\top G^{+-}C` leaves, per unit time,

        .. math::

           \tfrac{2h}{3}\bar D:\bigl[\hat F^-\!\cdot A^{-1}\partial_v^2\hat F^-
             - \partial_v^2\hat F^+\!\cdot A^{-1}\hat F^-
             - 2\,\partial_v\hat F^+\!\cdot A^{-1}\partial_v\hat F^-\bigr]
           - 4M_x h\,\bar D A^{-1}:\partial_x\hat F^-
           + \tfrac{7h}{6}\,\Omega^{\bar D}[\hat F]:A^{-1}\partial_v\hat F^-
           + \tfrac{2h}{3}\,\bar D_{kl}(\bar D A^{-1})_{mn}\,
             \partial_{v_k}\partial_{v_l}\partial_{v_m}\hat F^-_n .

        The last term is the cusp of the Stratonovich term
        :math:`\langle\bar D A^{-1}:\partial_v F^-\rangle`, which the raw
        :math:`\varphi^-` carries at :math:`\hat v` (the force moments
        subtract it at :math:`\hat v` too, so it is absent from the fit).

        Returns ``(K, l)`` integrands (``iab`` / ``ia``) such that the
        correction is :math:`C^\top K C + l^\top C`, or with ``C`` one per-row
        scalar integrand.
        """
        quad = [
            ("kl,ipa,pq,iklqb", ("D", "b-", "A", "Dvvb-"), 2.0 * h / 3.0),
            ("kl,iklpa,pq,iqb", ("D", "Dvvb+", "A", "b-"), -2.0 * h / 3.0),
            ("kl,ikpa,pq,ilqb", ("D", "Dvb+", "A", "Dvb-"), -4.0 * h / 3.0),
            ("imka,ml,kp,ilpb", ("Dvb", "D", "A", "Dvb-"), 7.0 * h / 6.0),
            ("km,imla,kp,ilpb", ("D", "Dvb", "A", "Dvb-"), -7.0 * h / 6.0),
        ]
        lin = [
            ("kl,ikla", ("DA", "Dxb-"), -4.0 * _ULI_POSITIONAL_DEFECT * h),
            ("kl,mn,iklmna", ("D", "DA", "Dvvvb-"), 2.0 * h / 3.0),
        ]
        if C is not None:
            return self._entropy_kinematic_integrand(quad + lin, contract=C)
        return (self._entropy_kinematic_integrand(quad), self._entropy_kinematic_integrand(lin))

    def _entropy_block_error(self, C, n_blocks: int = 16, *, mode=None, dt_correction=None, influence=None):
        """Empirical block-variance error bar for the entropy plug-in.

        Evaluates the per-row plug-in ΔŜ contributions with the fitted
        coefficients held fixed (on the rows of the enclosing
        ``shared_rows`` block, masks and extras included), adds the per-frame
        ``influence`` of the coefficients' own fluctuation when given
        (:meth:`_force_influence_series` along the gradient of ΔŜ: the delta
        method), sums them over ``n_blocks`` contiguous windows of the frame
        axis (datasets laid end to end) and returns ``sqrt(K/(K-1) · K ·
        Var_k)`` — an error bar that includes the slowly-correlated current
        fluctuations the analytic (martingale) formula misses.  The windows
        partition the rows of the estimate, so their sums add up to ΔŜ (the
        influence rows sum to zero).  Returns ``None`` when a window would
        span fewer than 16 frames; callers fall back to the analytic bar.
        """
        T_total = sum(int(ds.T) for ds in self.data.datasets)
        block_len = T_total // n_blocks
        if block_len < 16:
            return None
        rows = integrate_rows(
            self.data, self._entropy_scalar_program(C, mode=mode, dt_correction=dt_correction),
            chunk_target_bytes=self._chunk_target_bytes,
        )
        offsets = np.cumsum([0] + [int(ds.T) for ds in self.data.datasets])
        vals = np.zeros(n_blocks)
        for ds_idx, (t_idx, Y) in list(rows.items()) + list((influence or {}).items()):
            k = np.clip((offsets[ds_idx] + np.asarray(t_idx)) // block_len, 0, n_blocks - 1)
            np.add.at(vals, k, np.asarray(Y, dtype=float))
        K = float(n_blocks)
        var_total = K * float(np.var(vals)) * K / (K - 1.0)
        return float(var_total ** 0.5)

    def _mean_v2_trace(self) -> float:
        """Time-average of |v̂|² (per row, summed over particles and components).

        Used for the γ̂ ≈ Tr(D̄)/⟨|v̂|²⟩ sampling-resolution heuristic; for
        multi-particle data the per-particle normalization cancels between
        numerator and denominator at the level of this order-of-magnitude
        check, so we normalize by the particle count.
        """
        mode = getattr(self, "__force_M_mode__", "symmetric")
        v_hat = self._get_v_hat(M_mode=mode)
        v_op = TimeOperand(v_hat, alias="v")
        prog = Integrand(times=[v_op], terms=[Term(eq="im,im->i", ops=("v", "v"))])
        total = float(
            integrate(
                self.data, prog, reduce="mean", weight_by_dt=False,
                chunk_target_bytes=self._chunk_target_bytes,
            )
        )
        n_particles = int(self.data.peek_row(require={"X"})["X"].shape[0])
        return total / max(n_particles, 1)

    def compute_force_error(self):
        """See :meth:`LangevinInferenceBase.compute_force_error`.  After a linear fit, also checks the path resolution
        of the basis (:meth:`_check_path_resolution`: a warning when the sampling does not resolve how features change
        along the motion, so that their coefficients are biased beyond their error bars) and, after
        ``preset='model-free'`` / ``'constant-noise'``, the localisation noise's share of the kinematics
        (:meth:`_check_noise_ratio`)."""
        super().compute_force_error()
        if self.metadata.get("force_method") != "linear":
            return
        self._check_path_resolution()
        if self.metadata.get("force_preset") in ("model-free", "constant-noise"):
            self._check_noise_ratio()

    def _check_noise_ratio(self) -> None:
        r"""Record the localisation noise's share of the kinematics and warn when it dominates at stride 1.

        :math:`\rho = 9\,\mathrm{tr}\,\Lambda / (2\,\mathrm{tr}\,\bar D\,h^3)` is the ratio of the noise variance of
        a position second difference to its Brownian part, at the fit's frame interval :math:`h`
        (``metadata["force_noise_ratio"]``).  At :math:`\rho \ge 1` the noise sets the error bars of the
        velocity-dependent coefficients, and since :math:`\rho` falls as ``stride**-3`` a coarser stride can be more
        precise; after a stride-1 fit the call then points to ``stride='auto'``.
        """
        try:
            h = self._frame_interval("noise ratio", self._force_fit_data())
            lam = float(np.trace(np.atleast_2d(np.asarray(self.Lambda, dtype=float))))
            dbar = float(np.trace(np.atleast_2d(np.asarray(self.diffusion_average, dtype=float))))
            rho = 4.5 * lam / (dbar * h ** 3)
        except Exception:                              # no constant D-bar / Lambda, or differing frame intervals
            return
        self.metadata["force_noise_ratio"] = float(rho)
        if rho >= 1.0 and getattr(self, "_force_stride", 1) == 1:
            warnings.warn(
                f"compute_force_error: localisation noise dominates the kinematics at this sampling (rho = 9 tr Lambda "
                f"/ (2 tr D h^3) = {rho:.3g}: the noise variance of a position second difference is {rho:.3g}x its "
                "Brownian part).  The error bars of the velocity-dependent coefficients are then set by the noise; "
                "rho falls as stride**-3, and infer_force_linear(..., stride='auto') picks the stride with the "
                "smallest predicted error.  metadata['force_noise_ratio'].", UserWarning, stacklevel=2)

    def _force_influence_series(self, g, support) -> dict:
        r"""Per-frame influence of the force coefficients on :math:`g\cdot\hat C_S` (delta method):
        ``{dataset: (frames, values)}``, rows whose sum over frames is the linearised error of :math:`g\cdot
        \hat C_S`, summed over the particles of each frame.

        :math:`\hat C_S` is the scorer's restricted estimator on ``support``, :math:`G_{SS}^{-1} M_S`.  After
        ``preset='model-free'`` / ``'constant-noise'`` (scorer :math:`(F\hat C, F)`): the fit's long-run influence
        rows (the rows of its sandwich covariance) projected by :math:`F_{:S} F_{SS}^{-1} g`.  Otherwise the rows
        of the normal equations, :math:`G_{SS}^{-\top} g \cdot (m_t - G_t \hat C)_S`.
        """
        S = np.asarray(support)
        g = np.asarray(g, dtype=float)
        st = getattr(self, "_force_longrun_state", None)
        if st is not None:
            from SFI.inference import _uli_constant_noise, _uli_model_free

            F = np.asarray(self.force_fisher_full, dtype=float)
            v = F[:, S] @ np.linalg.solve(F[np.ix_(S, S)], g)
            with self._structural_scope(self.force_basis):
                if st["preset"] == "model-free":
                    rows = _uli_model_free.influence_series(
                        self._force_fit_data(), self.force_basis, st["A_inv"], st["Lam"], st["state"], v[None, :],
                        chunk_target_bytes=self._chunk_target_bytes)
                else:
                    rows = _uli_constant_noise.influence_series(
                        self._force_fit_data(), self.force_basis, st["state"], v[None, :],
                        chunk_target_bytes=self._chunk_target_bytes)
            return {ds: (np.asarray(t), np.asarray(y, dtype=float)[:, 0]) for ds, (t, y) in rows.items()}
        G = np.asarray(self.force_G_full, dtype=float)
        w = np.zeros(G.shape[0])
        w[S] = np.linalg.solve(G[np.ix_(S, S)].T, g)
        C = np.asarray(self.force_coefficients_full, dtype=float)
        # psi_t = m_t - G_t C with G = (sum of the Gram program's rows)^T (the Gram is returned transposed)
        moments = self._force_moments(program_only=True)
        mode = getattr(self, "__force_M_mode__", "symmetric")
        w_pref = {"symmetric": 1.0, "early": 1.0 / 3.0, "anticipated": 0.0}[mode]
        progs = [_contract_features(self._force_G_matrix(program_only=True), [C, w], scale=-1.0),
                 _contract_features(moments[0], [w])]
        if len(moments) > 1 and w_pref:
            progs.append(_contract_features(moments[1], [w], scale=-w_pref))
        out = {}
        with self._structural_scope(self.force_basis), shared_rows(self._force_linear_frames()):
            for prog in progs:
                for ds, (t, y) in integrate_rows(self.data, prog, chunk_target_bytes=self._chunk_target_bytes).items():
                    t0, y0 = out.get(ds, (np.asarray(t), 0.0))
                    out[ds] = (t0, y0 + np.asarray(y, dtype=float))
        return out

    def _entropy_coefficient_covariance(self, support: str):
        """Coefficient covariance on the entropy production's support: the restricted estimator's (inverse selection
        metric on the active support) for ``"current"``, the full fit's for ``"full"``; None before any fit."""
        if support == "current":
            return getattr(self, "force_G_pinv", None)
        fisher = getattr(self, "force_fisher_full", None)
        G = fisher if fisher is not None else getattr(self, "force_G_full", None)
        return None if G is None else stable_pinv(G)

    @staticmethod
    def _psd_rank(G, rtol: float = 1e-5) -> int:
        """Numerical rank of a (nominally PSD) Gram matrix via eigvalsh.

        The tolerance is calibrated for float32 extensive sums: parity-even
        features cancel in the four-term ``G^{--}`` construction only to
        roundoff, leaving spurious eigenvalues ~1e-7 of the largest —
        comfortably below 1e-5 — while genuinely independent odd features
        sit orders of magnitude above it.
        """
        G = jnp.asarray(G)
        if G.size == 0:
            return 0
        w = jnp.linalg.eigvalsh(0.5 * (G + G.T))
        wmax = float(jnp.max(jnp.abs(w)))
        if wmax <= 0.0:
            return 0
        return int(jnp.sum(w > rtol * wmax))

    def _diffusion_G_matrix(self, *, program_only: bool = False, return_measure: bool = False) -> jnp.ndarray:
        # Diffusion is per-point: weight the projection per-point (weight_by_dt=False).
        return self.__G_matrix__(
            self.diffusion_basis,
            self.diffusion_basis,
            self.__diffusion_G_mode__,
            "imna,imnb->iab",
            weight_by_dt=False,
            program_only=program_only,
            return_measure=return_measure,
        )

    def _diffusion_basis_operand(self) -> ExprOperand:
        """Diffusion basis at the kinematics (X_t, V_t) of the chosen local estimator."""
        method = getattr(self, "__diffusion_M_mode__", None)
        if method is None:
            raise RuntimeError("Missing __diffusion_M_mode__. Call infer_diffusion_linear() first.")

        if method == "noisy":
            x_hat = _X_noisy_uli
            v_hat = _V_noisy_uli
        elif method == "MSD":
            # Reuse the symmetric ULI reconstruction
            x_hat = _X_sym_uli
            v_hat = _V_sym_uli
        elif method == "WeakNoise":
            x_hat = _X_weaknoise_uli
            v_hat = velocity("dX", "dt")
        else:
            raise KeyError(f"Unknown underdamped diffusion moment method: {method!r}")

        return ExprOperand(expr=self.diffusion_basis, x=x_hat, v=v_hat, alias="B")

    def _diffusion_moments(self, *, program_only: bool = False) -> jnp.ndarray:
        """
        ULI diffusion linear moments.

        For each method, define kinematics (X_t, V_t) and use the corresponding instantaneous
        diffusion estimator D_inst(t):

            noisy:
                X_t = 0.25*(X + X_minus + X_plus + X_plusplus)
                V_t = (4 dX + dX_plus + dX_minus) / (6 dt)
            MSD:
                X_t = (X + X_minus + X_plus)/3
                V_t = (dX + dX_minus)/(2 dt)
            WeakNoise:
                X_t = (X + X_plus)/2
                V_t = dX/dt

        Then:
            M_a = < B_a(X_t, V_t) : D_inst(t) >
                = sum_t sum_i  einsum('imna,imn->ia', B, D_inst)
        """
        method = getattr(self, "__diffusion_M_mode__", None)
        B = self._diffusion_basis_operand()
        logger.debug("Computing diffusion linear moments (method=%s).", method)

        # Instantaneous diffusion estimator matching the method string
        D_op = self.get_diffusion_timeop(method)

        prog = Integrand(
            exprs=[B],
            times=[D_op],
            terms=[Term(eq="imna,imn->ia", ops=("B", D_op.alias))],
        )
        # Per-point (weight_by_dt=False): each increment's diffusion estimate counts equally.
        if program_only:
            return prog
        return integrate(self.data, prog, reduce="sum", weight_by_dt=False,
                         chunk_target_bytes=self._chunk_target_bytes)

    def _update_force_inferred(self) -> None:
        """
        Materialize fitted force as SF and wrap in InferenceResultSF.
        """
        P: PSF = self.force_basis.to_psf()
        theta = {"coeff": jnp.asarray(self.force_coefficients_full)}
        sf = SF(P, theta)

        # the preset that ran; the mode triple only describes the three-frame (legacy) presets (the new ones keep
        # symmetric kinematics internally for downstream read-outs, but their design is their own)
        preset = self.metadata.get("force_preset")
        own_design = preset in ("model-free", "constant-noise")
        meta = dict(
            kind="force",
            preset=preset,
            design=self.metadata.get("force_design") if own_design else None,
            modes=None if own_design else dict(
                M=getattr(self, "__force_M_mode__", None),
                G=getattr(self, "__force_G_mode__", None),
            ),
            diffusion_method=(self.metadata.get("force_noise_correction") if own_design
                              else getattr(self, "__force_diffusion_method__", None)),
            A_inv=jnp.asarray(getattr(self, "A_inv", None)) if hasattr(self, "A_inv") else None,
            basis_features=int(getattr(self.force_basis, "n_features", 0)),
            basis_labels=getattr(self.force_basis, "labels", None),
        )
        # New coefficients: their covariance is set by compute_force_error
        # (sparsify_force refreshes it), never inherited from previous ones.
        self.force_inferred = InferenceResultSF(sf, param_cov=None, meta=meta)

    def _update_diffusion_inferred(self) -> None:
        """
        Materialize fitted diffusion as SF and wrap in InferenceResultSF.
        """
        if self.diffusion_basis is None:
            raise RuntimeError("_update_diffusion_inferred called before diffusion was fitted.")
        P: PSF = self.diffusion_basis.to_psf()
        theta = {"coeff": jnp.asarray(self.diffusion_coefficients_full)}
        sf = SF(P, theta)

        meta = dict(
            kind="diffusion",
            modes=dict(
                M=getattr(self, "__diffusion_M_mode__", None),
                G=getattr(self, "__diffusion_G_mode__", None),
            ),
            A_inv=jnp.asarray(getattr(self, "A_inv", None)) if hasattr(self, "A_inv") else None,
            basis_features=int(getattr(self.diffusion_basis, "n_features", 0)),
            basis_labels=getattr(self.diffusion_basis, "labels", None),
        )
        # New coefficients: their covariance is set by compute_diffusion_error
        # (sparsify_diffusion refreshes it), never inherited from previous ones.
        self.diffusion_inferred = InferenceResultSF(sf, param_cov=None, meta=meta)

    # ------------------------------ shared helpers ------------------------------ #

    def __G_matrix__(
        self,
        b_left: callable,
        b_right: callable,
        G_mode: str,
        einsum_string: str,
        subsampling: int = 1,
        weight_by_dt: bool = True,
        program_only: bool = False,
        return_measure: bool = False,
    ) -> jnp.ndarray:
        """
        ULI Gram matrix.

        Uses secant velocities from raw displacements:
          V(t)      = dX/dt
          V_minus(t)= dX_minus/dt
          V_plus(t) = dX_plus/dt

        Modes — the returned Gram is the transpose Gᵀ of the tabulated outer
        product.  The averaging is asymmetric in the left/right factors, and
        Gᵀ is the better-conditioned regressor, so it is the canonical form:

        rectangle:   < bL(X, V) ⊗ bR(X, V) >
        shift:       < bL(X, V) ⊗ bR(X_minus, V_minus) >
        trapeze:     < bL(X, V) ⊗ 0.5*(bR(X, V) + bR(X_minus, V_minus)) >
        doubleshift: < bL(X_plus, V_plus) ⊗ bR(X_minus, V_minus) >
        """
        logger.debug(
            "Computing ULI G matrix (mode=%s) with einsum: %s",
            G_mode,
            einsum_string,
        )

        # Rectangle program
        BL = ExprOperand(expr=b_left, x=stream("X"), v=velocity("dX", "dt"), alias="BL")
        BR0 = ExprOperand(expr=b_right, x=stream("X"), v=velocity("dX", "dt"), alias="BR0")
        prog_rect = Integrand(exprs=[BL, BR0], terms=[Term(eq=einsum_string, ops=("BL", "BR0"))])

        if G_mode == "rectangle":
            prog = prog_rect

        elif G_mode in ("trapeze", "shift", "doubleshift"):
            BRm = ExprOperand(
                expr=b_right,
                x=stream("X_minus"),
                v=velocity("dX_minus", "dt"),
                alias="BRm",
            )
            prog_shift = Integrand(exprs=[BL, BRm], terms=[Term(eq=einsum_string, ops=("BL", "BRm"))])

            if G_mode == "shift":
                prog = prog_shift
            elif G_mode == "trapeze":
                prog = 0.5 * (prog_rect + prog_shift)
            else:  # doubleshift
                BLp = ExprOperand(
                    expr=b_left,
                    x=stream("X_plus"),
                    v=velocity("dX_plus", "dt"),
                    alias="BLp",
                )
                prog = Integrand(exprs=[BLp, BRm], terms=[Term(eq=einsum_string, ops=("BLp", "BRm"))])

        else:
            raise KeyError(f"Wrong G_mode argument for ULI: {G_mode}")
        if program_only:
            return prog

        # The ULI Gram is returned transposed (Gᵀ): the averaging is asymmetric
        # in the (left, right) factors and Gᵀ is the better-conditioned regressor.
        G = integrate(
            self.data,
            prog,
            reduce="sum",
            reduce_over_particles=True,
            subsampling=subsampling,
            weight_by_dt=weight_by_dt,
            chunk_target_bytes=self._chunk_target_bytes,
            return_measure=True,
        )
        G, measure = G
        # ``integrate`` returns the scalar ``0.0`` when the plan has no chunks,
        # i.e. the collection yielded no valid frames for this integrand. Feeding
        # that scalar to ``swapaxes`` below would raise a cryptic
        # "index -2 is out of bounds for axis 0 with size 0". Surface the real
        # cause instead.
        if jnp.ndim(G) < 2:
            raise ValueError(
                f"ULI Gram integration (G_mode={G_mode!r}) found no valid frames: "
                "the collection produced zero usable rows for this basis, so the "
                "Gram collapsed to a scalar instead of an (i, a, b) array. Common "
                "causes: the trajectory is too short for the requested stencil "
                "(secant velocities need a neighbouring frame), or — for an "
                "interaction/structural basis — the collection is missing the "
                "reserved structural extras the basis needs (frequent with "
                "bootstrapped collections built without those extras). Verify the "
                "collection has valid frames and carries the extras the basis requires."
            )
        G = jnp.swapaxes(G, -1, -2)
        return (G, measure) if return_measure else G

    # ------------------------------ diffusion timeops ------------------------------ #

    def _build_diffusion_timeoperands(self) -> None:
        if hasattr(self, "_diff_ops"):
            return
        from SFI.inference._uli_model_free import _d_t

        self._diff_ops = {
            "model-free": TimeOperand(_d_t, alias="D_model_free"),   # the model-free force design's own stencil
            "MSD": TimeOperand(_D_msd_uli, alias="D_msd"),
            "WeakNoise": TimeOperand(_D_weaknoise_uli, alias="D_weaknoise"),
            "noisy": TimeOperand(_D_noisy_uli, alias="D_noisy"),
            "Lambda": TimeOperand(_Lambda_uli, alias="Lambda"),
        }

    def get_diffusion_timeop(self, method: str) -> TimeOperand:
        self._build_diffusion_timeoperands()
        try:
            return self._diff_ops[method]  # type: ignore[attr-defined]
        except KeyError as e:
            raise KeyError(f"Unknown underdamped diffusion estimator method: {method}") from e

    # ------------------------------ kinematics selectors ------------------------------ #

    def _build_kinematics_timeoperands(self) -> None:
        if hasattr(self, "_kin_ops"):
            return
        self._kin_ops = {
            "x": {
                "symmetric": _X_sym_uli,
                "early": _X_early_uli,
                "anticipated": _X_anticipated_uli,
            },
            "v": {
                "symmetric": _V_sym_uli,
                "early": _V_early_uli,
                "anticipated": _V_anticipated_uli,
            },
            "a": {
                "symmetric": _A_sym_uli,
                "early": _A_sym_uli,
                "anticipated": _A_anticipated_uli,
            },
        }

    def _get_x_hat(self, *, M_mode: str, at: str = "t") -> TimeOp:
        if at != "t":
            raise NotImplementedError("x_hat shifting not implemented yet (only at='t').")
        self._build_kinematics_timeoperands()
        return self._kin_ops["x"][M_mode]  # type: ignore[index]

    def _get_v_hat(self, *, M_mode: str, at: str = "t") -> TimeOp:
        if at != "t":
            raise NotImplementedError("v_hat shifting not implemented yet (only at='t').")
        self._build_kinematics_timeoperands()
        return self._kin_ops["v"][M_mode]  # type: ignore[index]

    def _get_a_hat(self, *, M_mode: str, at: str = "t") -> TimeOp:
        if at != "t":
            raise NotImplementedError("a_hat shifting not implemented yet (only at='t').")
        self._build_kinematics_timeoperands()
        return self._kin_ops["a"][M_mode]  # type: ignore[index]


# -------------------- Underdamped (ULI) kinematics as TimeOps -------------------- #
# .. physics:: ULI kinematic reconstructions
#    :label: uli-kinematics
#    :category: Kinematics
#
# The underdamped inference reconstructs (x̂, v̂, â) from observed positions
# via finite differences.  Three modes:
#
# Symmetric:   x̂ = (x_{t-1}+x_t+x_{t+1})/3,   v̂ = (dX+dX⁻)/(2dt),   â = (dX−dX⁻)/dt²
# Early:       x̂ = x_t,                          v̂ = dX⁻/dt
# Anticipated: x̂ = (x_t+x_{t+1}+x_{t+2})/3,    â = (dX⁺−dX)/dt²


@timeop(name="X_sym_uli")
def _X_sym_uli(**streams):
    r"""
    .. physics:: Symmetric ULI kinematic reconstruction
       :label: uli-kinematics-symmetric
       :category: Kinematics

       .. math::

          \\hat x(t) = \\tfrac{1}{3}\\bigl[x_{t-1}+x_t+x_{t+1}\\bigr],
          \\quad
          \\hat v(t) = \\frac{\\mathrm{d}X_t+\\mathrm{d}X_{t-1}}{2\\,\\mathrm{d}t},
          \\quad
          \\hat a(t) = \\frac{\\mathrm{d}X_t - \\mathrm{d}X_{t-1}}{\\mathrm{d}t^2}
    """
    # x̂(t) = (x(t-1) + x(t) + x(t+1)) / 3
    return (streams["X"] + streams["X_minus"] + streams["X_plus"]) / 3.0


_X_sym_uli._requires = frozenset({"X", "X_minus", "X_plus"})  # type: ignore[attr-defined]


@timeop(name="X_early_uli")
def _X_early_uli(**streams):
    # x̂(t) = x(t)
    return streams["X"]


_X_early_uli._requires = frozenset({"X"})  # type: ignore[attr-defined]


@timeop(name="X_anticipated_uli")
def _X_anticipated_uli(**streams):
    # x̂(t) = (x(t) + x(t+1) + x(t+2)) / 3
    return (streams["X"] + streams["X_plus"] + streams["X_plusplus"]) / 3.0


_X_anticipated_uli._requires = frozenset({"X", "X_plus", "X_plusplus"})  # type: ignore[attr-defined]


@timeop(name="V_sym_uli")
def _V_sym_uli(**streams):
    # v̂(t) = (dX(t) + dX_minus(t)) / (2 dt)
    dt = streams["dt"][..., None, None]
    return 0.5 * (streams["dX"] + streams["dX_minus"]) / dt


_V_sym_uli._requires = frozenset({"dX", "dX_minus", "dt"})  # type: ignore[attr-defined]


@timeop(name="V_early_uli")
def _V_early_uli(**streams):
    # v̂(t) = dX_minus(t) / dt
    dt = streams["dt"][..., None, None]
    return streams["dX_minus"] / dt


_V_early_uli._requires = frozenset({"dX_minus", "dt"})  # type: ignore[attr-defined]


@timeop(name="V_anticipated_uli")
def _V_anticipated_uli(**streams):
    # v̂(t) = dX_minus(t) / dt
    dt = streams["dt"][..., None, None]
    return streams["dX_minus"] / dt


_V_anticipated_uli._requires = frozenset({"dX_minus", "dt"})  # type: ignore[attr-defined]


@timeop(name="A_sym_uli")
def _A_sym_uli(**streams):
    # â(t) = (dX(t) - dX_minus(t)) / dt^2
    dt = streams["dt"][..., None, None]
    return (streams["dX"] - streams["dX_minus"]) / (dt**2)


_A_sym_uli._requires = frozenset({"dX", "dX_minus", "dt"})  # type: ignore[attr-defined]


@timeop(name="A_anticipated_uli")
def _A_anticipated_uli(**streams):
    # â(t) = (dX_plus(t) - dX(t)) / dt^2
    dt = streams["dt"][..., None, None]
    return (streams["dX_plus"] - streams["dX"]) / (dt**2)


_A_anticipated_uli._requires = frozenset({"dX_plus", "dX", "dt"})  # type: ignore[attr-defined]

# -------------------- Underdamped (ULI) diffusion kinematics as TimeOps -------------------- #


@timeop(name="X_noisy_uli")
def _X_noisy_uli(**streams):
    # X_t (noisy diffusion): 0.25*(X + X_minus + X_plus + X_plusplus)
    return 0.25 * (streams["X"] + streams["X_minus"] + streams["X_plus"] + streams["X_plusplus"])


_X_noisy_uli._requires = frozenset({"X", "X_minus", "X_plus", "X_plusplus"})  # type: ignore[attr-defined]


@timeop(name="V_noisy_uli")
def _V_noisy_uli(**streams):
    # V_t (noisy diffusion): (4 dX + dX_plus + dX_minus) / (6 dt)
    dt = streams["dt"][..., None, None]
    return (4.0 * streams["dX"] + streams["dX_plus"] + streams["dX_minus"]) / (6.0 * dt)


_V_noisy_uli._requires = frozenset({"dX", "dX_plus", "dX_minus", "dt"})  # type: ignore[attr-defined]


@timeop(name="X_weaknoise_uli")
def _X_weaknoise_uli(**streams):
    # X_t (WeakNoise diffusion): 0.5*(X + X_plus)
    return 0.5 * (streams["X"] + streams["X_plus"])


_X_weaknoise_uli._requires = frozenset({"X", "X_plus"})  # type: ignore[attr-defined]

# -------------------- Underdamped (ULI) diffusion estimators as TimeOps -------------------- #


def _symmetrize_imn(M: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (M + jnp.swapaxes(M, -1, -2))


@timeop(name="D_msd_uli")
def _D_msd_uli(**streams):
    r"""
    ULI 'MSD' instantaneous diffusion estimator:
        D = (3/4) * ( (dX - dX_minus) ⊗ (dX - dX_minus) ) / dt^3
    Returns (N, d, d).

    .. physics:: MSD diffusion estimator (underdamped)
       :label: D-msd-underdamped
       :category: Estimator

       .. math::

          \hat D_{\text{MSD}}^{\text{ULI}}(t)
          = \frac{3}{4}\,
            \frac{(\mathrm{d}X_t - \mathrm{d}X_{t-1})
            \otimes (\mathrm{d}X_t - \mathrm{d}X_{t-1})}
            {\mathrm{d}t^3}
    """
    dX = streams["dX"]
    dXm = streams["dX_minus"]
    ddX = dX - dXm
    dt = streams["dt"][..., None, None]
    return 0.75 * jnp.einsum("im,in->imn", ddX, ddX) / (dt**3)


_D_msd_uli._requires = frozenset({"dX", "dX_minus", "dt"})  # type: ignore[attr-defined]


@timeop(name="D_weaknoise_uli")
def _D_weaknoise_uli(**streams):
    r"""
    ULI 'WeakNoise' estimator:
        D = (1/2) * ( (2 dX - dX_minus - dX_plus) ⊗ (2 dX - dX_minus - dX_plus) ) / dt^3
    Returns (N, d, d).

    .. physics:: Weak-noise diffusion estimator (underdamped)
       :label: D-weaknoise-underdamped
       :category: Estimator

       .. math::

          \hat D_{\text{WN}}^{\text{ULI}}(t)
          = \frac{1}{2}\,
            \frac{(2\,\mathrm{d}X_t - \mathrm{d}X_{t-1} - \mathrm{d}X_{t+1})
            \otimes (\cdots)}{\mathrm{d}t^3}
    """
    dX = streams["dX"]
    dXm = streams["dX_minus"]
    dXp = streams["dX_plus"]
    u = 2.0 * dX - dXm - dXp
    dt = streams["dt"][..., None, None]
    return 0.5 * jnp.einsum("im,in->imn", u, u) / (dt**3)


_D_weaknoise_uli._requires = frozenset({"dX", "dX_minus", "dX_plus", "dt"})  # type: ignore[attr-defined]


@timeop(name="D_noisy_uli")
def _D_noisy_uli(**streams):
    r"""
    ULI 'noisy' diffusion estimator:
        D = (3 / (11 dt^3)) * sym( -a + b + c - 3d + e + f )
    with:
        a = dX ⊗ dX
        b = dX_minus ⊗ dX_minus
        c = dX_plus ⊗ dX_plus
        d = dX_plus ⊗ dX_minus
        e = dX ⊗ dX_plus
        f = dX ⊗ dX_minus
    Returns (N, d, d).

    .. physics:: Noisy diffusion estimator (underdamped)
       :label: D-noisy-underdamped
       :category: Estimator

       .. math::

          \hat D_{\text{noisy}}^{\text{ULI}}(t)
          = \frac{3}{11\,\mathrm{d}t^3}\,\operatorname{sym}\!
            \bigl[-a + b + c - 3d + e + f\bigr]

       where :math:`a = \mathrm{d}X_t\otimes\mathrm{d}X_t`,
       :math:`b = \mathrm{d}X_{t-1}\otimes\mathrm{d}X_{t-1}`, etc.
       Optimally handles both signal and localization noise.

       Non-uniform sampling: two interval-pattern effects are handled.
       The stencil's *ballistic* cancellation — the :math:`\langle v^2
       \rangle` terms sum to :math:`Q(u,v,w) = -u^2+v^2+w^2-3wv+uw+uv`
       with :math:`(u,v,w) = (\mathrm{d}t, \mathrm{d}t^-, \mathrm{d}t^+)`,
       zero only at equal intervals — is restored by subtracting
       :math:`Q\,\widehat{v^2}` with the η-clean velocity-square estimate
       :math:`\widehat{v^2} = \mathrm{sym}(\mathrm{d}X^+\!\otimes
       \mathrm{d}X^-)/(\mathrm{d}t^+ \mathrm{d}t^-)` (no shared
       localization noise, so the Λ cancellation — which is
       interval-independent — is untouched).  The :math:`\mathrm{d}t^3`
       normalisation uses the local three-interval mean.  Both corrections
       vanish *bitwise* at uniform sampling; under jitter the estimator is
       initialisation-grade (the exact-core likelihood profile refines
       :math:`\hat D`).
    """
    dX = streams["dX"]
    dXm = streams["dX_minus"]
    dXp = streams["dX_plus"]

    a = jnp.einsum("im,in->imn", dX, dX)
    b = jnp.einsum("im,in->imn", dXm, dXm)
    c = jnp.einsum("im,in->imn", dXp, dXp)
    d = jnp.einsum("im,in->imn", dXp, dXm)
    e = jnp.einsum("im,in->imn", dX, dXp)
    f = jnp.einsum("im,in->imn", dX, dXm)

    M = (-1.0) * a + (1.0) * b + (1.0) * c + (-3.0) * d + (1.0) * e + (1.0) * f
    M = _symmetrize_imn(M)

    dt = streams["dt"][..., None, None]
    dtm = streams["dt_minus"][..., None, None]
    dtp = streams["dt_plus"][..., None, None]
    # ballistic-leakage correction: Q = −dt² + dt⁻² + dt⁺² − 3dt⁺dt⁻
    # + dt·dt⁺ + dt·dt⁻, written in the exact difference form
    # δ⁻² + δ⁺² − 3δ⁻δ⁺ (δ± = dt± − dt) so that Q ≡ 0.0 bitwise at equal
    # intervals; the η-clean dX⁺⊗dX⁻ estimate keeps the
    # localization-noise cancellation intact.
    dv, dw = dtm - dt, dtp - dt
    Q = dv * dv + dw * dw - 3.0 * dv * dw
    M = M - Q * _symmetrize_imn(d) / (dtp * dtm)
    # local 3-interval mean for the dt³ normalisation (bitwise dt at
    # uniform sampling: the correction term is exactly 0.0 there)
    dt_bar = dt + ((dtm - dt) + (dtp - dt)) / 3.0
    return (3.0 / 11.0) * M / (dt_bar**3)


_D_noisy_uli._requires = frozenset({"dX", "dX_minus", "dX_plus", "dt",
                                    "dt_minus", "dt_plus"})  # type: ignore[attr-defined]


@timeop(name="Lambda_uli")
def _Lambda_uli(**streams):
    r"""
    ULI 'Lambda' instantaneous measurement-noise estimator:
        Λ = sym( 10a + b + c + 8d - 10e - 10f ) / 44
    with the same (a..f) definitions as in _D_noisy_uli.
    Returns (N, d, d).

    .. physics:: Measurement noise estimator (underdamped)
       :label: Lambda-underdamped
       :category: Estimator

       .. math::

          \hat\Lambda^{\text{ULI}}
          = \frac{1}{44}\,\operatorname{sym}\!
            \bigl[10a + b + c + 8d - 10e - 10f\bigr]

       Same displacement products :math:`(a\ldots f)` as the noisy
       diffusion estimator.  Extracts localization noise for
       underdamped systems.
    """
    dX = streams["dX"]
    dXm = streams["dX_minus"]
    dXp = streams["dX_plus"]

    a = jnp.einsum("im,in->imn", dX, dX)
    b = jnp.einsum("im,in->imn", dXm, dXm)
    c = jnp.einsum("im,in->imn", dXp, dXp)
    d = jnp.einsum("im,in->imn", dXp, dXm)
    e = jnp.einsum("im,in->imn", dX, dXp)
    f = jnp.einsum("im,in->imn", dX, dXm)

    M = (10.0) * a + (1.0) * b + (1.0) * c + (8.0) * d + (-10.0) * e + (-10.0) * f
    return _symmetrize_imn(M) / 44.0


_Lambda_uli._requires = frozenset({"dX", "dX_minus", "dX_plus"})  # type: ignore[attr-defined]
