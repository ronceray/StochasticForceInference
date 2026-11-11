"""
SFI.inference.sparse.result — Sparsity result container
=======================================================

:class:`SparsityResult` is the return type of every search strategy.
It stores the Pareto front (best info / support / coefficients per
cardinality *k*) and provides information-criterion selection.

Supported information criteria
------------------------------
* **AIC** — Akaike (1974), penalty *k*.
* **BIC** — Schwarz (1978), penalty (k/2) ln τ.  Uses the
  continuous-time formulation of Gerardos & Ronceray (2025).
* **EBIC** — Chen & Chen (2008), BIC + 2 γ ln C(n₀, k).
* **PASTIS** — Gerardos & Ronceray (2025), penalty k ln(n₀/p₀).
* **SIC** — Secret Information Criterion (unpublished, Ronceray),
  penalty k ln(I_total).

When the search runs over *units* (protected terms and groups, see
:mod:`SFI.inference.sparse.units`), PASTIS charges each unit of
:math:`m` parameters :func:`pastis_unit_penalty`, AIC, BIC and SIC count
parameters, and EBIC's combinatorial term counts units.
"""

from __future__ import annotations

import functools
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import jax.numpy as jnp
import numpy as np

logger = logging.getLogger(__name__)

Array = jnp.ndarray


def pastis_unit_penalty(m: int, n0: int, p_param: float) -> float:
    r"""PASTIS penalty of one candidate unit of ``m`` parameters.

    .. physics:: PASTIS penalty of a group of parameters
       :label: pastis-group-penalty
       :category: Model selection

       A spurious unit of :math:`m` parameters gains
       :math:`\Delta\mathcal I\sim\tfrac12\chi^2_m` (Wilks).  PASTIS's
       :math:`\ln(n_0/p_0)` is the exact :math:`\tfrac12\chi^2_1` quantile
       at the per-candidate level :math:`q_1 =
       \operatorname{erfc}\sqrt{\ln(n_0/p_0)}`; a unit of any size is
       given the same false-inclusion probability:

       .. math::

          \Delta_m = Q^{-1}\!\Big(\tfrac m2,\ \operatorname{erfc}\sqrt{\ln(n_0/p_0)}\Big),
          \qquad Q(a,x) = \frac{\Gamma(a,x)}{\Gamma(a)},

       so that :math:`\Delta_1 = \ln(n_0/p_0)` (the PASTIS penalty) and
       :math:`\Delta_2 = -\ln\operatorname{erfc}\sqrt{\ln(n_0/p_0)}`.  The
       probability of selecting a superfluous unit is then
       :math:`1-(1-q_1)^{n_0-n^\ast}` for independent units, whatever
       their sizes, with :math:`n_0` the number of candidate units.

    Parameters
    ----------
    m : int
        Degrees of freedom of the unit (its number of parameters).
    n0 : int
        Number of candidate units of the search.
    p_param : float
        PASTIS significance level :math:`p_0`.

    Returns
    -------
    float
        The information (nats) the unit must add to enter the model.
    """
    return _pastis_unit_penalty(int(m), n0, p_param)


@functools.lru_cache(maxsize=512)
def _pastis_unit_penalty(m: int, n0, p_param) -> float:
    if m < 1:
        raise ValueError(f"A unit has at least one parameter (got m={m}).")
    L = math.log(n0 / p_param)
    if m == 1:
        return L
    if not L > 0:
        raise ValueError(f"PASTIS penalises groups only for p < n0 (got n0={n0}, p={p_param}).")
    from scipy.special import erfc, gammainccinv

    return float(gammainccinv(0.5 * m, erfc(math.sqrt(L))))


def _log_comb(n: int, k: int) -> float:
    """log C(n, k) via lgamma — exact for integer args."""
    if k < 0 or k > n:
        return 0.0
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _ic_penalty_counts(name: str, counts: Dict[int, int], *, n0: int, p_param, tau, gamma: float,
                       total_info: float) -> float:
    """Penalty of a model holding ``counts[m]`` units of ``m`` parameters (unit-level search).

    PASTIS: :func:`pastis_unit_penalty` per unit.  AIC, BIC and SIC: per
    parameter.  EBIC: BIC plus ``2 γ ln C(n0, k)`` over the ``k`` units.
    """
    k = sum(counts.values())
    dof = sum(m * c for m, c in counts.items())
    if name == "AIC":
        return float(dof)
    if name in ("BIC", "EBIC"):
        if tau is None:
            raise ValueError(
                f"Criterion {name!r} requires the total trajectory time 'tau'.  Pass tau=<float> to select_by_ic()."
            )
        penalty = 0.5 * dof * math.log(tau)
        if name == "EBIC":
            penalty += 2.0 * gamma * _log_comb(n0, k)
        return penalty
    if name == "PASTIS":
        return sum(c * pastis_unit_penalty(m, n0, p_param) for m, c in sorted(counts.items()))
    if name == "SIC":
        return dof * math.log(total_info) if total_info > 0 else math.inf
    raise ValueError(f"Unknown criterion {name!r}")


@dataclass(frozen=True)
class SparsityResult:
    """Frozen container for the output of a sparsity search.

    Attributes
    ----------
    p : int
        Total number of candidate basis functions.
    total_info : float
        Information gain of the full (dense) model.
    method : str
        Name of the strategy that produced this result (e.g.
        ``"beam"``, ``"greedy"``, ``"stlsq"``, ``"lasso"``).
    best_info_by_k : list[float]
        ``best_info_by_k[k]`` is the highest information gain found
        among all explored supports of cardinality *k*.  Unexplored
        cardinalities are ``-inf``.
    best_support_by_k : list[list[int]]
        The support achieving ``best_info_by_k[k]``.
    best_coeffs_by_k : list[Array | None]
        The corresponding coefficient vector.
    second_info_by_k : list[float]
        Second-best information gain per *k* (for robustness
        diagnostics).  May be all ``-inf`` if the strategy does not
        track runner-ups.
    second_support_by_k : list[list[int]]
        Support achieving the second-best info per *k*.
    selection : dict
        Settings of the final selection (``criterion``, ``p_param``,
        ``tau``), filled in by ``sparsify_force``.
    units : tuple of tuple of int or None
        Unit-level search only (``sparsify_force(protected=...,
        groups=...)``): the function indices of each candidate unit.
        ``None`` for a plain search over functions.  In a unit-level
        search ``p`` is the number of candidate units, *k* counts units,
        every information is the gain over the protected-only model, and
        supports are function indices of the basis, protected functions
        included.
    unit_names : tuple of str
        Unit-level search only: the name of each unit.
    unit_dof : tuple of int
        Unit-level search only: the degrees of freedom of each unit (its
        rank on the data given the protected functions).
    protected : tuple of int
        Unit-level search only: the functions present in every model.
    protected_info : float
        Unit-level search only: the information of the protected-only
        model (the offset of every ``best_info_by_k`` entry).
    n_features : int or None
        Unit-level search only: the number of basis functions.
    best_units_by_k : list[list[int]]
        Unit-level search only: the unit indices of ``best_support_by_k``.
    front : dict
        Unit-level search only: the best model of every size signature
        (sorted ``(dof, count)`` pairs), as a dict with ``info``, ``k``,
        ``dof``, ``units``, ``support`` and ``coeffs``.  With units of
        different sizes the PASTIS penalty is not a function of *k*, and
        :meth:`select_by_ic` maximises the criterion over this front.
    """

    p: int
    total_info: float
    method: str

    best_info_by_k: list = field(default_factory=list)
    best_support_by_k: list = field(default_factory=list)
    best_coeffs_by_k: list = field(default_factory=list)

    second_info_by_k: list = field(default_factory=list)
    second_support_by_k: list = field(default_factory=list)

    #: Selection settings used by the inference engine (``criterion``,
    #: ``p_param``, ``tau``), so plots mark the model actually selected.
    selection: dict = field(default_factory=dict)

    # Unit-level search (protected terms / groups); see the class docstring.
    units: Optional[tuple] = None
    unit_names: tuple = ()
    unit_dof: tuple = ()
    protected: tuple = ()
    protected_info: float = 0.0
    n_features: Optional[int] = None
    best_units_by_k: list = field(default_factory=list)
    front: dict = field(default_factory=dict)

    # -----------------------------------------------------------------
    # Information-criterion selection
    # -----------------------------------------------------------------
    def select_by_ic(
        self,
        name: str,
        *,
        p_param: Optional[float] = None,
        tau: Optional[float] = None,
        gamma: float = 0.5,
    ) -> Tuple[int, List[int], float, Optional[Array]]:
        r"""Return the support that maximises a given information criterion.

        .. physics:: Information criteria for sparse model selection
           :label: information-criteria
           :category: Model selection

           .. math::

              \text{AIC}(k)    &= \mathcal{I}(k) - k \\
              \text{BIC}(k)    &= \mathcal{I}(k) - \tfrac{1}{2}\,k\,\ln\tau \\
              \text{EBIC}(k)   &= \text{BIC}(k) - 2\gamma\,\ln\binom{n_0}{k} \\
              \text{PASTIS}(k) &= \mathcal{I}(k) - k\,\ln(n_0 / p_0) \\
              \text{SIC}(k)    &= \mathcal{I}(k) - k\,\ln(\mathcal{I}_{\text{total}})

           where :math:`\mathcal{I}(k)` is the log-likelihood gain with
           *k* basis terms out of :math:`n_0` candidates, :math:`\tau`
           is the total trajectory time, :math:`p_0` is the PASTIS
           significance level, and :math:`\gamma \in [0,1]` controls EBIC
           stringency.

        References
        ----------
        * **AIC** — Akaike, H. (1974). "A new look at the statistical
          model identification." *IEEE Trans. Automat. Control*, 19(6),
          716–723.
        * **BIC** — Schwarz, G. (1978). "Estimating the dimension of a
          model." *Ann. Statist.*, 6(2), 461–464.  The continuous-time
          formulation :math:`\tfrac{k}{2}\ln\tau` follows from the
          Laplace approximation of the SDE marginal likelihood
          (Gerardos & Ronceray, 2025).
        * **EBIC** — Chen, J. & Chen, Z. (2008). "Extended Bayesian
          information criteria for model selection with large model
          spaces." *Biometrika*, 95(3), 759–771.
        * **PASTIS** — Gerardos, A. & Ronceray, P. (2025).
          "Principled model selection for stochastic dynamics."
        * **SIC** — Unpublished (Ronceray).

        Parameters
        ----------
        name : ``"AIC"`` | ``"BIC"`` | ``"EBIC"`` | ``"PASTIS"`` | ``"SIC"``
            Information criterion to maximise.
        p_param : float or None
            Significance level :math:`p_0` for the PASTIS penalty.  ``None``
            uses the level recorded by ``sparsify_force`` (``selection``),
            else ``1e-3``.
        tau : float or None
            Total trajectory time.  **Required** for BIC and EBIC; ``None``
            uses the value recorded by ``sparsify_force`` if any.
        gamma : float, default 0.5
            EBIC tuning parameter (:math:`\gamma \in [0,1]`).  Only used
            when *name* is ``"EBIC"``.

        Returns
        -------
        k_star : int
            Selected model size.
        support : list[int]
            Basis-function indices of the chosen model.
        score : float
            Value of the information criterion at ``k_star``.
        coeffs : Array or None
            Coefficient vector for the selected support.
        """
        name = name.upper()
        if p_param is None:
            p_param = self.selection.get("p_param", 1e-3)
        if tau is None:
            tau = self.selection.get("tau")
        if self.units is not None:
            entry = self._select_unit_model(name, p_param=p_param, tau=tau, gamma=gamma)
            return entry["k"], entry["support"], entry["score"], entry["coeffs"]
        n0 = self.p
        total_info = self.total_info

        # Validate tau for criteria that need it
        if name in ("BIC", "EBIC") and tau is None:
            raise ValueError(
                f"Criterion {name!r} requires the total trajectory time 'tau'.  Pass tau=<float> to select_by_ic()."
            )

        def _log_comb(n: int, k: int) -> float:
            """log C(n, k) via lgamma — exact for integer args."""
            if k < 0 or k > n:
                return 0.0
            return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

        def _score(k: int, info: float) -> float:
            if info == -np.inf:
                return -np.inf
            if name == "AIC":
                return info - k
            if name == "BIC":
                return info - 0.5 * k * math.log(tau)
            if name == "EBIC":
                return info - 0.5 * k * math.log(tau) - 2.0 * gamma * _log_comb(n0, k)
            if name == "PASTIS":
                return info - k * math.log(n0 / p_param)
            if name == "SIC":
                return info - k * math.log(total_info)
            raise ValueError(f"Unknown criterion {name!r}")

        scores = [_score(k, info) for k, info in enumerate(self.best_info_by_k)]
        k_star = int(np.argmax(scores))
        logger.info(
            "Criterion %s selected a model with %d terms out of %d.",
            name,
            k_star,
            self.p,
        )
        return (
            k_star,
            self.best_support_by_k[k_star],
            scores[k_star],
            self.best_coeffs_by_k[k_star],
        )

    def _select_unit_model(self, name: str, *, p_param, tau, gamma: float) -> dict:
        """Unit-level selection: the criterion maximised over the size-signature front."""
        best = None
        for sig, entry in self.front.items():
            penalty = _ic_penalty_counts(name, dict(sig), n0=self.p, p_param=p_param, tau=tau, gamma=gamma,
                                         total_info=self.total_info)
            score = entry["info"] - penalty
            if best is None or score > best[0]:
                best = (score, entry)
        if best is None:
            raise ValueError("The sparsity result holds no scored model.")
        score, entry = best
        logger.info(
            "Criterion %s selected a model with %d of %d units (%d parameters).",
            name,
            entry["k"],
            self.p,
            entry["dof"],
        )
        return dict(k=entry["k"], support=list(entry["support"]), score=float(score), coeffs=entry["coeffs"],
                    info=entry["info"], dof=entry["dof"], units=list(entry["units"]),
                    names=[self.unit_names[u] for u in entry["units"]])

    def selected(
        self,
        name: str = "PASTIS",
        *,
        p_param: Optional[float] = None,
        tau: Optional[float] = None,
        gamma: float = 0.5,
    ) -> dict:
        """The model an information criterion selects, with its information and size.

        Same selection as :meth:`select_by_ic`, returned as a dict:
        ``k`` (terms, or units in a unit-level search), ``support``,
        ``score``, ``coeffs``, ``info`` (information gain of the model),
        ``dof`` (number of parameters, protected excluded), and in a
        unit-level search ``units`` and ``names`` (``None`` otherwise).
        """
        if self.units is not None:
            name = name.upper()
            if p_param is None:
                p_param = self.selection.get("p_param", 1e-3)
            if tau is None:
                tau = self.selection.get("tau")
            return self._select_unit_model(name, p_param=p_param, tau=tau, gamma=gamma)
        k, support, score, coeffs = self.select_by_ic(name, p_param=p_param, tau=tau, gamma=gamma)
        return dict(k=k, support=list(support), score=float(score), coeffs=coeffs,
                    info=float(self.best_info_by_k[k]), dof=k, units=None, names=None)

    # -----------------------------------------------------------------
    # Convenience: all ICs at once
    # -----------------------------------------------------------------
    def all_ic(
        self,
        *,
        p_param: Optional[float] = None,
        tau: Optional[float] = None,
        gamma: float = 0.5,
        true_support: Optional[List[int]] = None,
        true_coeffs: Optional[List[float]] = None,
        Phi_test: Optional[Array] = None,
        verbose: bool = True,
    ) -> Dict[str, Dict]:
        """Compute all information criteria and optionally compare to ground truth.

        Parameters
        ----------
        p_param : float or None
            PASTIS significance level.  ``None`` uses the level recorded by
            ``sparsify_force`` / ``sparsify_diffusion`` (``selection``), else
            ``1e-3`` (as :meth:`select_by_ic`).
        tau : float or None
            Total trajectory time.  ``None`` uses the value recorded in
            ``selection`` if any.  BIC and EBIC are included when a
            :math:`\\tau` is available, skipped otherwise.
        gamma : float, default 0.5
            EBIC tuning parameter.
        true_support, true_coeffs : optional
            Ground-truth support and coefficients for overlap metrics.
        Phi_test : optional Array
            Held-out design matrix for predictive NMSE.
        verbose : bool
            If *True*, log a summary table at INFO level.

        Returns
        -------
        dict
            Keyed by IC name, each value is a dict with ``k``,
            ``support``, ``score``, ``coeffs``, and optionally overlap
            and predictive-NMSE entries.
        """
        from .metrics import overlap_metrics, predictive_nmse

        if tau is None:
            tau = self.selection.get("tau")
        # Build list of criteria — BIC/EBIC only when tau is available
        ic_names = ["AIC"]
        if tau is not None:
            ic_names += ["BIC", "EBIC"]
        ic_names += ["PASTIS", "SIC"]

        summary: Dict[str, Dict] = {}
        for ic_name in ic_names:
            k, support, score, coeffs = self.select_by_ic(
                ic_name,
                p_param=p_param,
                tau=tau,
                gamma=gamma,
            )
            entry: dict = dict(k=k, support=support, score=float(score), coeffs=coeffs)
            if true_support is not None:
                entry.update(overlap_metrics(true_support, support))
                if Phi_test is not None and true_coeffs is not None:
                    entry["predictive_NMSE"] = predictive_nmse(Phi_test, true_support, true_coeffs, support, coeffs)
            summary[ic_name] = entry

        if verbose:
            has_overlap = any("exact" in e for e in summary.values())
            has_nmse = any("predictive_NMSE" in e for e in summary.values())

            hdr_parts = [f"{'IC':<8}", f"{'k*':>3}", f"{'score':>10}"]
            if has_overlap:
                hdr_parts.append(f"{'TP/FP/FN':>15}")
                hdr_parts.append(f"{'exact':>10}")
            if has_nmse:
                hdr_parts.append(f"{'pred NMSE':>10}")
            hdr_parts.append("support")

            lines = ["=== Information-criterion summary ===", "  ".join(hdr_parts)]
            for ic_name, entry in summary.items():
                row_parts = [f"{ic_name:<8}", f"{entry['k']:>3}", f"{entry['score']:10.2f}"]
                if has_overlap:
                    row_parts.append(f"{entry['TP']}/{entry['FP']}/{entry['FN']:>9}")
                    row_parts.append(f"{str(entry['exact']):>10}")
                if has_nmse:
                    row_parts.append(f"{entry['predictive_NMSE']:10.4f}")
                row_parts.append(str(entry["support"]))
                lines.append("  ".join(row_parts))
            logger.info("\n".join(lines))

        return summary
