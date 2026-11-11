"""
SFI.inference.sparse.units — Protected terms and grouped terms
==============================================================

A *unit* is what a search adds or removes in one move: a single basis
function, or a *group* of functions that enter and leave the model
together (the ``(cos, sin)`` pair of a harmonic, the per-dataset copies
of a term, the components of a vector feature).  *Protected* functions
are in every model and are not candidates (nuisance blocks, a friction
the physics requires, the terms an effect is measured "given").

:class:`UnitLayout` validates and stores this structure.
:class:`UnitScorer` adapts a feature-level :class:`SparseScorer` so
that every search strategy runs over units, unchanged:

* the protected functions are profiled out.  With a symmetric metric
  (every default selection metric) this is exact block elimination: the
  search scores the Schur complement of the protected block, so a
  support's information is its gain over the protected-only model and
  the empty support keeps information 0;
* a unit support is scored as the union of its functions;
* every scored support is recorded on a front indexed by its *size
  signature* (how many units of each size it holds).  The per-unit
  PASTIS penalty depends on the sizes, so with groups of different sizes
  the penalty is not a function of the number of units alone, and the
  selection must compare supports of equal signature.

The penalties themselves live in :mod:`SFI.inference.sparse.result`
(:func:`~SFI.inference.sparse.pastis_unit_penalty`).
"""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable, Optional, Sequence

import jax.numpy as jnp
import numpy as np

from .result import SparsityResult, _ic_penalty_counts
from .scorer import SparseScorer

__all__ = ["UnitLayout", "UnitScorer"]


# =====================================================================
# Layout
# =====================================================================


def _resolve_feature(entry, labels: Optional[Sequence[str]], n_features: int, where: str) -> int:
    """One feature index from an integer index or a basis label."""
    if isinstance(entry, (bool, np.bool_)):
        raise TypeError(f"{where}: {entry!r} is a boolean, not a feature index or label.")
    if isinstance(entry, (int, np.integer)):
        idx = int(entry)
        if not 0 <= idx < n_features:
            raise ValueError(f"{where}: feature index {idx} is out of range (the basis has {n_features} functions).")
        return idx
    if isinstance(entry, str):
        if labels is None:
            raise ValueError(f"{where}: no feature labels are available for this fit; give feature indices instead "
                             f"of {entry!r}.")
        matches = [i for i, lab in enumerate(labels) if lab == entry]
        if not matches:
            raise ValueError(f"{where}: unknown feature label {entry!r}.")
        if len(matches) > 1:
            raise ValueError(f"{where}: the label {entry!r} names several features {matches}; give indices.")
        return matches[0]
    raise TypeError(f"{where}: expected a feature index or label, got {type(entry).__name__} {entry!r}.")


def _as_member_list(group, where: str) -> list:
    if isinstance(group, (str, bytes, int, np.integer)) or not isinstance(group, Iterable):
        raise TypeError(f"{where}: expected a list of feature indices or labels, got {group!r}.")
    return list(group)


@dataclass(frozen=True)
class UnitLayout:
    """Validated description of the candidate units of a sparse search.

    Build it with :meth:`build`.  Every function of the basis is either
    protected or a member of exactly one unit; functions named in no
    group are units of their own.

    Attributes
    ----------
    n_features : int
        Number of basis functions (coefficients) of the fit.
    protected : tuple of int
        Sorted indices of the protected functions.
    units : tuple of tuple of int
        Candidate units, each a sorted tuple of function indices; units
        are ordered by their first function.
    names : tuple of str
        One name per unit: the group's key for a dict of groups, the
        members' labels joined by ``+`` otherwise (indices when no labels
        are known).
    """

    n_features: int
    protected: tuple
    units: tuple
    names: tuple

    @classmethod
    def build(cls, n_features: int, *, protected=None, groups=None, labels=None) -> "UnitLayout":
        """Validate ``protected`` and ``groups`` against a basis of ``n_features`` functions.

        Parameters
        ----------
        n_features : int
            Number of basis functions.
        protected : sequence of int or str, optional
            Functions kept in every model (indices or labels).
        groups : sequence of sequences, or dict of name -> sequence, optional
            Functions that enter and leave together.  Groups must be
            disjoint and must not contain protected functions.
        labels : sequence of str, optional
            Labels of the basis functions (``Basis.labels``), needed to
            name functions by label.

        Raises
        ------
        TypeError, ValueError
            On a malformed, out-of-range, unknown, ambiguous, duplicated
            or overlapping entry, or when every function is protected.
        """
        n = int(n_features)
        if labels is not None:
            labels = [str(lab) for lab in labels]
            if len(labels) != n:
                labels = None  # labels that do not describe the coefficients cannot name them

        prot: list[int] = []
        if protected is not None:
            for entry in _as_member_list(protected, "protected"):
                idx = _resolve_feature(entry, labels, n, "protected")
                if idx in prot:
                    raise ValueError(f"protected: feature {idx} is listed twice.")
                prot.append(idx)
        prot_set = set(prot)

        if groups is None:
            named = []
        elif isinstance(groups, dict):
            named = [(str(key), _as_member_list(val, f"groups[{key!r}]")) for key, val in groups.items()]
        else:
            named = [(None, _as_member_list(g, f"groups[{i}]")) for i, g in enumerate(_as_member_list(groups, "groups"))]

        owner: dict[int, str] = {}
        units, names = [], []
        for i, (name, members) in enumerate(named):
            where = f"groups[{name!r}]" if name is not None else f"groups[{i}]"
            if not members:
                raise ValueError(f"{where}: a group needs at least one feature.")
            idx = []
            for entry in members:
                j = _resolve_feature(entry, labels, n, where)
                if j in idx:
                    raise ValueError(f"{where}: feature {j} is listed twice.")
                if j in prot_set:
                    raise ValueError(f"{where}: feature {j} is protected; a protected feature cannot be in a group.")
                if j in owner:
                    raise ValueError(f"{where}: feature {j} is already in group {owner[j]}; groups must be disjoint.")
                owner[j] = where
                idx.append(j)
            units.append(tuple(sorted(idx)))
            if name is None:
                name = "+".join(labels[j] for j in sorted(idx)) if labels is not None else "+".join(map(str, sorted(idx)))
            names.append(name)

        for j in range(n):
            if j not in prot_set and j not in owner:
                units.append((j,))
                names.append(labels[j] if labels is not None else str(j))
        if not units:
            raise ValueError("Every feature is protected: there is nothing to select.")

        order = sorted(range(len(units)), key=lambda u: units[u][0])
        return cls(n_features=n, protected=tuple(sorted(prot)),
                   units=tuple(units[u] for u in order), names=tuple(names[u] for u in order))

    # -----------------------------------------------------------------
    @property
    def n_units(self) -> int:
        """Number of candidate units (the :math:`N` of the PASTIS penalty)."""
        return len(self.units)

    @property
    def sizes(self) -> tuple:
        """Number of functions in each unit."""
        return tuple(len(u) for u in self.units)

    @property
    def free(self) -> tuple:
        """Sorted indices of the non-protected functions."""
        return tuple(sorted(j for u in self.units for j in u))

    @property
    def is_trivial(self) -> bool:
        """``True`` when nothing is protected and every unit is a single function
        (the plain feature-level search)."""
        return not self.protected and all(len(u) == 1 for u in self.units)

    def feature_support(self, unit_support: Iterable[int]) -> list:
        """Sorted function indices of a model: the protected functions and the
        members of the given units."""
        feats = list(self.protected)
        for u in unit_support:
            feats.extend(self.units[int(u)])
        return sorted(feats)


# =====================================================================
# Protected block elimination
# =====================================================================


def _numerical_rank(A: np.ndarray, eps: float) -> int:
    """Rank of a small block, with the usual relative singular-value cut
    ``s_max * size * eps`` (a numerical tolerance at the metric's precision)."""
    if A.size == 0:
        return 0
    s = np.linalg.svd(A, compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return 0
    return int(np.sum(s > s[0] * max(A.shape) * eps))


def _reduce_protected(M: np.ndarray, G: np.ndarray, P: np.ndarray, U: np.ndarray, eps: float):
    """Eliminate the protected block ``P`` from ``G C = M`` (float64, host).

    Returns ``(M_red, G_red, info_P)`` with
    ``G_red = G_UU - G_UP G_PP⁺ G_PU`` and ``M_red = M_U - G_UP G_PP⁺ M_P``
    (the minimum-norm solve covers collinear protected functions), and
    ``info_P = ½ C_P·M_P`` the information of the protected-only model.
    """
    G_PP = G[np.ix_(P, P)]
    rank = _numerical_rank(G_PP, eps)
    if rank < P.size:
        warnings.warn(f"The {P.size} protected features have rank {rank} on the data (collinear); they are profiled "
                      "out by a minimum-norm solve.", RuntimeWarning, stacklevel=4)
    rhs = np.column_stack([G[np.ix_(P, U)], M[P]])
    X = np.linalg.lstsq(G_PP, rhs, rcond=None)[0]
    G_red = G[np.ix_(U, U)] - G[np.ix_(U, P)] @ X[:, :-1]
    M_red = M[U] - G[np.ix_(U, P)] @ X[:, -1]
    info_P = 0.5 * float(X[:, -1] @ M[P])
    return M_red, 0.5 * (G_red + G_red.T), info_P


# =====================================================================
# Unit-level scorer
# =====================================================================


class UnitScorer:
    r"""Score supports of *units* with a feature-level :class:`SparseScorer`.

    Exposes the scorer interface every strategy uses (``p``,
    ``info_and_coeffs``, ``vmap_info``, ``total_info``, ``total_C``), with
    ``p`` the number of candidate units and supports given as unit
    indices.  The information of a unit support :math:`S` is the gain over
    the protected-only model, :math:`\mathcal I(P\cup S) - \mathcal I(P)`.

    With a symmetric metric the protected block is eliminated once
    (Schur complement, float64): the search then scores the reduced
    system, which is exact and keeps the gains free of the protected
    information (no cancellation against a large :math:`\mathcal I(P)`
    in float32).  Protected functions therefore need a symmetric metric
    scored by its quadratic information: a non-symmetric one (legacy
    Itô-shift moments) or a residual-based scorer raises.

    Every scored support is recorded; :meth:`finalize` turns the records
    into the :class:`SparsityResult` (best supports per number of units
    and per size signature, coefficients on the original functions).

    Parameters
    ----------
    scorer : SparseScorer
        Feature-level scorer of the fit (``n_features`` functions).
    layout : UnitLayout
        Units and protected functions.

    Notes
    -----
    A unit's degrees of freedom are its rank on the data given the
    protected functions (Wilks: a spurious unit gains
    :math:`\tfrac12\chi^2_r`).  A group whose rank is below its size is
    reported with a warning and penalised for its rank.
    """

    def __init__(self, scorer: SparseScorer, layout: UnitLayout):
        if layout.n_features != scorer.p:
            raise ValueError(f"The layout describes {layout.n_features} features but the scorer has {scorer.p}.")
        self.base = scorer
        self.layout = layout
        self.p: int = layout.n_units

        P = np.asarray(layout.protected, dtype=int)
        U = np.asarray(layout.free, dtype=int)
        M64 = np.asarray(scorer.M, dtype=float)
        G64 = np.asarray(scorer.G, dtype=float)
        eps = float(np.finfo(np.asarray(scorer.G).dtype).eps)
        # The reduction is exact for the quadratic information ½ Mᵀ G⁻¹ M of a symmetric metric.
        if P.size and (not scorer.G_is_symmetric or scorer.use_residuals):
            raise ValueError("protected functions need a symmetric metric scored by its quadratic information "
                             "(the default presets); this fit's metric is "
                             + ("residual-based." if scorer.use_residuals else
                                "not symmetric (legacy Itô-shift moments): use a symmetric preset."))
        self.reduced: bool = bool(P.size)

        if self.reduced:
            M_red, G_red, self.protected_info = _reduce_protected(M64, G64, P, U, eps)
            dtype = scorer.M.dtype
            self.feature_scorer = SparseScorer(M=jnp.asarray(M_red, dtype=dtype), G=jnp.asarray(G_red, dtype=dtype),
                                               pinv_tol=scorer.pinv_tol)
            local = {int(f): i for i, f in enumerate(U)}
            self._unit_features = [np.asarray([local[f] for f in u], dtype=np.int32) for u in layout.units]
            G_cond = G_red
        else:
            self.feature_scorer = scorer
            self._unit_features = [np.asarray(u, dtype=np.int32) for u in layout.units]
            G_cond = G64[np.ix_(U, U)]
            self.protected_info = 0.0

        # Wilks degrees of freedom of each unit: its rank given the protected functions.
        pos = {int(f): i for i, f in enumerate(U)}
        dof = []
        for name, u in zip(layout.names, layout.units):
            m = len(u)
            if m == 1:
                dof.append(1)
                continue
            idx = [pos[j] for j in u]
            r = _numerical_rank(G_cond[np.ix_(idx, idx)], eps)
            if r < m:
                warnings.warn(f"Group {name!r} has rank {r} < {m} on the data (given the protected features): "
                              + (f"its penalty counts {r} degrees of freedom." if r >= 1 else
                                 "it carries no information and keeps its nominal size."),
                              RuntimeWarning, stacklevel=3)
            dof.append(r if r >= 1 else m)
        self.unit_dof: tuple = tuple(dof)

        self._front: dict = {}  # signature -> (info, unit support)
        self._top: dict = {}    # k -> [(info, unit support)], best two
        self._record((), 0.0)
        self.total_info, self.total_C = self.info_and_coeffs(np.arange(self.p))

    # -----------------------------------------------------------------
    @property
    def feature_level(self) -> bool:
        """``True`` when unit indices are feature indices of :attr:`M` / :attr:`G`
        (single-function units, protected block eliminated or absent), so that
        coefficient-level strategies (STLSQ, LASSO) can run on this scorer."""
        return all(len(u) == 1 for u in self.layout.units)

    def _require_feature_level(self, what: str):
        if not self.feature_level:
            raise AttributeError(f"UnitScorer.{what} is defined only when every unit is a single function.")

    @property
    def M(self):
        """Moments of the (reduced) feature problem; see :attr:`feature_level`."""
        self._require_feature_level("M")
        return self.feature_scorer.M

    @property
    def G(self):
        """Metric of the (reduced) feature problem; see :attr:`feature_level`."""
        self._require_feature_level("G")
        return self.feature_scorer.G

    # -----------------------------------------------------------------
    def signature(self, unit_support) -> tuple:
        """Size signature of a unit support: sorted ``(dof, count)`` pairs."""
        return tuple(sorted(Counter(self.unit_dof[int(u)] for u in unit_support).items()))

    def ic_penalty(self, name: str, unit_support, *, p_param=None, tau=None, gamma: float = 0.5) -> float:
        """Penalty of an information criterion for a unit support (used by
        :class:`~SFI.inference.sparse.HillClimbStrategy` as its objective)."""
        return _ic_penalty_counts(name.upper(), dict(self.signature(unit_support)), n0=self.p, p_param=p_param,
                                  tau=tau, gamma=gamma, total_info=float(self.total_info))

    def _features(self, units: tuple) -> np.ndarray:
        parts = [np.zeros(0, dtype=np.int32)] + [self._unit_features[u] for u in units]
        return np.sort(np.concatenate(parts)).astype(np.int32)

    def _record(self, units: tuple, info: float) -> None:
        if not np.isfinite(info):
            return
        sig = self.signature(units)
        best = self._front.get(sig)
        if best is None or info > best[0]:
            self._front[sig] = (info, units)
        top = self._top.setdefault(len(units), [])
        if any(units == s for _, s in top):
            return
        top.append((info, units))
        top.sort(key=lambda t: -t[0])
        del top[2:]

    # -----------------------------------------------------------------
    def info_and_coeffs(self, B):
        """Information gain and coefficients of one unit support.

        The coefficients are those of the scored feature problem: the
        reduced functions of the support (protected block eliminated).
        :meth:`finalize` re-scores the kept models on the original
        functions.
        """
        units = tuple(sorted(int(u) for u in np.asarray(B).ravel()))
        feats = self._features(units)
        if feats.size == 0:
            info, C = 0.0, jnp.zeros(0, dtype=self.base.M.dtype)
        else:
            info_j, C = self.feature_scorer.info_and_coeffs(jnp.asarray(feats))
            info = float(info_j)
        self._record(units, info)
        return jnp.asarray(info), C

    def vmap_info(self, batch):
        """Score a batch of unit supports of equal length.

        Supports are grouped by their number of functions and each group
        is scored in one batched call.  Returns ``(infos, coeffs)`` with
        ``coeffs`` a list (the coefficient vectors may differ in length).
        """
        rows = np.asarray(batch, dtype=int).reshape(len(batch), -1)
        units = [tuple(sorted(int(u) for u in row)) for row in rows]
        feats = [self._features(u) for u in units]
        infos = np.empty(len(units))
        coeffs: list = [None] * len(units)
        by_len: dict = {}
        for i, f in enumerate(feats):
            by_len.setdefault(f.size, []).append(i)
        for size, idx in by_len.items():
            if size == 0:
                for i in idx:
                    infos[i], coeffs[i] = 0.0, jnp.zeros(0, dtype=self.base.M.dtype)
                continue
            inf_b, c_b = self.feature_scorer.vmap_info(jnp.asarray(np.stack([feats[i] for i in idx])))
            inf_b = np.asarray(inf_b, dtype=float)
            for j, i in enumerate(idx):
                infos[i], coeffs[i] = inf_b[j], c_b[j]
        for u, info in zip(units, infos):
            self._record(u, float(info))
        return jnp.asarray(infos), coeffs

    # -----------------------------------------------------------------
    def run(self, strategy, *, max_k: Optional[int] = None) -> SparsityResult:
        """Run a strategy over the units and return the finalized result."""
        return self.finalize(strategy.run(self, max_k=self.p if max_k is None else max_k))

    def finalize(self, result: SparsityResult) -> SparsityResult:
        """Turn a strategy's run over this scorer into the unit-level result.

        The fronts come from every support the strategy scored (a superset
        of what it kept); supports are given as function indices of the
        original basis, protected functions included, with their
        coefficients re-scored on the original scorer.
        """
        max_k = len(result.best_info_by_k) - 1
        lay = self.layout

        def lift(units: tuple):
            feats = lay.feature_support(units)
            if not feats:
                return feats, jnp.zeros(0, dtype=self.base.M.dtype)
            _, C = self.base.info_and_coeffs(jnp.asarray(feats, dtype=jnp.int32))
            return feats, C

        n = max_k + 1
        best_info, best_support, best_coeffs, best_units = [-np.inf] * n, [[] for _ in range(n)], [None] * n, \
            [[] for _ in range(n)]
        second_info, second_support = [-np.inf] * n, [[] for _ in range(n)]
        for k in range(n):
            top = self._top.get(k, [])
            if top:
                info, units = top[0]
                best_info[k], best_units[k] = info, list(units)
                best_support[k], best_coeffs[k] = lift(units)
            if len(top) > 1:
                second_info[k], second_support[k] = top[1][0], lay.feature_support(top[1][1])

        front = {}
        for sig, (info, units) in sorted(self._front.items(), key=lambda kv: (len(kv[1][1]), kv[0])):
            if len(units) > max_k:
                continue
            feats, C = lift(units)
            front[sig] = dict(info=float(info), k=len(units), dof=int(sum(d * c for d, c in sig)),
                              units=list(units), support=feats, coeffs=C)

        return replace(
            result,
            p=self.p,
            total_info=float(self.total_info),
            best_info_by_k=best_info,
            best_support_by_k=best_support,
            best_coeffs_by_k=best_coeffs,
            second_info_by_k=second_info,
            second_support_by_k=second_support,
            units=lay.units,
            unit_names=lay.names,
            unit_dof=self.unit_dof,
            protected=lay.protected,
            protected_info=float(self.protected_info),
            n_features=lay.n_features,
            best_units_by_k=best_units,
            front=front,
        )
