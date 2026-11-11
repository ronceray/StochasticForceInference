"""
SFI.inference.sparse.exhaustive — Exhaustive search
===================================================

:class:`ExhaustiveStrategy` scores every support of at most ``max_k``
candidates, in batches through ``scorer.vmap_info``.  Its Pareto front is
exact: ``best_info_by_k[k]`` is the best information over all supports
of size *k*, not the best a heuristic search found.

The number of supports grows as :math:`\\sum_{k\\le k_{\\max}}\\binom pk`
(:math:`2^p` for the full lattice), so the strategy refuses a search
larger than ``max_supports`` (a compute bound, not a statistical
setting) and points to beam search instead.  Over units
(:class:`~SFI.inference.sparse.UnitScorer`), *p* counts units, so
protected functions and groups make the exhaustive front affordable for
larger bases.
"""

from __future__ import annotations

import itertools
import logging
import math
import time

import jax.numpy as jnp
import numpy as np

from .base import SparsityStrategy
from .result import SparsityResult

logger = logging.getLogger(__name__)


class ExhaustiveStrategy(SparsityStrategy):
    """Score every support of at most ``max_k`` candidates.

    Parameters
    ----------
    max_supports : int, default 2**20
        Largest number of supports the search may score; above it the
        search raises and suggests beam search.  A compute bound: each
        support costs one restricted solve.
    batch_size : int, default 4096
        Supports scored per batched call.
    report_time : bool, default False
        Log elapsed wall-clock time when done.
    """

    name = "exhaustive"

    def __init__(self, *, max_supports: int = 2**20, batch_size: int = 4096, report_time: bool = False):
        if int(max_supports) < 1 or int(batch_size) < 1:
            raise ValueError("max_supports and batch_size must be positive integers.")
        self.max_supports = int(max_supports)
        self.batch_size = int(batch_size)
        self.report_time = report_time

    # -----------------------------------------------------------------
    def run(self, scorer, *, max_k: int, **_kwargs) -> SparsityResult:
        t0 = time.perf_counter()
        p = scorer.p
        max_k = min(int(max_k), p)
        n_supports = sum(math.comb(p, k) for k in range(max_k + 1))
        if n_supports > self.max_supports:
            raise ValueError(
                f"An exhaustive search over {p} candidates (max_k={max_k}) scores {n_supports:,} supports, more than "
                f"max_supports={self.max_supports:,}.  Use method='beam', lower max_k, or raise max_supports."
            )

        best_info = [-np.inf] * (max_k + 1)
        best_support = [[] for _ in range(max_k + 1)]
        best_coeffs = [None] * (max_k + 1)
        second_info = [-np.inf] * (max_k + 1)
        second_support = [[] for _ in range(max_k + 1)]
        best_info[0] = 0.0  # null model

        for k in range(1, max_k + 1):
            combos = itertools.combinations(range(p), k)
            while True:
                chunk = list(itertools.islice(combos, self.batch_size))
                if not chunk:
                    break
                infos, coeffs = scorer.vmap_info(jnp.asarray(np.asarray(chunk, dtype=np.int32)))
                infos = np.nan_to_num(np.asarray(infos, dtype=float), nan=-np.inf)
                order = np.argsort(-infos)[:2]
                for i in order:
                    info = float(infos[i])
                    if info > best_info[k]:
                        second_info[k], second_support[k] = best_info[k], best_support[k]
                        best_info[k], best_support[k], best_coeffs[k] = info, list(chunk[i]), coeffs[i]
                    elif info > second_info[k]:
                        second_info[k], second_support[k] = info, list(chunk[i])

        if self.report_time:
            logger.info("Exhaustive search done in %.2fs (%d supports).", time.perf_counter() - t0, n_supports)

        return SparsityResult(
            p=p,
            total_info=float(scorer.total_info),
            method=self.name,
            best_info_by_k=best_info,
            best_support_by_k=best_support,
            best_coeffs_by_k=best_coeffs,
            second_info_by_k=second_info,
            second_support_by_k=second_support,
        )
