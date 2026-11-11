"""Protected terms and groups in sparse selection (``SFI.inference.sparse.units``), scorer level.

Float64 checks of the unit layout, the exact elimination of the protected block (Schur complement), the per-unit
PASTIS penalty (the exact chi-squared quantile at a PASTIS singleton's false-inclusion level), the size-signature
front, and every search strategy running over units.  The engines' ``sparsify_force(protected=, groups=)`` are
tested in ``test_sparsify_protected_groups.py``.
"""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erfc, gammaincc

from SFI.inference.sparse import (
    BeamSearchStrategy,
    ExhaustiveStrategy,
    GreedyStepwiseStrategy,
    HillClimbStrategy,
    LassoStrategy,
    SparseScorer,
    STLSQStrategy,
    UnitLayout,
    UnitScorer,
    pastis_unit_penalty,
)


pytestmark = pytest.mark.sparsity  # deselected by default; run with -m sparsity

@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    """Float64: the reduced and full solves are compared to 1e-10."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


# 12 functions: 0, 1 protected; groups h1 = (4, 5), h2 = (6, 7), trip = (8, 10, 11); singletons 2, 3, 9.
LAYOUT = dict(protected=[0, 1], groups={"h1": [4, 5], "h2": [6, 7], "trip": [8, 10, 11]})
TRUE_SUPPORT = [0, 1, 4, 5, 9]


def _normalised_problem(c, seed, n=400, shared=0.3):
    """(M, G) of a linear-Gaussian model with unit noise: M ~ N(G c, G), the scorer's normalised likelihood."""
    rng = np.random.default_rng(seed)
    p = len(c)
    Phi = rng.standard_normal((n, p)) + shared * rng.standard_normal((n, 1))
    y = Phi @ c + rng.standard_normal(n)
    return Phi.T @ y, Phi.T @ Phi


@pytest.fixture(scope="module")
def problem():
    c = np.zeros(12)
    c[[0, 1]] = [1.0, -0.8]
    c[[4, 5]] = [0.5, 0.4]
    c[9] = 0.7
    M, G = _normalised_problem(c, seed=0)
    return SparseScorer(M=jnp.asarray(M), G=jnp.asarray(G)), UnitLayout.build(12, **LAYOUT)


# ── penalty ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("n0, p", [(14, 0.05), (100, 1e-3), (3, 0.5), (1000, 1e-6)])
def test_singleton_penalty_is_the_pastis_penalty(n0, p):
    assert pastis_unit_penalty(1, n0, p) == math.log(n0 / p)


@pytest.mark.parametrize("n0, p", [(14, 0.05), (100, 1e-3), (6, 1.0)])
def test_group_penalty_is_the_chi2_quantile_at_the_singleton_level(n0, p):
    L = math.log(n0 / p)
    q1 = erfc(math.sqrt(L))
    pens = [pastis_unit_penalty(m, n0, p) for m in range(1, 15)]
    for m, pen in enumerate(pens, start=1):
        assert gammaincc(m / 2, pen) == pytest.approx(q1, rel=1e-9)
    assert pens[1] == pytest.approx(-math.log(q1), rel=1e-12)  # chi2_2 / 2 is exponential
    assert np.all(np.diff(pens) > 0)


def test_penalty_rejects_bad_input():
    with pytest.raises(ValueError, match="at least one parameter"):
        pastis_unit_penalty(0, 10, 0.05)
    with pytest.raises(ValueError, match="p < n0"):
        pastis_unit_penalty(2, 3, 5.0)


# ── layout ───────────────────────────────────────────────────────────────────


def test_layout_resolves_labels_and_names_units():
    labels = ["1", "x", "cos", "sin", "x2", "v"]
    lay = UnitLayout.build(6, protected=["1"], groups=[["cos", "sin"], [5]], labels=labels)
    assert lay.protected == (0,)
    assert lay.units == ((1,), (2, 3), (4,), (5,))
    assert lay.names == ("x", "cos+sin", "x2", "v")
    assert lay.sizes == (1, 2, 1, 1) and lay.n_units == 4 and lay.free == (1, 2, 3, 4, 5)
    assert lay.feature_support([1, 3]) == [0, 2, 3, 5]
    named = UnitLayout.build(6, groups={"harmonic": ["cos", "sin"]}, labels=labels)
    assert "harmonic" in named.names
    assert not lay.is_trivial and not named.is_trivial
    assert UnitLayout.build(6, groups=[[3]]).is_trivial
    assert UnitLayout.build(6, protected=[], groups=[]).is_trivial


@pytest.mark.parametrize("kwargs, err, match", [
    (dict(protected=[6]), ValueError, "out of range"),
    (dict(protected=[-1]), ValueError, "out of range"),
    (dict(protected=[1, 1]), ValueError, "listed twice"),
    (dict(protected=[True]), TypeError, "boolean"),
    (dict(groups=[[1, 2], [2, 3]]), ValueError, "disjoint"),
    (dict(groups=[[1, 1]]), ValueError, "listed twice"),
    (dict(groups=[[]]), ValueError, "at least one feature"),
    (dict(groups=["cos"]), TypeError, "list of feature indices"),
    (dict(groups=[1, 2]), TypeError, "list of feature indices"),
    (dict(protected=[2], groups=[[2, 3]]), ValueError, "protected"),
    (dict(protected=list(range(6))), ValueError, "nothing to select"),
    (dict(groups=[["nope"]]), ValueError, "unknown feature label"),
    (dict(groups=[["dup"]]), ValueError, "several features"),
    (dict(groups=[[1.5]]), TypeError, "feature index or label"),
])
def test_layout_rejects_bad_input(kwargs, err, match):
    with pytest.raises(err, match=match):
        UnitLayout.build(6, labels=["1", "x", "dup", "dup", "x2", "v"], **kwargs)


def test_labels_needed_for_names():
    with pytest.raises(ValueError, match="no feature labels"):
        UnitLayout.build(4, protected=["x"])


# ── scoring ──────────────────────────────────────────────────────────────────


def test_reduced_scorer_is_exact(problem):
    """The Schur-reduced gain is I(P ∪ S) - I(P), and the lifted coefficients are the full solve on P ∪ S."""
    scorer, lay = problem
    us = UnitScorer(scorer, lay)
    assert us.reduced and us.p == 6 and us.unit_dof == (1, 1, 2, 2, 3, 1)
    I_P = float(scorer.info_and_coeffs(jnp.asarray(lay.protected))[0])
    assert us.protected_info == pytest.approx(I_P, rel=1e-12)
    assert float(us.info_and_coeffs(np.zeros(0, int))[0]) == 0.0
    for S in [(0,), (2,), (0, 2), (1, 3, 4), tuple(range(6))]:
        feats = lay.feature_support(S)
        I_full = float(scorer.info_and_coeffs(jnp.asarray(feats))[0])
        assert float(us.info_and_coeffs(np.asarray(S))[0]) == pytest.approx(I_full - I_P, rel=1e-10)
    res = us.run(ExhaustiveStrategy())
    for entry in res.front.values():
        C_full = np.asarray(scorer.info_and_coeffs(jnp.asarray(entry["support"]))[1])
        np.testing.assert_allclose(np.asarray(entry["coeffs"]), C_full, rtol=1e-10, atol=1e-12)


def test_protected_needs_a_symmetric_metric(problem):
    """Protected functions on a non-symmetric metric (legacy Itô-shift moments) raise."""
    scorer, lay = problem
    G = np.asarray(scorer.G)
    A = np.triu(np.ones_like(G), 1)
    G_ns = G + 1e-3 * np.abs(G).max() * (A - A.T)
    ns = SparseScorer(M=scorer.M, G=jnp.asarray(G_ns))
    assert not ns.G_is_symmetric
    with pytest.raises(ValueError, match="symmetric"):
        UnitScorer(ns, lay)


def _assert_units_respected(res, lay):
    supports = [s for s in res.best_support_by_k if s] + [e["support"] for e in res.front.values()]
    for s in supports:
        assert set(lay.protected) <= set(s)
        for u in lay.units:
            assert set(u) <= set(s) or not set(u) & set(s), (u, s)


@pytest.mark.parametrize("strategy", [
    BeamSearchStrategy(beam_width=3),
    GreedyStepwiseStrategy(direction="forward"),
    GreedyStepwiseStrategy(direction="backward"),
    GreedyStepwiseStrategy(direction="both"),
    HillClimbStrategy(ic="PASTIS", p_param=0.05, seed=3, patience=60),
    ExhaustiveStrategy(),
], ids=lambda s: getattr(s, "direction", s.name))
def test_strategies_run_over_units(problem, strategy):
    scorer, lay = problem
    res = UnitScorer(scorer, lay).run(strategy)
    _assert_units_respected(res, lay)
    assert res.p == 6 and res.units == lay.units and res.protected == (0, 1)
    k, support, score, coeffs = res.select_by_ic("PASTIS", p_param=0.05)
    assert support == TRUE_SUPPORT and k == 2 and len(coeffs) == len(support)
    sel = res.selected("PASTIS", p_param=0.05)
    assert sel["names"] == ["h1", "9"] and sel["dof"] == 3 and sel["score"] == pytest.approx(score)


def test_coefficient_strategies_run_on_the_reduced_problem(problem):
    """Protected terms without groups: STLSQ and LASSO run on the Schur complement (unpenalised protected
    coefficients); with groups they cannot run."""
    scorer, lay = problem
    prot_only = UnitLayout.build(12, protected=[0, 1])
    us = UnitScorer(scorer, prot_only)
    assert us.feature_level
    for strat in (STLSQStrategy(), LassoStrategy()):
        res = UnitScorer(scorer, prot_only).run(strat)
        _assert_units_respected(res, prot_only)
        assert set(res.select_by_ic("PASTIS", p_param=0.05)[1]) >= {0, 1}
    with pytest.raises(AttributeError):
        UnitScorer(scorer, lay).M


def test_max_k_counts_units(problem):
    scorer, lay = problem
    res = UnitScorer(scorer, lay).run(BeamSearchStrategy(beam_width=3), max_k=1)
    assert len(res.best_info_by_k) == 2
    assert all(e["k"] <= 1 for e in res.front.values())
    assert res.best_units_by_k[1] in ([2], [5])  # the stronger of the true units h1 and 9


def test_signature_front_selects_across_sizes():
    """The best model with one unit is a 3-group (more information), but PASTIS prefers the singleton
    (smaller penalty): selection runs over the size-signature front, not over the best model per k."""
    rho, a2, b2 = 0.999, 20.0, 0.5
    G = np.eye(4)
    G[0, 1] = G[1, 0] = rho
    M = np.array([math.sqrt(a2), math.sqrt(a2), math.sqrt(b2), math.sqrt(b2)])
    lay = UnitLayout.build(4, groups={"g": [1, 2, 3]})
    res = UnitScorer(SparseScorer(M=jnp.asarray(M), G=jnp.asarray(G)), lay).run(ExhaustiveStrategy())
    assert res.best_units_by_k[1] == [1]  # the group has the most information among one-unit models
    k, support, score, _ = res.select_by_ic("PASTIS", p_param=0.05)
    assert support == [0] and k == 1
    assert score == pytest.approx(0.5 * a2 - math.log(2 / 0.05), rel=1e-12)


def test_rank_deficient_group_counts_its_rank():
    rng = np.random.default_rng(1)
    Phi = rng.standard_normal((300, 4))
    Phi[:, 3] = Phi[:, 2]  # the group (2, 3) spans one direction only
    G, M = Phi.T @ Phi, Phi.T @ rng.standard_normal(300)
    with pytest.warns(RuntimeWarning, match="rank 1 < 2"):
        us = UnitScorer(SparseScorer(M=jnp.asarray(M), G=jnp.asarray(G)), UnitLayout.build(4, groups=[[2, 3]]))
    assert us.unit_dof == (1, 1, 1)


def test_hillclimb_uses_the_unit_penalty(problem):
    scorer, lay = problem
    calls = []

    class Counting(UnitScorer):
        def ic_penalty(self, *args, **kwargs):
            calls.append(args[1])
            return super().ic_penalty(*args, **kwargs)

    Counting(scorer, lay).run(HillClimbStrategy(ic="PASTIS", p_param=0.05, seed=0, patience=20))
    assert calls and all(isinstance(s, set) for s in calls)


# ── exhaustive search ────────────────────────────────────────────────────────


def test_exhaustive_is_the_brute_force_front():
    rng = np.random.default_rng(5)
    Phi = rng.standard_normal((200, 7))
    G, M = Phi.T @ Phi, Phi.T @ (Phi[:, :3] @ [1.0, -0.5, 0.2] + rng.standard_normal(200))
    res = ExhaustiveStrategy().run(SparseScorer(M=jnp.asarray(M), G=jnp.asarray(G)), max_k=7)
    for k in range(1, 8):
        infos = {S: 0.5 * M[list(S)] @ np.linalg.solve(G[np.ix_(S, S)], M[list(S)])
                 for S in itertools.combinations(range(7), k)}
        best = max(infos, key=infos.get)
        assert res.best_info_by_k[k] == pytest.approx(infos[best], rel=1e-10)
        assert tuple(res.best_support_by_k[k]) == best
        if k < 7:
            assert res.second_info_by_k[k] == pytest.approx(sorted(infos.values())[-2], rel=1e-10)


def test_exhaustive_finds_the_model_greedy_misses():
    """c ≈ (a + b)/2 is the best single function, but {a, b} is the best pair: forward greedy keeps c."""
    rng = np.random.default_rng(2)
    a, b, d = rng.standard_normal((3, 500))
    c = 0.5 * (a + b) + 0.3 * rng.standard_normal(500)
    Phi = np.column_stack([a, b, c, d])
    y = a + b + 0.05 * rng.standard_normal(500)
    scorer = SparseScorer(M=jnp.asarray(Phi.T @ y), G=jnp.asarray(Phi.T @ Phi))
    greedy = GreedyStepwiseStrategy(direction="forward").run(scorer, max_k=4)
    exact = ExhaustiveStrategy().run(scorer, max_k=4)
    assert 2 in greedy.best_support_by_k[2]
    assert exact.best_support_by_k[2] == [0, 1]
    assert exact.best_info_by_k[2] > greedy.best_info_by_k[2]


def test_exhaustive_refuses_large_searches(problem):
    scorer, _ = problem
    with pytest.raises(ValueError, match="max_supports"):
        ExhaustiveStrategy(max_supports=1000).run(scorer, max_k=12)


# ── calibration ──────────────────────────────────────────────────────────────


def test_null_units_enter_at_the_singleton_rate():
    """Pure-noise units of sizes 1, 2 and 3: each enters with probability q1 = erfc(sqrt(ln(N/p))), whatever its
    size (end to end: unit scorer, exhaustive front, PASTIS over the signature front)."""
    rng = np.random.default_rng(11)
    sizes = [1, 1, 2, 2, 3, 3]
    lay = UnitLayout.build(12, groups=[[1, 2], [3, 4], [5, 6, 7], [8, 9, 10]])
    assert sorted(lay.sizes) == sorted(sizes)
    Phi = rng.standard_normal((2000, 12))
    G = Phi.T @ Phi
    Lg = np.linalg.cholesky(G)
    p0, n_draws = 1.0, 250
    q1 = erfc(math.sqrt(math.log(len(sizes) / p0)))
    hits = {1: 0, 2: 0, 3: 0}
    for _ in range(n_draws):
        M = Lg @ rng.standard_normal(12)
        res = UnitScorer(SparseScorer(M=jnp.asarray(M), G=jnp.asarray(G)), lay).run(ExhaustiveStrategy())
        for u in res.selected("PASTIS", p_param=p0)["units"]:
            hits[lay.sizes[u]] += 1
    for m, h in hits.items():
        n = 2 * n_draws
        assert abs(h - n * q1) < 4.5 * math.sqrt(n * q1 * (1 - q1)), (m, h, n * q1)
