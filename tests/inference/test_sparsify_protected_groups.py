"""``sparsify_force`` / ``sparsify_diffusion`` with protected terms and groups, through the inference engines.

Default fits in the session's precision: the overdamped default preset, the underdamped model-free preset (whose
selection metric is ``force_fisher_full``) and the linear diffusion fit.  The unit-level machinery itself is tested
in float64 in ``test_sparsity_units.py``.
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest
from jax import random

import SFI
from SFI.bases import identity_matrix_basis, monomials_up_to, unit_axes, x_components
from SFI.langevin import OverdampedProcess
from SFI.trajectory import TrajectoryCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _uli_helpers import oscillator  # noqa: E402

pytestmark = pytest.mark.sparsity  # deselected by default; run with -m sparsity

PROTECTED = ["1·e0", "1·e1"]
GROUPS = {"lin_x0": ["x0·e0", "x0·e1"], "lin_x1": ["x1·e0", "x1·e1"]}


@pytest.fixture(scope="module")
def od_coll():
    x, y = x_components(2)
    ex, ey = unit_axes(2)
    proc = OverdampedProcess(F=(-x + 0.5 * y) * ex + (-y - 0.5 * x) * ey, D=0.5 * identity_matrix_basis(2),
                             theta_F=jnp.array([1.0]), theta_D=jnp.array([1.0]))
    proc.initialize(jnp.array([0.1, 0.0]))
    return proc.simulate(dt=0.01, Nsteps=20_000, key=random.PRNGKey(1), prerun=100, oversampling=4)


@pytest.fixture(scope="module")
def od_fit(od_coll):
    basis = monomials_up_to(2, dim=2, rank="vector")
    inf = SFI.OverdampedLangevinInference(od_coll)
    inf.infer_force_linear(basis)
    inf.compute_force_error()
    return inf, basis


def _units_respected(support, groups_idx, protected_idx):
    s = set(int(i) for i in support)
    return set(protected_idx) <= s and all(set(g) <= s or not set(g) & s for g in groups_idx)


@pytest.mark.parametrize("method, kwargs", [
    ("beam", {}), ("greedy", {}), ("stlsq", {}), ("lasso", {}), ("hillclimb", {"seed": 0, "patience": 30}),
])
def test_single_function_units_are_the_plain_search(od_fit, method, kwargs):
    """Groups of one function and nothing protected: today's search, bit for bit."""
    inf, basis = od_fit
    r0 = inf.sparsify_force(p=0.05, method=method, **kwargs)
    s0, c0 = np.asarray(inf.force_support), np.asarray(inf.force_coefficients)
    r1 = inf.sparsify_force(p=0.05, method=method, protected=[], groups=[[i] for i in range(len(basis))], **kwargs)
    assert r1.units is None and r1.best_info_by_k == r0.best_info_by_k
    assert r1.best_support_by_k == r0.best_support_by_k
    np.testing.assert_array_equal(np.asarray(inf.force_support), s0)
    np.testing.assert_array_equal(np.asarray(inf.force_coefficients), c0)


def test_protected_terms_and_groups_by_label(od_fit):
    inf, basis = od_fit
    labels = list(basis.labels)
    res = inf.sparsify_force(p=0.05, protected=PROTECTED, groups=GROUPS)
    prot = [labels.index(lab) for lab in PROTECTED]
    groups = [[labels.index(lab) for lab in g] for g in GROUPS.values()]
    S = np.asarray(inf.force_support)
    assert sorted(S.tolist()) == [0, 1, 2, 3, 4, 5]
    assert res.selected()["names"] == ["lin_x0", "lin_x1"]
    assert res.p == len(basis) - 2 - 2 and res.protected == (0, 1)
    for entry in res.front.values():
        assert _units_respected(entry["support"], groups, prot)
    for info, s in zip(res.best_info_by_k, res.best_support_by_k):
        if np.isfinite(info):  # sizes the search never reached keep an empty placeholder, as in a plain search
            assert _units_respected(s, groups, prot)
    # the error read-outs describe the selected support
    assert np.asarray(inf.force_coefficients_stderr).shape == (S.size,)
    cov = np.asarray(inf.force_inferred.param_cov)
    assert cov.shape == (len(basis), len(basis))
    off = np.setdiff1d(np.arange(len(basis)), S)
    assert np.all(cov[off] == 0.0) and np.all(cov[:, off] == 0.0)
    # true linear force recovered within its error bars, quadratic terms pruned
    C = np.asarray(inf.force_coefficients_full)
    truth = np.array([0.0, 0.0, -1.0, -0.5, 0.5, -1.0])
    assert np.all(np.abs(C[S] - truth) < 4.0 * np.asarray(inf.force_coefficients_stderr))
    assert np.all(C[6:] == 0.0)


def test_selection_uses_the_fit_metric(od_fit):
    """The kept coefficients are the restricted solve of the fit's own selection metric (M, G) on the support."""
    inf, _ = od_fit
    inf.sparsify_force(p=0.05, protected=PROTECTED, groups=GROUPS)
    S = np.asarray(inf.force_support)
    M = np.asarray(inf.force_scorer.M, dtype=float)
    G = np.asarray(inf.force_scorer.G, dtype=float)
    np.testing.assert_allclose(np.asarray(inf.force_coefficients), np.linalg.solve(G[np.ix_(S, S)], M[S]),
                               rtol=2e-3, atol=1e-4)


def test_exhaustive_method_and_max_k(od_fit):
    inf, _ = od_fit
    beam = inf.sparsify_force(p=0.05, protected=PROTECTED, groups=GROUPS)
    exact = inf.sparsify_force(p=0.05, protected=PROTECTED, groups=GROUPS, method="exhaustive", max_k=2)
    assert exact.method == "exhaustive" and exact.selected()["support"] == beam.selected()["support"]
    assert exact.best_info_by_k[1] >= beam.best_info_by_k[1] - 1e-6
    capped = inf.sparsify_force(p=0.05, protected=PROTECTED, groups=GROUPS, max_k=1)
    assert len(capped.best_info_by_k) == 2 and capped.selected()["k"] <= 1


def test_coefficient_strategies(od_fit):
    inf, _ = od_fit
    inf.sparsify_force(p=0.05, method="lasso", protected=PROTECTED)
    assert {0, 1} <= set(np.asarray(inf.force_support).tolist())
    with pytest.raises(ValueError, match="cannot keep groups together"):
        inf.sparsify_force(method="stlsq", groups=GROUPS)


def test_bad_inputs_raise(od_fit):
    inf, _ = od_fit
    with pytest.raises(ValueError, match="unknown feature label"):
        inf.sparsify_force(protected=["not-a-label"])
    with pytest.raises(ValueError, match="disjoint"):
        inf.sparsify_force(groups=[["x0·e0", "x0·e1"], ["x0·e1"]])
    with pytest.raises(ValueError, match="Unknown sparsity method"):
        inf.sparsify_force(method="nope", groups=GROUPS)


def test_pareto_plot_marks_the_selected_unit_model(od_fit):
    import matplotlib.pyplot as plt

    from SFI.utils.plotting import plot_pareto_front

    inf, _ = od_fit
    res = inf.sparsify_force(p=0.05, protected=PROTECTED, groups=GROUPS)
    ax = plot_pareto_front(res, criteria=("PASTIS",))
    assert ax.get_xlabel() == "Model size k (units)"
    sel = res.selected()
    marks = [ln for ln in ax.get_lines() if ln.get_marker() == "o"]
    assert any(np.allclose(ln.get_ydata(), [sel["info"]]) for ln in marks)
    plt.close(ax.figure)


# ── underdamped: model-free metric ───────────────────────────────────────────


def test_underdamped_model_free_metric_with_protected_friction():
    """A protected friction and grouped quadratic terms, selected in the model-free metric ``force_fisher_full``;
    the error read-outs describe the support."""
    X = oscillator(1.0, 0.5, 0.05, 8_000, seed=1, n_walkers=10)
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=0.05)
    basis = monomials_up_to(order=2, dim=1, include_constant=True, include_x=True, include_v=True, rank="vector")
    labels = list(basis.labels)
    inf = SFI.UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant()
    inf.infer_force_linear(basis)
    inf.compute_force_error()
    F = np.asarray(inf.force_fisher_full, dtype=float)
    np.testing.assert_allclose(np.asarray(inf.force_scorer.G, dtype=float), F, rtol=1e-6)
    C_full = np.asarray(inf.force_coefficients_full, dtype=float)
    res = inf.sparsify_force(p=0.05, protected=["v0·e0"], groups=[[lab for lab in labels if "^2" in lab]])
    S = np.asarray(inf.force_support)
    assert [labels[i] for i in S] == ["x0·e0", "v0·e0"]
    assert res.protected == (labels.index("v0·e0"),)
    np.testing.assert_allclose(np.asarray(inf.force_coefficients), np.linalg.solve(F[np.ix_(S, S)], (F @ C_full)[S]),
                               rtol=2e-3)
    stderr = np.asarray(inf.force_coefficients_stderr)
    assert stderr.shape == (2,)
    assert np.all(np.abs(np.asarray(inf.force_coefficients) - [-1.0, -0.5]) < 4.0 * stderr)
    assert np.asarray(inf.force_inferred.param_cov).shape == (len(basis), len(basis))


# ── diffusion ────────────────────────────────────────────────────────────────


def test_sparsify_diffusion_with_protected_constant():
    """Blowtorch D(x) = D0 (1 + g x) on {1, x, x², x³}: the constant protected, (x², x³) as one group."""
    D0, g = 0.5, 0.3
    (x,) = x_components(1)
    (ex,) = unit_axes(1)
    proc = OverdampedProcess(F=(x - x**3) * ex, D=D0 * (1.0 + g * x) * identity_matrix_basis(1),
                             theta_F=jnp.array([1.0]), theta_D=jnp.array([1.0]))
    proc.initialize(jnp.array([0.5]))
    coll = proc.simulate(dt=0.01, Nsteps=50_000, key=random.PRNGKey(7), prerun=200, oversampling=10)
    inf = SFI.OverdampedLangevinInference(coll)
    inf.compute_diffusion_constant(method="WeakNoise")
    inf.infer_force_linear(monomials_up_to(3, dim=1, rank="vector"), preset="legacy-clean")
    inf.infer_diffusion_linear(monomials_up_to(3, dim=1, rank="symmetric_matrix"), M_mode="WeakNoise")
    res = inf.sparsify_diffusion(p=0.05, protected=[0], groups=[[2, 3]])
    assert sorted(np.asarray(inf.diffusion_support).tolist()) == [0, 1]
    assert res.protected == (0,) and res.units == ((1,), (2, 3))
    C = np.asarray(inf.diffusion_coefficients_full)
    np.testing.assert_allclose(C[:2], [D0, D0 * g], atol=0.02)
