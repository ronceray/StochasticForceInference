"""Underdamped linear fits: the path-resolution check (a covariate that varies along the motion within a stencil).

The motivating case: a velocity-quadratic force lam (grad rho(x) . v) v on a field rho that the particle crosses in a
frame or two.  The four-frame default then attenuates lam by the path attenuation kappa of the feature.
"""
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from SFI.bases import monomials_up_to
from SFI.inference import UnderdampedLangevinInference
from SFI.inference import _uli_path_resolution as pr
from SFI.langevin import UnderdampedProcess
from SFI.statefunc import make_basis, make_sf
from SFI.trajectory import TrajectoryCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _uli_helpers import oscillator  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Very short trajectory")


def _g(x, ell):
    """grad of ell sin(x0/ell) cos(x1/ell): a smooth field of wavenumber 1/ell, |g| <= 1."""
    return jnp.stack([jnp.cos(x[..., 0] / ell) * jnp.cos(x[..., 1] / ell),
                      -jnp.sin(x[..., 0] / ell) * jnp.sin(x[..., 1] / ell)], axis=-1)


def _basis(ell):
    return make_basis(lambda x, v, mask=None: jnp.stack([x, v, jnp.dot(_g(x, ell), v) * v], axis=-1), dim=2, rank=1,
                      n_features=3, needs_v=True, labels=["x", "v", "lam"])


def _sim(ell, dt, n, *, speed_dependent=False, seed=0, lam=-0.3):
    if speed_dependent:
        def D(x, v):
            s = v @ v
            return (0.02 + 0.58 * s / (s + 0.25)) * jnp.eye(2)
    else:
        def D(x, v):
            return 0.3 * jnp.eye(2)
    proc = UnderdampedProcess(_basis(ell), D=make_sf(D, dim=2, rank=2, needs_v=True),
                              theta_F=jnp.asarray([-1.0, -1.0, lam]))
    proc.initialize(jnp.zeros(2), v0=jnp.zeros(2))
    coll = proc.simulate(dt=dt, Nsteps=n, key=jax.random.PRNGKey(seed), prerun=200, oversampling=8)
    X = np.asarray(coll.datasets[0].X, dtype=float).reshape(n, 1, 2)
    return TrajectoryCollection.from_arrays(X=X, dt=dt)


def _fit(coll, basis, preset):
    inf = UnderdampedLangevinInference(coll)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        inf.compute_diffusion_constant()
        inf.infer_force_linear(basis, preset=preset)
        inf.compute_force_error()
    return inf, [str(w.message) for w in rec]


def _kappa_numpy(X, h, ell, design):
    """Reference kappa (piecewise-linear path, the same Gauss nodes), the velocity held at the stencil's v_hat."""
    spec = pr.DESIGNS[design]
    fr = spec["frames"]
    n = X.shape[0] - (fr[-1] - fr[0])
    x = {j: X[j - fr[0]: j - fr[0] + n] for j in fr}

    def b(xx, vv):
        return np.sum(np.asarray(_g(jnp.asarray(xx), ell)) * vv, -1)[..., None] * vv

    xh = sum(w * x[j] for j, w in spec["x"].items())
    vh = sum(w * x[j] for j, w in spec["v"].items()) / h
    xbar = 0.0
    bbar = 0.0
    for weights, c in pr._nodes(design):
        pos = sum(w * x[j] for j, w in weights.items())
        bbar = bbar + c * b(pos, vh)
        xbar = xbar + c * pos
    eps = 1e-6                                          # first-order term along x_bar - x_hat, by central difference
    lin = (b(xh + eps * (xbar - xh), vh) - b(xh - eps * (xbar - xh), vh)) / (2 * eps)
    b0 = b(xh, vh)
    return float(np.sum((bbar - lin) * b0) / np.sum(b0 * b0))


@pytest.fixture(scope="module")
def rough():
    return _sim(0.05, 0.2, 3000, seed=1)


def test_constant_and_linear_features_have_kappa_one():
    X = oscillator(1.0, 0.5, 0.05, 4000, 3, D0=0.5)
    coll = TrajectoryCollection.from_arrays(X=X, dt=0.05)
    B = monomials_up_to(order=1, dim=1, include_constant=True, include_v=True, rank="vector")
    for design in pr.DESIGNS:
        kappa = pr.path_resolution(coll, B, np.eye(1), design)["kappa"]
        np.testing.assert_allclose(kappa, 1.0, atol=1e-5)


@pytest.fixture
def x64():
    """float64 for an exact comparison (in float32 kappa carries ~3e-3 of accumulation rounding: its numerator is a
    small difference of node terms each the size of the denominator)."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


@pytest.mark.parametrize("design", sorted(pr.DESIGNS))
def test_kappa_matches_an_independent_computation(x64, design):
    coll = _sim(0.05, 0.2, 2000, seed=1)
    X = np.asarray(coll.datasets[0].X, dtype=float)[:, 0, :]
    got = pr.path_resolution(coll, _basis(0.05), np.eye(2), design)["kappa"]
    np.testing.assert_allclose(got[:2], 1.0, atol=1e-12)
    assert got[2] == pytest.approx(_kappa_numpy(X, 0.2, 0.05, design), abs=1e-7)


def test_unresolved_covariate_warns_and_resolved_one_does_not(rough):
    inf, msgs = _fit(rough, _basis(0.05), "model-free")
    meta = inf.metadata["force_path_resolution"]
    assert meta["available"] and meta["design"] == "K4"
    assert meta["unresolved"] == ["lam"]
    assert meta["kappa"][2] < 0.5 and meta["kappa"][:2] == pytest.approx([1.0, 1.0], abs=1e-5)
    assert any("does not resolve" in m and "lam" in m for m in msgs)

    smooth = _sim(2.0, 0.05, 3000, seed=2)
    inf, msgs = _fit(smooth, _basis(2.0), "model-free")
    assert inf.metadata["force_path_resolution"]["unresolved"] == []
    assert not any("does not resolve" in m for m in msgs)


def test_legacy_presets_check_their_own_stencil(rough):
    inf, _ = _fit(rough, _basis(0.05), "legacy-robust")
    meta = inf.metadata["force_path_resolution"]
    assert meta["design"] == "3-frame" and meta["kappa"][2] < 1.0


def test_the_check_never_breaks_the_error_analysis(rough, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("unsupported layout")

    monkeypatch.setattr(pr, "path_resolution", boom)
    inf, msgs = _fit(rough, _basis(0.05), "model-free")
    assert inf.metadata["force_path_resolution"] == {"available": False, "reason": "RuntimeError: unsupported layout"}
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_stderr)))


def test_the_fit_alone_runs_no_check(rough):
    """The check compares predicted biases with error bars: it runs with the error analysis, not in the fit (whose
    cost it would raise by a compilation)."""
    inf = UnderdampedLangevinInference(rough)
    inf.compute_diffusion_constant()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        inf.infer_force_linear(_basis(0.05))
    assert "force_path_resolution" not in inf.metadata
    assert not any("does not resolve" in str(w.message) for w in rec)


def test_the_check_follows_the_support(rough):
    inf, _ = _fit(rough, _basis(0.05), "model-free")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.sparsify_force(criterion="PASTIS", p=0.05)
        inf.compute_force_error()
    meta = inf.metadata["force_path_resolution"]
    support = np.asarray(inf.force_support, dtype=int)
    assert meta["labels"] == [["x", "v", "lam"][a] for a in support]
    assert len(meta["kappa"]) == len(meta["bias_z"]) == support.size


# ------------------------------------------------------------------------------------------------- legacy error bars

def test_legacy_error_bars_are_the_clean_fisher_formula():
    """A legacy fit reports G^-1 error bars and runs only the path-resolution check (no long-run comparison)."""
    coll = _sim(0.5, 0.125, 4000, speed_dependent=True, seed=3)
    inf, msgs = _fit(coll, _basis(0.5), "legacy-robust")
    assert "force_covariance_longrun" not in inf.metadata
    assert not any("long-run covariance" in m for m in msgs)
    np.testing.assert_allclose(np.asarray(inf.force_coefficients_stderr),
                               np.sqrt(np.diag(np.asarray(inf.force_G_pinv))), rtol=1e-6)
