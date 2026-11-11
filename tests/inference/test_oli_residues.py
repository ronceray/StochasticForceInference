"""Residues of the instrument fit's approximate corrections in its error bars (``preset="instrument"``).

The residues are bias estimates of the coefficients (with the covariance of their estimate).  They enter the error bars
of the model in use: along each direction of the joint eigenbasis of that covariance and the estimator's sampling
covariance, the squared bias less its estimation variance, floored at zero
(:func:`SFI.inference._oli_instrument.project_residues`); for a selected model, projected on it first.  On a collinear
dictionary a per-coefficient bound would carry the noise of the bias estimate into the combinations the data
determine well, and the error bars would change with the forward-noise draws.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from SFI import TrajectoryCollection
from SFI.bases import monomials_up_to
from SFI.inference import _oli_instrument
from SFI.inference._oli_instrument import project_residues
from SFI.inference.overdamped import OverdampedLangevinInference


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _spd(rng, k, scale=1.0):
    M = rng.standard_normal((k, k))
    return scale * (M @ M.T + 0.1 * np.eye(k))


def test_projection_does_not_depend_on_the_parametrization():
    rng = np.random.default_rng(0)
    k = 5
    sigma, V = _spd(rng, k), _spd(rng, k, 0.3)
    bias = [dict(delta=rng.standard_normal(k), cov=V), dict(delta=0.1 * rng.standard_normal(k), cov=None)]
    out = project_residues(bias, np.eye(k), sigma)
    M = rng.standard_normal((k, k)) + 3.0 * np.eye(k)            # new coefficients M C
    bias_M = [dict(delta=M @ t["delta"], cov=None if t["cov"] is None else M @ t["cov"] @ M.T) for t in bias]
    np.testing.assert_allclose(project_residues(bias_M, np.eye(k), M @ sigma @ M.T), M @ out @ M.T,
                               rtol=1e-8, atol=1e-10)


def test_noise_level_residue_adds_little_where_it_is_precise():
    """A bias estimate that is pure noise, a hundred times more precise than the estimator: the added covariance
    stays at its noise level relative to the sampling covariance, whatever the parametrization's collinearity."""
    rng = np.random.default_rng(1)
    k = 8
    Q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    sigma = Q @ np.diag(np.logspace(-6, 2, k)) @ Q.T          # strongly collinear coordinates
    V = 0.01 * sigma
    adds = []
    for seed in range(20):
        d = np.random.default_rng(seed).multivariate_normal(np.zeros(k), V)
        adds.append(np.trace(np.linalg.solve(sigma, project_residues([dict(delta=d, cov=V)], np.eye(k), sigma))))
    assert np.mean(adds) < 0.05 * k


def _pair_fit(seed):
    from scipy.linalg import expm, solve_continuous_lyapunov

    from SFI.bases.pairs import power_kernels, radial_pair_basis
    from SFI.statefunc import Basis

    P, h, D = 3, 0.05, 0.5
    K = np.eye(P) - 0.3 * (np.ones((P, P)) - P * np.eye(P))
    S = solve_continuous_lyapunov(-K, -2.0 * D * np.eye(P))
    Phi = expm(-K * h)
    L = np.linalg.cholesky(S - Phi @ S @ Phi.T)
    rng = np.random.default_rng(6)
    z = rng.standard_normal(P) @ np.linalg.cholesky(S).T
    X = np.empty((4000, P, 1))
    for t in range(X.shape[0]):
        z = z @ Phi.T + rng.standard_normal(P) @ L.T
        X[t, :, 0] = z
    X += np.sqrt(10.0 * D * h) * rng.standard_normal(X.shape)
    springs = radial_pair_basis(power_kernels(degrees=[1, 3]), dim=1).dispatch_pairs(
        symmetric=True, exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    basis = Basis.stack([monomials_up_to(order=3, dim=1, rank="vector"), springs])
    orig = _oli_instrument.fit
    _oli_instrument.fit = lambda c, b, **kw: orig(c, b, seed=seed, **kw)
    try:
        inf = OverdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h), verbosity=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inf.infer_force_linear(basis)
            inf.compute_force_error()
    finally:
        _oli_instrument.fit = orig
    return inf


@pytest.fixture(scope="module")
def pair_fits():
    return _pair_fit(0), _pair_fit(1)


def test_error_bars_do_not_follow_the_forward_draws(pair_fits):
    """Two draw seeds: the error bars agree to the Monte-Carlo noise of the noise map itself (a few per cent on this
    short record), not within a factor of several as a per-coefficient residue bound allowed."""
    a, b = pair_fits
    assert a.metadata["force_instrument"]["noise_map"] == "forward-l2"
    np.testing.assert_allclose(np.asarray(b.force_coefficients_stderr), np.asarray(a.force_coefficients_stderr),
                               rtol=0.1)
    assert abs(b.force_predicted_MSE / a.force_predicted_MSE - 1.0) < 0.1


def test_selected_model_gets_its_projected_residues(pair_fits):
    inf = pair_fits[0]
    st = inf._force_longrun_state
    assert st["preset"] == "instrument" and st["bias"]
    S = np.array([1, 4])                                       # x and the linear spring
    F = st["fisher64"]
    sigma = np.linalg.pinv(F[np.ix_(S, S)], hermitian=True)
    C_S = sigma @ (F @ np.asarray(inf.force_coefficients_full))[S]
    inf._update_force_coefficients(jnp.asarray(C_S), support=S)
    expected = sigma + project_residues(st["bias"], sigma @ F[S, :], sigma)
    np.testing.assert_allclose(np.asarray(inf.force_G_pinv), expected, rtol=1e-6, atol=1e-12)
