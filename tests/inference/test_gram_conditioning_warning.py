"""The linear force estimators warn when the force Gram loses directions.

A collinear dictionary (two features proportional to each other) makes the
Gram singular: the solve still returns coefficients, but along the null
direction they are rounding noise and the pseudo-inverse covariance gives them
zero variance.  The engine records the condition number of the unit-diagonal
Gram in ``metadata["force_gram_cond"]`` and warns when singular values fall
below the pseudo-inverse cutoff; a well-conditioned basis is silent, however
its features are scaled.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from SFI.bases import monomials_up_to
from SFI.inference.overdamped import OverdampedLangevinInference
from SFI.inference.underdamped import UnderdampedLangevinInference
from SFI.statefunc import make_basis
from SFI.trajectory import TrajectoryCollection
from SFI.utils.maths import normalized_gram, pinv_rtol


def _ou_collection(T=3000, dt=0.01, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((T, 1), dtype=np.float32)
    for t in range(T - 1):
        x[t + 1] = x[t] - dt * x[t] + np.sqrt(2.0 * 0.5 * dt) * rng.normal(size=1)
    return TrajectoryCollection.from_arrays(X=jnp.asarray(x), dt=dt)


def _collinear_basis():
    return make_basis(lambda x, mask=None: jnp.stack([x, 2.0 * x], axis=-1), dim=1, rank=1, n_features=2)


def _no_gram_warning(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fn()
    assert not [w for w in rec if "working precision" in str(w.message)]


def test_overdamped_collinear_basis_warns():
    inf = OverdampedLangevinInference(_ou_collection())
    inf.compute_diffusion_constant()
    with pytest.warns(UserWarning, match="working precision"):
        inf.infer_force_linear(_collinear_basis(), preset="legacy-clean")
    assert inf.metadata["force_gram_cond"] > 1e6
    assert inf.metadata["force_gram_rank_deficit"] == 1


def test_overdamped_well_conditioned_basis_is_silent():
    inf = OverdampedLangevinInference(_ou_collection())
    inf.compute_diffusion_constant()
    _no_gram_warning(lambda: inf.infer_force_linear(monomials_up_to(1, dim=1, rank="vector"), preset="legacy-clean"))
    assert 1.0 <= inf.metadata["force_gram_cond"] < 1e3


def test_underdamped_collinear_basis_warns():
    rng = np.random.default_rng(1)
    T, dt = 3000, 0.01
    x, v = np.zeros((T, 1), dtype=np.float32), np.zeros(1, dtype=np.float32)
    for t in range(T - 1):
        v = v + dt * (-x[t] - v) + np.sqrt(2.0 * 0.5 * dt) * rng.normal(size=1)
        x[t + 1] = x[t] + dt * v
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(x), dt=dt)
    inf = UnderdampedLangevinInference(coll)
    inf.compute_diffusion_constant()
    B = make_basis(lambda x, v, mask=None: jnp.stack([v, 3.0 * v], axis=-1), dim=1, rank=1, n_features=2, needs_v=True)
    with pytest.warns(UserWarning, match="working precision"):
        inf.infer_force_linear(B, preset="legacy-clean")
    assert inf.metadata["force_gram_cond"] > 1e6
    assert inf.metadata["force_gram_rank_deficit"] == 1


def test_badly_scaled_basis_is_silent():
    """Rescaling a feature changes the raw condition number, not the normalized one."""
    inf = OverdampedLangevinInference(_ou_collection())
    inf.compute_diffusion_constant()
    B = make_basis(lambda x, mask=None: jnp.stack([1e-3 * x, 1e3 * x**3], axis=-1), dim=1, rank=1, n_features=2)
    _no_gram_warning(lambda: inf.infer_force_linear(B, preset="legacy-clean"))
    G = inf.force_G_full
    assert float(jnp.linalg.cond(G)) > 1e6  # the raw Gram would have warned
    assert inf.metadata["force_gram_cond"] < 1e2
    assert inf.metadata["force_gram_rank_deficit"] == 0


def test_rank_deficit_is_the_pinv_cutoff():
    """The warning counts exactly the singular values the pseudo-inverse discards."""
    G = jnp.asarray(np.diag([1.0, 1.0, 1.0]) + 0.0, jnp.float32)
    G = G.at[1, 2].set(1.0 - 1e-7).at[2, 1].set(1.0 - 1e-7)  # nearly collinear pair, float32
    G_n = normalized_gram(G)
    s = np.asarray(jnp.linalg.svd(G_n, compute_uv=False))
    kept = np.linalg.matrix_rank(np.asarray(jnp.linalg.pinv(G_n, rtol=pinv_rtol(G_n)) @ G_n), tol=0.5)
    assert int(np.sum(s <= float(pinv_rtol(G_n)) * s[0])) == 3 - kept == 1
