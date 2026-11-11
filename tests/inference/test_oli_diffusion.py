"""``infer_diffusion_linear()`` (overdamped default, ``method="drift-corrected"``): the diffusion field regressed on the
residuals of the fitted force, a noise-robust stencil combined with the same-frame clean one.

On clean data the combination leans on the clean stencil; under localisation noise on the noise-robust one, which stays
unbiased where the clean stencil reads the noise as diffusion.  Error bars: long-run covariance of the rows.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from SFI import TrajectoryCollection
from SFI.bases import monomials_up_to
from SFI.inference.overdamped import OverdampedLangevinInference


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


D0, A_D = 0.5, 0.3                 # D(x) = D0 (1 + a x)
TRUE_D = np.array([D0, D0 * A_D, 0.0])            # coefficients of monomials_up_to(2, rank="symmetric_matrix")
FORCE_B = monomials_up_to(order=3, dim=1, rank="vector")
DIFF_B = monomials_up_to(order=2, dim=1, rank="symmetric_matrix")


def _multiplicative_well(n_frames, n_walkers, h, seed, substeps=20):
    """dx = (x - x^3) dt + sqrt(2 D(x)) dW (Ito), Euler-Maruyama on a fine grid, recorded every h."""
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.0, 1.0], size=n_walkers) + 0.2 * rng.standard_normal(n_walkers)
    dt = h / substeps
    out = np.empty((n_frames, n_walkers, 1))
    for t in range(n_frames):
        for _ in range(substeps):
            Dx = D0 * (1.0 + A_D * x)
            x = x + (x - x ** 3) * dt + np.sqrt(2.0 * Dx * dt) * rng.standard_normal(n_walkers)
        out[t, :, 0] = x
    return out


@pytest.fixture(scope="module")
def well():
    h = 0.02
    return _multiplicative_well(25_000, 4, h, seed=5), h


def _fit(X, h):
    inf = OverdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h), verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(FORCE_B)
        inf.infer_diffusion_linear(DIFF_B)
        inf.compute_diffusion_error()
    return inf


def test_clean_data_lean_on_the_clean_stencil(well):
    X, h = well
    inf = _fit(X, h)
    md = inf.metadata["diffusion_drift_corrected"]
    assert inf.metadata["diffusion_M_mode"] == "drift-corrected"
    assert md["frame_t"]["weight"] > 0.5
    C = np.asarray(inf.diffusion_coefficients_full)
    se = np.asarray(inf.diffusion_coefficients_stderr)
    assert np.all(np.isfinite(se)) and np.all(se > 0)
    assert np.all(np.abs(C - TRUE_D) < 4.0 * se), (C, se)


def test_noisy_data_keep_the_noise_robust_field(well):
    """Localisation noise of 2 D dt: the clean stencil reads it as diffusion (its level is off by many errors), the
    combination keeps the noise-robust field, consistent with the truth."""
    X, h = well
    sigma = np.sqrt(2.0 * D0 * h)
    Xn = X + sigma * np.random.default_rng(9).standard_normal(X.shape)
    inf = _fit(Xn, h)
    md = inf.metadata["diffusion_drift_corrected"]
    C = np.asarray(inf.diffusion_coefficients_full)
    se = np.asarray(inf.diffusion_coefficients_stderr)
    assert md["frame_t"]["weight"] < 0.2
    assert np.all(np.abs(C - TRUE_D) < 4.0 * se), (C, se)
    C_clean = np.asarray(md["coefficients_clean"])
    assert abs(C_clean[0] - D0) > 10.0 * se[0]
    np.testing.assert_allclose(np.asarray(md["Lambda"]).ravel()[0], sigma ** 2, rtol=0.1)


def test_without_a_force_fit_and_modes_select_the_legacy_fit(well):
    X, h = well
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:2000]), dt=h)
    inf = OverdampedLangevinInference(coll, verbosity=0)
    with pytest.raises(RuntimeError, match="infer_force_linear"):
        inf.infer_diffusion_linear(DIFF_B, method="drift-corrected")
    nofit = OverdampedLangevinInference(coll, verbosity=0)          # 2.0 scripts that fit the field first still run
    with pytest.warns(FutureWarning, match="without a linear force fit"):
        nofit.infer_diffusion_linear(DIFF_B)
    assert nofit.metadata["diffusion_M_mode"] in ("noisy", "WeakNoise")
    inf2 = OverdampedLangevinInference(coll, verbosity=0)
    inf2.compute_diffusion_constant(method="WeakNoise")
    inf2.infer_diffusion_linear(DIFF_B, M_mode="WeakNoise")
    assert inf2.metadata["diffusion_M_mode"] == "WeakNoise"
    with pytest.raises(ValueError, match="one or the other"):
        OverdampedLangevinInference(coll, verbosity=0).infer_diffusion_linear(DIFF_B, method="drift-corrected",
                                                                            M_mode="noisy")


def test_selection_and_default_basis(well):
    """sparsify_diffusion keeps the two true terms; without a basis the field is the constant symmetric matrix."""
    X, h = well
    inf = _fit(X, h)
    inf.sparsify_diffusion(criterion="PASTIS")
    assert sorted(int(i) for i in np.asarray(inf.diffusion_support)) == [0, 1]
    inf2 = OverdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h), verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf2.infer_force_linear(FORCE_B)
        inf2.infer_diffusion_linear()
    assert np.asarray(inf2.diffusion_coefficients_full).shape == (1,)


def test_two_dimensional_field_and_unsupported_input():
    """A 2-D field (rotating trap, constant isotropic D) is consistent with the truth; dataset weights other than 1
    make the default warn and run the legacy stencil fit."""
    from scipy.linalg import expm, solve_continuous_lyapunov

    K = np.array([[1.0, -0.7], [0.7, 1.0]])
    D, h, n = 0.5, 0.02, 20_000
    S = solve_continuous_lyapunov(-K, -2.0 * D * np.eye(2))
    Phi = expm(-K * h)
    L = np.linalg.cholesky(S - Phi @ S @ Phi.T)
    rng = np.random.default_rng(2)
    z = rng.standard_normal((4, 2)) @ np.linalg.cholesky(S).T
    X = np.empty((n, 4, 2))
    for t in range(n):
        z = z @ Phi.T + rng.standard_normal(z.shape) @ L.T
        X[t] = z
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h)
    B = monomials_up_to(order=1, dim=2, rank="symmetric_matrix")
    truth = np.zeros(B.n_features)
    labels = list(B.labels)
    truth[labels.index("1·S00")] = truth[labels.index("1·S11")] = D
    inf = OverdampedLangevinInference(coll, verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(monomials_up_to(order=1, dim=2, rank="vector"))
        inf.infer_diffusion_linear(B)
        inf.compute_diffusion_error()
    C, se = np.asarray(inf.diffusion_coefficients_full), np.asarray(inf.diffusion_coefficients_stderr)
    assert np.all(np.abs(C - truth) < 4.0 * se), (C, se)
    w = OverdampedLangevinInference(coll.with_weights([2.0]), verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w.infer_force_linear(monomials_up_to(order=1, dim=2, rank="vector"))
    with pytest.warns(UserWarning, match="legacy stencil fit"):
        w.infer_diffusion_linear(B)
    assert w.metadata["diffusion_M_mode"] in ("noisy", "WeakNoise")
