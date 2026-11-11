"""The default underdamped diffusion estimators: the model-free force design's per-frame diffusion.

``compute_diffusion_constant()`` averages, and ``infer_diffusion_linear(basis)`` regresses, the 8-frame
per-frame diffusion D_t of ``infer_force_linear(preset="model-free")`` (the same stencil,
``SFI.inference._uli_model_free._d_t``).  The field is regressed at the force design's 4-frame test point
with its localisation noise removed by Gaussian deconvolution, on the plain (deconvolved) Gram.  No force
is needed.  Both are pinned against numpy references; the retired ``method="auto"`` runs the default with a
``FutureWarning``; the legacy stencils stay available by name.
"""

import warnings
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm, solve_continuous_lyapunov

from SFI import TrajectoryCollection
from SFI.bases import monomials_up_to
from SFI.inference.underdamped import UnderdampedLangevinInference


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    """Run this module in float64 (the fits are compared to numpy references to 1e-9)."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _exact_ar(A, D, h, n_frames, n_walkers, seed):
    """Stationary exact samples of dz = A z dt + noise on v, positions (T, N, d)."""
    d = D.shape[0]
    Q = np.zeros((2 * d, 2 * d))
    Q[d:, d:] = 2.0 * D
    S = solve_continuous_lyapunov(A, -Q)
    S = 0.5 * (S + S.T)
    Phi = expm(A * h)
    C = S - Phi @ S @ Phi.T
    L = np.linalg.cholesky(0.5 * (C + C.T))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_walkers, 2 * d)) @ np.linalg.cholesky(S).T
    out = np.empty((n_frames, n_walkers, d))
    for t in range(n_frames):
        z = z @ Phi.T + rng.standard_normal((n_walkers, 2 * d)) @ L.T
        out[t] = z[:, :d]
    return out


D_BASIS = monomials_up_to(order=2, dim=1, include_v=True, rank="symmetric_matrix")    # 1, x, v, x², xv, v²
EXPS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
A_OSC = np.array([[0.0, 1.0], [-1.0, -0.5]])


def _collection(X, h, mask=None):
    return TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h, mask=None if mask is None else jnp.asarray(mask))


def _per_frame_D(X, h):
    """K4's per-frame diffusion, numpy: D_t = sum_jk W_jk x_{t+j} x_{t+k} / h^3 on frames t-3 .. t+4 (1-D)."""
    from SFI.inference._uli_model_free import _W

    T = X.shape[0]
    t = np.arange(3, T - 4)
    Y = np.stack([X[t + j] for j in range(-3, 5)])           # (8, rows, N)
    return t, np.einsum("jtn,jk,ktn->tn", Y, _W, Y) / h ** 3


def _hermite(z, k, s):
    """Probabilists' Hermite polynomial He_k with variance s: E[He_k(z + noise)] = z^k."""
    return sum((-1) ** j * factorial(k) / (factorial(j) * factorial(k - 2 * j) * 2 ** j) * s ** j * z ** (k - 2 * j)
               for j in range(k // 2 + 1))


def _field_reference(X, h, lam):
    """The model-free D field in 1-D with numpy (deconvolved monomials, plain Gram).  X (T, N); Λ scalar."""
    from SFI.inference._uli_model_free import _P2, _Q2

    t, Dt = _per_frame_D(X, h)
    Dt = Dt.ravel()
    xh = (0.25 * (X[t - 1] + X[t] + X[t + 1] + X[t + 2])).ravel()
    vh = ((-0.3 * X[t - 1] - 0.1 * X[t] + 0.1 * X[t + 1] + 0.3 * X[t + 2]) / h).ravel()
    sx, sv = _P2 * lam, _Q2 * lam / h ** 2

    def U(e):                                     # deconvolved monomial x^e0 v^e1
        return _hermite(xh, e[0], sx) * _hermite(vh, e[1], sv)

    n = len(EXPS)
    G, M = np.zeros((n, n)), np.zeros(n)
    for a, ea in enumerate(EXPS):
        M[a] = np.mean(U(ea) * Dt)
        for b, eb in enumerate(EXPS):
            G[a, b] = np.mean(U((ea[0] + eb[0], ea[1] + eb[1])))
    return np.linalg.solve(G, M)


@pytest.fixture(scope="module")
def oscillator():
    h, D = 0.1, 0.5
    X = _exact_ar(A_OSC, D * np.eye(1), h, 30_000, 2, seed=31)
    Xn = X + np.sqrt(D * h ** 3) * np.random.default_rng(32).standard_normal(X.shape)      # r = Λ/(D h³) = 1
    return Xn, h, D


def test_constant_is_the_force_stencils_mean(oscillator):
    X, h, D = oscillator
    inf = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
    inf.compute_diffusion_constant()
    assert inf.metadata["diffusion_constant_method"] == "model-free"
    _, Dt = _per_frame_D(X[..., 0], h)
    assert np.allclose(float(np.asarray(inf.diffusion_average)[0, 0]), Dt.mean(), rtol=1e-10, atol=0.0)
    assert np.allclose(np.asarray(inf.A), 2.0 * np.asarray(inf.diffusion_average))


def test_auto_is_retired_and_runs_the_default(oscillator):
    X, h, D = oscillator
    ref = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
    ref.compute_diffusion_constant()
    inf = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
    with pytest.warns(FutureWarning, match="retired"):
        inf.compute_diffusion_constant(method="auto")
    assert inf.metadata["diffusion_constant_method"] == "model-free"
    assert np.array_equal(np.asarray(inf.diffusion_average), np.asarray(ref.diffusion_average))
    legacy = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
    legacy.compute_diffusion_constant(method="noisy")             # the legacy stencils stay available by name
    assert legacy.metadata["diffusion_constant_method"] == "noisy"
    with pytest.raises(ValueError, match="unknown method"):
        UnderdampedLangevinInference(_collection(X, h), verbosity=0).compute_diffusion_constant(method="lags")


def test_constant_is_free_of_the_drift_power():
    """On a coarse, noisy oscillator the 3-frame noisy stencil reads D-bar high by its O(dt) drift term
    (15/11) dt B; the default is exact at that order and in the noise."""
    h, D = 0.1, 0.5
    X = _exact_ar(A_OSC, D * np.eye(1), h, 200_000, 4, seed=33)
    X = X + np.sqrt(0.5 * D * h ** 3) * np.random.default_rng(34).standard_normal(X.shape)   # r = 0.5
    errs = {}
    for m in (None, "noisy"):
        inf = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
        inf.compute_diffusion_constant(method=m)
        errs[m] = float(np.asarray(inf.diffusion_average)[0, 0]) / D - 1.0
    assert abs(errs[None]) < 0.025, errs                    # long-run sd ~0.55 % at r = 0.5, 8e5 rows
    assert errs["noisy"] > 0.08, errs                       # the legacy stencil's drift bias


def test_field_matches_a_hermite_reference(oscillator):
    X, h, D = oscillator
    inf = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
    inf.compute_diffusion_constant()
    inf.infer_diffusion_linear(D_BASIS)                     # no force needed
    lam = float(np.asarray(inf.Lambda)[0, 0])
    C_ref = _field_reference(X[..., 0], h, lam)
    C = np.asarray(inf.diffusion_coefficients_full)
    assert np.allclose(C, C_ref, rtol=1e-9, atol=1e-12), (C, C_ref)
    assert inf.metadata["diffusion_M_mode"] == "model-free"
    assert np.isclose(inf.metadata["diffusion_model_free"]["Dbar"][0][0],
                      float(np.asarray(inf.diffusion_average)[0, 0]), rtol=1e-10)


def test_field_recovers_constant_diffusion_under_noise(oscillator):
    X, h, D = oscillator
    inf = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
    inf.compute_diffusion_constant()
    inf.infer_diffusion_linear(D_BASIS)
    inf.compute_diffusion_error()
    C = np.asarray(inf.diffusion_coefficients_full)
    se = np.asarray(inf.diffusion_coefficients_stderr)
    truth = np.array([D, 0, 0, 0, 0, 0])
    assert np.all(np.isfinite(se)) and np.all(se > 0)
    assert np.all(np.abs(C - truth) < 5.0 * se), (C, se)


def test_field_recovers_velocity_dependent_noise():
    from SFI.bases import identity_matrix_basis, unit_axes, v_components, x_components
    from SFI.langevin import UnderdampedProcess

    (x,), (v,), (ex,) = x_components(1), v_components(1), unit_axes(1)
    k, gamma, D0, vc, dt = 1.0, 1.0, 0.5, 1.0, 0.05
    F_model = (-k * x - gamma * v) * ex
    D_model = D0 * (1.0 + (v / vc) ** 2) * identity_matrix_basis(1)
    proc = UnderdampedProcess(F=F_model, D=D_model, theta_F=jnp.ones(F_model.n_features),
                              theta_D=jnp.ones(D_model.n_features))
    proc.initialize(jnp.array([0.0]), v0=jnp.array([0.0]))
    coll = proc.simulate(dt=dt, Nsteps=200_000, key=jax.random.PRNGKey(3), prerun=500, oversampling=20)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant()
    inf.infer_diffusion_linear(D_BASIS)
    inf.compute_diffusion_error()
    C = np.asarray(inf.diffusion_coefficients_full)
    se = np.asarray(inf.diffusion_coefficients_stderr)
    truth = np.array([D0, 0.0, 0.0, 0.0, 0.0, D0 / vc ** 2])
    assert np.all(np.abs(C - truth) < 5.0 * se + 0.02), (C, se)


def test_particles_frame_loss_and_sparsify():
    h, D = 0.1, 0.5
    X = _exact_ar(A_OSC, D * np.eye(1), h, 20_000, 3, seed=35)
    X = X + np.sqrt(D * h ** 3) * np.random.default_rng(36).standard_normal(X.shape)
    mask = np.random.default_rng(37).random(X.shape[:2]) > 0.1
    inf = UnderdampedLangevinInference(_collection(X, h, mask=mask), verbosity=0)
    inf.compute_diffusion_constant()
    inf.infer_diffusion_linear(D_BASIS)
    inf.sparsify_diffusion(criterion="PASTIS")
    assert list(np.asarray(D_BASIS.labels)[np.asarray(inf.diffusion_support)]) == ["1·S00"]
    inf.compute_diffusion_error()
    assert abs(float(np.asarray(inf.diffusion_coefficients)[0]) - D) < 5.0 * float(
        np.asarray(inf.diffusion_coefficients_stderr)[0])


def test_argument_checks(oscillator):
    X, h, D = oscillator
    coll = _collection(X[:3000], h)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant()
    with pytest.raises(ValueError, match="do not apply"):
        inf.infer_diffusion_linear(D_BASIS, method="model-free", M_mode="noisy")
    with pytest.raises(ValueError, match="unknown method"):
        inf.infer_diffusion_linear(D_BASIS, method="something")
    with pytest.raises(RuntimeError, match="fitted force"):
        inf.infer_diffusion_linear(D_BASIS, method="drift-corrected")
    inf.infer_diffusion_linear(D_BASIS, M_mode="noisy")                # the legacy fit, by name
    assert inf.metadata["diffusion_M_mode"] == "noisy" and inf.metadata["diffusion_G_mode"] == "rectangle"
    legacy_g = UnderdampedLangevinInference(coll, verbosity=0)
    legacy_g.compute_diffusion_constant(method="WeakNoise")
    legacy_g.infer_diffusion_linear(D_BASIS, G_mode="rectangle")       # G_mode alone also selects the legacy fit
    assert legacy_g.metadata["diffusion_M_mode"] == "noisy"
    short = UnderdampedLangevinInference(_collection(X[:7], h), verbosity=0)
    with pytest.raises(ValueError, match="8 consecutive frames"):
        short.compute_diffusion_constant()


@pytest.mark.slow
def test_error_bars_are_calibrated():
    h, D, r = 0.1, 0.5, 1.0
    C, V = [], []
    for s in range(24):
        X = _exact_ar(A_OSC, D * np.eye(1), h, 20_000, 1, seed=500 + s)
        X = X + np.sqrt(r * D * h ** 3) * np.random.default_rng(600 + s).standard_normal(X.shape)
        inf = UnderdampedLangevinInference(_collection(X, h), verbosity=0)
        inf.compute_diffusion_constant()
        inf.infer_diffusion_linear(D_BASIS)
        inf.compute_diffusion_error()
        C.append(np.asarray(inf.diffusion_coefficients_full))
        V.append(np.diag(np.asarray(inf.diffusion_coefficients_covariance)))
    ratio = np.var(np.asarray(C), axis=0, ddof=1) / np.mean(V, axis=0)
    assert np.all((ratio > 0.45) & (ratio < 2.0)), ratio            # 95 % band of 23 dof: 0.54 - 1.6
