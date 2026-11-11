"""``infer_diffusion_linear(method="drift-corrected")``: the exact underdamped D-field design (R8d).

An 8-frame per-frame diffusion on second differences from which the fitted force is subtracted, regressed
at the 4-frame test point of the model-free force design with its localisation noise deconvolved and its
smoothing corrected in the Gram matrix.  Exact at first order in Δt for D quadratic in (x, v) and exact
in the localisation noise.  The 1-D estimator is pinned against a numpy reference written with Hermite
polynomials (the prototype's deconvolution); the error bars are the long-run sandwich of the estimating
function rows, Gram rows included.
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
    """Run this module in float64 (the fit is compared to a numpy reference to 1e-9)."""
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


F_BASIS = monomials_up_to(order=1, dim=1, include_constant=False, include_x=True, include_v=True, rank="vector")
D_BASIS = monomials_up_to(order=2, dim=1, include_v=True, rank="symmetric_matrix")    # 1, x, v, x², xv, v²
EXPS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]


def _fit(X, h, *, mask=None):
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h, mask=None if mask is None else jnp.asarray(mask))
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="noisy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(F_BASIS, preset="model-free")
    inf.infer_diffusion_linear(D_BASIS, method="drift-corrected")
    return inf


def _hermite(z, k, s):
    """Probabilists' Hermite polynomial He_k with variance s: E[He_k(z + noise)] = z^k."""
    return sum((-1) ** j * factorial(k) / (factorial(j) * factorial(k - 2 * j) * 2 ** j) * s ** j * z ** (k - 2 * j)
               for j in range(k // 2 + 1))


def _reference(X, h, coef_force, lam):
    """R8d in 1-D with numpy: X (T, N); force coefficients on (x, v); Λ scalar.  Returns C on EXPS."""
    from SFI.inference._uli_diffusion import _M
    from SFI.inference._uli_model_free import _C7, _P2, _Q2

    T = X.shape[0]
    F = lambda x, v: coef_force[0] * x + coef_force[1] * v          # noqa: E731
    t = np.arange(3, T - 4)
    r = []
    for m in range(-2, 4):
        xm1, x0, xp1 = X[t + m - 1], X[t + m], X[t + m + 1]
        r.append(xp1 - 2.0 * x0 + xm1 - h * h * F((xm1 + x0 + xp1) / 3.0, (xp1 - xm1) / (2.0 * h)))
    r = np.stack(r)
    Dt = np.einsum("jtn,jk,ktn->tn", r, _M, r).ravel() / h ** 3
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
            e = (ea[0] + eb[0], ea[1] + eb[1])
            G[a, b] = np.mean(U(e))
            if e[1] >= 2:                         # -c7 h <D_t d_v^2 (g_a g_b)~>
                G[a, b] -= _C7 * h * e[1] * (e[1] - 1) * np.mean(Dt * U((e[0], e[1] - 2)))
    return np.linalg.solve(G, M)


@pytest.fixture(scope="module")
def oscillator():
    h, D = 0.1, 0.5
    A = np.array([[0.0, 1.0], [-1.0, -0.5]])
    X = _exact_ar(A, D * np.eye(1), h, 30_000, 2, seed=21)
    return X, h, D


def test_matches_a_hermite_reference(oscillator):
    X, h, D = oscillator
    Xn = X + np.sqrt(2.0 * D * h ** 3 * 4.5 / 9.0) * np.random.default_rng(22).standard_normal(X.shape)
    inf = _fit(Xn, h)
    lam = float(np.asarray(inf.Lambda)[0, 0])
    C_ref = _reference(Xn[..., 0], h, np.asarray(inf.force_coefficients_full), lam)
    C = np.asarray(inf.diffusion_coefficients_full)
    assert np.allclose(C, C_ref, rtol=1e-9, atol=1e-12), (C, C_ref)
    assert inf.metadata["diffusion_M_mode"] == "drift-corrected"


def test_recovers_constant_diffusion_under_noise(oscillator):
    X, h, D = oscillator
    Xn = X + np.sqrt(2.0 * D * h ** 3 * 4.5 / 9.0) * np.random.default_rng(23).standard_normal(X.shape)
    inf = _fit(Xn, h)
    inf.compute_diffusion_error()
    C = np.asarray(inf.diffusion_coefficients_full)
    se = np.asarray(inf.diffusion_coefficients_stderr)
    truth = np.array([D, 0, 0, 0, 0, 0])
    assert np.all(np.isfinite(se)) and np.all(se > 0)
    assert np.all(np.abs(C - truth) < 5.0 * se), (C, se)


def test_recovers_velocity_dependent_noise():
    from SFI.bases import unit_axes, v_components, x_components
    from SFI.langevin import UnderdampedProcess

    (x,), (v,), (ex,) = x_components(1), v_components(1), unit_axes(1)
    from SFI.bases import identity_matrix_basis

    k, gamma, D0, vc, dt = 1.0, 1.0, 0.5, 1.0, 0.05
    F_model = (-k * x - gamma * v) * ex
    D_model = D0 * (1.0 + (v / vc) ** 2) * identity_matrix_basis(1)
    proc = UnderdampedProcess(F=F_model, D=D_model, theta_F=jnp.ones(F_model.n_features),
                              theta_D=jnp.ones(D_model.n_features))
    proc.initialize(jnp.array([0.0]), v0=jnp.array([0.0]))
    coll = proc.simulate(dt=dt, Nsteps=200_000, key=jax.random.PRNGKey(3), prerun=500, oversampling=20)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="noisy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(F_BASIS, preset="model-free")
    inf.infer_diffusion_linear(D_BASIS, method="drift-corrected")
    inf.compute_diffusion_error()
    C = np.asarray(inf.diffusion_coefficients_full)
    se = np.asarray(inf.diffusion_coefficients_stderr)
    truth = np.array([D0, 0.0, 0.0, 0.0, 0.0, D0 / vc ** 2])
    assert np.all(np.abs(C - truth) < 5.0 * se + 0.02), (C, se)


def test_sparsify_and_frame_loss(oscillator):
    X, h, D = oscillator
    Xn = X + np.sqrt(2.0 * D * h ** 3 * 4.5 / 9.0) * np.random.default_rng(24).standard_normal(X.shape)
    mask = np.random.default_rng(25).random(X.shape[:2]) > 0.1
    inf = _fit(Xn, h, mask=mask)
    inf.sparsify_diffusion(criterion="PASTIS")
    assert list(np.asarray(D_BASIS.labels)[np.asarray(inf.diffusion_support)]) == ["1·S00"]
    inf.compute_diffusion_error()
    assert abs(float(np.asarray(inf.diffusion_coefficients)[0]) - D) < 5.0 * float(
        np.asarray(inf.diffusion_coefficients_stderr)[0])


def test_argument_checks(oscillator):
    X, h, D = oscillator
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:3000]), dt=h)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="noisy")
    with pytest.raises(RuntimeError, match="fitted force"):
        inf.infer_diffusion_linear(D_BASIS, method="drift-corrected")
    inf.infer_force_linear(F_BASIS, preset="legacy-robust")
    with pytest.raises(ValueError):
        inf.infer_diffusion_linear(D_BASIS, method="drift-corrected", M_mode="MSD")
    with pytest.raises(ValueError):
        inf.infer_diffusion_linear(D_BASIS, method="something")
    inf.infer_diffusion_linear(D_BASIS, method="drift-corrected")      # any force preset drives the correction
    assert np.all(np.isfinite(np.asarray(inf.diffusion_coefficients_full)))


@pytest.mark.slow
def test_error_bars_are_calibrated():
    h, D, rho = 0.1, 0.5, 4.5
    A = np.array([[0.0, 1.0], [-1.0, -0.5]])
    C, V = [], []
    for s in range(24):
        X = _exact_ar(A, D * np.eye(1), h, 20_000, 1, seed=300 + s)
        X = X + np.sqrt(2.0 * D * h ** 3 * rho / 9.0) * np.random.default_rng(400 + s).standard_normal(X.shape)
        inf = _fit(X, h)
        inf.compute_diffusion_error()
        C.append(np.asarray(inf.diffusion_coefficients_full))
        V.append(np.diag(np.asarray(inf.diffusion_coefficients_covariance)))
    r = np.var(np.asarray(C), axis=0, ddof=1) / np.mean(V, axis=0)
    assert np.all((r > 0.45) & (r < 2.0)), r                  # 95 % band of 23 dof: 0.54 - 1.6
