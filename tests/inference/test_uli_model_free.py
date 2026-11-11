"""``infer_force_linear(preset="model-free")``: the exact underdamped design (K4).

Exact AR data of linear systems (no integrator error), many independent walkers.  The design is exact at
O(Δt) for any D(x, v) and in the localisation noise, so on the damped oscillator the coefficients sit
within a few percent of the truth at γΔt = 0.025 with or without noise.  The gyroscopic
correction (on by default) removes the O(Δt) bias of a rotating velocity coupling: without it a magnetic rotation rate
comes out as Ω(1 − 2c_Ω γΔt), c_Ω = 103/120.  The coefficient covariance is the long-run sandwich of
the influence rows; the clean-Fisher G⁻¹ is too narrow under localisation noise.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm, solve_continuous_lyapunov

from SFI import TrajectoryCollection
from SFI.bases import monomials_up_to
from SFI.inference.underdamped import UnderdampedLangevinInference

C_OMEGA = 103.0 / 120.0


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    """Run this module in float64 (the long-run covariance is compared to a reference to 1e-6)."""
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
    L = np.linalg.cholesky(0.5 * (S - Phi @ S @ Phi.T + (S - Phi @ S @ Phi.T).T))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_walkers, 2 * d)) @ np.linalg.cholesky(S).T
    out = np.empty((n_frames, n_walkers, d))
    for t in range(n_frames):
        z = z @ Phi.T + rng.standard_normal((n_walkers, 2 * d)) @ L.T
        out[t] = z[:, :d]
    return out


def _fit(X, h, basis, *, gyroscopic=False, mask=None):
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h, mask=None if mask is None else jnp.asarray(mask))
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="noisy")
    inf.infer_force_linear(basis, preset="model-free", gyroscopic=gyroscopic)
    return inf, np.asarray(inf.force_coefficients_full, dtype=float).ravel()


@pytest.fixture(scope="module")
def oscillator():
    k, g, D, h = 1.0, 0.5, 0.5, 0.05
    A = np.array([[0.0, 1.0], [-k, -g]])
    X = _exact_ar(A, D * np.eye(1), h, 20_000, 20, seed=1)
    basis = monomials_up_to(order=1, dim=1, include_constant=False, include_x=True, include_v=True, rank="vector")
    return X, h, D, basis, np.array([-k, -g])


def test_model_free_recovers_the_damped_oscillator(oscillator):
    X, h, D, basis, truth = oscillator
    inf, c = _fit(X, h, basis)
    assert np.max(np.abs(c - truth)) < 0.03, c
    assert inf.metadata["force_preset"] == "model-free"
    rows = inf.metadata["force_rows_model_free"]
    assert rows["rows_diffusion"] < rows["rows_force"]           # 8-frame rows are fewer than 4-frame rows
    inf.compute_force_error()
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_stderr)))


def test_model_free_is_exact_in_the_localisation_noise(oscillator):
    X, h, D, basis, truth = oscillator
    sigma = np.sqrt(2.0 * D * h ** 3 * 4.5 / 9.0)                  # rho = 4.5
    Xn = X + sigma * np.random.default_rng(2).standard_normal(X.shape)
    _, c = _fit(Xn, h, basis)
    assert np.max(np.abs(c - truth)) < 0.05, c


def test_model_free_with_missing_frames(oscillator):
    X, h, D, basis, truth = oscillator
    mask = np.random.default_rng(3).random(X.shape[:2]) > 0.05      # 5 % of the observations missing
    inf, c = _fit(X, h, basis, mask=mask)
    assert np.max(np.abs(c - truth)) < 0.05, c


def test_gyroscopic_option_removes_the_rotation_bias():
    k, g, Om, D, h = 1.0, 1.0, 1.0, 0.5, 0.1
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -k * np.eye(2)
    A[2:, 2:] = -g * np.eye(2) + Om * R
    X = _exact_ar(A, D * np.eye(2), h, 20_000, 10, seed=4)
    basis = monomials_up_to(order=1, dim=2, include_constant=False, include_x=True, include_v=True, rank="vector")
    lab = list(basis.labels)
    iy, ix = lab.index("v1·e0"), lab.index("v0·e1")
    omega, on = {}, {}
    for gyro in (False, None):                                      # None: the preset's default, the step on
        inf, c = _fit(X, h, basis, gyroscopic=gyro)
        omega[gyro] = 0.5 * (c[ix] - c[iy])
        on[gyro] = inf.metadata["force_gyroscopic"]
    assert on == {False: False, None: True}
    assert abs(omega[None] - Om) < 0.03, omega
    # without the correction: the leading-order bias -2 c_Omega gamma h (0.83 here), plus O(h^2)
    assert abs(omega[False] - Om * (1.0 - 2.0 * C_OMEGA * g * h)) < 0.04, omega


def test_entropy_production_after_a_model_free_fit(oscillator):
    X, h, D, basis, truth = oscillator
    inf, _ = _fit(X, h, basis)
    out = inf.compute_entropy_production()
    assert out["Sdot_dt_bias"] == 0.0                             # no first-order coefficient bias to report
    assert np.isfinite(out["Sdot"]) and np.isfinite(out["Sdot_error"])
    assert abs(out["Sdot"]) < 4.0 * out["Sdot_error"] + 0.05      # equilibrium oscillator: no dissipation
    # bias count tr(G-- Cov) with the long-run covariance (the rank is still reported)
    md = inf.metadata["entropy_production"]
    assert md["bias_count"] == "tr(G-- Cov)" and out["Nminus"] == 1
    assert 0.5 < out["Nminus_eff"] < 3.0, out["Nminus_eff"]
    assert out["Sdot_bias"] == pytest.approx(2.0 * out["Nminus_eff"] / out["tauN"], rel=1e-9)
    # the bar carries the coefficients' fluctuation through the fit's long-run influence rows
    assert md["error_includes_coefficients"] and np.isfinite(md["error_block"])
    inf.compute_entropy_production(coefficients=inf.force_coefficients_full)
    assert md["error_block"] != inf.metadata["entropy_production"]["error_block"]
    # delete-half jackknife: halves refitted with the same preset
    out_jk = inf.compute_entropy_production(jackknife=True)
    assert abs(out_jk["Sdot_jackknife"]) < 4.0 * out["Sdot_error"] + 0.05, out_jk


def test_model_free_argument_checks(oscillator):
    X, h, D, basis, truth = oscillator
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:2000]), dt=h)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="noisy")
    with pytest.raises(ValueError):
        inf.infer_force_linear(basis, preset="model-free", diffusion_method="noisy")
    with pytest.raises(ValueError):
        inf.infer_force_linear(basis, preset="legacy-robust", gyroscopic=True)


def test_interacting_form_reduces_to_the_single_particle_one(oscillator):
    """The interacting form (derivatives along the stencil's increment directions over all particles; sign probes
    for the localisation-noise sums, exact on a particle's own block) gives the single-particle fit on a
    single-particle basis, localisation noise included."""
    from SFI.inference import _uli_model_free as mf

    X, h, D, basis, truth = oscillator
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:3000, :4]), dt=h)
    A_inv, Lam = np.eye(1) / (2.0 * D), np.eye(1) * (2.0 * D * h ** 3 * 4.5 / 9.0)
    single, pairs = (mf.fit(coll, basis, A_inv, Lam, pairs=p) for p in (False, True))
    np.testing.assert_allclose(np.asarray(pairs[0]), np.asarray(single[0]), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(pairs[1]), np.asarray(single[1]), rtol=1e-10)


def _dashpot_chain(n_frames, seed, rho=0.0):
    """Three particles in 1-D with springs and dashpots between all pairs (exact AR), the pair basis and the
    projection C* of the true force on it."""
    from SFI.bases.pairs import pair_velocity_difference, power_kernels, radial_pair_basis, scalar_pair_basis
    from SFI.statefunc import Basis

    P, k, g, kap, eta, D, h = 3, 1.0, 0.5, 0.3, 0.3, 0.5, 0.0625
    one = np.ones((P, P))
    K = -k * np.eye(P) + kap * (one - P * np.eye(P))
    Gm = -g * np.eye(P) + eta * (one - P * np.eye(P))
    A = np.block([[np.zeros((P, P)), np.eye(P)], [K, Gm]])
    onsite = monomials_up_to(order=1, dim=1, include_constant=False, include_x=True, include_v=True, rank="vector")
    springs = radial_pair_basis(power_kernels(degrees=[1]), dim=1).dispatch_pairs(
        symmetric=True, exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    dash = (scalar_pair_basis(power_kernels(degrees=[0]), dim=1) * pair_velocity_difference(dim=1)).dispatch_pairs(
        exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    basis = Basis.stack([onsite, springs, dash])
    Z = np.random.default_rng(5).standard_normal((2000, 2 * P))
    Phi = np.asarray(basis(jnp.asarray(Z[:, :P, None]), v=jnp.asarray(Z[:, P:, None]))).reshape(-1, 4)
    C_star = np.linalg.lstsq(Phi, (Z[:, :P] @ K.T + Z[:, P:] @ Gm.T).reshape(-1), rcond=None)[0]
    X = _exact_ar(A, D * np.eye(P), h, n_frames, 1, seed=seed).reshape(n_frames, P, 1)
    X = X + np.sqrt(2.0 * D * h ** 3 * rho / 9.0) * np.random.default_rng(seed + 1).standard_normal(X.shape)
    return X, h, basis, C_star


def test_model_free_on_a_pair_basis():
    X, h, basis, C_star = _dashpot_chain(30_000, seed=21, rho=4.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf, c = _fit(X, h, basis, gyroscopic=None)
    assert inf.metadata["force_gyroscopic"] is True
    inf.compute_force_error()
    z = (c - C_star) / np.asarray(inf.force_coefficients_stderr)
    assert np.all(np.abs(z) < 4.0), (c, C_star, z)


def _reference_fit(X, mask, h, A, Lam):
    """Model-free fit and long-run covariance, in numpy, for the linear basis (x, v) in 1-D.

    X, mask: (T, N).  Force rows read frames t-1 .. t+2, D rows t-3 .. t+4; each row set is centred on its
    own mean, and each pair of row sets is lag-summed over the lags at which its rows share a frame.
    """
    from SFI.inference._uli_model_free import _C7, _M_INTERIOR, _MX, _P2, _Q2

    T, N = X.shape
    Xz = np.where(mask, X, 0.0)

    def anchors(lo, hi):
        t = np.arange(-lo, T - hi)
        ok = np.ones((len(t), N), bool)
        for j in range(lo, hi + 1):
            ok &= mask[t + j]
        return t, ok

    def lin(t, w):
        return sum(c * Xz[t + j] for j, c in zip((-1, 0, 1, 2), w))

    tf, okf = anchors(-1, 2)
    B = np.stack([lin(tf, (0.25,) * 4), lin(tf, (-0.3, -0.1, 0.1, 0.3)) / h], axis=-1)
    a = lin(tf, (0.5, -0.5, -0.5, 0.5)) / h ** 2
    mf = A * a[..., None] * B
    gf = A * B[..., :, None] * B[..., None, :]
    gf[..., 1, 1] -= A * _Q2 * Lam / h ** 2
    gf[..., 0, 0] -= A * _P2 * Lam
    td, okd = anchors(-3, 4)
    lap = np.stack([Xz[td + m + 1] - 2.0 * Xz[td + m] + Xz[td + m - 1] for m in range(-2, 4)])
    Dt = np.einsum("jtn,jk,ktn->tn", lap, _M_INTERIOR, lap) / h ** 3
    md = np.stack([-2.0 * _MX * h * A * Dt, -A * Dt], axis=-1)
    gd = np.zeros(Dt.shape + (2, 2))
    gd[..., 1, 1] = -2.0 * _C7 * h * A * Dt
    nf, nd = okf.sum(), okd.sum()
    G = gf[okf].sum(0) / nf + gd[okd].sum(0) / nd
    C = np.linalg.solve(G, mf[okf].sum(0) / nf + md[okd].sum(0) / nd)
    Gi = np.linalg.inv(G)

    def influence(t, m, g, ok, n):
        psi = np.where(ok[..., None], m - np.einsum("...ab,b->...a", g, C), 0.0)
        u = np.where(ok[..., None], psi - psi.sum((0, 1)) / n, 0.0) / n @ Gi.T
        U = np.zeros((T, N, 2))
        U[t] = u
        return U

    Uf, Ud = influence(tf, mf, gf, okf, nf), influence(td, md, gd, okd, nd)

    def lag(a_, b_, kmin, kmax):
        return sum(np.einsum("tna,tnb->ab", a_[max(0, -k): T - max(0, k)], b_[max(0, k): T - max(0, -k)])
                   for k in range(kmin, kmax + 1))

    cross = lag(Uf, Ud, -5, 5)
    return C, lag(Uf, Uf, -3, 3) + lag(Ud, Ud, -7, 7) + cross + cross.T


def test_longrun_covariance_matches_a_numpy_reference(oscillator):
    X, h, D, basis, truth = oscillator
    X = X[:6000, :3]
    Xn = X + np.sqrt(2.0 * D * h ** 3 * 45.0 / 9.0) * np.random.default_rng(8).standard_normal(X.shape)
    mask = np.random.default_rng(9).random(X.shape[:2]) > 0.1
    inf, c = _fit(Xn, h, basis, mask=mask)
    inf.compute_force_error()
    A, Lam = float(np.asarray(inf.A_inv)[0, 0]), float(np.asarray(inf.Lambda)[0, 0])
    C_ref, cov_ref = _reference_fit(Xn[..., 0], mask, h, A, Lam)
    assert np.allclose(c, C_ref, rtol=1e-6, atol=0.0)
    assert np.allclose(np.asarray(inf.force_coefficients_covariance), cov_ref, rtol=1e-6, atol=0.0)
    # the clean-Fisher G^-1 is far too narrow on the friction at this noise level
    assert cov_ref[1, 1] > 20.0 * float(np.asarray(jnp.linalg.pinv(inf.force_G_full))[1, 1])
    assert inf.metadata["force_covariance"] == "long-run sandwich"


def test_unidentified_gram_is_flagged():
    h, rho = 0.3, 200.0
    A = np.array([[0.0, 1.0], [-1.0, -0.5]])
    X = _exact_ar(A, 0.5 * np.eye(1), h, 4000, 4, seed=11)
    X = X + np.sqrt(2.0 * 0.5 * h ** 3 * rho / 9.0) * np.random.default_rng(12).standard_normal(X.shape)
    basis = monomials_up_to(order=3, dim=1, include_constant=False, include_x=True, include_v=True, rank="vector")
    with pytest.warns(UserWarning, match="not identified"):
        inf, _ = _fit(X, h, basis)
    assert inf.metadata["force_gram_identification"]["z"] < 1.96


def test_sparsify_in_the_longrun_metric(oscillator):
    X, h, D, basis, truth = oscillator
    Xn = X + np.sqrt(2.0 * D * h ** 3 * 4.5 / 9.0) * np.random.default_rng(10).standard_normal(X.shape)
    big = monomials_up_to(order=2, dim=1, include_constant=True, include_x=True, include_v=True, rank="vector")
    inf, _ = _fit(Xn, h, big)
    inf.sparsify_force(criterion="PASTIS", p=0.001)
    labels = np.asarray(big.labels)[np.asarray(inf.force_support)]
    assert sorted(labels) == ["v0·e0", "x0·e0"], labels
    inf.compute_force_error()
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_stderr)))


@pytest.mark.slow
def test_error_bars_are_calibrated_under_strong_noise():
    k, g, D, h, rho = 1.0, 0.5, 0.5, 0.1, 45.0
    A = np.array([[0.0, 1.0], [-k, -g]])
    basis = monomials_up_to(order=1, dim=1, include_constant=False, include_x=True, include_v=True, rank="vector")
    coefs, var_sand, var_fisher = [], [], []
    for seed in range(24):
        X = _exact_ar(A, D * np.eye(1), h, 20_000, 1, seed=100 + seed)
        X = X + np.sqrt(2.0 * D * h ** 3 * rho / 9.0) * np.random.default_rng(200 + seed).standard_normal(X.shape)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inf, c = _fit(X, h, basis)
        inf.compute_force_error()
        coefs.append(c)
        var_sand.append(np.diag(np.asarray(inf.force_coefficients_covariance)))
        var_fisher.append(np.diag(np.asarray(jnp.linalg.pinv(inf.force_G_full))))
    spread = np.var(np.asarray(coefs), axis=0, ddof=1)
    r_sand = spread / np.mean(var_sand, axis=0)
    r_fisher = spread / np.mean(var_fisher, axis=0)
    assert np.all((r_sand > 0.5) & (r_sand < 2.0)), r_sand      # 95 % band of 23 dof: 0.54 - 1.6
    assert r_fisher[1] > 5.0, r_fisher                            # friction: clean Fisher far too narrow
