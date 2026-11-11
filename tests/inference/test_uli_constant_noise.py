"""``infer_force_linear(preset="constant-noise")``: the constant-noise underdamped design (A + D̄dc2).

Three-frame kinematics with a constant D̄ in the Itô term; D̄ and Λ estimated by the preset (lag-GLS pilot,
then drift-corrected passes on the residual lag moments).  Exact at first order in Δt and in the
localisation noise for constant noise, so on exact AR data of a damped oscillator the coefficients and D̄
sit within a few per cent of the truth with or without noise.  The coefficient covariance is the long-run
sandwich including the plug-in (D̄, Λ̂).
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


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _exact_ar(A, D, h, n_frames, n_walkers, seed):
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


B1 = monomials_up_to(order=1, dim=1, include_constant=False, include_x=True, include_v=True, rank="vector")


def _fit(X, h, basis=B1, *, gyroscopic=False, mask=None, constant_first=False):
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h, mask=None if mask is None else jnp.asarray(mask))
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    if constant_first:
        inf.compute_diffusion_constant(method="noisy")
    inf.infer_force_linear(basis, preset="constant-noise", gyroscopic=gyroscopic)
    return inf, np.asarray(inf.force_coefficients_full, dtype=float)


@pytest.fixture(scope="module")
def oscillator():
    k, g, D, h = 1.0, 0.5, 0.5, 0.05
    A = np.array([[0.0, 1.0], [-k, -g]])
    X = _exact_ar(A, D * np.eye(1), h, 20_000, 10, seed=31)
    return X, h, D, np.array([-k, -g])


@pytest.mark.parametrize("rho", [0.0, 45.0])
def test_recovers_the_oscillator_and_its_noise(oscillator, rho):
    X, h, D, truth = oscillator
    Xn = X + np.sqrt(2.0 * D * h ** 3 * rho / 9.0) * np.random.default_rng(32).standard_normal(X.shape)
    inf, c = _fit(Xn, h)
    inf.compute_force_error()
    se = np.asarray(inf.force_coefficients_stderr)
    assert np.all(np.abs(c - truth) < 4.0 * se + 0.01), (c, se)
    info = inf.metadata["force_constant_noise"]
    # D-bar: relative standard error ~ sqrt(LRV / N), LRV ~ 5 (clean) to ~ 500 (rho 45) in D^2 units, N = 2e5 rows
    assert abs(info["Dbar"][0][0] - D) < (0.02 if rho == 0 else 0.15) * D, info["Dbar"]
    lam = 2.0 * D * h ** 3 * rho / 9.0
    assert abs(info["Lambda"][0][0] - lam) < 0.1 * D * h ** 3 + 0.05 * lam
    # without a prior compute_diffusion_constant() the preset's D-bar becomes the object's constant diffusion
    assert np.allclose(np.asarray(inf.diffusion_average), info["Dbar"])
    assert inf.metadata["force_covariance"] == "long-run sandwich"


def test_keeps_a_prior_constant_diffusion(oscillator):
    X, h, D, truth = oscillator
    inf, _ = _fit(X[:5000], h, constant_first=True)
    assert inf.metadata["diffusion_constant_method"] == "noisy"


def test_gyroscopic_option():
    k, g, Om, D, h = 1.0, 1.0, 1.0, 0.5, 0.1
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -k * np.eye(2)
    A[2:, 2:] = -g * np.eye(2) + Om * R
    X = _exact_ar(A, D * np.eye(2), h, 20_000, 10, seed=33)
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
    assert abs(omega[False] - Om * (1.0 - 2.0 * (7.0 / 12.0) * g * h)) < 0.04, omega


def test_argument_checks(oscillator):
    X, h, D, truth = oscillator
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:2000]), dt=h)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    with pytest.raises(ValueError):
        inf.infer_force_linear(B1, preset="constant-noise", G_mode="trapeze")


@pytest.mark.parametrize("own_depth", [1, -1])
def test_interacting_form_reduces_to_the_single_particle_one(monkeypatch, own_depth):
    """On one particle the interacting form (sign probes: every same-particle product exact) is the single-particle
    design: fit, D-bar and long-run covariance, with localisation noise, the smoothing term, second derivatives and
    the gyroscopic term; own blocks from the same-particle Jacobians (own_depth 1) or from the probes (-1)."""
    from SFI.inference import _uli_constant_noise as cn

    h = 0.1
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -np.eye(2)
    A[2:, 2:] = -0.5 * np.eye(2) + np.array([[0.0, -1.0], [1.0, 0.0]])
    X = _exact_ar(A, np.array([[0.5, 0.1], [0.1, 0.3]]), h, 1500, 1, seed=35)
    X = X + np.sqrt(2.0 * 0.4 * h ** 3 * 4.5 / 9.0) * np.random.default_rng(36).standard_normal(X.shape)
    data = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h)
    basis = monomials_up_to(order=2, dim=2, include_constant=False, include_x=True, include_v=True, rank="vector")
    monkeypatch.setattr(cn, "_OWN_DEPTH", own_depth)
    out = []
    for pairs in (False, True):
        G, M, _, info = cn.fit(data, basis, h, gyroscopic=True, pairs=pairs)
        res = (np.asarray(G), np.asarray(M), info["Dbar"])
        if own_depth == 1:           # (the covariance's θ-derivatives come from one generic transform of the terms)
            res += (cn.longrun_covariance(data, basis, info["state"])[0],)
        out.append(res)
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-12 * np.abs(a).max())


def _dashpot_chain(n_frames, seed, rho):
    """Three particles in 1-D, springs and dashpots between all pairs, independent noise (exact AR); the pair basis
    and the projection C* of the true force on it."""
    from SFI.bases.pairs import pair_velocity_difference, power_kernels, radial_pair_basis, scalar_pair_basis
    from SFI.statefunc import Basis

    P, k, g, kap, eta, D, h = 3, 1.0, 0.5, 0.3, 0.3, 0.5, 0.0625
    one = np.ones((P, P))
    K = -k * np.eye(P) + kap * (one - P * np.eye(P))
    Gm = -g * np.eye(P) + eta * (one - P * np.eye(P))
    A = np.block([[np.zeros((P, P)), np.eye(P)], [K, Gm]])
    springs = radial_pair_basis(power_kernels(degrees=[1]), dim=1).dispatch_pairs(
        symmetric=True, exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    dash = (scalar_pair_basis(power_kernels(degrees=[0]), dim=1) * pair_velocity_difference(dim=1)).dispatch_pairs(
        exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    basis = Basis.stack([B1, springs, dash])
    Z = np.random.default_rng(5).standard_normal((2000, 2 * P))
    Phi = np.asarray(basis(jnp.asarray(Z[:, :P, None]), v=jnp.asarray(Z[:, P:, None]))).reshape(-1, 4)
    C_star = np.linalg.lstsq(Phi, (Z[:, :P] @ K.T + Z[:, P:] @ Gm.T).reshape(-1), rcond=None)[0]
    X = _exact_ar(A, D * np.eye(P), h, n_frames, 1, seed=seed).reshape(n_frames, P, 1)
    X = X + np.sqrt(2.0 * D * h ** 3 * rho / 9.0) * np.random.default_rng(seed + 1).standard_normal(X.shape)
    return X, h, D, basis, C_star


def test_constant_noise_on_a_pair_basis():
    X, h, D, basis, C_star = _dashpot_chain(30_000, seed=21, rho=4.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf, c = _fit(X, h, basis, gyroscopic=None)
    assert inf.metadata["force_gyroscopic"] is True
    inf.compute_force_error()
    z = (c - C_star) / np.asarray(inf.force_coefficients_stderr)
    assert np.all(np.abs(z) < 4.0), (c, C_star, z)
    assert abs(inf.metadata["force_constant_noise"]["Dbar"][0][0] - D) < 0.03 * D
    inf.compute_diffusion_constant(method="drift-corrected")      # the noise pattern sums over neighbours
    assert abs(float(np.asarray(inf.diffusion_average)[0, 0]) - D) < 0.03 * D


def _ar2(n_frames, n_walkers, seed):
    """A noisy 2-D damped oscillator with a rotating velocity coupling (exact AR) and the h of its frames."""
    h = 0.1
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -np.eye(2)
    A[2:, 2:] = -0.5 * np.eye(2) + np.array([[0.0, -1.0], [1.0, 0.0]])
    X = _exact_ar(A, np.array([[0.5, 0.1], [0.1, 0.3]]), h, n_frames, n_walkers, seed=seed)
    return X + np.sqrt(2.0 * 0.4 * h ** 3 * 4.5 / 9.0) * np.random.default_rng(seed + 1).standard_normal(X.shape), h


def _direct(data, terms_by_name, ops, consts, frames):
    """Means of row terms integrated directly (one pass per group), as the passes of the multi-pass fit."""
    from SFI.inference import _uli_constant_noise as cn
    from SFI.integrate.api import integrate, shared_rows

    out = {}
    with shared_rows(frames):
        for name, terms in terms_by_name.items():
            v, meas = integrate(data, cn._program(ops, terms, consts), reduce="sum", return_measure=True)
            out[name] = np.asarray(v, dtype=float) / float(meas)
    return out


@pytest.mark.parametrize("case", ["single", "gaps", "pairs", "time"])
def test_moment_tensors_reproduce_the_direct_passes(case):
    """The one-pass fit's moment tensors, contracted with the constants of a step, equal the averages a direct pass
    of the integrator gives at those constants: both designs (moments, Gram, gyroscopic), the drift's noise
    pattern, the raw and residual lag moments and their Jacobian; with missing frames (one pass per lag), on a
    pair basis (structured probes drawn from the same per-row keys) and on a basis reading the time (the per-row
    route of time-varying extras)."""
    from SFI.inference import _uli_constant_noise as cn
    from SFI.integrate.api import integrate, required_frames, shared_rows
    from SFI.integrate.integrand import ConstOperand

    if case == "pairs":
        X, h, _, basis, _ = _dashpot_chain(4000, seed=23, rho=4.5)
        data = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h)
    elif case == "time":
        from SFI.bases import V, time_fourier, unit_vector_basis
        from SFI.bases import X as Xb

        h = 0.05
        X = _exact_ar(np.array([[0.0, 1.0], [-1.0, -0.5]]), 0.5 * np.eye(1), h, 1500, 1, seed=45)
        data = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h)
        basis = Xb(dim=1) & V(dim=1) & (time_fourier(1, period=5.0) * unit_vector_basis(1))
    else:
        X, h = _ar2(3000, 2, seed=41)
        mask = None
        if case == "gaps":
            mask = np.random.default_rng(42).random(X.shape[:2]) > 0.05
        data = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h,
                                                mask=None if mask is None else jnp.asarray(mask))
        basis = monomials_up_to(order=2, dim=2, include_constant=False, include_x=True, include_v=True, rank="vector")
    pairs = cn._is_pairs(basis)
    d = basis.dim
    Dbar, Lam = np.diag(np.linspace(0.3, 0.5, d)), np.diag(np.linspace(1e-4, 2e-4, d))
    for kind in ("LS4m", "A3"):
        mom = cn._DesignMoments(data, basis, kind, pairs, noise=kind == "A3")
        ops, (m, g, om) = cn._design(basis, kind, pairs)
        groups = dict(m=m, g=g, **({"om": om} if om else {}))
        if kind == "A3":
            groups.update(cn._noise_terms(ops, d, pairs))
        ref = _direct(data, groups, ops, cn._consts(Dbar, Lam, h), cn._frames(basis, kind, pairs))
        c = cn._const_values(Dbar, Lam, h)
        for name, val in ref.items():
            np.testing.assert_allclose(mom.t.value(name, c), val, rtol=1e-9, atol=1e-12 * np.abs(val).max(),
                                       err_msg=f"{case} {kind} {name}")
    lags = cn._LagMoments(data, basis)
    C = np.random.default_rng(43).standard_normal(basis.n_features)
    cop = [ConstOperand(jnp.asarray(C), alias="Cd")]
    S_ref, R_ref = [], []
    for group in cn._lag_groups(data, cn._L):
        for terms, out in ((cn._RR, S_ref), (cn._RR[:1], R_ref)):
            prog = cn._lags_program(basis, terms, cop, group)
            with shared_rows(required_frames(prog)):
                v, meas = integrate(data, prog, reduce="sum", return_measure=True)
            out.append(np.asarray(v, dtype=float) / float(meas))
    S_ref, R_ref = cn._sym(np.concatenate(S_ref)), cn._sym(np.concatenate(R_ref))
    np.testing.assert_allclose(lags.S(C), S_ref, rtol=1e-9, atol=1e-12 * np.abs(S_ref).max())
    np.testing.assert_allclose(lags.S(), R_ref, rtol=1e-9, atol=1e-12 * np.abs(R_ref).max())
    # the Jacobian of the residual moments: central differences (exact for a quadratic)
    e = np.random.default_rng(44).standard_normal(len(C))
    np.testing.assert_allclose(np.einsum("mabc,c->mab", lags.dS(C), e), 0.5 * (lags.S(C + e) - lags.S(C - e)),
                               rtol=1e-8, atol=1e-11 * np.abs(S_ref).max())


def test_sandwich_jacobians_match_finite_differences(monkeypatch):
    """The sandwich's analytic Jacobians (designs at fixed A, drift-corrected (D-bar, Lambda) in the drift) equal
    central differences of the fits they linearise."""
    from SFI.inference import _uli_constant_noise as cn
    from SFI.integrate.integrand import ConstOperand

    X, h = _ar2(4000, 4, seed=35)
    data = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h)
    basis = monomials_up_to(order=1, dim=2, include_constant=False, include_x=True, include_v=True, rank="vector")
    lags = cn._LagMoments(data, basis)
    ls4m = cn._DesignMoments(data, basis, "LS4m", False)
    a3 = cn._DesignMoments(data, basis, "A3", False, noise=True)
    Dbar, Lam, p = cn._lag_constant(lags.S(), h)
    # drift-corrected (D-bar, Lambda) as a function of the drift's coefficients, along one direction
    noise = a3.noise()
    Cd = ls4m.solve(Dbar, Lam, h, True)[0]

    def theta(C):
        return cn._theta_vec(*cn.drift_corrected(lags.S(C), noise, C, h, p)[:2])

    S = lags.S(Cd)
    D1, L1, wD, wL = cn.drift_corrected(S, noise, Cd, h, p)
    Jd = cn._drift_jacobian(dict(S=S, noise=noise, Cd=Cd, h=h, p=p, Dbar=D1, wD=wD, wL=wL, moments=dict(lags=lags)))
    e = np.random.default_rng(37).standard_normal(len(Cd))
    eps = 1e-4 * np.abs(Cd).max()
    np.testing.assert_allclose(Jd @ e, (theta(Cd + eps * e) - theta(Cd - eps * e)) / (2.0 * eps),
                               rtol=1e-5, atol=1e-7 * np.abs(Jd @ e).max())
    # final design (gyroscopic): dC/dθ at fixed A = (2 D-bar)^-1, for one D-bar and one Lambda entry
    A0 = np.linalg.inv(2.0 * D1)
    consts = cn._consts
    monkeypatch.setattr(cn, "_consts",
                        lambda Db, L, hh: [ConstOperand(jnp.asarray(A0), alias="A")] + consts(Db, L, hh)[1:])
    C, C0, M, G, Gom, _ = a3.solve(D1, L1, h, True)
    J = a3.jacobian(D1, L1, h, True, (C0, M, G, Gom))
    E = cn._sym_units(2)
    for j, (dD, dL, eps) in {1: (E[1], 0.0 * E[1], 1e-5), 3: (0.0 * E[0], E[0], 1e-5 * h ** 3)}.items():
        cp = a3.solve(D1 + eps * dD, L1 + eps * dL, h, True)[0]
        cm = a3.solve(D1 - eps * dD, L1 - eps * dL, h, True)[0]
        np.testing.assert_allclose(J[:, j], (cp - cm) / (2.0 * eps), rtol=1e-5, atol=1e-7 * np.abs(J[:, j]).max())


@pytest.mark.slow
def test_error_bars_are_calibrated_under_strong_noise():
    k, g, D, h, rho = 1.0, 0.5, 0.5, 0.1, 45.0
    A = np.array([[0.0, 1.0], [-k, -g]])
    coefs, var_s, var_f = [], [], []
    for seed in range(24):
        X = _exact_ar(A, D * np.eye(1), h, 20_000, 1, seed=500 + seed)
        X = X + np.sqrt(2.0 * D * h ** 3 * rho / 9.0) * np.random.default_rng(600 + seed).standard_normal(X.shape)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inf, c = _fit(X, h)
        inf.compute_force_error()
        coefs.append(c)
        var_s.append(np.diag(np.asarray(inf.force_coefficients_covariance)))
        var_f.append(np.diag(np.asarray(jnp.linalg.pinv(inf.force_G_full))))
    spread = np.var(np.asarray(coefs), axis=0, ddof=1)
    r_s, r_f = spread / np.mean(var_s, axis=0), spread / np.mean(var_f, axis=0)
    assert np.all((r_s > 0.5) & (r_s < 2.0)), r_s
    assert r_f[1] > 1.5, r_f


def test_covariance_is_floored_at_the_clean_path_information():
    # Short, noisy record on a cubic basis: the long-run sum is non-positive along some directions (sampling noise of
    # its lagged sums).  The preset floors it at the inverse of its extensive Gram, the Fisher information of the
    # clean continuous path, and reports that matrix exactly: on the full basis and, after a selection, as F_SS^-1.
    from SFI.inference import _uli_constant_noise as CN
    from SFI.utils.maths import _floored_covariance

    k, g, D, h, rho = 1.0, 0.5, 0.5, 0.1, 45.0
    A = np.array([[0.0, 1.0], [-k, -g]])
    X = _exact_ar(A, D * np.eye(1), h, 5000, 1, seed=7)
    X = X + np.sqrt(2.0 * D * h ** 3 * rho / 9.0) * np.random.default_rng(8).standard_normal(X.shape)
    B3 = monomials_up_to(order=3, dim=1, include_constant=True, include_x=True, include_v=True, rank="vector")
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        inf, _ = _fit(X, h, basis=B3)
    assert not any("negative eigenvalue" in str(w.message) for w in wl)
    inf.compute_force_error()
    st = inf._force_longrun_state["state"]
    with inf._structural_scope(inf.force_basis):
        raw, _ = CN.longrun_covariance(inf.data, inf.force_basis, st)
    assert np.linalg.eigvalsh(raw)[0] < 0.0                          # the case the floor is for
    info = np.asarray(inf.force_G_full, dtype=float)
    cov_f, F, report = _floored_covariance(raw, info)
    assert report["floored"] and report["n_raised"] >= report["n_negative"] > 0
    assert inf.metadata["force_covariance_floor"]["n_raised"] == report["n_raised"]
    assert inf.metadata["force_covariance_floor"]["floored"]
    cov = np.asarray(inf.force_coefficients_covariance, dtype=float)
    np.testing.assert_allclose(cov, cov_f, rtol=1e-9, atol=1e-12 * np.abs(cov_f).max())
    np.testing.assert_allclose(np.asarray(inf.force_fisher_full) @ cov, np.eye(len(cov)), atol=1e-8)
    L = np.linalg.cholesky(0.5 * (info + info.T))
    assert np.linalg.eigvalsh(L.T @ cov @ L)[0] > 1.0 - 1e-9          # Cov >= (T G)^-1
    # a selected support: the restricted estimator's covariance, F_SS^-1
    S = np.array([1, 2, 7])
    C_S = np.linalg.solve(F[np.ix_(S, S)], (F @ np.asarray(inf.force_coefficients_full))[S])
    inf._update_force_coefficients(jnp.asarray(C_S), S)
    inf.compute_force_error()
    np.testing.assert_allclose(np.asarray(inf.force_coefficients_covariance), np.linalg.inv(F[np.ix_(S, S)]),
                               rtol=1e-9)


@pytest.mark.parametrize("rho", [0.0, 4.5])
def test_drift_corrected_diffusion_constant(oscillator, rho):
    """``compute_diffusion_constant(method="drift-corrected")`` after a force fit: D-bar and Lambda from the lag
    moments of the second differences minus the fitted force."""
    X, h, D, truth = oscillator
    lam = 2.0 * D * h ** 3 * rho / 9.0
    Xn = X + np.sqrt(lam) * np.random.default_rng(34).standard_normal(X.shape)
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(Xn), dt=h)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    with pytest.raises(RuntimeError):
        inf.compute_diffusion_constant(method="drift-corrected")          # needs a force fit
    inf.compute_diffusion_constant(method="noisy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(B1, preset="model-free")
    inf.compute_diffusion_constant(method="drift-corrected")
    assert inf.metadata["diffusion_constant_method"] == "drift-corrected"
    assert inf.metadata["diffusion_constant_drift_corrected"]["previous"]["method"] == "noisy"
    assert abs(float(np.asarray(inf.diffusion_average)[0, 0]) - D) < 0.03 * D
    assert abs(float(np.asarray(inf.Lambda)[0, 0]) - lam) < 0.05 * D * h ** 3 + 0.05 * lam
    assert np.allclose(np.asarray(inf.A), 2.0 * np.asarray(inf.diffusion_average))
