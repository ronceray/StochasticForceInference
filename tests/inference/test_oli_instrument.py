"""``infer_force_linear(preset="instrument")``: the overdamped instrument fit with the frame-t combination.

The instrument fit (moments with an instrument built from frames <= t-1, trapezoid right factor, noise map) is
consistent under white localisation noise; the same-frame clean fit is efficient without noise and biased with it.
The preset combines them with a Mallows weight capped by the Hausman overdispersion of their difference: weight ~1 on
clean data (the clean fit), ~0 under noise (the instrument fit).  Error bars: long-run sandwich of the rows plus
residues.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm, solve_continuous_lyapunov

from SFI import TrajectoryCollection
from SFI.bases import monomials_up_to
from SFI.inference.overdamped import OverdampedLangevinInference


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _exact_ou(K, D, h, n_frames, n_walkers, seed):
    """Exact samples of dx = -K x dt + sqrt(2D) dW at interval h, (n_frames, n_walkers, d)."""
    S = solve_continuous_lyapunov(-K, -2.0 * D)
    Phi = expm(-K * h)
    C = S - Phi @ S @ Phi.T
    L = np.linalg.cholesky(0.5 * (C + C.T))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_walkers, K.shape[0])) @ np.linalg.cholesky(S).T
    out = np.empty((n_frames, n_walkers, K.shape[0]))
    for t in range(n_frames):
        z = z @ Phi.T + rng.standard_normal(z.shape) @ L.T
        out[t] = z
    return out


def _double_well(n_frames, n_walkers, h, D, seed, substeps=20):
    """dx = (x - x^3) dt + sqrt(2D) dW, Euler-Maruyama on a fine grid, recorded every h."""
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.0, 1.0], size=n_walkers) + 0.3 * rng.standard_normal(n_walkers)
    dt = h / substeps
    out = np.empty((n_frames, n_walkers, 1))
    for t in range(n_frames):
        for _ in range(substeps):
            x = x + (x - x ** 3) * dt + np.sqrt(2.0 * D * dt) * rng.standard_normal(n_walkers)
        out[t, :, 0] = x
    return out


def _fit(X, h, basis, *, preset="instrument", prior=False):
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h)
    inf = OverdampedLangevinInference(coll, verbosity=0)
    if prior:
        inf.compute_diffusion_constant(method="noisy")
    inf.infer_force_linear(basis, preset=preset)
    inf.compute_force_error()
    return inf, np.asarray(inf.force_coefficients_full, dtype=float), np.asarray(inf.force_coefficients_stderr)


LIN2 = monomials_up_to(order=1, dim=2, rank="vector")          # 1, x0, x1 per component
K_ROT = np.array([[1.0, -0.7], [0.7, 1.0]])
TRUE_ROT = np.array([0.0, 0.0, -1.0, -0.7, 0.7, -1.0])        # coefficients of LIN2 for F = -K x


@pytest.fixture(scope="module")
def rotating_trap():
    D, h = 0.5, 0.02
    return _exact_ou(K_ROT, D * np.eye(2), h, 20_000, 4, seed=1), h, D


def test_clean_data_give_the_clean_fit(rotating_trap):
    X, h, D = rotating_trap
    inf, c, se = _fit(X, h, LIN2)
    info = inf.metadata["force_instrument"]
    assert inf.metadata["force_preset"] == "instrument"
    assert info["noise_map"] == "exact"
    assert info["frame_t"]["weight"] > 0.9
    # the combination sits on the same-frame clean fit (within a small fraction of its error bar)
    assert np.all(np.abs(c - np.asarray(info["coefficients_clean"])) < 0.3 * se)
    assert np.all(np.abs(c - TRUE_ROT) < 4.0 * se + 0.01), (c, se)
    # without a prior compute_diffusion_constant() the preset's D-bar becomes the object's
    assert np.allclose(np.asarray(inf.diffusion_average), info["Dbar"])
    assert abs(info["Dbar"][0][0] - D) < 0.05 * D
    # error bars: the clean fit's sampling error (no inflation by the instrument fit's)
    _, _, se_clean = _fit(X, h, LIN2, preset="legacy-clean", prior=True)
    assert np.all(se < 1.3 * se_clean), (se, se_clean)
    # entropy production of the rotating trap: 2 w^2 / k
    ep = inf.compute_entropy_production()
    assert abs(ep["Sdot"] - 2 * 0.7 ** 2) < 4.0 * ep["Sdot_error"] + 0.05
    # the selection metric never claims more information than the clean, continuously observed path: F <= G
    F, G = np.asarray(inf.force_fisher_full, float), np.asarray(inf.force_G_full, float)
    assert np.max(np.linalg.eigvals(np.linalg.solve(G, F)).real) <= 1.0 + 1e-6
    assert info["identification"]["z"] > 1.96


def test_noisy_data_give_the_instrument_fit(rotating_trap):
    X, h, D = rotating_trap
    rho = 30.0
    Xn = X + np.sqrt(rho * D * h) * np.random.default_rng(2).standard_normal(X.shape)
    inf, c, se = _fit(Xn, h, LIN2)
    info = inf.metadata["force_instrument"]
    assert info["frame_t"]["weight"] < 0.2
    assert np.all(np.abs(c - TRUE_ROT) < 4.0 * se), (c, se)
    assert abs(np.trace(np.asarray(info["Lambda"])) - 2 * rho * D * h) < 0.1 * 2 * rho * D * h
    # the same-frame clean fit is biased at this noise level
    c_clean = np.asarray(info["coefficients_clean"])
    assert np.max(np.abs(c_clean - TRUE_ROT) / se) > 8.0


def test_double_well_exact_noise_map():
    D, h, rho = 0.5, 0.05, 10.0
    X = _double_well(8_000, 20, h, D, seed=3)
    Xn = X + np.sqrt(rho * D * h) * np.random.default_rng(4).standard_normal(X.shape)
    basis = monomials_up_to(order=3, dim=1, rank="vector")          # 1, x, x^2, x^3: closed under d^2/dx^2
    inf, c, se = _fit(Xn, h, basis, prior=True)
    info = inf.metadata["force_instrument"]
    assert info["noise_map"] == "exact"
    assert inf.metadata["diffusion_constant_method"] == "noisy"     # a prior constant diffusion is kept
    truth = np.array([0.0, 1.0, 0.0, -1.0])
    assert np.all(np.abs(c - truth) < 4.0 * se + 0.02), (c, se)
    # robust preset on the same data: biased by the noise on the cubic term
    _, c_rob, se_rob = _fit(Xn, h, basis, preset="legacy-robust", prior=True)
    assert abs(c[3] - truth[3]) < abs(c_rob[3] - truth[3])
    # selection and error analysis run in the fit's covariance metric
    inf.sparsify_force()
    assert set(np.asarray(inf.force_support).tolist()) >= {1, 3}
    inf.compute_force_error()
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_stderr)))
    ep = inf.compute_entropy_production()                            # equilibrium: no entropy production
    assert abs(ep["Sdot_debiased"]) < 4.0 * ep["Sdot_error"]


def test_pair_basis_forward_noise_map():
    from SFI.bases.pairs import power_kernels, radial_pair_basis
    from SFI.statefunc import Basis

    P, k, kap, D, h, rho = 3, 1.0, 0.3, 0.5, 0.05, 10.0
    one = np.ones((P, P))
    K = k * np.eye(P) - kap * (one - P * np.eye(P))
    springs = radial_pair_basis(power_kernels(degrees=[1]), dim=1).dispatch_pairs(
        symmetric=True, exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    basis = Basis.stack([monomials_up_to(order=1, dim=1, rank="vector"), springs])
    Z = np.random.default_rng(5).standard_normal((2000, P))
    Phi = np.asarray(basis(jnp.asarray(Z[:, :, None]))).reshape(-1, 3)
    C_star = np.linalg.lstsq(Phi, (-Z @ K.T).reshape(-1), rcond=None)[0]
    X = _exact_ou(K, D * np.eye(P), h, 20_000, 1, seed=6).reshape(20_000, P, 1)
    Xn = X + np.sqrt(rho * D * h) * np.random.default_rng(7).standard_normal(X.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf, c, se = _fit(Xn, h, basis)
        inf2, c2, _ = _fit(Xn, h, basis)
    assert inf.metadata["force_instrument"]["noise_map"] == "forward-l2"
    assert np.all(np.abs(c - C_star) < 4.0 * se), (c, C_star, se)
    assert np.array_equal(c, c2)                                     # the forward-noise draws are seeded


def test_modes_do_not_apply():
    X = np.random.default_rng(0).standard_normal((200, 1, 1))
    inf = OverdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=0.1), verbosity=0)
    basis = monomials_up_to(order=1, dim=1, rank="vector")
    for kw in (dict(M_mode="Ito"), dict(G_mode="shift"), dict(correction_stencil="noisy"),
               dict(cross_particle="same-particle")):
        with pytest.raises(ValueError, match="instrument"):
            inf.infer_force_linear(basis, preset="instrument", **kw)


def _previous_default_matches(coll, basis, prior=None):
    """The default on input the preset does not take: a warning, the previous default ('robust' / 'clean' by the
    sign of Lambda), labelled as such, equal to running that preset directly."""
    inf = OverdampedLangevinInference(coll, verbosity=0)
    if prior:
        inf.compute_diffusion_constant(method=prior)
    with pytest.warns(UserWarning, match="previous default"):
        inf.infer_force_linear(basis)
    ran = inf.metadata["force_preset"]
    assert ran in ("legacy-robust", "legacy-clean") and inf.metadata["force_preset_requested"] == "instrument"
    ref = OverdampedLangevinInference(coll, verbosity=0)
    ref.compute_diffusion_constant(method=prior or "auto")
    ref.infer_force_linear(basis, preset=ran)
    np.testing.assert_allclose(np.asarray(inf.force_coefficients_full), np.asarray(ref.force_coefficients_full),
                               rtol=1e-10, atol=1e-12)
    return inf


def test_one_frame_interval():
    rng = np.random.default_rng(0)
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(rng.standard_normal((300, 1, 1))), dt=0.1)
    coll = coll.concat([TrajectoryCollection.from_arrays(X=jnp.asarray(rng.standard_normal((300, 1, 1))), dt=0.2)])
    _previous_default_matches(coll, monomials_up_to(order=1, dim=1, rank="vector"))


def test_dataset_weights_and_collinear_features(rotating_trap):
    """Dataset weights other than 1 and a duplicated feature: the previous default, not a wrong or failed fit."""
    X, h, D = rotating_trap
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:4000]), dt=h)
    _previous_default_matches(coll.with_weights([2.0]), LIN2)
    from SFI.statefunc import Basis

    dup = Basis.stack([LIN2, LIN2])
    _previous_default_matches(coll, dup, prior="WeakNoise")


def test_fallback_keeps_the_noise_check_honest():
    """The not-identified fallback records the preset that ran: with detected noise the previous default is the
    noise-robust 'robust', and the noise-consistency check sees a consistent pair."""
    rng = np.random.default_rng(3)
    X = np.concatenate([_exact_ou(K_ROT, 0.5 * np.eye(2), 0.5, 6, 1, seed=s) for s in range(8)], axis=1)
    X = X + 0.3 * rng.standard_normal(X.shape)
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:, :1]), dt=0.5)
    coll = coll.concat([TrajectoryCollection.from_arrays(X=jnp.asarray(X[:, k:k + 1]), dt=0.5) for k in range(1, 8)])
    inf = OverdampedLangevinInference(coll, verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(monomials_up_to(order=3, dim=2, rank="vector"))
    assert inf.metadata["force_preset_requested"] == "instrument"
    ran = inf.metadata["force_preset"]
    assert ran == ("legacy-robust" if inf.Lambda_trace > 0 else "legacy-clean")
    if ran == "legacy-robust":
        assert inf._noise_consistency_issue() is None


def test_entropy_production_after_the_diffusion_swap(rotating_trap):
    """compute_diffusion_constant('drift-corrected') after the fit refreshes the force read-outs: the entropy production
    then equals that of a fit whose diffusion was the drift-corrected one from the start."""
    X, h, D = rotating_trap
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:8000]), dt=h)
    a = OverdampedLangevinInference(coll, verbosity=0)
    a.compute_diffusion_constant(method="MSD")
    a.infer_force_linear(LIN2)
    a.compute_diffusion_constant(method="drift-corrected")
    b = OverdampedLangevinInference(coll, verbosity=0)
    b.infer_force_linear(LIN2)
    np.testing.assert_allclose(np.asarray(a.diffusion_average), np.asarray(b.diffusion_average), rtol=1e-8)
    np.testing.assert_allclose(a.compute_entropy_production()["Sdot"], b.compute_entropy_production()["Sdot"],
                               rtol=1e-6)
    c = OverdampedLangevinInference(coll, verbosity=0)                # a mode-pair fit is redone with the new D-bar
    c.compute_diffusion_constant(method="MSD")
    c.infer_force_linear(LIN2, preset="legacy-clean")
    c.compute_diffusion_constant(method="drift-corrected")
    assert c.metadata["force_preset"] == "legacy-clean"
    ref = _clean_with_D(coll, np.asarray(c.diffusion_average))
    np.testing.assert_allclose(c.compute_entropy_production()["Sdot"], ref.compute_entropy_production()["Sdot"],
                               rtol=1e-6)


def _clean_with_D(coll, Dbar):
    from SFI.bases.constants import constant_array
    from SFI.utils.maths import sqrtm_psd

    inf = OverdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="WeakNoise")
    inf.diffusion_average = jnp.asarray(Dbar)
    inf.diffusion_inferred = constant_array(inf.diffusion_average)
    inf.A = 2.0 * inf.diffusion_average
    inf.A_inv = jnp.linalg.inv(inf.A)
    inf.sqrtA = sqrtm_psd(inf.A)
    inf.sqrtA_inv = jnp.linalg.inv(inf.sqrtA)
    inf.infer_force_linear(LIN2, preset="legacy-clean")
    return inf


def test_unidentified_fit_runs_the_previous_default():
    """Few short records and a large basis: the instrument Gram's weakest direction is not identified (cross-fitted
    test), so the preset warns and runs the previous default ('robust' when Lambda is detected, else 'clean'),
    labelled as such and equal to that preset run directly."""
    rng = np.random.default_rng(3)
    X = np.concatenate([_exact_ou(K_ROT, 0.5 * np.eye(2), 0.5, 6, 1, seed=s) for s in range(8)], axis=1)
    X = X + 0.3 * rng.standard_normal(X.shape)
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:, :1]), dt=0.5)
    coll = coll.concat([TrajectoryCollection.from_arrays(X=jnp.asarray(X[:, k:k + 1]), dt=0.5) for k in range(1, 8)])
    B = monomials_up_to(order=3, dim=2, rank="vector")
    inf = OverdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="MSD")       # 48 noisy frames: no positive drift-corrected D-bar of its own
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        inf.infer_force_linear(B, preset="instrument")
    info = inf.metadata["force_instrument"]
    assert info["identification"]["z"] < 1.96
    assert info["noise_statistics"] == "drift-free"
    assert any("not identified" in str(w.message) for w in ws)
    ran = inf.metadata["force_preset"]
    assert ran == ("legacy-robust" if inf.Lambda_trace > 0 else "legacy-clean")
    assert inf.metadata["force_preset_requested"] == "instrument"
    C = np.asarray(inf.force_coefficients_full)
    assert np.all(np.isfinite(C))
    ref = OverdampedLangevinInference(coll, verbosity=0)
    ref.compute_diffusion_constant(method="MSD")
    ref.infer_force_linear(B, preset=ran)
    np.testing.assert_allclose(C, np.asarray(ref.force_coefficients_full), rtol=1e-10, atol=1e-12)


def test_default_preset_and_retired_auto(rotating_trap):
    """infer_force_linear() runs preset='instrument'; preset='auto' warns and runs it too; without a prior
    compute_diffusion_constant the preset's drift-corrected D-bar becomes the object's."""
    X, h, D = rotating_trap
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X[:5000]), dt=h)
    inf = OverdampedLangevinInference(coll, verbosity=0)
    inf.infer_force_linear(LIN2)
    assert inf.metadata["force_preset"] == "instrument"
    assert inf.metadata["diffusion_constant_method"] == "drift-corrected (preset='instrument')"
    np.testing.assert_allclose(np.diag(np.asarray(inf.diffusion_average)), D, rtol=0.05)
    inf2 = OverdampedLangevinInference(coll, verbosity=0)
    with pytest.warns(FutureWarning, match="retired"):
        inf2.infer_force_linear(LIN2, preset="auto")
    assert inf2.metadata["force_preset"] == "instrument"
    np.testing.assert_allclose(np.asarray(inf2.force_coefficients_full), np.asarray(inf.force_coefficients_full))


def test_drift_corrected_diffusion_after_any_linear_fit(rotating_trap):
    """compute_diffusion_constant(method='drift-corrected') after a linear fit replaces D-bar and Lambda by the
    residual lag-GLS pair: on clean data it is close to the truth, where the 'noisy' stencil reads a confined process
    low; after the instrument preset it equals the pair the preset installed."""
    X, h, D = rotating_trap
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h)
    inf = OverdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant(method="noisy")
    inf.infer_force_linear(LIN2, preset="legacy-clean")
    inf.compute_diffusion_constant(method="drift-corrected")
    assert inf.metadata["diffusion_constant_method"] == "drift-corrected"
    assert inf.metadata["diffusion_constant_drift_corrected"]["previous"]["method"] == "noisy"
    np.testing.assert_allclose(np.diag(np.asarray(inf.diffusion_average)), D, rtol=0.02)
    inf2 = OverdampedLangevinInference(coll, verbosity=0)
    inf2.infer_force_linear(LIN2)
    D_preset = np.asarray(inf2.diffusion_average)
    inf2.compute_diffusion_constant(method="drift-corrected")
    np.testing.assert_allclose(np.asarray(inf2.diffusion_average), D_preset, rtol=1e-8)
    inf3 = OverdampedLangevinInference(coll, verbosity=0)
    with pytest.raises(RuntimeError, match="infer_force_linear"):
        inf3.compute_diffusion_constant(method="drift-corrected")
