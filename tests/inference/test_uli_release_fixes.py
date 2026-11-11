"""Fixes from the 2.1 release review of the underdamped linear estimators.

1. Replacing the constant D-bar (method="drift-corrected") keeps a fitted diffusion field.
2. Datasets given by a time vector (no ``dt``) work with the designs that take one frame interval.
3. The drift-corrected diffusion field's operator sees the row's particle mask.
4. A singular (collinear) basis warns instead of raising in the new presets.
5. Periodic pair bases are refused up front by the lag-pass designs.
7. The entropy-production jackknife refits its halves with the fit's own constants.
8. Shared-noise influence rows (legacy presets) sum to zero at the fitted coefficients.
9. A position-only basis runs the default preset.
10. A constant diffusion that finds no complete row leaves the object reusable.

(6, the jackknife's support after a selection, is tested in test_entropy_production_ud.py.)
"""
import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from SFI import TrajectoryCollection
from SFI.bases import monomials_up_to
from SFI.inference.underdamped import UnderdampedLangevinInference
from SFI.statefunc import make_basis

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _uli_helpers import oscillator  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


B1 = monomials_up_to(order=1, dim=1, include_v=True, rank="vector")


def _inf(X, h, **kw):
    return UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h, **kw), verbosity=0)


def test_replacing_dbar_keeps_a_fitted_field():
    inf = _inf(oscillator(4.0, 0.5, 0.15, 20_000, 3), 0.15)
    inf.compute_diffusion_constant()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(B1)
        inf.infer_diffusion_linear(monomials_up_to(order=0, dim=1, rank="symmetric_matrix"))
        field, D_default = inf.diffusion_inferred, np.asarray(inf.diffusion_average).copy()
        inf.compute_diffusion_constant(method="drift-corrected")
    assert inf.diffusion_inferred is field                     # simulation and compare_to_exact read the field
    assert not np.allclose(np.asarray(inf.diffusion_average), D_default)
    np.testing.assert_allclose(np.asarray(inf.A), 2.0 * np.asarray(inf.diffusion_average))


def test_time_vector_datasets():
    h = 0.05
    X = oscillator(1.0, 0.5, h, 20_000, 5)
    coll = TrajectoryCollection.from_arrays(X=jnp.asarray(X), t=np.arange(X.shape[0]) * h)
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(B1, preset="constant-noise")
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_full)))
    inf2 = UnderdampedLangevinInference(coll, verbosity=0)
    inf2.compute_diffusion_constant()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf2.infer_force_linear(B1)
        assert inf2.diagnose().diffusion["available"]
        inf2.compute_diffusion_constant(method="drift-corrected")
    assert inf2.metadata["diffusion_constant_drift_corrected"]["check"] is not None


def test_frame_interval_must_be_common_to_all_datasets():
    X = jnp.asarray(oscillator(1.0, 0.5, 0.05, 2_000, 6))
    coll = TrajectoryCollection.from_arrays(X=X, dt=0.05).concat([TrajectoryCollection.from_arrays(X=X, dt=0.1)],
                                                                 weights="pool")
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    with pytest.raises(NotImplementedError, match="one frame interval"):
        inf._frame_interval("preset='constant-noise'")


def test_drift_corrected_field_operator_sees_the_mask():
    from SFI.inference._uli_diffusion import _dt_op
    from SFI.inference._uli_model_free import _KEY

    seen = {}

    class Zero:
        required_extras = ()
        structural_extras = ()

        def __call__(self, x, v=None, mask=None, **kw):
            seen["mask"] = mask
            return jnp.zeros_like(x)

    op = _dt_op(Zero())
    rng = np.random.default_rng(0)
    streams = {k: jnp.asarray(rng.standard_normal((3, 2))) for k in _KEY.values()}
    streams[_KEY[0]] = streams[_KEY[0]].at[1].set(jnp.nan)     # particle 1 unobserved in this row
    m = jnp.array([True, False, True])
    streams.update(dt=jnp.asarray(0.1), mask_state=m, mask_out=m)
    D = np.asarray(op(**streams))
    assert seen["mask"] is not None and np.array_equal(np.asarray(seen["mask"]), np.asarray(m))
    assert np.all(np.isfinite(D)) and np.all(D[1] == 0.0)
    assert np.all(D[[0, 2]] != 0.0)          # (a single frame's estimate need not be positive: W is indefinite)


@pytest.mark.parametrize("preset", ["model-free", "constant-noise"])
def test_singular_basis_warns_instead_of_raising(preset):
    inf = _inf(oscillator(1.0, 0.5, 0.05, 20_000, 7), 0.05)
    B = make_basis(lambda x, v, mask=None: jnp.stack([x, v, 2.0 * v], axis=-1), dim=1, rank=1, n_features=3,
                   needs_v=True)
    if preset == "model-free":
        inf.compute_diffusion_constant()
    with pytest.warns(UserWarning, match="working precision"):
        inf.infer_force_linear(B, preset=preset)
    assert inf.metadata["force_gram_rank_deficit"] == 1
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_full)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.compute_force_error()
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_covariance)))


def test_periodic_pair_basis_is_refused_up_front():
    from SFI.bases.pairs import gaussian_kernels, radial_pair_basis

    B = radial_pair_basis(gaussian_kernels([1.0]), dim=2, box=jnp.array([10.0, 10.0])).dispatch_pairs(
        symmetric=True, exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    X = np.cumsum(0.05 * np.random.default_rng(0).standard_normal((200, 4, 2)), axis=0) + 5.0
    inf = _inf(X, 0.1)
    with pytest.raises(NotImplementedError, match="periodic pair"):
        inf.infer_force_linear(B, preset="constant-noise")


def test_jackknife_halves_refit_with_the_fit_constants(monkeypatch):
    inf = _inf(oscillator(4.0, 0.5, 0.15, 20_000, 9, d=2, curl=0.5), 0.15)
    inf.compute_diffusion_constant()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(monomials_up_to(order=1, dim=2, include_v=True, rank="vector"))
        lam_fit, ainv_fit = np.asarray(inf.Lambda).copy(), np.asarray(inf.A_inv).copy()
        inf.compute_diffusion_constant(method="drift-corrected")
        inf.compute_force_error()
    assert not np.allclose(np.asarray(inf.A_inv), ainv_fit)
    seen = []
    original = UnderdampedLangevinInference.infer_force_linear

    def spy(self, *args, **kwargs):
        if self is not inf:
            seen.append((np.asarray(self.Lambda).copy(), np.asarray(self.A_inv).copy()))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(UnderdampedLangevinInference, "infer_force_linear", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.compute_entropy_production(jackknife=True)
    assert len(seen) == 2
    for lam, ainv in seen:
        np.testing.assert_allclose(lam, lam_fit)
        np.testing.assert_allclose(ainv, ainv_fit)


def test_shared_noise_influence_rows_sum_to_zero():
    from SFI.inference.graph_diffusion import SharedNoiseULI
    from SFI.langevin import UnderdampedProcess
    from SFI.langevin.graph_noise import GraphNoise, NoiseFamily
    from SFI.statefunc import make_interactor

    N, d, dt = 8, 2, 0.02
    nb = np.array([[(i - 1) % N, (i + 1) % N] for i in range(N)], np.int32).reshape(-1)
    ex = {"ring/indptr": jnp.asarray(np.arange(0, 2 * N + 1, 2, dtype=np.int32)), "ring/indices": jnp.asarray(nb)}
    ex["edge/indptr"] = jnp.asarray(np.arange(0, 2 * N + 1, 2, dtype=np.int32))
    ex["edge/indices"] = jnp.asarray(np.array([[i, (i + 1) % N] for i in range(N)], np.int32).reshape(-1))
    sgn = jnp.array([1.0, -1.0])
    pair = NoiseFamily(lambda Xk, m, e: sgn[:, None, None] * jnp.eye(d)[None] / jnp.sqrt(2.0),
                       "edge/indptr", "edge/indices", n_noise=d, Kmax=2, label="pair")
    coup = make_interactor(lambda Xk, v: (v[1] - v[0])[:, None], dim=d, rank=1, K=2, n_features=1, needs_v=True)
    B = make_basis(lambda x, v: jnp.stack([x, v], -1), dim=d, rank=1, n_features=2, needs_v=True) & \
        coup.dispatch_pairs_from_extras(indptr_key="ring/indptr", indices_key="ring/indices")
    proc = UnderdampedProcess(B, D=GraphNoise([pair, NoiseFamily.white(d)], [0.4, 0.05], dim=d),
                              theta_F=jnp.asarray([-1.0, -0.5, 0.8]))
    proc.set_extras(extras_global=ex)
    proc.initialize(jnp.asarray(np.random.default_rng(0).standard_normal((N, d))))
    X = np.asarray(proc.simulate(dt=dt, Nsteps=3000, key=jax.random.PRNGKey(1), oversampling=4).datasets[0].X)
    inf = SharedNoiseULI(TrajectoryCollection.from_arrays(X=X, dt=dt, extras_global=ex))
    inf.compute_diffusion_constant(method="WeakNoise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(B, preset="legacy-robust")
    p = np.asarray(inf.force_coefficients_full).size
    rows = inf._force_influence_series(np.ones(p), np.arange(p))
    total = sum(float(np.sum(y)) for _, y in rows.values())
    scale = sum(float(np.sum(np.abs(y))) for _, y in rows.values())
    assert abs(total) < 1e-6 * scale, (total, scale)


def test_blocked_longrun_covariances_match_the_in_memory_ones():
    """A small memory budget processes the rows in blocks (the default for long records): same covariances."""
    from SFI.inference import _uli_diffusion as udiff
    from SFI.inference import _uli_model_free as mf

    X = oscillator(4.0, 0.5, 0.1, 3_000, 1, r=1.0)
    mask = np.ones(X.shape[:2], bool)
    mask[np.random.default_rng(2).random(X.shape[0]) < 0.1] = False
    inf = _inf(X, 0.1, mask=jnp.asarray(mask))
    Bd = monomials_up_to(order=1, dim=1, include_v=True, rank="symmetric_matrix")
    inf.compute_diffusion_constant()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(B1)
        inf.infer_diffusion_linear(Bd)
    st = inf._force_longrun_state
    with inf._structural_scope(B1):
        c1, i1 = mf.longrun_covariance(inf.data, B1, st["A_inv"], st["Lam"], st["state"])
        c2, i2 = mf.longrun_covariance(inf.data, B1, st["A_inv"], st["Lam"], st["state"], chunk_target_bytes=100_000)
    np.testing.assert_allclose(c2, c1, rtol=1e-10, atol=1e-12 * np.abs(c1).max())
    assert i2["z"] == pytest.approx(i1["z"], rel=1e-10)
    dst, C = inf._dfield_state, np.asarray(inf.diffusion_coefficients_full)
    with inf._structural_scope(Bd):
        S1 = udiff.score_covariance(inf.data, Bd, dst["force"], dst["Lam"], dst, C)
        S2 = udiff.score_covariance(inf.data, Bd, dst["force"], dst["Lam"], dst, C, chunk_target_bytes=100_000)
    np.testing.assert_allclose(S2, S1, rtol=1e-10, atol=1e-12 * np.abs(S1).max())


def test_legacy_field_by_stencil_name_and_mode_validation():
    X = oscillator(1.0, 0.5, 0.05, 20_000, 13)
    Bd = monomials_up_to(order=0, dim=1, rank="symmetric_matrix")
    fits = []
    for kw in ({"method": "noisy"}, {"M_mode": "noisy"}):
        inf = _inf(X, 0.05)
        inf.compute_diffusion_constant()
        inf.infer_diffusion_linear(Bd, **kw)
        fits.append(np.asarray(inf.diffusion_coefficients_full))
    np.testing.assert_allclose(fits[0], fits[1], rtol=1e-12)
    inf = _inf(X, 0.05)
    inf.compute_diffusion_constant()
    with pytest.raises(ValueError, match="unknown M_mode"):
        inf.infer_diffusion_linear(Bd, M_mode="model-free")
    assert not hasattr(inf, "diffusion_basis")                  # refused before touching the fit state
    with pytest.warns(FutureWarning, match="M_mode='auto'"):
        inf.infer_diffusion_linear(Bd, M_mode="auto")


def test_position_only_basis_runs_the_default_preset():
    inf = _inf(oscillator(1.0, 0.5, 0.05, 20_000, 11), 0.05)
    inf.compute_diffusion_constant()
    bx = monomials_up_to(order=1, dim=1, include_constant=True, include_x=True, include_v=False, rank="vector")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(bx)
        inf.compute_force_error()
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_full)))
    assert np.all(np.isfinite(np.asarray(inf.force_coefficients_covariance)))


def test_failed_constant_leaves_the_object_reusable():
    inf = _inf(oscillator(1.0, 0.5, 0.05, 7, 12), 0.05)        # 7 frames: no row of the 8-frame default stencil
    for _ in range(2):                                          # the retry fails the same way, not "already computed"
        with pytest.raises(ValueError, match="8 consecutive frames"):
            inf.compute_diffusion_constant()
        assert not hasattr(inf, "diffusion_average")
        assert "diffusion_constant_method" not in inf.metadata and "diffusion_constant_stride" not in inf.metadata
    inf.compute_diffusion_constant(method="noisy")              # a shorter stencil on the same object
    assert inf.metadata["diffusion_constant_method"] == "noisy"
    assert np.all(np.isfinite(np.asarray(inf.diffusion_average)))
