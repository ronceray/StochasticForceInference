"""Overdamped defaults under a small memory budget: the feature rows evaluated block by block agree with the
in-memory rows to rounding (force by the instrument fit, drift-corrected D-bar, D(x) field, forward-noise map).

``max_memory_gb`` sets the budget.  When about three copies of the rows do not fit, ``_oli_instrument._Rows`` evaluates
them on blocks of frames (``_LazyRows``); the forward-noise draws are keyed by (seed, dataset, frame), so the block-wise
and in-memory fits see the same noise.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from SFI import TrajectoryCollection
from SFI.bases import monomials_up_to
from SFI.inference import _oli_instrument
from SFI.inference.overdamped import OverdampedLangevinInference

TINY_GB = 2e5 / 1024 ** 3          # 200 kB: three or four windows on the records below


@pytest.fixture(autouse=True, scope="module")
def _enable_x64_for_module():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


@pytest.fixture
def lazy_windows(monkeypatch):
    """Count the windows the lazy rows evaluate."""
    seen = []
    orig = _oli_instrument._LazyRows.__init__

    def init(self, evaluate, *args, **kwargs):
        def counted(lo, hi):
            seen.append((lo, hi))
            return evaluate(lo, hi)

        orig(self, counted, *args, **kwargs)

    monkeypatch.setattr(_oli_instrument._LazyRows, "__init__", init)
    return seen


def _well(n_frames, n_walkers, h, seed, noise):
    """dx = (x - x^3) dt + sqrt(2 D(x)) dW with D(x) = 0.5 (1 + 0.3 x), recorded every h, plus localisation noise."""
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.0, 1.0], size=n_walkers) + 0.2 * rng.standard_normal(n_walkers)
    out = np.empty((n_frames, n_walkers, 1))
    for t in range(n_frames):
        for _ in range(10):
            Dx = 0.5 * (1.0 + 0.3 * x)
            x = x + (x - x ** 3) * h / 10 + np.sqrt(2.0 * Dx * h / 10) * rng.standard_normal(n_walkers)
        out[t, :, 0] = x
    return out + noise * rng.standard_normal(out.shape)


def _one_body(X, h, gb):
    inf = OverdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h), verbosity=0,
                                      max_memory_gb=gb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(monomials_up_to(order=3, dim=1, rank="vector"))
        inf.compute_force_error()
        F = (np.asarray(inf.force_coefficients_full), np.asarray(inf.force_coefficients_stderr))
        inf.compute_diffusion_constant(method="drift-corrected")
        Dbar = np.asarray(inf.diffusion_average)
        inf.infer_diffusion_linear(monomials_up_to(order=2, dim=1, rank="symmetric_matrix"))
        inf.compute_diffusion_error()
    return F + (Dbar, np.asarray(inf.diffusion_coefficients_full), np.asarray(inf.diffusion_coefficients_stderr))


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_block_rows_match_in_memory_one_body(noise, lazy_windows):
    X = _well(2000, 2, 0.02, seed=4, noise=noise)
    ref = _one_body(X, 0.02, 1.0)
    assert not lazy_windows
    out = _one_body(X, 0.02, TINY_GB)
    assert len({lo for lo, _ in lazy_windows}) >= 3
    for a, b in zip(ref, out):
        np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-12)


@pytest.mark.slow
def test_block_forward_noise_map_matches_in_memory(lazy_windows):
    """Pair basis (no pointwise Laplacian): the noise map is the forward-noise L2 map, drawn window by window."""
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
    X = np.empty((3000, P, 1))
    for t in range(X.shape[0]):
        z = z @ Phi.T + rng.standard_normal(P) @ L.T
        X[t, :, 0] = z
    X += np.sqrt(10.0 * D * h) * rng.standard_normal(X.shape)
    springs = radial_pair_basis(power_kernels(degrees=[1, 3]), dim=1).dispatch_pairs(
        symmetric=True, exclude_self=True, owners="focal", reducer="sum", return_as="basis")
    basis = Basis.stack([monomials_up_to(order=3, dim=1, rank="vector"), springs])
    out = []
    for gb in (1.0, TINY_GB):
        inf = OverdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h), verbosity=0,
                                          max_memory_gb=gb)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inf.infer_force_linear(basis)
            inf.compute_force_error()
        assert inf.metadata["force_instrument"]["noise_map"] == "forward-l2"
        out.append((np.asarray(inf.force_coefficients_full), np.asarray(inf.force_coefficients_stderr)))
    assert len({lo for lo, _ in lazy_windows}) >= 3
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-12)
