"""The drift check of the default underdamped diffusion constant.

``compute_diffusion_constant(method="drift-corrected")`` replacing the default (model-free) constant compares
the two on the same data: their difference, its long-run standard error from the joint influence rows, and a
chi-squared test; a significant difference warns (the default's second-order drift remainder is resolved).
``diagnose()`` reports the same check.  On an oscillator sampled at omega dt = 0.3 the default reads D about
+20 % high (leading-order prediction (137.16/120) h^2 (2k - gamma^2) = +19.9 %) and the check flags it; at
omega dt = 0.02 it stays silent, and its z is standard normal over seeds.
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


D0 = 0.5
B1 = monomials_up_to(order=1, dim=1, include_v=True, rank="vector")


def _data(k, gamma, h, n, seed, *, r=0.0, d=1, curl=0.0):
    A = np.zeros((2 * d, 2 * d))
    A[:d, d:] = np.eye(d)
    K = k * np.eye(d)
    if d == 2:
        K = K + curl * np.array([[0.0, 1.0], [-1.0, 0.0]])
    A[d:, :d] = -K
    A[d:, d:] = -gamma * np.eye(d)
    X = _exact_ar(A, D0 * np.eye(d), h, n, 1, seed)
    if r:
        X = X + np.sqrt(r * D0 * h ** 3) * np.random.default_rng(seed + 1).standard_normal(X.shape)
    return X


def _fit(X, h, method=None):
    """Constant diffusion by ``method`` (None: the default), then the default linear force fit."""
    d = X.shape[-1]
    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=jnp.asarray(X), dt=h), verbosity=0)
    inf.compute_diffusion_constant(method=method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inf.infer_force_linear(B1 if d == 1 else monomials_up_to(order=1, dim=2, include_v=True, rank="vector"))
    return inf


def _fitted(k, gamma, h, n, seed, **kw):
    return _fit(_data(k, gamma, h, n, seed, **kw), h)


def test_flags_the_default_at_coarse_sampling():
    inf = _fitted(4.0, 0.5, 0.15, 100_000, 11)
    D_default = float(np.asarray(inf.diffusion_average)[0, 0])
    report = inf.diagnose()
    assert report.diffusion["available"] and report.diffusion["source"] == "computed"
    assert any(m.startswith("[diffusion/drift]") for m in report.flag_issues())
    with pytest.warns(UserWarning, match="drift-corrected"):
        inf.compute_diffusion_constant(method="drift-corrected")
    chk = inf.metadata["diffusion_constant_drift_corrected"]["check"]
    assert np.isclose(chk["Dbar_default"][0][0], D_default, rtol=1e-10)
    assert np.isclose(chk["Dbar_drift_corrected"][0][0], float(np.asarray(inf.diffusion_average)[0, 0]), rtol=1e-12)
    assert 0.14 < chk["rel_difference"] < 0.28, chk                      # predicted +19.9 % at leading order
    assert chk["pvalue"] < 1e-6 and chk["dof"] == 1
    assert abs(float(np.asarray(inf.diffusion_average)[0, 0]) / D0 - 1.0) < 0.1
    stored = inf.diagnose().diffusion
    assert stored["source"] == "stored" and np.isclose(stored["z"], chk["z"])


def test_silent_at_fine_sampling():
    inf = _fitted(1.0, 0.5, 0.02, 100_000, 13)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        inf.compute_diffusion_constant(method="drift-corrected")
    chk = inf.metadata["diffusion_constant_drift_corrected"]["check"]
    assert chk["pvalue"] > 0.05, chk
    assert abs(chk["rel_difference"]) < 0.02


def test_drift_corrected_value_does_not_depend_on_the_check():
    """The check path gives the same drift-corrected constant as the plain pass (after a legacy constant)."""
    X = _data(4.0, 0.5, 0.15, 30_000, 12)
    out = []
    for method in (None, "noisy"):
        inf = _fit(X, 0.15, method)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inf.compute_diffusion_constant(method="drift-corrected")
        out.append((float(np.asarray(inf.diffusion_average)[0, 0]),
                    inf.metadata["diffusion_constant_drift_corrected"]["check"]))
    assert out[0][1] is not None and out[1][1] is None
    assert np.isclose(out[0][0], out[1][0], rtol=1e-10), out


def test_two_dimensions_and_the_field_flag():
    inf = _fitted(4.0, 0.5, 0.15, 50_000, 17, d=2, curl=0.5)            # stable for curl^2 < gamma^2 k = 1
    inf.infer_diffusion_linear(monomials_up_to(order=0, dim=2, rank="symmetric_matrix"))   # default field
    with pytest.warns(UserWarning, match="drift-corrected"):
        inf.compute_diffusion_constant(method="drift-corrected")
    chk = inf.metadata["diffusion_constant_drift_corrected"]["check"]
    assert chk["dof"] == 3 and chk["pvalue"] < 1e-6
    msgs = inf.diagnose().flag_issues()
    assert any(m.startswith("[diffusion/field]") for m in msgs), msgs


@pytest.mark.slow
def test_z_is_standard_normal_without_a_resolvable_bias():
    zs = []
    for s in range(24):
        inf = _fitted(1.0, 0.5, 0.02, 20_000, 700 + s, r=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inf.compute_diffusion_constant(method="drift-corrected")
        zs.append(inf.metadata["diffusion_constant_drift_corrected"]["check"]["z"])
    v = float(np.var(zs, ddof=1))
    assert 0.54 < v < 1.6 and abs(float(np.mean(zs))) < 0.7, (v, zs)    # 95 % band of 23 dof; mean sd 0.2
