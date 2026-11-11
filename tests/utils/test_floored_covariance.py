"""``SFI.utils.maths._floored_covariance``: a long-run covariance made valid, floored at an information bound."""
import numpy as np

from SFI.utils.maths import _floored_covariance


def _spd(n, rng, scale=1.0):
    Q = rng.standard_normal((n, n))
    return scale * (Q @ Q.T + n * np.eye(n))


def test_floor_raises_only_what_is_below_the_bound():
    rng = np.random.default_rng(0)
    n = 6
    info = _spd(n, rng)
    L = np.linalg.cholesky(info)
    # whitened eigenvalues straddling 1, some negative
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    w = np.array([-0.5, 0.2, 0.9, 1.0, 3.0, 10.0])
    Li = np.linalg.inv(L)
    cov = Li.T @ (U * w) @ U.T @ Li
    cov_f, F, rep = _floored_covariance(cov, info)
    assert rep == dict(floored=True, n_raised=3, n_negative=1, n_uninformed=0)
    wf = np.linalg.eigvalsh(L.T @ cov_f @ L)
    np.testing.assert_allclose(np.sort(wf), [1.0, 1.0, 1.0, 1.0, 3.0, 10.0], atol=1e-10)
    np.testing.assert_allclose(F @ cov_f, np.eye(n), atol=1e-10)
    # above the bound: unchanged; the floor is idempotent
    ok = np.linalg.inv(info) + _spd(n, rng, 0.1)
    np.testing.assert_allclose(_floored_covariance(ok, info)[0], ok, rtol=1e-10)
    np.testing.assert_allclose(_floored_covariance(cov_f, info)[0], cov_f, rtol=1e-10)


def test_without_a_bound_negative_eigenvalues_are_clipped():
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    cov = (U * np.array([-1.0, 0.5, 2.0, 4.0])) @ U.T
    for info, n_un in ((None, 0), (-np.eye(4), 4)):    # no information, or one with no positive part
        cov_f, F, rep = _floored_covariance(cov, info)
        assert rep == dict(floored=False, n_raised=0, n_negative=1, n_uninformed=n_un)
        np.testing.assert_allclose(np.linalg.eigvalsh(cov_f), [0.0, 0.5, 2.0, 4.0], atol=1e-12)
        np.testing.assert_allclose(F, np.linalg.pinv(cov_f, hermitian=True), atol=1e-12)


def test_floor_on_the_positive_part_of_an_indefinite_information():
    # A noise-corrected Gram can be indefinite: the bound holds on its positive part, the other directions get
    # zero information (none of it can be in the estimator).
    rng = np.random.default_rng(2)
    n = 5
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    wi = np.array([3.0, 2.0, 1.5, 1.0, -0.5])
    info = (V * wi) @ V.T
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    cov = (U * np.array([-0.2, 0.05, 0.3, 1.0, 4.0])) @ U.T
    cov_f, F, rep = _floored_covariance(cov, info)
    assert rep["floored"] and rep["n_uninformed"] == 1 and rep["n_negative"] == 1
    u_out = V[:, 4]
    np.testing.assert_allclose(F @ u_out, 0.0, atol=1e-12)              # no information outside the positive part
    L = V[:, :4] * np.sqrt(wi[:4])
    assert np.linalg.eigvalsh(L.T @ cov_f @ L)[0] > 1.0 - 1e-10          # the floor on the positive part
    np.testing.assert_allclose(cov_f, np.linalg.pinv(F, hermitian=True), atol=1e-12)
    # positive definite information: the eigen form is the Cholesky floor (whitening up to a rotation)
    pd = (V * np.abs(wi)) @ V.T
    cf, Ff, _ = _floored_covariance(cov, pd)
    Lc = np.linalg.cholesky(pd)
    K = Lc.T @ cov @ Lc
    w, Uk = np.linalg.eigh(K)
    ref = np.linalg.inv(Lc).T @ ((Uk * np.maximum(w, 1.0)) @ Uk.T) @ np.linalg.inv(Lc)
    np.testing.assert_allclose(cf, ref, rtol=1e-10, atol=1e-12)
