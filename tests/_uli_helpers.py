"""Shared helpers of the underdamped (ULI) tests: exact samples of linear underdamped processes.

Import with ``sys.path.insert(0, str(Path(__file__).resolve().parents[1]))`` then ``from _uli_helpers import ...``
(as ``_abp_helpers``).
"""
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


def exact_ar(A, D, h, n_frames, n_walkers, seed):
    """Stationary exact samples of dz = A z dt + noise on v (z = (x, v), D the velocity diffusion): positions
    (n_frames, n_walkers, d)."""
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


def oscillator(k, gamma, h, n_frames, seed, *, D0=0.5, d=1, curl=0.0, r=0.0, n_walkers=1):
    """Damped oscillator dv = (-k x - gamma v) dt (+ curl x rotation in d = 2) + sqrt(2 D0) dW, sampled exactly
    every h, with white localisation noise of variance r D0 h^3 when ``r``: positions (n_frames, n_walkers, d)."""
    A = np.zeros((2 * d, 2 * d))
    A[:d, d:] = np.eye(d)
    K = k * np.eye(d)
    if d == 2:
        K = K + curl * np.array([[0.0, 1.0], [-1.0, 0.0]])
    A[d:, :d] = -K
    A[d:, d:] = -gamma * np.eye(d)
    X = exact_ar(A, D0 * np.eye(d), h, n_frames, n_walkers, seed)
    if r:
        X = X + np.sqrt(r * D0 * h ** 3) * np.random.default_rng(seed + 1).standard_normal(X.shape)
    return X
