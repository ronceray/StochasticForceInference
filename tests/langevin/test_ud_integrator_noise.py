"""Underdamped integrator: substep noise with the exact free-particle covariance.

Independent half-kicks gave the position a variance D d^3 per substep instead
of (2/3) D d^3, an extra white increment noise that inflated diffusion
estimates by about 1/oversampling^2 (+100% at oversampling 1, +6% at 4).
"""
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from SFI.bases import V
from SFI.langevin import UnderdampedProcess

D, GAMMA, H = 0.3, 2.0, 0.05


def _weaknoise_ratio(oversampling, seed=0):
    """WeakNoise estimate of D over the true D on a pure-friction run."""
    proc = UnderdampedProcess(F=V(dim=1), D=D, theta_F=jnp.array([-GAMMA]))
    proc.initialize(jnp.array([0.0]), v0=jnp.array([0.0]))
    coll = proc.simulate(dt=H, Nsteps=100_000, key=random.PRNGKey(seed), prerun=100,
                         oversampling=oversampling)
    dx = np.diff(np.asarray(coll.datasets[0].X).reshape(-1))
    u = 2.0 * dx[1:-1] - dx[:-2] - dx[2:]
    return 0.5 * np.mean(u * u) / H ** 3 / D


@pytest.mark.parametrize("oversampling", [1, 2])
def test_diffusion_unbiased_at_low_oversampling(oversampling):
    assert abs(_weaknoise_ratio(oversampling) - 1.0) < 0.02
