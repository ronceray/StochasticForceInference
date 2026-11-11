"""The linear underdamped estimators warn on non-uniform frame intervals.

Their stencils assume equal adjacent intervals: a relative mismatch ε adds
ε·v/Δt to the reconstructed acceleration.  The guard warns once per object,
records the RMS mismatch, ignores timestamp rounding and accepts datasets
whose intervals differ from each other but are uniform within each one.
"""

import warnings

import numpy as np
import pytest

from SFI.bases import monomials_up_to
from SFI.inference.underdamped import UnderdampedLangevinInference
from SFI.trajectory.collection import TrajectoryCollection
from SFI.trajectory.dataset import TrajectoryDataset

MSG = "frame intervals are not uniform"


def _oscillator(dts, *, k=1.0, g=0.5, D=0.1, seed=0, n_micro=10):
    """Damped oscillator sampled after each interval of ``dts`` (Euler substeps)."""
    rng = np.random.default_rng(seed)
    x, v = 1.0, 0.0
    out = [x]
    for dt in dts:
        h = dt / n_micro
        for _ in range(n_micro):
            v += (-k * x - g * v) * h + np.sqrt(2 * D * h) * rng.standard_normal()
            x += v * h
        out.append(x)
    return np.asarray(out)[:, None, None]


def _coll(X, **kw):
    return TrajectoryCollection.from_dataset(TrajectoryDataset.from_arrays(X=X, **kw))


def _guard_messages(run):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        run()
    return [str(w.message) for w in rec if MSG in str(w.message)]


def test_uniform_scalar_dt_is_silent():
    T, dt = 3000, 0.05
    inf = UnderdampedLangevinInference(_coll(_oscillator(np.full(T - 1, dt)), dt=dt))

    def run():
        inf.compute_diffusion_constant()
        inf.infer_force_linear(monomials_up_to(1, dim=1, include_v=True, rank="vector"))

    assert _guard_messages(run) == []
    assert inf.metadata["dt_mismatch_rms"] == 0.0


def test_timestamp_rounding_is_not_jitter():
    # uniform times with an offset: the stored intervals carry rounding noise, not jitter
    T, dt = 3000, 0.01
    t = 10.0 + dt * np.arange(T)
    coll = _coll(_oscillator(np.diff(t)), t=t)
    assert np.ptp(np.diff(np.asarray(coll.datasets[0].t, dtype=np.float64))) > 0.0
    inf = UnderdampedLangevinInference(coll)
    assert _guard_messages(inf.compute_diffusion_constant) == []
    assert inf.metadata["dt_mismatch_rms"] == 0.0


def test_jittered_intervals_warn_once():
    rng = np.random.default_rng(1)
    T = 3000
    dts = 0.05 * (1.0 + 0.3 * (2.0 * rng.uniform(size=T - 1) - 1.0))
    inf = UnderdampedLangevinInference(_coll(_oscillator(dts), dt=np.concatenate([dts, dts[-1:]])))
    with pytest.warns(UserWarning, match=MSG):
        inf.compute_diffusion_constant()
    # one warning per object: the force fit does not repeat it
    msgs = _guard_messages(lambda: inf.infer_force_linear(
        monomials_up_to(1, dim=1, include_v=True, rank="vector")))
    assert msgs == []
    # ε = (Δt − Δt⁻)/Δt for ±30 % uniform jitter: RMS ≈ 0.25
    assert 0.15 < inf.metadata["dt_mismatch_rms"] < 0.35


def test_single_gap_is_reported():
    T, dt = 3000, 0.05
    dts = np.full(T - 1, dt)
    dts[1500] = 3 * dt
    inf = UnderdampedLangevinInference(_coll(_oscillator(dts), dt=np.concatenate([dts, dts[-1:]])))
    msgs = _guard_messages(inf.compute_diffusion_constant)
    assert len(msgs) == 1 and f"at 2 of {T - 2} frames" in msgs[0]


def test_datasets_with_different_uniform_intervals_are_silent():
    T = 2000
    c1 = _coll(_oscillator(np.full(T - 1, 0.05), seed=2), dt=0.05)
    c2 = _coll(_oscillator(np.full(T - 1, 0.1), seed=3), dt=0.1)
    inf = UnderdampedLangevinInference(c1.concat([c2]))
    assert _guard_messages(inf.compute_diffusion_constant) == []
    assert inf.metadata["dt_mismatch_rms"] == 0.0
