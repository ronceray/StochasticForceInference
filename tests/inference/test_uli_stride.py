"""Underdamped estimates at a frame stride: ``infer_force_linear(..., stride=s | 'auto')`` and
``compute_diffusion_constant(stride=s | 'auto')``.

At fine sampling under strong localisation noise the noise dominates the kinematics (its share of a position second
difference, rho = 9 tr Lambda / (2 tr D h^3), grows as h^-3), so fitting every frame is less precise than fitting every
s-th one.  ``stride='auto'`` scans strides 1, 2, 4, ... and keeps the finest one whose predicted error is as small as
the best, among the strides whose estimates agree with every finer one.  The diffusion constant has its own scan: its
stencil cancels the noise in the mean but not in the variance, so at rho >~ sqrt(n) its sign is random at stride 1.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from SFI.bases import monomials_up_to
from SFI.inference import UnderdampedLangevinInference, _uli_model_free
from SFI.trajectory import TrajectoryCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _uli_helpers import oscillator  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Very short trajectory")

H = 0.01
B = monomials_up_to(order=1, dim=1, include_constant=False, include_v=True, rank="vector")


def _noisy(rho=100.0, n=60_000, seed=5):
    X = oscillator(1.0, 1.0, H, n, seed, D0=1.0)
    sigma = np.sqrt(2.0 * H ** 3 * rho / 9.0)
    return X + sigma * np.random.default_rng(seed + 1).standard_normal(X.shape)


def _inf(X):
    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X, dt=H))
    inf.compute_diffusion_constant()
    return inf


def _fit(X, stride, preset="model-free"):
    inf = _inf(X)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        inf.infer_force_linear(B, preset=preset, stride=stride)
        inf.compute_force_error()
    return inf, [str(w.message) for w in rec]


@pytest.fixture(scope="module")
def noisy():
    return _noisy()


def test_explicit_stride_is_the_fit_of_the_strided_collection(noisy):
    inf, _ = _fit(noisy, 4)
    assert inf.metadata["force_stride"] == 4
    ref = UnderdampedLangevinInference(
        TrajectoryCollection.from_arrays(X=noisy, dt=H).degrade(downsample=4, reweight="keep"))
    for k in ("diffusion_average", "A", "A_inv", "sqrtA", "sqrtA_inv", "Lambda", "Lambda_trace"):
        setattr(ref, k, getattr(inf, k))
    ref.infer_force_linear(B)
    np.testing.assert_array_equal(np.asarray(inf.force_coefficients_full), np.asarray(ref.force_coefficients_full))
    # the read-outs that re-read the fit's rows use the strided collection
    assert inf.metadata["force_path_resolution"]["rows"] == noisy.shape[0] // 4


def test_auto_stride_under_strong_noise(noisy):
    inf1, msgs1 = _fit(noisy, 1)
    inf, msgs = _fit(noisy, "auto")
    scan = inf.metadata["force_stride_scan"]
    assert scan["selected"] >= 4 and inf.metadata["force_stride"] == scan["selected"]
    assert [r["stride"] for r in scan["strides"]][:3] == [1, 2, 4]
    se1 = np.asarray(inf1.force_coefficients_stderr)
    se = np.asarray(inf.force_coefficients_stderr)
    assert se[1] < 0.25 * se1[1]                       # friction: the noise-dominated coefficient
    assert abs(-float(np.asarray(inf.force_coefficients_full).ravel()[1]) - 1.0) < 4 * se[1]
    # the diagnostic points to stride='auto' at stride 1 only
    assert inf1.metadata["force_noise_ratio"] > 1.0
    assert any(m.startswith("compute_force_error: localisation noise dominates") for m in msgs1)
    assert not any(m.startswith("compute_force_error: localisation noise dominates") for m in msgs)
    # the selected stride is warned, with why
    note = next(m for m in msgs if f"selected stride {scan['selected']}" in m)
    assert "force_stride_warning" not in inf.metadata
    assert "the localisation noise dominates the kinematics" in note and "compute_entropy_production" in note


def test_auto_stride_keeps_every_frame_on_clean_data():
    X = oscillator(1.0, 1.0, H, 60_000, 7, D0=1.0)
    inf, msgs = _fit(X, "auto")
    assert inf.metadata["force_stride_scan"]["selected"] == 1
    assert inf.metadata["force_stride"] == 1 and inf.metadata["force_noise_ratio"] < 1.0
    assert not any(m.startswith("compute_force_error: localisation noise dominates") for m in msgs)
    assert not any("selected stride" in m for m in msgs)


def _identification_hidden(monkeypatch, hidden):
    """The model-free long-run covariance with the Gram reported unidentified on records longer than ``hidden``
    frames (the scan's logic, isolated from where the noise statistics put the boundary)."""
    real = _uli_model_free.longrun_covariance

    def patched(data, *a, **k):
        cov, ident = real(data, *a, **k)
        if max(int(np.asarray(ds.X).shape[0]) for ds in data.datasets) > hidden:
            ident = dict(ident, z=-1.0)
        return cov, ident

    monkeypatch.setattr(_uli_model_free, "longrun_covariance", patched)


def test_auto_stride_skips_strides_where_the_noise_hides_the_gram(noisy, monkeypatch):
    _identification_hidden(monkeypatch, noisy.shape[0] // 4)          # strides 1 and 2 not identified
    inf, _ = _fit(noisy, "auto")
    scan = inf.metadata["force_stride_scan"]["strides"]
    assert [r["status"] for r in scan[:3]] == ["not identified", "not identified", "candidate"]
    assert scan[0]["noise_ratio"] > scan[1]["noise_ratio"] >= 1.0  # the noise dominates there: coarsen
    assert inf.metadata["force_stride"] >= 4


def test_auto_stride_falls_back_to_every_frame_when_no_stride_is_identified(noisy, monkeypatch):
    _identification_hidden(monkeypatch, 0)
    inf, msgs = _fit(noisy, "auto")
    meta = inf.metadata["force_stride_scan"]
    assert meta["selected"] == 1 and inf.metadata["force_stride"] == 1
    assert {r["status"] for r in meta["strides"]} == {"not identified"}
    # the scan coarsens while the noise dominates, and stops at the first stride where it does not
    rho = [r["noise_ratio"] for r in meta["strides"]]
    assert all(x >= 1.0 for x in rho[:-1]) and rho[-1] < 1.0
    assert any("not identified" in m for m in msgs)                    # the stride-1 fit, with its warning


def test_a_diffusion_constant_that_is_not_positive_definite_warns_and_skips_the_scan():
    X = _noisy(rho=1e4, n=60_000, seed=5)                              # stride-1 D-hat = -15 (noise-dominated)
    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X, dt=H))
    with pytest.warns(UserWarning, match="not positive definite"):
        inf.compute_diffusion_constant()
    with pytest.warns(UserWarning, match="stride='auto': the diffusion constant is not positive definite"):
        inf.infer_force_linear(B, stride="auto")
    meta = inf.metadata["force_stride_scan"]
    assert meta["selected"] == 1 and meta["strides"] == [] and "not positive definite" in meta["skipped"]
    assert inf.metadata["force_stride"] == 1


@pytest.mark.slow
def test_constant_noise_preset_takes_a_stride(noisy):
    inf, _ = _fit(noisy, "auto", preset="constant-noise")
    assert inf.metadata["force_stride_scan"]["selected"] >= 2


def test_entropy_production_refuses_a_strided_fit(noisy):
    inf, _ = _fit(noisy, 2)
    with pytest.raises(NotImplementedError, match="strided force fit"):
        inf.compute_entropy_production()


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "fine"])
def test_stride_validation(noisy, bad):
    with pytest.raises(ValueError, match="stride"):
        _inf(noisy[:5000]).infer_force_linear(B, stride=bad)


def test_legacy_presets_take_no_stride(noisy):
    with pytest.raises(ValueError, match="stride applies to"):
        _inf(noisy[:5000]).infer_force_linear(B, preset="legacy-robust", stride=2)


# ------------------------------------------------------------------------------------------------ diffusion constant

def test_explicit_diffusion_stride_is_the_estimate_of_the_strided_collection(noisy):
    coll = TrajectoryCollection.from_arrays(X=noisy, dt=H)
    inf = UnderdampedLangevinInference(coll)
    inf.compute_diffusion_constant(stride=4)
    assert inf.metadata["diffusion_constant_stride"] == 4
    ref = UnderdampedLangevinInference(coll.degrade(downsample=4, reweight="keep"))
    ref.compute_diffusion_constant()
    np.testing.assert_array_equal(np.asarray(inf.diffusion_average), np.asarray(ref.diffusion_average))
    # the localisation noise is estimated on every frame
    np.testing.assert_array_equal(np.asarray(inf.Lambda), np.asarray(_inf(noisy).Lambda))


def test_auto_diffusion_stride_under_strong_noise_and_the_force_on_top():
    X = _noisy(rho=1e3, n=60_000, seed=5)
    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X, dt=H))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        inf.compute_diffusion_constant(stride="auto")
        inf.infer_force_linear(B, stride="auto")
        inf.compute_force_error()
    scan = inf.metadata["diffusion_constant_stride_scan"]
    assert scan["strides"][0]["D"][0][0] < 0.0                        # every frame: a noise-dominated, negative D
    assert scan["strides"][0]["status"] == "not identified"           # ... that sets no noise scale for the scan
    assert scan["selected"] >= 4 and inf.metadata["diffusion_constant_stride"] == scan["selected"]
    sel = next(r for r in scan["strides"] if r["stride"] == scan["selected"])
    assert abs(float(np.ravel(inf.diffusion_average)[0]) - 1.0) < 4 * sel["stderr"][0]
    assert not any("not positive definite" in str(w.message) for w in rec)
    note = next(str(w.message) for w in rec if str(w.message).startswith("compute_diffusion_constant(stride='auto') "
                                                                        "selected stride"))
    assert "drift check" in note and "diffusion_constant_stride_warning" not in inf.metadata
    # the force at its own stride, on that constant: near the path limit sqrt(2 gamma / T) = 0.058
    se = np.asarray(inf.force_coefficients_stderr)
    assert inf.metadata["force_stride"] >= 4 and se[1] < 0.1
    assert abs(float(np.asarray(inf.force_coefficients_full).ravel()[1]) + 1.0) < 4 * se[1]


def test_auto_diffusion_stride_keeps_every_frame_on_clean_data():
    X = oscillator(1.0, 1.0, H, 60_000, 7, D0=1.0)
    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X, dt=H))
    inf.compute_diffusion_constant(stride="auto")
    assert inf.metadata["diffusion_constant_stride_scan"]["selected"] == 1
    np.testing.assert_array_equal(np.asarray(inf.diffusion_average), np.asarray(_inf(X).diffusion_average))


def test_constant_longrun_covariance_against_numpy_and_in_windows():
    from SFI.inference._uli_model_free import _M_INTERIOR, constant_longrun

    X = _noisy(rho=10.0, n=3000, seed=2)
    coll = TrajectoryCollection.from_arrays(X=X, dt=H)
    op = UnderdampedLangevinInference(coll).get_diffusion_timeop("model-free")
    res = constant_longrun(coll, op)
    # numpy: the 8-frame stencil row by row (frames t-3 .. t+4), centred, lag sums over the shared frames (|k| <= 7)
    x = np.asarray(X, dtype=float).ravel()
    t = np.arange(3, x.size - 4)
    lap = np.stack([x[t + m + 1] - 2.0 * x[t + m] + x[t + m - 1] for m in range(-2, 4)])
    Dt = np.einsum("jn,jk,kn->n", lap, np.asarray(_M_INTERIOR), lap) / H ** 3
    c = Dt - Dt.mean()
    var = sum(c[max(0, -k):c.size - max(0, k)] @ c[max(0, k):c.size + min(0, k)] for k in range(-7, 8)) / c.size ** 2
    assert res["span"] == 7
    assert res["D"][0, 0] == pytest.approx(Dt.mean(), rel=1e-4)
    assert res["cov"][0, 0] == pytest.approx(var, rel=1e-3)
    # windows of rows (a small memory budget) give the single-pass covariance
    win = constant_longrun(coll, op, chunk_target_bytes=20_000)
    np.testing.assert_allclose(win["cov"], res["cov"], rtol=1e-5)


@pytest.mark.parametrize("bad", [0, -2, 2.0, False, "fine"])
def test_diffusion_stride_validation(noisy, bad):
    with pytest.raises(ValueError, match="stride"):
        UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=noisy[:5000], dt=H)).compute_diffusion_constant(
            stride=bad)


def test_drift_corrected_constant_takes_no_stride(noisy):
    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=noisy[:5000], dt=H))
    with pytest.raises(ValueError, match="stride applies to the stencil estimators"):
        inf.compute_diffusion_constant(method="drift-corrected", stride="auto")


def test_diagnostics_after_a_strided_constant(noisy):
    from SFI.diagnostics.diffusion_check import diffusion_drift_check
    from SFI.diagnostics.residuals import build_residuals

    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=noisy, dt=H))
    inf.compute_diffusion_constant(stride=4)
    inf.infer_force_linear(B)
    b = build_residuals(inf)
    # the constant's stencil cells are every 4th frame's: their 8-frame stencils span 4 x 7 frames of the record
    assert b.chi2_calibration["lag_window"] >= 28 and np.isfinite(b.chi2_stderr)
    check = diffusion_drift_check(inf)
    assert not check["available"] and "stride 4" in check["reason"]


# ------------------------------------------------------------------------------------------------- diffusion field

D_BASIS = monomials_up_to(order=2, dim=1, include_v=True, rank="symmetric_matrix")    # 1, x, v, x², xv, v²


def _field_error(inf):
    """Relative error of the fitted field against the true constant D = 1 (the oscillator's), on the data."""
    C = np.ravel(np.asarray(inf.diffusion_coefficients_full))
    return float(np.sum((C - np.array([1.0, 0, 0, 0, 0, 0])) ** 2))


def test_explicit_field_stride_is_the_fit_of_the_strided_collection(noisy):
    coll = TrajectoryCollection.from_arrays(X=noisy, dt=H)
    inf = UnderdampedLangevinInference(coll)
    inf.compute_diffusion_constant()
    inf.infer_diffusion_linear(D_BASIS, stride=4)
    inf.compute_diffusion_error()
    assert inf.metadata["diffusion_stride"] == 4
    ref = UnderdampedLangevinInference(coll.degrade(downsample=4, reweight="keep"))
    ref.Lambda, ref.Lambda_trace = inf.Lambda, inf.Lambda_trace          # the every-frame noise estimate
    ref.infer_diffusion_linear(D_BASIS)
    ref.compute_diffusion_error()
    np.testing.assert_allclose(np.asarray(inf.diffusion_coefficients_full), np.asarray(ref.diffusion_coefficients_full),
                               rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(np.asarray(inf.diffusion_coefficients_stderr),
                               np.asarray(ref.diffusion_coefficients_stderr), rtol=1e-5)


def test_auto_field_stride_under_strong_noise():
    X = _noisy(rho=1e3, n=60_000, seed=5)
    fits, msgs = {}, {}
    for stride in (1, "auto"):
        inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X, dt=H))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inf.compute_diffusion_constant(stride="auto")
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            inf.infer_diffusion_linear(D_BASIS, stride=stride)
        fits[stride], msgs[stride] = inf, [str(w.message) for w in rec]
    scan = fits["auto"].metadata["diffusion_stride_scan"]
    assert scan["selected"] >= 4 and fits["auto"].metadata["diffusion_stride"] == scan["selected"]
    assert _field_error(fits["auto"]) < 0.01 * _field_error(fits[1])
    assert any(m.startswith(f"infer_diffusion_linear(stride='auto') selected stride {scan['selected']}")
               for m in msgs["auto"])
    assert not any("selected stride" in m for m in msgs[1])


def test_field_stride_validation(noisy):
    inf = _inf(noisy[:5000])
    with pytest.raises(ValueError, match="stride applies to method"):
        inf.infer_diffusion_linear(D_BASIS, M_mode="noisy", stride=2)
    with pytest.raises(ValueError, match="stride"):
        inf.infer_diffusion_linear(D_BASIS, stride=0)


# ---------------------------------------------------------------- the scan on synthetic strides (no fit)
def _table_scan(table, order=2, n=10 ** 6):
    """``_uli_stride.scan`` on a table {stride: (x, V, rho)} (1-D estimates, metric 1)."""
    from SFI.inference import _uli_stride

    def step(s, data):
        if s not in table:
            raise KeyError(s)
        x, V, rho = table[s]
        return dict(x=[x], V=[[V]], identified=True, rho=rho, n=n, record={})

    old = _uli_stride.long_enough
    _uli_stride.long_enough = lambda data, *a: data in table
    try:
        return _uli_stride.scan(step, lambda s: s, span=7, lag=7, order=order, metric=np.eye(1))
    finally:
        _uli_stride.long_enough = old


def test_scan_takes_the_bias_from_the_precise_neighbour():
    # bias 0.01 s^2; stride 1 noise-dominated and off by 0.3 (30 of its standard errors): the step from 1 to 2
    # measures stride 1's error, the step from 2 to 4 the bias.  The finer step alone would credit stride 2 with a
    # squared bias of 0.13 and select stride 1.
    table = {1: (0.31, 1e-4, 45.0), 2: (0.04, 1e-6, 5.6), 4: (0.16, 1e-6, 0.7), 8: (0.64, 1e-6, 0.09)}
    best, recs, _ = _table_scan(table)
    assert best == 2
    r2 = next(r for r in recs if r["stride"] == 2)
    assert r2["predicted_bias2"] == pytest.approx(0.04 ** 2, rel=0.05)
    assert [r["status"] for r in recs] == ["candidate"] * 3                # past the minimum at 4: stop


def test_scan_selection_survives_vanishing_predicted_errors():
    from SFI.inference import _uli_stride

    cands = [dict(stride=1, predicted_error=-2e-15, predicted_error_rel_se=0.4),
             dict(stride=2, predicted_error=-3e-15, predicted_error_rel_se=0.6)]
    assert _uli_stride.select(cands) in (1, 2)
    # a non-finite fit ends the scan as a failed fit
    best, recs, _ = _table_scan({1: (1.0, 1e-4, 0.1), 2: (np.nan, 1e-4, 0.01)})
    assert best == 1 and recs[-1]["status"] == "fit failed (FloatingPointError)"


def test_constant_identification_over_every_direction():
    # D = diag(2, 0.1); the entries' standard errors 0.1 (D_xx), 0.1 (D_xy), 0.2 (D_yy): z = (20, 0.5)
    D = np.diag([2.0, 0.1])
    cov = np.diag([0.01, 0.01, 0.04])                                 # vech order: xx, xy, yy
    ident = _uli_model_free.constant_identification(D, cov)
    np.testing.assert_allclose(sorted(ident["z_directions"]), [0.5, 20.0])
    assert ident["z"] == pytest.approx(0.5)
    # a rotated constant: the same eigenvalues; the off-diagonal entry counts twice in u^T D u
    c, s = np.cos(0.3), np.sin(0.3)
    R = np.array([[c, -s], [s, c]])
    ident_r = _uli_model_free.constant_identification(R @ D @ R.T, np.diag([1e-4, 1e-4, 1e-4]))
    u = R[:, 1]
    a = np.array([u[0] ** 2, 2 * u[0] * u[1], u[1] ** 2])
    assert ident_r["z"] == pytest.approx(0.1 / np.sqrt(a @ a * 1e-4))


def test_auto_diffusion_stride_noise_scale_is_tested_over_the_ladder(monkeypatch):
    # rho = 1e6 / (D s^3); deep in the noise the constant's standard error grows as rho, and stride 4 is identified
    # by chance (z = 2.08) at D = 300.  As the noise scale it would make stride 16 look noise-free (rho 0.8), and
    # stride 16, unidentified, would end the scan on D = 300.  The scale is the best of the ladder's strides, so it is
    # tested at 2.5 % / K (K = 12 strides here: z >= 2.87): stride 64 sets it.
    from SFI.inference import _uli_stride

    X = _noisy(rho=1e6, n=60_000, seed=5)
    T = X.shape[0]
    table = {1: (-3000.0, 4600.0), 2: (200.0, 800.0), 4: (300.0, 144.0), 8: (-10.0, 25.0), 16: (3.0, 4.5),
             32: (1.2, 0.8), 64: (1.1, 0.15), 128: (1.05, 0.08), 256: (1.3, 0.1), 512: (2.0, 0.15),
             1024: (3.0, 0.25), 2048: (2.5, 0.3)}

    def constant_longrun(data, op, **kw):
        frames = int(np.asarray(data.datasets[0].X).shape[0])
        D, se = table[next(s for s in table if -(-T // s) == frames)]
        return dict(D=np.array([[D]]), cov=np.array([[se ** 2]]))

    inf = UnderdampedLangevinInference(TrajectoryCollection.from_arrays(X=X, dt=H))
    assert _uli_stride.ladder_length(inf.data, 7, 7) == 12
    monkeypatch.setattr(_uli_model_free, "constant_longrun", constant_longrun)
    inf.compute_diffusion_constant(stride="auto")
    scan = inf.metadata["diffusion_constant_stride_scan"]
    assert scan["noise_reference_z"] == pytest.approx(2.865, abs=1e-3)
    recs = {r["stride"]: r for r in scan["strides"]}
    assert recs[4]["status"] == "candidate" and recs[4]["noise_reference_stride"] is None
    assert recs[16]["status"] == "not identified" and recs[16]["noise_ratio"] == float("inf")
    assert recs[64]["noise_reference_stride"] == 64
    assert scan["selected"] in (64, 128)


def test_stride_selection_warning_says_why():
    from SFI.inference._uli_stride import selection_warning

    recs = [dict(stride=1, status="candidate", noise_ratio=500.0, predicted_error=8.0, predicted_bias2=0.0),
            dict(stride=2, status="candidate", noise_ratio=62.5, predicted_error=0.5, predicted_bias2=0.0),
            dict(stride=4, status="candidate", noise_ratio=7.8125, predicted_error=0.04, predicted_bias2=0.01)]
    msg = selection_warning("f(stride='auto')", "the force", recs, 4, scan_key="force_stride_scan",
                            frame_interval=0.01, frames=(1000, 250), consequences="X.")
    assert msg.startswith("f(stride='auto') selected stride 4: the force is estimated on one frame in 4 "
                          "(interval 0.04 instead of 0.01; 250 of 1000 frames).")
    assert "(noise ratio 9 tr Lambda / (2 tr D h^3) = 500)" in msg and "200 times that at stride 4" in msg
    assert "the noise ratio is 7.81 and the extrapolated finite-dt bias makes 25 % of the predicted error" in msg
    assert msg.endswith("X. Pass stride=1 to estimate on every frame; the scan is in metadata['force_stride_scan'].")
    # an unidentified stride 1 with no noise scale yet (the constant's scan): the scale of the selected stride
    recs[0] = dict(stride=1, status="not identified", noise_ratio=float("inf"))
    recs[2]["predicted_bias2"] = 0.0
    msg = selection_warning("g", "the constant", recs, 4, scan_key="k")
    assert "= 500) and the estimate is not identified." in msg
    assert "the neighbouring strides resolve no finite-dt bias" in msg
