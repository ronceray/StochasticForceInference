"""ULI linear force-inference presets: the ``model-free`` default, the legacy three-frame presets, retired names.

``UnderdampedLangevinInference.infer_force_linear`` defaults to ``preset="model-free"``.  The three-frame designs
are ``legacy-`` presets (see ``_resolve_force_linear_preset``):

* ``legacy-robust`` — ``symmetric`` / ``trapeze`` / ``noisy``: for noisy data;
* ``legacy-clean``  — ``symmetric`` / ``trapeze`` / ``WeakNoise``: for verified noise-free data;
* ``legacy-clean-v1.0`` / ``legacy-noisy-v1.0`` — the SFI v1.0 conventions.

Their ``(M_mode, G_mode, diffusion_method)`` surface can be overridden axis by axis.  The retired names ``robust``,
``clean`` and ``auto`` (the old default) still work with a ``FutureWarning``: ``auto`` runs ``model-free``, or with
explicit modes fills them as it did, on the sign of the measurement-noise estimate ``Lambda_trace``.
"""
from __future__ import annotations

import pytest

from SFI.inference.underdamped import _resolve_force_linear_preset


def test_legacy_robust_preset_is_symmetric_trapeze_noisy():
    (M, G, D), name = _resolve_force_linear_preset("legacy-robust")
    assert (M, G, D) == ("symmetric", "trapeze", "noisy")
    assert name == "legacy-robust"


def test_legacy_clean_preset_is_symmetric_trapeze_weaknoise():
    (M, G, D), name = _resolve_force_linear_preset("legacy-clean")
    assert (M, G, D) == ("symmetric", "trapeze", "WeakNoise")
    assert name == "legacy-clean"


def test_retired_names_resolve_to_their_legacy_presets():
    assert _resolve_force_linear_preset("robust") == _resolve_force_linear_preset("legacy-robust")
    assert _resolve_force_linear_preset("clean") == _resolve_force_linear_preset("legacy-clean")


def test_auto_fill_with_measurement_noise_picks_noisy():
    (M, G, D), name = _resolve_force_linear_preset("auto", noise_detected=True)
    assert (M, G, D) == ("symmetric", "trapeze", "noisy")
    assert name == "legacy-robust"


def test_auto_fill_without_measurement_noise_picks_weaknoise():
    (M, G, D), name = _resolve_force_linear_preset("auto", noise_detected=False)
    assert (M, G, D) == ("symmetric", "trapeze", "WeakNoise")
    assert name == "legacy-clean"


def test_auto_fill_falls_back_to_robust_when_indicator_unknown():
    (M, G, D), name = _resolve_force_linear_preset("auto", noise_detected=None)
    assert (M, G, D) == ("symmetric", "trapeze", "noisy")
    assert name == "legacy-robust"


def test_manual_override_wins_over_preset():
    (M, G, D), _ = _resolve_force_linear_preset("legacy-robust", diffusion_method="MSD")
    assert (M, G, D) == ("symmetric", "trapeze", "MSD")


def test_manual_override_wins_over_auto_fill():
    (M, G, D), _ = _resolve_force_linear_preset("auto", G_mode="shift", noise_detected=False)
    assert (M, G, D) == ("symmetric", "shift", "WeakNoise")


def test_partial_overrides_compose_with_preset():
    (M, G, D), _ = _resolve_force_linear_preset("legacy-clean", M_mode="early", diffusion_method="MSD")
    assert (M, G, D) == ("early", "trapeze", "MSD")


def test_legacy_clean_v1_preset():
    (M, G, D), name = _resolve_force_linear_preset("legacy-clean-v1.0")
    assert (M, G, D) == ("early", "rectangle", "MSD")
    assert name == "legacy-clean-v1.0"


def test_legacy_noisy_v1_preset():
    (M, G, D), name = _resolve_force_linear_preset("legacy-noisy-v1.0")
    assert (M, G, D) == ("symmetric", "rectangle", "noisy")
    assert name == "legacy-noisy-v1.0"


def test_unknown_preset_raises():
    with pytest.raises(ValueError, match="unknown preset"):
        _resolve_force_linear_preset("turbo")


# --------------------------------------------------------------------------- #
# Integration: the default, the legacy presets and the retired names end to end
# --------------------------------------------------------------------------- #

import jax.numpy as jnp
from jax import random

from SFI.bases.constants import identity_matrix_basis
from SFI.bases.monomials import monomials_up_to
from SFI.inference.underdamped import UnderdampedLangevinInference
from SFI.langevin import UnderdampedProcess
from SFI.statefunc.factory import make_basis


def _vdp_process():
    def vdp_force(x, *, v, mask=None):
        return jnp.array([2.0 * (1.0 - x[0] ** 2) * v[0] - x[0]])

    F = make_basis(vdp_force, dim=1, rank=1, n_features=1, needs_v=True).to_psf()
    D = identity_matrix_basis(1).to_psf()
    proc = UnderdampedProcess(F, D=D)
    proc.set_params(theta_F={"coeff": jnp.array([1.0])}, theta_D={"coeff": jnp.array([1.0])})
    proc.initialize(jnp.array([1.0]), v0=jnp.array([0.0]))
    return proc


def _force_basis():
    return monomials_up_to(
        order=3, dim=1, include_constant=True, include_x=True, include_v=True, rank="vector"
    )


@pytest.fixture(scope="module")
def vdp_clean():
    """Clean VdP trajectory in the dt~0.02 band where Lambda_trace<0 (force persistence)."""
    proc = _vdp_process()
    coll = proc.simulate(dt=0.02, Nsteps=20000, key=random.PRNGKey(0), prerun=100, oversampling=10)
    return proc, coll


def _inf(coll):
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    inf.compute_diffusion_constant()
    return inf


def test_default_is_model_free(vdp_clean):
    _, coll = vdp_clean
    inf = _inf(coll)
    inf.infer_force_linear(_force_basis())
    assert inf.metadata["force_preset"] == "model-free"


def test_retired_auto_runs_model_free_with_a_warning(vdp_clean):
    _, coll = vdp_clean
    inf = _inf(coll)
    with pytest.warns(FutureWarning, match="'auto' is retired"):
        inf.infer_force_linear(_force_basis(), preset="auto")
    assert inf.metadata["force_preset"] == "model-free"
    ref = _inf(coll)
    ref.infer_force_linear(_force_basis())
    assert jnp.allclose(inf.force_coefficients_full, ref.force_coefficients_full)


@pytest.mark.parametrize("old,new", [("robust", "legacy-robust"), ("clean", "legacy-clean")])
def test_renamed_presets_warn_and_run_their_legacy_preset(vdp_clean, old, new):
    _, coll = vdp_clean
    inf = _inf(coll)
    with pytest.warns(FutureWarning, match=f"renamed '{new}'"):
        inf.infer_force_linear(_force_basis(), preset=old)
    assert inf.metadata["force_preset"] == new
    ref = _inf(coll)
    ref.infer_force_linear(_force_basis(), preset=new)
    assert jnp.allclose(inf.force_coefficients_full, ref.force_coefficients_full)


@pytest.mark.parametrize("modes", [{"M_mode": "symmetric"}, {"G_mode": "trapeze"}, {"diffusion_method": "noisy"},
                                   {"cross_particle": "same-particle"}])
def test_retired_auto_with_modes_raises_and_names_the_legacy_presets(vdp_clean, modes):
    _, coll = vdp_clean
    inf = _inf(coll)
    with pytest.raises(ValueError, match="'auto' is retired") as exc:
        inf.infer_force_linear(_force_basis(), preset="auto", **modes)
    for name in ("legacy-robust", "legacy-clean", "legacy-clean-v1.0", "legacy-noisy-v1.0"):
        assert name in str(exc.value)
    assert "force_preset" not in inf.metadata and not hasattr(inf, "force_G_full")


def test_modes_without_a_preset_fill_weaknoise_on_clean_data(vdp_clean):
    # explicit modes and no preset: the legacy preset chosen on the sign of Lambda_trace
    _, coll = vdp_clean
    inf = _inf(coll)
    assert inf.Lambda_trace < 0  # clean data: force persistence dominates
    with pytest.warns(FutureWarning, match="without a preset"):
        inf.infer_force_linear(_force_basis(), M_mode="symmetric")
    assert inf.metadata["force_diffusion_method"] == "WeakNoise"
    assert inf.metadata["force_preset"] == "legacy-clean"


def test_modes_without_a_preset_fill_noisy_on_noisy_data(vdp_clean):
    _, coll = vdp_clean
    inf = _inf(coll.degrade(noise=0.05, seed=3))
    assert inf.Lambda_trace > 0  # measurement noise dominates the increment structure
    with pytest.warns(FutureWarning, match="without a preset"):
        inf.infer_force_linear(_force_basis(), G_mode="trapeze")
    assert inf.metadata["force_diffusion_method"] == "noisy"
    assert inf.metadata["force_preset"] == "legacy-robust"


def test_modes_without_a_preset_keep_the_old_fill_with_a_warning(vdp_clean):
    # Power-user path: explicit (M_mode, G_mode, diffusion_method) without a preset behave as before the switch.
    _, coll = vdp_clean
    inf = _inf(coll)
    with pytest.warns(FutureWarning, match="without a preset"):
        inf.infer_force_linear(_force_basis(), M_mode="symmetric", G_mode="shift", diffusion_method="MSD")
    assert inf.metadata["force_M_mode"] == "symmetric"
    assert inf.metadata["force_G_mode"] == "shift"
    assert inf.metadata["force_diffusion_method"] == "MSD"


def test_legacy_robust_forces_noisy_on_clean_data(vdp_clean):
    _, coll = vdp_clean
    inf = _inf(coll)
    inf.infer_force_linear(_force_basis(), preset="legacy-robust")
    assert inf.metadata["force_diffusion_method"] == "noisy"


def test_explicit_diffusion_method_overrides_legacy_preset(vdp_clean):
    _, coll = vdp_clean
    inf = _inf(coll)
    inf.infer_force_linear(_force_basis(), preset="legacy-clean", diffusion_method="MSD")
    assert inf.metadata["force_diffusion_method"] == "MSD"


@pytest.mark.parametrize("preset", ["model-free", "constant-noise"])
def test_new_presets_refuse_mode_overrides(vdp_clean, preset):
    _, coll = vdp_clean
    with pytest.raises(ValueError, match="legacy presets only"):
        _inf(coll).infer_force_linear(_force_basis(), preset=preset, diffusion_method="noisy")
    with pytest.raises(ValueError, match="legacy presets only"):
        _inf(coll).infer_force_linear(_force_basis(), preset=preset, cross_particle="same-particle")


@pytest.mark.parametrize("preset", [None, "legacy-robust"])
def test_presets_require_diffusion_constant(vdp_clean, preset):
    # The force inference needs A_inv from compute_diffusion_constant(); the preset does not change that contract.
    _, coll = vdp_clean
    inf = UnderdampedLangevinInference(coll, verbosity=0)
    with pytest.raises(RuntimeError, match="iffusion"):
        inf.infer_force_linear(_force_basis(), preset=preset)
