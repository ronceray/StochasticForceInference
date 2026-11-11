"""OLI linear force-inference mode-pair presets and the retired Lambda-based ``auto`` switch.

``OverdampedLangevinInference.infer_force_linear`` defaults to ``preset="instrument"`` (its own estimator).  The 2.0
mode-pair presets bundle the ``(M_mode, G_mode)`` convention surface (see ``_resolve_force_linear_preset``):

* ``legacy-robust`` — ``Strato`` / ``shift``: the 2.0 noise-robust default.
* ``legacy-clean``  — ``Ito`` / ``trapeze``: sharper on verified clean / fine data.
* ``legacy-KM``     — ``Ito`` / ``rectangle``: plain Kramers–Moyal moments.
* ``legacy-noisy-v1.0`` — ``Strato`` / ``rectangle``: the published SFI v1.0 default (Vestergaard correction).

The 2.0 names (``robust``, ``clean``, ``KM``, ``legacy-sfi-v1.0``) resolve to these.  ``auto`` (retired, still used to
complete mode arguments) routes between ``legacy-robust`` and ``legacy-clean`` on the sign of ``Lambda_trace``.
"""
from __future__ import annotations

import pytest

from SFI.inference.overdamped import _resolve_force_linear_preset


@pytest.mark.parametrize("name, modes", [("legacy-robust", ("Strato", "shift")), ("legacy-clean", ("Ito", "trapeze")),
                                         ("legacy-KM", ("Ito", "rectangle")),
                                         ("legacy-noisy-v1.0", ("Strato", "rectangle"))])
def test_mode_pair_presets(name, modes):
    M, G, resolved = _resolve_force_linear_preset(name)
    assert (M, G) == modes and resolved == name


@pytest.mark.parametrize("old, new", [("robust", "legacy-robust"), ("clean", "legacy-clean"), ("KM", "legacy-KM"),
                                      ("legacy-sfi-v1.0", "legacy-noisy-v1.0")])
def test_2_0_names_resolve_to_the_legacy_presets(old, new):
    assert _resolve_force_linear_preset(old) == _resolve_force_linear_preset(new)


def test_auto_routes_on_the_noise_estimate():
    assert _resolve_force_linear_preset("auto", noise_detected=True) == ("Strato", "shift", "legacy-robust")
    assert _resolve_force_linear_preset("auto", noise_detected=False) == ("Ito", "trapeze", "legacy-clean")


def test_auto_requires_noise_indicator():
    # preset='auto' needs the measurement-noise estimate to route.
    with pytest.raises(RuntimeError, match="auto"):
        _resolve_force_linear_preset("auto", noise_detected=None)


def test_explicit_modes_override_preset():
    M, G, _ = _resolve_force_linear_preset("legacy-clean", M_mode="Strato")
    assert (M, G) == ("Strato", "trapeze")
    M, G, _ = _resolve_force_linear_preset("legacy-robust", G_mode="rectangle")
    assert (M, G) == ("Strato", "rectangle")


def test_legacy_m_mode_auto_synonym_uses_preset():
    # Back-compat: M_mode="auto" is treated as "use the preset".
    M, G, name = _resolve_force_linear_preset("auto", M_mode="auto", noise_detected=False)
    assert (M, G, name) == ("Ito", "trapeze", "legacy-clean")


def test_unknown_preset_raises():
    with pytest.raises(ValueError, match="unknown preset"):
        _resolve_force_linear_preset("turbo")
