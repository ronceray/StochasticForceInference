"""The guide for AI agents (``SFI/AGENT_GUIDE.md``, ``python -m SFI guide``) and the README examples stay runnable.

Agents copy these snippets verbatim: a renamed method, a changed workflow or a guide missing from the wheel must
fail here, not in a user's session.
"""
import os
import re
import subprocess
import sys
from importlib import import_module, resources
from pathlib import Path

import numpy as np
import yaml

import SFI
from SFI import DiagnosticsReport, OverdampedLangevinInference, TrajectoryCollection, UnderdampedLangevinInference
from SFI.__main__ import SKILL_DESCRIPTION, SKILL_NAME, guide_text, main

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _uli_helpers import oscillator  # noqa: E402

GUIDE = guide_text()
README = Path(__file__).resolve().parents[1] / "README.md"


def _python_blocks(text):
    return re.findall(r"```python\n(.*?)```", text, re.S)


# ---------------------------------------------------------------------------
# Packaging and command line
# ---------------------------------------------------------------------------


def test_guide_ships_in_the_package():
    assert resources.files("SFI").joinpath("AGENT_GUIDE.md").is_file()
    assert GUIDE.startswith("# SFI")
    assert "python -m SFI guide" in GUIDE


def test_cli_prints_the_guide(capsys):
    assert main(["guide"]) == 0
    assert capsys.readouterr().out == GUIDE


def test_cli_skill_front_matter_is_valid_yaml(capsys):
    assert main(["guide", "--skill"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("---\n")
    front, body = out[4:].split("\n---\n\n", 1)
    meta = yaml.safe_load(front)
    assert meta == {"name": SKILL_NAME, "description": SKILL_DESCRIPTION}
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", SKILL_NAME) and len(SKILL_NAME) <= 64
    assert 0 < len(SKILL_DESCRIPTION) <= 1024
    assert body == GUIDE


def test_cli_without_command_prints_the_version(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert SFI.__version__ in out and "python -m SFI guide" in out


def test_python_dash_m_runs():
    env = dict(os.environ)
    src = str(Path(SFI.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    done = subprocess.run(
        [sys.executable, "-m", "SFI", "guide"], capture_output=True, text=True, env=env, timeout=300, check=True
    )
    assert done.stdout == GUIDE


# ---------------------------------------------------------------------------
# Every name the guide uses exists
# ---------------------------------------------------------------------------


def test_guide_imports_resolve():
    for block in _python_blocks(GUIDE):
        for module, names in re.findall(r"^from (SFI[\w.]*) import ([\w, ]+)$", block, re.M):
            mod = import_module(module)
            for name in names.split(","):
                assert hasattr(mod, name.strip()), f"{module}.{name.strip()}"


def test_guide_dotted_names_resolve():
    for dotted in set(re.findall(r"\bSFI(?:\.\w+)+", GUIDE)):
        parts = dotted.split(".")
        obj = SFI
        for i, part in enumerate(parts[1:], start=1):
            if not hasattr(obj, part):
                obj = import_module(".".join(parts[: i + 1]))
            else:
                obj = getattr(obj, part)


def test_guide_methods_exist():
    engines = (OverdampedLangevinInference, UnderdampedLangevinInference)
    methods = set(re.findall(r"\binf\.(\w+)", GUIDE))
    # Backticked engine verbs in the prose, e.g. `infer_force_linear` or `compute_entropy_production()`.
    methods |= set(re.findall(r"`((?:infer|compute|sparsify|simulate)_\w+)", GUIDE))
    assert {"infer_force_linear", "sparsify_force", "diagnose", "report_dict"} <= methods
    for name in methods:
        if name in {"force_inferred"}:
            continue
        assert any(hasattr(e, name) for e in engines), name
    for name in set(re.findall(r"TrajectoryCollection\.(\w+)", GUIDE)):
        assert hasattr(TrajectoryCollection, name), name
    for name in ("flag_issues", "to_json", "print_summary"):
        assert name in GUIDE and hasattr(DiagnosticsReport, name), name


# ---------------------------------------------------------------------------
# The workflows run as written
# ---------------------------------------------------------------------------


def _ou_positions(n_frames=4000, dt=0.01, seed=0):
    """Exact samples of the 2-d Ornstein-Uhlenbeck process dx = -x dt + dW (D = 0.5)."""
    rng = np.random.default_rng(seed)
    a = np.exp(-dt)
    s = np.sqrt(0.5 * (1.0 - a * a))
    X = np.empty((n_frames, 2))
    x = rng.standard_normal(2) * np.sqrt(0.5)
    for t in range(n_frames):
        x = a * x + s * rng.standard_normal(2)
        X[t] = x
    return X


def test_guide_overdamped_workflow_runs(tmp_path, monkeypatch):
    blocks = _python_blocks(GUIDE)
    monkeypatch.chdir(tmp_path)
    np.save("positions.npy", _ou_positions())
    ns = {}
    exec(blocks[0], ns)  # the standard workflow: np.load("positions.npy") ... diagnose()
    exec(blocks[1], ns)  # optional next steps: diffusion fit, entropy production
    for key in ("force_coefficients", "force_coefficients_stderr", "force_support", "diffusion_average", "Lambda"):
        assert key in ns["report"], key
    assert isinstance(ns["issues"], list)
    for key in ("Sdot", "Sdot_error", "Sdot_debiased"):
        assert key in ns["ep"], key
    assert ns["inf"].force_inferred.labels


def test_guide_underdamped_workflow_runs():
    block = next(b for b in _python_blocks(GUIDE) if "UnderdampedLangevinInference(coll)" in b)
    X = oscillator(k=1.0, gamma=1.0, h=0.05, n_frames=4000, seed=1)
    ns = {"coll": TrajectoryCollection.from_arrays(X=X, dt=0.05)}
    exec(block, ns)
    assert ns["inf"].force_inferred is not None


def test_readme_examples_run(tmp_path, monkeypatch):
    experimental, synthetic = _python_blocks(README.read_text(encoding="utf-8"))[:2]
    monkeypatch.chdir(tmp_path)
    np.savez("my_experiment.npz", positions=_ou_positions())
    exec(experimental, {})
    exec(synthetic, {})

