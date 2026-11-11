"""``SFI.__version__`` when the package is used from a source tree without installed metadata.

A checkout put on ``sys.path`` (``PYTHONPATH``, a vendored copy) has no distribution metadata; ``import SFI``
used to raise ``PackageNotFoundError`` there.  The version now falls back to the source tree's ``pyproject.toml``.
"""
import tomllib
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

import SFI
from SFI import _version
from SFI._version import UNKNOWN, resolve_version

_NO_DIST = "No-Such-Distribution-For-SFI-Tests"


def _write(path, name, ver):
    path.write_text(f'[project]\nname = "{name}"\nversion = "{ver}"\n', encoding="utf-8")
    return path


def test_version_is_a_nonempty_string():
    assert isinstance(SFI.__version__, str) and SFI.__version__


def test_missing_metadata_reads_the_source_trees_pyproject(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(_version, "version", missing)
    repo_pyproject = Path(SFI.__file__).resolve().parents[1] / "pyproject.toml"
    expected = tomllib.loads(repo_pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert resolve_version() == expected


def test_missing_metadata_with_an_explicit_pyproject(tmp_path):
    pp = _write(tmp_path / "pyproject.toml", "StochasticForceInference", "9.8.7")
    assert resolve_version(_NO_DIST, pyproject=pp) == "9.8.7"


@pytest.mark.parametrize("case", ["absent", "foreign", "malformed"])
def test_no_usable_source_gives_unknown(tmp_path, case):
    pp = tmp_path / "pyproject.toml"
    if case == "foreign":
        _write(pp, "some-other-project", "1.0")
    elif case == "malformed":
        pp.write_text("[project\nname = ", encoding="utf-8")
    assert resolve_version(_NO_DIST, pyproject=pp) == UNKNOWN
