"""SFI's version string: the installed distribution's metadata, else the source tree's ``pyproject.toml``.

A checkout put on ``sys.path`` without being installed (``PYTHONPATH=...``, a vendored copy) has no distribution
metadata; ``import SFI`` must still work, so the version is then read from the ``pyproject.toml`` next to the
package, and is ``"0+unknown"`` when neither source exists.
"""
from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

DIST_NAME = "StochasticForceInference"
UNKNOWN = "0+unknown"


def _from_pyproject(path: Path) -> str | None:
    """``[project] version`` of a ``pyproject.toml`` whose project is SFI, or None."""
    try:
        project = tomllib.loads(path.read_text(encoding="utf-8")).get("project", {})
    except (OSError, ValueError):
        return None
    if project.get("name") != DIST_NAME or not isinstance(project.get("version"), str):
        return None
    return project["version"]


def resolve_version(dist_name: str = DIST_NAME, pyproject: Path | None = None) -> str:
    """Version of ``dist_name`` from its installed metadata, else from ``pyproject`` (default: the
    ``pyproject.toml`` of the source tree holding this package), else :data:`UNKNOWN`."""
    try:
        return version(dist_name)
    except PackageNotFoundError:
        pass
    path = Path(__file__).resolve().parents[1] / "pyproject.toml" if pyproject is None else Path(pyproject)
    return _from_pyproject(path) or UNKNOWN
