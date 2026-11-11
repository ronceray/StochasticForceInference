"""
SFI — Stochastic Force Inference.

Learn stochastic differential equations (Langevin dynamics) from time series
and trajectory data: drift / force and diffusion fields with error bars,
sparse model selection (PASTIS), entropy production, overdamped and
underdamped dynamics, interacting particles.

Quick start::

    from SFI import OverdampedLangevinInference, TrajectoryCollection
    from SFI.bases import monomials_up_to

    coll = TrajectoryCollection.from_arrays(X=X, dt=dt)   # X: (T, d) or (T, N, d)
    inf = OverdampedLangevinInference(coll)
    inf.infer_force_linear(monomials_up_to(order=3, dim=coll.d, rank="vector"))
    inf.sparsify_force(criterion="PASTIS")
    inf.print_report()

AI agents: ``python -m SFI guide`` prints a workflow guide matched to this
version (the file ``AGENT_GUIDE.md`` next to this module).
Documentation: https://stochasticforceinference.readthedocs.io
"""

import logging as _logging
import os as _os

# ---------------------------------------------------------------------------
# JAX persistent compilation cache  (opt-in)
# ---------------------------------------------------------------------------
# Loading cached XLA executables triggers a per-hit C++ warning from the
# PjRt-IFRT layer ("Assume version compatibility …"), so the cache is OFF
# by default.  Enable it by setting SFI_JAX_CACHE_DIR to a directory path,
# e.g.  export SFI_JAX_CACHE_DIR=~/.cache/sfi/jax_cache
# XLA compilations dominate small-data runtime (~5 s for lorenz_demo T=100);
# caching cuts repeat runs to ~1 s.
_cache_dir = _os.environ.get("SFI_JAX_CACHE_DIR", "")
if _cache_dir:
    import jax

    jax.config.update("jax_compilation_cache_dir", _cache_dir)
    # Many SFI compilations are 50–500 ms each; the default 1 s threshold
    # would skip them, defeating the purpose of the cache.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    del jax
del _cache_dir

# Library-level null handler (silences output unless the user configures logging)
_logging.getLogger(__name__).addHandler(_logging.NullHandler())


def enable_logging(level: str = "INFO") -> None:
    """Quick helper to turn on SFI log output.

    >>> import SFI
    >>> SFI.enable_logging()          # INFO-level messages
    >>> SFI.enable_logging("DEBUG")   # everything
    """
    _logger = _logging.getLogger(__name__)
    _logger.setLevel(getattr(_logging, level.upper(), _logging.INFO))
    if not any(
        isinstance(h, _logging.StreamHandler) for h in _logger.handlers if not isinstance(h, _logging.NullHandler)
    ):
        _handler = _logging.StreamHandler()
        _handler.setFormatter(_logging.Formatter("[SFI %(levelname)s] %(message)s"))
        _logger.addHandler(_handler)


# Public API --------------------------------------------------------------
from . import bases, diagnostics, inference, integrate, langevin, trajectory, utils
from ._version import resolve_version as _resolve_version

# Convenience re-exports so users can write ``from SFI import ...``
from .diagnostics import DiagnosticsReport, DynamicsOrderReport, assess, classify_dynamics
from .inference import (
    InferenceResultSF,
    OverdampedLangevinInference,
    UnderdampedLangevinInference,
)
from .statefunc import PSF, SF, Basis, make_sf
from .trajectory import TrajectoryCollection, TrajectoryDataset

__version__ = _resolve_version()   # installed metadata, else the source tree's pyproject.toml
del _resolve_version
