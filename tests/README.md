# Tests

Run the collected test suite with:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/ -x --ff -q
```

The default run (`pyproject.toml` addopts) deselects two markers:

- `slow`: statistical recovery / calibration checks already covered more
  cheaply elsewhere. Run with `-m slow`.
- `sparsity`: protected terms, groups and the exhaustive search in sparse
  selection (`SFI/inference/sparse/units.py`, `exhaustive.py`, the
  `protected=` / `groups=` paths of `sparsify_force` / `sparsify_diffusion`;
  about 2.5 minutes).  Run with `-m sparsity` when changing sparse selection.
  The plain search stays covered by the default run (`test_sparsity.py`,
  `test_diffusion_selection.py`).

Use `-m ''` to run everything.

For a full run, spread the modules over a few workers (`pytest-xdist`, in
the `dev` extras):

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/ -q -n 4 --dist loadfile
```

`--dist loadfile` keeps each module on one worker, so module-scoped
simulation fixtures run once. Keep the worker count small: every worker is
a separate JAX process with its own compile cache, memory and thread pool.

---

## File inventory

### Collected by pytest (`test_*.py`)

| File | What it covers |
|------|---------------|
| `test_dual_mask.py` | Dual-mask trajectory handling |
| `test_parametric_mask.py` | Masked-trajectory parametric inference |
| `test_parametric_mask_abp.py` | ABP-specific masked parametric inference |
| `test_same_particle_jacobian.py` | Per-edge Jacobian correctness |
| `bases/` | Basis-function correctness |
| `diagnostics/` | Diagnostic utilities |
| `inference/` | Overdamped and underdamped inference, linear and parametric |
| `integrate/` | Numerical integrator correctness |
| `langevin/` | Langevin simulator |
| `statefunc/` | State-function / structured-expression machinery |
| `trajectory/` | Trajectory / collection objects |
| `utils/` | Formatting and utility helpers |

### Not collected — smoke scripts (`smoke_*.py`)

Quick integration checks meant to be run locally or in CI pre-flight.

| File | Description |
|------|-------------|
| `smoke_abp_multi.py` | One cell of the multi-particle ABP smoke check |
| `smoke_dw.py` | Double-well only, with memory tracking |

### Helpers

| File | Description |
|------|-------------|
| `conftest.py` | pytest fixtures shared across the suite |
| `_abp_helpers.py` | ABP simulation helpers used by ABP-related tests |
| `_uli_helpers.py` | Exact samples of linear underdamped processes for the ULI tests |
