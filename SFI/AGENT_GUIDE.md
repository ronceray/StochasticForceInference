# SFI — guide for AI agents using the library

This guide ships inside the installed package and matches its version.
Print it with `python -m SFI guide`. It is written for an agent (or a
person in a hurry) who has a time series and wants the stochastic
equation behind it. To modify SFI itself, read `AGENTS.md` in the
source repository instead.

Package name on PyPI: `StochasticForceInference`. Import name: `SFI`.
Docs: https://stochasticforceinference.readthedocs.io

## 1. Is SFI the right tool?

SFI learns a stochastic differential equation (Langevin dynamics) from
time-ordered observations of a continuous state:

    dx = F(x) dt + sqrt(2 D(x)) dW

It estimates the drift or force field `F`, the diffusion `D` (constant or
state-dependent), which terms of a candidate model the data supports
(sparse model selection with the PASTIS criterion), error bars, and the
entropy production. The fitted model can be simulated. Underdamped
(inertial) dynamics `dv = F(x, v) dt + sqrt(2 D) dW` are inferred from
positions alone.

The same problem goes by other names. All of these are SFI problems:

| The user says… | SFI route |
| --- | --- |
| drift and diffusion estimation; first and second Kramers–Moyal coefficients; Fokker–Planck equation from data | `OverdampedLangevinInference`: `infer_force_linear` (drift), `infer_diffusion_linear` (diffusion field) |
| Langevin/SDE system identification; equation discovery from noisy or stochastic data (stochastic SINDy) | a candidate basis + `sparsify_force(criterion="PASTIS")` |
| force field or potential landscape from trajectories or molecular reaction coordinates; optical-trap calibration; Ornstein–Uhlenbeck or mean-reverting series | overdamped engine with a polynomial basis |
| population dynamics: microbial, ecological or cell-population abundances, growth rates, species interactions | overdamped engine, usually on log-abundances, + `sparsify_force` for the interaction network; sparse censuses: `infer_force` (gallery: Lotka–Volterra) |
| gene-expression, protein or metabolite levels; biochemical concentrations (chemical Langevin dynamics) | overdamped engine with a state-dependent diffusion `D(x)` for noise that scales with the level (`infer_diffusion_linear` with a basis) |
| noisy oscillators and chaotic signals: genetic or circadian clocks, hair bundles, neural rhythms | overdamped engine with a nonlinear basis on the observed variables; `UnderdampedLangevinInference` when only one coordinate of an inertial oscillator is observed |
| single-particle tracking: diffusivity and force maps, localization error | overdamped engine; the default estimators correct white localization noise |
| cell migration, animal movement, persistent random walks, active particles, velocity data | `UnderdampedLangevinInference` (positions only) |
| interaction forces between particles; collective motion; flocking | pair bases in `SFI.bases.pairs` |
| entropy production, irreversibility, broken detailed balance | `compute_entropy_production()` on either engine |
| overdamped or underdamped? | `SFI.classify_dynamics(coll).verdict` |
| reaction–diffusion or other spatio-temporal fields from movies | `SFI.bases.spde` (experimental, linear estimators only) |

SFI is usually **not** the right tool when the data are categorical,
small counts (low copy numbers, where the state is not effectively
continuous) or events; when only forecasting matters; when you only have
snapshots without time correlation between frames; when the dynamics
have long memory or depend on hidden variables that are not in the
state; or when the process has jumps (no jump-diffusion model, no
Kramers–Moyal coefficients beyond the second).

## 2. Install

```bash
pip install StochasticForceInference      # then: import SFI
```

Requires Python >= 3.11 and JAX >= 0.10. The CPU build of JAX is enough;
for a GPU, install the matching JAX wheel first. Each fit compiles its
computations with JAX, which dominates the run time on small datasets
(seconds). To cache compilations across runs, set the environment
variable `SFI_JAX_CACHE_DIR` to a directory before importing SFI.

## 3. The standard workflow (overdamped)

```python
import numpy as np
from SFI import OverdampedLangevinInference, TrajectoryCollection, classify_dynamics
from SFI.bases import monomials_up_to

X = np.load("positions.npy")                 # (T, d): d state variables; or (T, N, d) for N particles
coll = TrajectoryCollection.from_arrays(X=X, dt=0.01)   # dt = frame interval in physical units

print(classify_dynamics(coll).verdict)       # "OD", "UD" or "inconclusive"

B = monomials_up_to(order=3, dim=coll.d, rank="vector")  # generic polynomial candidate model
inf = OverdampedLangevinInference(coll)
inf.infer_force_linear(B)                    # closed-form fit; also estimates D and the noise level
inf.compute_force_error()
inf.sparsify_force(criterion="PASTIS")       # keep only the terms the data supports
inf.compute_force_error()
inf.print_report()                           # coefficient table with error bars

report = inf.report_dict()                   # the same results as a dict
issues = inf.diagnose().flag_issues()        # [] when the residual tests pass; else warnings with hints
```

Optional next steps:

```python
from SFI.bases import identity_matrix_basis
inf.infer_diffusion_linear(identity_matrix_basis(dim=coll.d))  # or a state-dependent basis for D(x)
ep = inf.compute_entropy_production()        # dict: "Sdot", "Sdot_error", "Sdot_debiased", ...
```

## 4. Decisions to make, and how

**Overdamped or underdamped?** Overdamped means the state's increments
are uncorrelated noise around the drift (Brownian particles, most
colloids, molecular coordinates). Underdamped means velocities persist
over several frames (migrating cells, animals, swimmers, flocks).
`classify_dynamics` decides from the positions; on "inconclusive",
prefer the physics of the system.

**Linear or parametric estimator?** Start with the linear estimators
(`infer_force_linear`, `infer_diffusion_linear`): closed form, no initial
guess, seconds on large datasets. Their defaults correct white
localization noise and the leading finite-time-step bias. Switch to the
parametric estimators (`infer_force`, `infer_diffusion`, same engines)
when the frame interval is not small compared with the dynamics' time
scales, when measurement noise dominates, or when the model is
nonlinear in its parameters (including neural-network drifts built with
`SFI.statefunc.make_psf`). They are iterative and slower. `infer_force`
accepts the same basis `B`. When in doubt, run both: agreement is itself a
check, and a disagreement measures the bias the linear estimator cannot
absorb.

**Which candidate model (basis)?** `monomials_up_to(order=3, dim=d,
rank="vector")` is the generic start for a force; add
`include_v=True` for underdamped models. Pair interactions:
`SFI.bases.pairs`. Custom functions: `SFI.statefunc.make_basis`. Do not
hand-prune the basis: fit a generous one, then `sparsify_force`.

**Constant or state-dependent diffusion?** A constant `D` comes with the
force fit. For `D(x)`, call `infer_diffusion_linear` with a basis, and
`sparsify_diffusion(criterion="PASTIS")` to select its terms. Noise that
scales with the state is the rule for abundances and expression levels:
fit `D(x)`, or change coordinates (log-abundances for populations).

## 5. Underdamped workflow

```python
from SFI import UnderdampedLangevinInference
from SFI.bases import monomials_up_to

inf = UnderdampedLangevinInference(coll)      # coll holds positions only; velocities are reconstructed
inf.compute_diffusion_constant()
B = monomials_up_to(order=3, dim=coll.d, include_v=True, rank="vector")
inf.infer_force_linear(B)
inf.sparsify_force(criterion="PASTIS")
inf.compute_force_error()
inf.print_report()
```

## 6. Getting data in

- **Arrays**: `TrajectoryCollection.from_arrays(X=X, dt=dt)` with `X` of
  shape `(T, d)` or `(T, N, d)`. Several measured variables of one system
  (species abundances, genes, channels) are the `d` coordinates of its
  state; the particle axis `N` is for copies of the same system observed
  together (tracked particles, cells, replicate wells). `dt` is the frame interval in physical
  units (a scalar, or a per-step array; or pass absolute times `t=`).
  Keep the sampling regular where you can: the underdamped estimators
  warn on irregular frame intervals.
- **Tracking tables** (trackpy, TrackMate, ...):
  `TrajectoryCollection.from_dataframe(df, particle="track_id",
  time="frame", coords=("x", "y"), dt=0.05)`. Each track becomes a
  particle of one system.
- **Files**: `TrajectoryCollection.load(path)` reads CSV, Parquet and HDF5
  (Parquet and HDF5 need `pip install "StochasticForceInference[io]"`).
- **Missing frames**: NaNs in valid positions raise an error. Pass a
  mask instead: `mask = np.isfinite(X).all(axis=-1)`, `X =
  np.nan_to_num(X)`, then `from_arrays(X=X, dt=dt, mask=mask)`.
- **Separate recordings**: build one collection each and combine them
  with `coll = coll1 & coll2` (or `coll1.concat([coll2, coll3])`). Do
  not glue recordings end to end into one array: the junction becomes a
  fake jump.
- **Synthetic data** for tests: `SFI.langevin.OverdampedProcess` /
  `UnderdampedProcess` simulate a model and return a collection.

## 7. Reading and reporting results

- `print_report()` lists each coefficient with its standard error and
  signal-to-noise ratio, the selected support, the diffusion and
  measurement-noise estimates, and the predicted normalized error of the
  force. The standard errors cover sampling error only, not
  discretization bias.
- `report_dict()` returns the same numbers (`force_coefficients`,
  `force_coefficients_stderr`, `force_support`, `diffusion_average`,
  `Lambda` = measurement noise, `metadata`) for programmatic use.
- `inf.force_inferred` is the fitted model; `inf.force_inferred.labels`
  names the basis terms.
- `inf.diagnose()` runs residual tests. `flag_issues()` lists failures,
  each with a hint at the likely cause; `to_json()` serializes the full
  report; `print_summary()` prints it.
- To validate, simulate the fitted model with
  `inf.simulate_bootstrapped_trajectory(key)` and compare its statistics
  with the data.

When you report to the user, give the selected equation with error
bars, the diffusion estimate, any diagnostic flags, and the caveats that
apply (short recordings give large error bars; coarse sampling biases
the linear estimators).

## 8. Do not re-implement

SFI already handles these; do not write your own:

- finite differences or `np.diff(X) / dt` for increments (the
  collection's increments are mask-aware);
- an Euler–Maruyama simulator (`SFI.langevin`);
- polynomial feature builders (`SFI.bases`);
- least squares on hand-built design matrices (the engines track the
  covariance and the noise corrections);
- thresholding small coefficients by hand (`sparsify_force`).

## 9. Coming from the original SFI scripts or older example code

Code written for the original scripts (`from StochasticForceInference
import *`, `StochasticTrajectoryData`, `S.compute_drift(basis={...})`, or
the separate `UnderdampedLangevinInference` repository) does not run on
SFI 2. The equivalents:

| Original scripts | SFI 2 |
| --- | --- |
| `StochasticTrajectoryData(X, t)` | `TrajectoryCollection.from_arrays(X=X, t=t)` |
| `StochasticForceInference(data)` | `OverdampedLangevinInference(coll)` |
| `UnderdampedLangevinInference(data)` (separate package) | `SFI.UnderdampedLangevinInference(coll)` |
| `S.compute_drift(basis={"type": "polynomial", "order": n})` | `inf.infer_force_linear(monomials_up_to(order=n, dim=d, rank="vector"))` |
| `S.compute_diffusion(method=..., basis=...)` | `inf.infer_diffusion_linear(basis)` |
| `S.compute_drift_error()` | `inf.compute_force_error()` |
| `S.compute_entropy()` | `inf.compute_entropy_production()` |
| `print_report`, `compare_to_exact`, `simulate_bootstrapped_trajectory` | same names, new signatures |

## 10. More

- Choosing a route for your data: https://stochasticforceinference.readthedocs.io/en/stable/start_here.html
- Worked examples: https://stochasticforceinference.readthedocs.io/en/stable/gallery/index.html
- Estimator choice in detail: https://stochasticforceinference.readthedocs.io/en/stable/inference/user_guide.html
- Index for language models: https://stochasticforceinference.readthedocs.io/llms.txt
- How to cite (software DOI and method papers): https://stochasticforceinference.readthedocs.io/en/stable/#how-to-cite
- Issues: https://github.com/ronceray/StochasticForceInference/issues
