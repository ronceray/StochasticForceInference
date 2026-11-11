.. _inference-user-guide:

Running inference
=================

The :mod:`SFI.inference` subpackage is the core of SFI: it estimates the
force (drift) and diffusion fields of a stochastic system from trajectory
data.

.. tip::

   **Which engine?**

   - **Overdamped** (:class:`~SFI.inference.OverdampedLangevinInference`):
     positions evolve as
     :math:`\mathrm{d}\mathbf{x} = \mathbf{F}\,\mathrm{d}t + \sqrt{2\mathbf{D}}\,\mathrm{d}W`.
     Use when inertia is negligible — colloids, molecular motors, cells
     migrating on a substrate.
   - **Underdamped** (:class:`~SFI.inference.UnderdampedLangevinInference`):
     positions and velocities evolve jointly.  Use when inertia matters —
     vibrated grains, swimming organisms, underdamped Brownian motion.

   Unsure which fits your data?  The experimental
   :ref:`overdamped/underdamped classifier <dynamics-order-classifier>`
   decides from raw positions.

Both engines share one workflow and API (inherited from
``BaseLangevinInference``); they differ only in the physics of the moment
estimators.


Workflow at a glance
--------------------

A fit is a short sequence of method calls on the engine.  Take the linear
path or the parametric path (see :ref:`choosing-an-estimator`):

.. code-block:: python

   inf = SFI.OverdampedLangevinInference(coll)   # or Underdamped...

   # Linear path — fast closed-form projection
   # (underdamped: call inf.compute_diffusion_constant() before step 1)
   inf.infer_force_linear(basis)                  # 1. force F(x); overdamped: also the constant D and noise
   inf.infer_diffusion_linear(basis_D)            # 2. optional: state-dependent D(x)
   inf.sparsify_force(criterion="PASTIS")         # 3. optional: sparse selection
   inf.compute_force_error()                      # 4. predicted error
   inf.diagnose()                                 # 5. consistency diagnostics
   inf.print_report()                             # 6. inspect

.. code-block:: python

   inf = SFI.OverdampedLangevinInference(coll)

   # Parametric path — iterative likelihood fit,
   # robust to measurement noise and coarse sampling
   inf.infer_force(F)                             # 1. force; profiles (D, Λ)
   inf.infer_diffusion(basis_D)                   # 2. optional: diffusion field D(x)
   inf.compute_force_error()                      # 3. predicted error
   inf.diagnose()                                 # 4. consistency diagnostics
   inf.print_report()                             # 5. inspect

Each call populates attributes on the engine (``diffusion_average``,
``force_inferred``, ``force_predicted_MSE``, …).  The fit is itself a usable
model — evaluate it or simulate from it:

.. code-block:: python

   F_hat = inf.force_inferred                     # fitted force (an SF): F_hat(x)
   coll_boot, proc_boot = inf.simulate_bootstrapped_trajectory(key)


.. _choosing-an-estimator:

Choosing an estimator
---------------------

SFI offers two families of force/diffusion estimators that share the same
API.  Choose by your data, not by habit.

**Linear estimators** —
:meth:`~SFI.inference.OverdampedLangevinInference.infer_force_linear`,
:meth:`~SFI.inference.OverdampedLangevinInference.infer_diffusion_linear`,
:meth:`~SFI.inference.OverdampedLangevinInference.compute_diffusion_constant`
— solve a closed-form projection onto a basis: no initial guess, no
iterations, seconds even on very large datasets.  They are exact in the
fine-sampling, low-noise limit and stay the fastest first look outside it, at
the cost of a bias that more data will not remove.

**Parametric estimators** —
:meth:`~SFI.inference.OverdampedLangevinInference.infer_force`,
:meth:`~SFI.inference.OverdampedLangevinInference.infer_diffusion`
— fit a likelihood instead.  Each observation interval is advanced with an
accurate **RK4** step (a fourth-order Runge–Kutta integrator), and the
diffusion and measurement-noise levels :math:`(\mathbf{D}, \Lambda)` are
estimated as part of the fit rather than assumed.  This buys robustness to
measurement noise and coarse sampling, and it fits force models a basis
cannot express — families nonlinear in their parameters, such as
neural-network or gated drifts.  The price is compute: an iterative fit,
typically minutes where the linear path takes seconds.

Route by data regime:

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - Data regime
     - Use
     - Why
   * - Clean data, fine sampling
     - linear
     - exact in this limit; fastest
   * - Quick exploration / first pass
     - linear
     - no initial guess, runs in seconds
   * - Huge dataset
     - linear
     - closed form, streams through data
   * - Measurement (localization) noise
     - parametric
     - estimates the noise level :math:`\Lambda` and corrects the bias
       it would otherwise cause
   * - Coarse sampling (large Δt)
     - parametric
     - the RK4 step follows the motion across each interval, where a
       finite-difference velocity breaks down
   * - Non-uniform sampling (irregular ``t`` or per-step ``dt``)
     - parametric
     - per-interval flow steps and process covariances — no
       resampling or interpolation
   * - Model nonlinear in its parameters (e.g. neural-network drift)
     - parametric
     - only the parametric estimators can fit models of this kind
   * - Multi-particle / interacting
     - either
     - linear for speed; parametric when noise or coarse Δt is also
       present
   * - SPDE / grid fields
     - linear
     - the (experimental) SPDE toolbox is validated on the linear
       estimators only

.. note::

   The split is not "linear = clean data only".  The linear estimators'
   defaults already absorb a good deal of measurement noise and
   finite-:math:`\Delta t` bias (the underdamped default is exact at first
   order in both), so the fast path stays useful on real data without extra
   knobs.  Reach for the parametric estimators when linear and
   parametric disagree, not reflexively;
   :doc:`/inference/noise_and_sampling` covers the symptoms and the workflow
   in depth.

When in doubt, run the linear estimator first to fix scales and candidate
terms, then confirm with the parametric estimator — agreement is itself a
diagnostic, and disagreement usually flags noise or sampling effects the
linear path cannot absorb.


Diffusion estimation
--------------------

*Overdamped:* fit the force first.  The default force preset estimates the
constant diffusion and the measurement-noise covariance :math:`\Lambda` from
the residuals of the fitted force, where the drift no longer biases them, and
they become the object's;
:meth:`~SFI.inference.OverdampedLangevinInference.compute_diffusion_constant`
with ``method="drift-corrected"`` does the same after any linear fit.
*Underdamped:* call
:meth:`~SFI.inference.UnderdampedLangevinInference.compute_diffusion_constant`
before the force (default ``"model-free"``, see
:doc:`/inference/underdamped`).  **The parametric estimators need neither**;
they profile :math:`(\mathbf{D}, \Lambda)` natively as part of the fit.

The stencil estimators remain available by name (overdamped, before any force
fit; the default of
:meth:`~SFI.inference.OverdampedLangevinInference.compute_diffusion_constant`
is ``"noisy"``, and ``"WeakNoise"`` and ``"MSD"`` are the alternatives; the
2.0 choice ``method="auto"`` is retired).  They see the drift: on a confined process the ``"noisy"``
one reads :math:`\bar D` low by about :math:`2k\Delta t` even on clean data.

.. list-table::
   :header-rows: 1

   * - Method
     - When to use
   * - ``"noisy"``
     - Measurement noise present (:math:`\mathrm{tr}(\Lambda) > 0`); the
       noise-robust estimator (overdamped: Vestergaard–Blainey–Flyvbjerg)
   * - ``"WeakNoise"``
     - Clean data (no localization error)
   * - ``"MSD"``
     - Simplest mean-square-displacement estimator (biased by noise)

The estimator names are the same in both engines.  After this step,
``inf.diffusion_average`` holds the :math:`d \times d` diffusion matrix and
``inf.Lambda`` the estimated measurement-noise covariance :math:`\Lambda` (the
localization-error matrix).  The ``"noisy"`` estimator fits :math:`\Lambda`
jointly with the diffusion; if your measurement noise is known from
calibration instead, pass it directly to the parametric estimators via
``Lambda=``.

State-dependent diffusion :math:`D(x)` can be inferred via
:meth:`~SFI.inference.OverdampedLangevinInference.infer_diffusion_linear`,
which takes a rank-2 :class:`~SFI.statefunc.Basis`, or via the parametric
:meth:`~SFI.inference.OverdampedLangevinInference.infer_diffusion`.  The
overdamped default regresses the residuals of the fitted force (fit the force
first): a noise-robust stencil combined with the clean-data one by the same
rule as the force preset, sharp on clean data and consistent under
localisation noise; ``M_mode=`` selects the legacy stencil fit.


Force inference
---------------

Linear estimators
^^^^^^^^^^^^^^^^^

Express the force as a linear combination of basis functions
:math:`F(x) = \sum_a c_a \phi_a(x)` and solve for the coefficient vector
:math:`c` by generalized least squares
(:meth:`~SFI.inference.OverdampedLangevinInference.infer_force_linear`):

.. code-block:: python

   from SFI.bases import monomials_up_to

   B = monomials_up_to(order=3, dim=2, rank='vector')
   inf.infer_force_linear(B)                      # the engine's default preset

**Conventions.** A single ``preset`` keyword bundles the estimator's
conventions; each engine's default is the right choice for most data, so you
rarely set it by hand.  Overdamped: ``"instrument"`` (the default:
consistent under any white localisation noise and as sharp as the clean-data
fit on clean data), and the 2.0 mode-pair presets ``"legacy-robust"`` (handles
measurement noise), ``"legacy-clean"`` (sharper on verified clean data),
``"legacy-KM"`` and ``"legacy-noisy-v1.0"`` (the published SFI v1.0
default).
Underdamped: ``"model-free"`` (the default)
and ``"constant-noise"``, exact at first order in :math:`\Delta t`, plus the
earlier three-frame designs as ``legacy-*`` presets.

*Overdamped* — the ``preset`` sets the moment convention ``M_mode`` and the
Gram construction ``G_mode`` (``"instrument"`` is its own estimator):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``preset``
     - Resolves to (M_mode, G_mode)
   * - ``"instrument"``
     - not a mode pair: an instrument fit (instrument from the frames before
       each step, trapezoid right factor, own :math:`\hat\Lambda` and
       :math:`\bar D`, coefficients mapped through the noise) combined with
       the same-frame clean fit when the data show no noise bias; error bars
       from the long-run covariance of its rows (default)
   * - ``"legacy-robust"``
     - Stratonovich moments + ``"shift"`` Gram (the 2.0 noise-robust default)
   * - ``"legacy-clean"``
     - Itô moments + ``"trapeze"`` Gram (sharper on clean / fine-sampled data)
   * - ``"legacy-KM"``
     - Kramers–Moyal: Itô moments + ``"rectangle"`` Gram
   * - ``"legacy-noisy-v1.0"``
     - Stratonovich + ``"rectangle"`` (the published SFI v1.0 default)
   * - ``"auto"``
     - retired (``FutureWarning``): runs the default; it picked
       ``"legacy-robust"`` when measurement noise was detected, else
       ``"legacy-clean"``.  The 2.0 names ``"robust"``, ``"clean"``,
       ``"KM"`` and ``"legacy-sfi-v1.0"`` work with a ``FutureWarning``.

``"instrument"`` needs uniform sampling and one frame interval for all
datasets; its weight on the clean fit, noise statistics and the size of each
approximate correction are in ``metadata["force_instrument"]``.  The
previous-frame instrument with the trapezoid right factor was derived by
Wanner & Mezić (SIAM J. Appl. Dyn. Syst. 23, 1504, 2024) and, independently,
in Amri et al. (Phys. Rev. Research 6, 043030, 2024) and Gerardos & Ronceray
(Phys. Rev. Lett. 135, 167401, 2025).  On coarse
data with a relaxation time near the frame interval and strong noise the
instrument is weak: its error bars say so, and the combination closes only
part of the gap to the clean fit.  When the instrument fit is not identified
at all (short records, many terms), or on input it does not take (dataset
weights other than 1, non-uniform or differing frame intervals), the preset
runs the previous default with a warning (``"legacy-robust"`` when
localisation noise is detected, else ``"legacy-clean"``; ``metadata["force_preset"]`` says
which).  Fit the force before the diffusion: without a prior
:meth:`~SFI.inference.OverdampedLangevinInference.compute_diffusion_constant`
the preset's drift-corrected :math:`\bar D` and :math:`\hat\Lambda` become
the object's (``compute_diffusion_constant(method="drift-corrected")`` does
the same after any linear fit), free of the drift bias of the stencil
estimators.

*Underdamped* — the velocity is reconstructed from positions; the default
design removes the :math:`O(\Delta t)` bias of the earlier three-frame
designs (see :doc:`/inference/underdamped` for the details and the choice):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``preset``
     - Design
   * - ``"model-free"``
     - four-frame kinematics, per-frame diffusion in the Itô term; exact at
       first order in :math:`\Delta t` for any :math:`\mathbf{D}(\mathbf{x},
       \mathbf{v})` and in the localisation noise (default)
   * - ``"constant-noise"``
     - constant :math:`\bar D` and :math:`\Lambda` estimated by the preset;
       far lower variance under strong localisation noise when the noise is
       constant
   * - ``"legacy-robust"``
     - ``symmetric`` + ``trapeze`` + ``noisy`` (the ``"robust"`` preset of
       SFI ≤ 2.0)
   * - ``"legacy-clean"``
     - ``symmetric`` + ``trapeze`` + ``WeakNoise`` (the ``"clean"`` preset
       of SFI ≤ 2.0)
   * - ``"legacy-clean-v1.0"``
     - ``early`` + ``rectangle`` + ``MSD`` (SFI v1.0)
   * - ``"legacy-noisy-v1.0"``
     - ``symmetric`` + ``rectangle`` + ``noisy`` (SFI v1.0)

The retired underdamped names ``"auto"``, ``"robust"`` and ``"clean"`` still
work with a ``FutureWarning`` (``"auto"`` runs ``"model-free"``).

Power users can override the individual axes: ``M_mode``, ``G_mode`` (and,
underdamped, ``diffusion_method``, legacy presets only) take precedence over
the preset when set explicitly.

Parametric estimators
^^^^^^^^^^^^^^^^^^^^^

For models that are not a simple linear combination of basis functions, or
when measurement noise and coarse sampling dominate.  Pass the model to
:meth:`~SFI.inference.OverdampedLangevinInference.infer_force`; each
observation interval is advanced with an accurate RK4 step (refined into
``n_substeps`` sub-steps for very coarse data), and
:math:`(\mathbf{D}, \Lambda)` are estimated as part of the fit:

.. code-block:: python

   # Overdamped
   inf = SFI.OverdampedLangevinInference(coll)
   inf.infer_force(F)                            # Basis or PSF
   inf.infer_diffusion(basis_D)                  # state-dependent D(x)

   # Underdamped
   inf_ud = SFI.UnderdampedLangevinInference(coll_ud)
   inf_ud.infer_force(F_ud)                      # F(x, v), needs_v=True
   inf_ud.infer_diffusion(basis_D_ud)            # D(x, v)

``F`` can be either kind of model:

- a **Basis** — the force is a linear combination of fixed functions (the
  same object the linear estimators take).  This takes the fast
  :term:`Gauss–Newton` route and needs **no starting guess**: the fit begins
  at zero.  PASTIS sparsification is wired in automatically.
- a **PSF** (*parametric state function*) — any differentiable force model
  with adjustable parameters, including ones where the parameters enter
  nonlinearly (a saturating force, a gated term, a neural-network drift).
  This takes the *damped* Gauss–Newton route (keeping the
  errors-in-variables instrument active) and **needs an initial guess**
  for the parameters, since a general nonlinear fit will not converge
  from an arbitrary start.  On the overdamped engine an
  :term:`L-BFGS` route can be forced with ``inner="lbfgs"`` (raise
  ``inner_maxiter`` for NN-scale families):

.. code-block:: python

   from SFI.statefunc import make_psf

   # Define a parametric force (single-sample function)
   def my_force(x, *, params, mask=None, extras=None):
       k, a = params["k"], params["a"]
       return -k * x + a * x**3

   F = make_psf(my_force, dim=2, rank=1, n_features=1,
                params={"k": (), "a": ()})

   inf.infer_force(F, {"k": 1.0, "a": 0.0})

Beyond fitting non-linear models, the parametric estimators add: the
measurement-noise level :math:`\Lambda` is **modelled** and its bias
corrected (the linear estimators can only partly absorb it); the RK4 step
gives **coarse-sampling robustness**, following the deterministic motion
across each interval instead of a finite-difference velocity; and
**diffusion and noise are estimated automatically** during the force fit.

A note on large :math:`\Delta t`: raise ``n_substeps`` to 2 when the
dynamics is fast on the observation interval (the flow model saturates at
``n_substeps=2``), and on (near-)clean data pass ``eiv=False`` — at coarse
sampling the noise profile cannot separate a :math:`\Delta t`-independent
:math:`\Lambda` from the process noise and can fit a spurious one.  When
both ``D=`` and ``Lambda=`` are given they are held fixed and the
estimation step is skipped — the fast path when the noise levels are
already known.  See :doc:`/inference/noise_and_sampling` for when these
effects matter and how to diagnose them.

.. seealso::

   :ref:`parametric-concept` — mathematical foundations.

   :ref:`parametric-algorithm` — detailed algorithm description and full
   parameter reference.


Interacting particle systems
----------------------------

Both estimator families handle interacting particles — forces that depend on
the relative positions (and, underdamped, velocities) of neighbours.  You
build the interaction model **compositionally** from the pair primitives in
:mod:`SFI.bases.pairs` and dispatch it over neighbours; the data layout and
full recipes are in :doc:`/particles/user_guide`.  In brief:

- **Linear** — stack ready-made pair bases
  (:func:`~SFI.bases.pairs.radial_pair_basis`,
  :func:`~SFI.bases.pairs.angular_pair_basis`, …) alongside any
  single-particle basis with ``&``, then pass the result to
  ``infer_force_linear`` — nothing else changes.
- **Parametric** — compose the same primitives with *learnable* kernels:
  :func:`~SFI.bases.pairs.parametric_radial_kernel` fits a scalar radial
  kernel :math:`k(r;\theta)`, multiplied by a direction
  (:func:`~SFI.bases.pairs.pair_direction`) or an angular coupling, and you
  hand the resulting model to ``infer_force``.  Worked examples:
  :doc:`/gallery/abp_nonreciprocal_demo`.

For a fully custom K-body rule, drop to
:func:`~SFI.statefunc.make_interactor` directly
(:doc:`/particles/user_guide`); the pre-built primitives cover the common
cases.

The underdamped interacting solver scales **linearly in the number of
particles**: it keeps the within-particle coupling and drops the small
cross-particle terms, which contribute only at higher order in
:math:`\Delta t`.  Worked example:
:doc:`/gallery/advanced/flocking_3d_demo` — 3-D underdamped flocking of 20
particles, with the two solvers checked head-to-head.


Sparse model selection
----------------------

When the basis is larger than the true model, many coefficients should be
zero.  :meth:`~SFI.inference.OverdampedLangevinInference.sparsify_force`
explores the space of sparse supports and selects the optimal model via an
information criterion:

.. code-block:: python

   result = inf.sparsify_force(criterion="PASTIS", method="beam")

Four search methods are available: **beam search** (default, PASTIS
original), **greedy stepwise**, **STLSQ** (SINDy-style), and **LASSO**.  The
last two are deterministic-regression sparsifiers kept for benchmarking
against those toolchains, not the recommended path for stochastic data — see
:ref:`sparsity-user-guide`.  Available criteria: ``"PASTIS"`` (recommended),
``"AIC"``, ``"BIC"``.

The returned :class:`~SFI.inference.sparse.SparsityResult` holds the full
Pareto front and can be re-queried for any criterion without re-running the
search.

.. seealso::

   :ref:`sparsity-user-guide` — full user guide with all parameters.

   :ref:`sparsity-theory` — mathematical foundations and software
   architecture.


Error estimation and data requirements
---------------------------------------

After force inference,
:meth:`~SFI.inference.OverdampedLangevinInference.compute_force_error`
computes the parameter covariance and the predicted error:

.. code-block:: python

   inf.compute_force_error()

It sets:

- ``inf.force_coefficients_covariance`` — :math:`\Sigma_c`
- ``inf.force_coefficients_stderr`` — :math:`\sqrt{\mathrm{diag}(\Sigma_c)}`
- ``inf.force_predicted_MSE`` — the expected normalised mean-square error
  (NMSE) of the inferred force

That predicted NMSE is your main guide to whether you have enough data — SFI
estimates its own error, so you rarely need to guess a threshold:

- As a rule of thumb, values below ~0.1 indicate a quantitatively reliable
  fit; values above ~0.5 an underpowered one.
- In the variance-limited regime the error falls inversely with the amount of
  data: doubling the total observation time roughly halves the predicted
  NMSE.  A larger basis costs proportionally more data for the same accuracy —
  sparsification
  (:meth:`~SFI.inference.OverdampedLangevinInference.sparsify_force`) recovers
  most of that cost when the true model is sparse.
- When the predicted error keeps shrinking with more data but the *realised*
  error (against held-out data or ground truth) plateaus, you have hit a bias
  floor — typically measurement noise or coarse sampling.  Switch to the
  parametric estimators (:doc:`/inference/noise_and_sampling`).

To confirm a suspected bias floor with an explicit train/test split, use
:meth:`~SFI.inference.OverdampedLangevinInference.holdout_score`:

.. code-block:: python

   train, test = coll.split_time(0.8)
   inf = SFI.OverdampedLangevinInference(train)
   # ... fit on train ...
   inf.compute_force_error()
   inf.holdout_score(test)
   # {"holdout_NMSE": ..., "predicted_NMSE": ..., "ratio": ..., ...}
   # ratio ≈ 1: sampling-limited.  ratio ≫ 1: bias floor.

.. note::

   Held-out validation is a **side feature for data-abundant scenarios**.
   SFI works hard to be data-efficient — the predicted error and the
   diagnostics suite cost no data at all — and holding out a significant
   fraction for testing runs against that spirit.  Use it when data is
   plentiful, or as the decisive check on a suspected bias floor.  The score
   is a bias detector, not a precision instrument: its resolution is set by
   the χ² fluctuations of the residuals (the calibrated quantity is
   ``excess_z``).


Consistency diagnostics
-----------------------

Once the fit and its predicted error are in hand, the canonical sanity check
is :func:`SFI.diagnostics.assess` — equivalently,
:meth:`~SFI.inference.OverdampedLangevinInference.diagnose`:

.. code-block:: python

   from SFI.diagnostics import assess

   report = assess(inf, level="standard")   # or inf.diagnose()
   report.print_summary()
   for msg in report.flag_issues(alpha=0.01):
       print("warn:", msg)

The report contains residual moments, Ljung--Box / Box--Pierce
autocorrelation tests on :math:`z_t` and :math:`z_t^2`, Kolmogorov--Smirnov /
Anderson--Darling / Jarque--Bera normality tests, the probability integral
transform, the conditioning of the Gram matrix, coefficient z-scores, and a
comparison of predicted vs realised :math:`\chi^2`.  See the
:ref:`Diagnostics user guide <diagnostics_user_guide>` for the full
inventory, plotting helpers, and interpretation guide.


Validation against ground truth
-------------------------------

When the true model is available (simulation benchmarks), compare against it
with :meth:`~SFI.inference.OverdampedLangevinInference.compare_to_exact`:

.. code-block:: python

   inf.compare_to_exact(
       model_exact=proc,       # LangevinProcess with .force_sf, .diffusion_sf
       data_exact=coll,        # clean trajectory for evaluation
       maxpoints=2000,
   )
   print(f"NMSE_force = {inf.NMSE_force:.4f}")

Alternatively, pass explicit callables:

.. code-block:: python

   inf.compare_to_exact(
       force_exact=my_force_sf,
       diffusion_exact=my_D_matrix,
   )


Bootstrapped simulation
-----------------------

Generate a trajectory from the inferred model as a qualitative validation
with
:meth:`~SFI.inference.OverdampedLangevinInference.simulate_bootstrapped_trajectory`:

.. code-block:: python

   coll_boot, proc_boot = inf.simulate_bootstrapped_trajectory(
       key, oversampling=10,
   )

This builds an :class:`~SFI.langevin.OverdampedProcess` (or
:class:`~SFI.langevin.UnderdampedProcess`) from the inferred force and
diffusion, simulates it, and returns the trajectory and process object.

For a **pooled multi-experiment fit** (one with :term:`per-dataset
parameters <per-dataset parameter>`), pass ``dataset=k`` to reproduce a
specific experiment.  The inferred model is collapsed to that condition — its
per-dataset parameters are folded at ``k`` and the ``dataset_index``
dependence is removed — so the returned process and trajectory are a
standalone single experiment:

.. code-block:: python

   coll_k, proc_k = inf.simulate_bootstrapped_trajectory(key, dataset=k)

``proc_k`` is experiment ``k``'s own model and ``coll_k`` a plain single
trajectory, so re-inferring on it uses an ordinary (non-pooled) basis.  You
can collapse the fitted model the same way without simulating, via
``inf.force_inferred.specialize(dataset=k)``.


Entropy production
------------------

Both engines can estimate the dissipation of the observed dynamics with
``compute_entropy_production()`` — after ``infer_force_linear()`` (any
preset), and optionally after ``sparsify_force()``.

**Overdamped**
(:meth:`~SFI.inference.OverdampedLangevinInference.compute_entropy_production`):

.. code-block:: python

   out = inf.compute_entropy_production()
   print(f"Sdot = {out['Sdot']:.3g} +- {out['Sdot_error']:.3g} kB/time "
         f"(fluctuation bias {out['Sdot_bias']:.3g})")

The estimator projects the phase-space velocity (mean local velocity)
:math:`v = F - D\nabla\ln\rho` onto the force basis and contracts it with
the inverse average diffusion — :math:`\Delta\hat S = 2\,M_v^\top G^{-1}
M_v` in units of :math:`k_B` (Frishman & Ronceray 2020; see
:doc:`/physics_reference` for the formulas).  The totals ``DeltaS`` /
``error_DeltaS`` also appear in
:meth:`~SFI.inference.OverdampedLangevinInference.print_report` and
:meth:`~SFI.inference.OverdampedLangevinInference.report_dict`.

Interpretation and caveats:

- **Lower bound.**  The projection sees only the currents resolved by the
  basis in the *observed* phase space: hidden degrees of freedom and
  coarse-graining can only decrease the estimate (up to the reported
  :math:`+2 N_b/\tau_N` fluctuation bias, which is not subtracted).
- **Detection floor.**  For detailed-balance dynamics the estimate is
  consistent with zero within error bars; to *detect* irreversibility you
  must accumulate a few :math:`k_B` of dissipated entropy over the
  trajectory.
- **Constant diffusion.**  The contraction uses the average :math:`\bar D`;
  a warning is emitted when a state-dependent diffusion field was fitted.
- **Measurement noise.**  Localization noise adds a positive
  :math:`O(\Lambda/\Delta t)` bias not included in the error bar (a warning
  is emitted when the estimated :math:`\mathrm{Tr}\,\Lambda` is
  non-negligible relative to :math:`\mathrm{Tr}\,\bar D\,\Delta t`).

**Underdamped**
(:meth:`~SFI.inference.UnderdampedLangevinInference.compute_entropy_production`):
the same call evaluates the Stratonovich log path-probability ratio with
the fitted acceleration field split into its time-reversal even/odd
parts in the reconstructed velocity — no velocity measurements needed.
:meth:`~SFI.inference.UnderdampedLangevinInference.time_reversal_split`
returns the reversible / irreversible parts :math:`(\hat F^{+}, \hat
F^{-})` of the fit as callables.  Underdamped-specific caveats: the
sampling must resolve the velocity correlation time
(:math:`\hat\gamma\,\Delta t \lesssim 0.5`, warned otherwise); error
bars are set by the odd-sector fluctuation scale (friction), reported
via an analytic formula and an empirical block-variance estimate; the
plug-in bias of the fitted coefficients is :math:`O(1/\tau_N)`:
``Sdot_debiased`` subtracts its static part and ``jackknife=True``
removes all of it (cross-fitting through the ``coefficients`` argument
only its same-sample correlation part).  The bars are
**provisional** pending the full underdamped bias derivation.

See :doc:`/inference/stochastic_thermodynamics` for the physics context
and :doc:`/gallery/entropy_production_demo` for a worked example (a
driven optical trap).


Reporting and serialization
---------------------------

:meth:`~SFI.inference.OverdampedLangevinInference.print_report` writes a
human-readable summary to stdout;
:meth:`~SFI.inference.OverdampedLangevinInference.report_dict` returns the
same results as a machine-readable dict.  Persist a fit with
:func:`~SFI.inference.save_results` / :func:`~SFI.inference.load_results`
(lightweight summary) or :func:`~SFI.inference.save_model` /
:func:`~SFI.inference.load_model` (the full callable model, a JAX pytree via
equinox):

.. code-block:: python

   inf.print_report()          # human-readable summary to stdout
   d = inf.report_dict()       # machine-readable dict of all results

   # Save / load lightweight summary
   from SFI.inference import save_results, load_results
   save_results(inf, "results.npz")
   summary = load_results("results.npz")

   # Save / load the full callable model (JAX pytree via equinox)
   from SFI.inference import save_model, load_model
   save_model(inf.force_inferred, "force.eqx")


Troubleshooting
---------------

**NMSE is large (> 0.5).**
The basis may be too small, or the data too short.  Try increasing the
polynomial order or adding more kernel length scales, and check that the
trajectory covers the relevant state space.

**All coefficients are pruned by PASTIS.**
The signal is too weak for the library size.  Reduce the basis, increase the
trajectory length, or check that ``dt`` is appropriate.

**Gram matrix is singular.**
The basis contains linearly dependent features (e.g. redundant monomials).
Remove duplicates or use a smaller basis.

**Diffusion estimate is negative or noisy.**
The trajectory may be too short, or ``dt`` too large.  The drift-corrected
estimates follow the force fit: check it first (overdamped: a warning that the
instrument fit is not identified means short records or too many terms).

**Diagnostics flag residual autocorrelation or MSE inconsistency.**
On experimental data this usually signals measurement noise or coarse
sampling rather than a wrong basis — see
:doc:`/inference/noise_and_sampling`.
