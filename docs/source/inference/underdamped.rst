.. _underdamped-guide:

Underdamped systems
===================

When inertia matters — vibrated grains, swimming or flying organisms,
underdamped colloids, oscillators — positions and velocities evolve
jointly:

.. math::

   \frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = \mathbf{v}, \qquad
   \frac{\mathrm{d}\mathbf{v}}{\mathrm{d}t}
   = \mathbf{F}(\mathbf{x},\mathbf{v})
   + \sqrt{2\,\mathbf{D}(\mathbf{x},\mathbf{v})}\;\mathrm{d}W_t .

:class:`~SFI.inference.UnderdampedLangevinInference` (ULI) infers
:math:`\mathbf{F}(\mathbf{x},\mathbf{v})` and
:math:`\mathbf{D}(\mathbf{x},\mathbf{v})` from **positions only**:
velocities are reconstructed internally from finite differences
("secant velocities"), and the estimators are built to correct for the
biases this reconstruction introduces.  You never supply velocities.


When to use the underdamped engine
----------------------------------

Use ULI rather than the overdamped engine when:

- trajectories oscillate or overshoot (ballistic short-time behaviour
  rather than diffusive),
- the velocity autocorrelation time is resolved by your sampling
  (several frames per relaxation time),
- the force you care about depends on velocity (friction, drag,
  alignment, motility).

If relaxation to the steady drift happens *within* one frame, the
system is effectively overdamped at your resolution — use
:class:`~SFI.inference.OverdampedLangevinInference` instead.

Unsure which regime your data is in?  The **experimental**
:ref:`overdamped/underdamped classifier <dynamics-order-classifier>`
reads raw positions and returns an ``"OD"`` / ``"UD"`` /
``"inconclusive"`` verdict, robust to localization noise and coarse
sampling.


Workflow
--------

The API mirrors the overdamped engine; only the physics of the moment
estimators differs.  The basis may now depend on velocity:

.. code-block:: python

   from SFI import UnderdampedLangevinInference
   from SFI.bases import monomials_up_to

   inf = UnderdampedLangevinInference(coll)     # positions-only data
   inf.compute_diffusion_constant()             # constant D (method="model-free") + measurement-noise (Λ) estimate

   # F(x, v): build a basis over the (x, v) phase space
   B = monomials_up_to(order=3, dim=1, rank='vector', include_v=True)
   inf.infer_force_linear(B)                     # preset="model-free" (the default)

   inf.compute_force_error()
   inf.sparsify_force(criterion="PASTIS")
   inf.print_report()

For compositional bases, the velocity primitives are first-class:
``v_components(dim)`` and ``frame(dim, velocity=True)`` — see
:doc:`/bases/user_guide`.

Presets (linear estimators)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The linear force estimator
(:meth:`~SFI.inference.UnderdampedLangevinInference.infer_force_linear`)
is set by a ``preset``:

.. list-table::
   :header-rows: 1
   :widths: 26 50 24

   * - ``preset``
     - Design
     - Use
   * - ``"model-free"`` *(default)*
     - four-frame kinematics at mid-interval; the Itô term built from an
       8-frame per-frame diffusion estimate (no model of
       :math:`\mathbf{D}`); the Gram corrected for the localisation
       noise.  Exact at first order in :math:`\Delta t` for any
       :math:`\mathbf{D}(\mathbf{x},\mathbf{v})`, and in the localisation
       noise
     - any data, including state-dependent noise and noise shared
       between particles
   * - ``"constant-noise"``
     - three-frame kinematics with a constant :math:`\bar D` in the Itô
       term; :math:`\bar D` and :math:`\Lambda` estimated by the preset
       itself, from drift-corrected lag moments.  Exact at first order
       when the noise is one constant matrix per particle
     - constant noise, above all strong localisation noise (much lower
       variance there)
   * - ``"legacy-robust"``
     - ``symmetric`` / ``trapeze`` / ``noisy``: the three-frame design
       (the ``"robust"`` preset of SFI ≤ 2.0), :math:`O(\Delta t)` bias
     - speed, measurement noise present
   * - ``"legacy-clean"``
     - ``symmetric`` / ``trapeze`` / ``WeakNoise`` (the ``"clean"``
       preset of SFI ≤ 2.0), :math:`O(\Delta t)` bias
     - speed, verified noise-free data
   * - ``"legacy-clean-v1.0"``
     - ``early`` / ``rectangle`` / ``MSD``
     - reproduces SFI v1.0
   * - ``"legacy-noisy-v1.0"``
     - ``symmetric`` / ``rectangle`` / ``noisy``
     - reproduces SFI v1.0

**Which preset.**  ``"model-free"`` removes both the :math:`O(\Delta t)`
coefficient bias of the three-frame designs and the bias from
localisation noise, whatever the diffusion: at coarse sampling or under
localisation noise it is typically an order of magnitude more accurate.
Its rows need 8 consecutive frames, and a fit costs 2–3× a three-frame
fit on one particle, more on large interacting systems.  When the noise
is constant and the localisation noise strong, use ``"constant-noise"``:
it estimates :math:`\bar D` and :math:`\Lambda` itself and has far lower
variance there.  The ``"legacy-"`` presets are faster, and they do
better in a few corners under strong localisation noise: forces
nonlinear in the velocity, many missing frames.

The retired names ``"robust"``, ``"clean"`` and ``"auto"`` (the old
default) still work, with a ``FutureWarning``: the first two run their
``"legacy-"`` presets and ``"auto"`` runs ``"model-free"``.

Power users can override any axis of a legacy preset — e.g.
``infer_force_linear(B, preset="legacy-robust", diffusion_method="MSD")``
or ``infer_force_linear(B, preset="legacy-clean", M_mode="anticipated",
G_mode="rectangle")`` — and the explicit value wins while the preset
fills the rest.  The available modes are ``M_mode`` ∈ {``symmetric``,
``early``, ``anticipated``}; ``G_mode`` ∈ {``rectangle``, ``trapeze``,
``shift``, ``doubleshift``}; ``diffusion_method`` ∈ {``noisy``,
``WeakNoise``, ``MSD``}.  The ``"model-free"`` and ``"constant-noise"``
designs are fixed and refuse these overrides.

State-dependent diffusion :math:`\mathbf{D}(\mathbf{x},\mathbf{v})` is
inferred with
:meth:`~SFI.inference.UnderdampedLangevinInference.infer_diffusion_linear`
(rank-2 basis), or with the parametric
:meth:`~SFI.inference.UnderdampedLangevinInference.infer_diffusion`.

The linear diffusion estimators default to the model-free force design's
own 8-frame per-frame diffusion: ``compute_diffusion_constant()`` averages
it and ``infer_diffusion_linear(basis)`` regresses it at the force design's
test point, with the test point's localisation noise removed.  Both are exact
in the localisation noise and at first order in :math:`\Delta t` for a
constant :math:`\mathbf{D}`, free of the drift power that biases the
three-frame stencils, and need no force fit.  After a force fit,
``method="drift-corrected"`` subtracts the fitted force from the differences:
lower bias at coarse sampling and lower variance under localisation noise,
as long as the force fit is reliable.  When it replaces the default constant
it also tests it (difference, standard error, :math:`\chi^2` test, a warning
when significant), and :func:`~SFI.diagnostics.assess` reports the same
check.  The legacy three-frame stencils stay
available by name (``method="noisy"`` / ``"WeakNoise"`` / ``"MSD"``;
``infer_diffusion_linear(basis, M_mode=...)``).

.. note::

   Each inference object supports **one** fit: re-running
   ``infer_force_linear`` on the same instance raises an error.
   Create a fresh :class:`~SFI.inference.UnderdampedLangevinInference` per model.

.. _underdamped-stride:

Frame stride
~~~~~~~~~~~~

At fine sampling under strong localisation noise, the noise dominates the
kinematics: its share of a position second difference grows as
:math:`\Delta t^{-3}`, while the finite-:math:`\Delta t` bias of a coarser
frame grows only as a power of the interval.  An estimate from every
:math:`s`-th frame can then be far more precise than one from every frame.
:meth:`~SFI.inference.UnderdampedLangevinInference.infer_force_linear`
(``preset="model-free"`` and ``"constant-noise"``),
:meth:`~SFI.inference.UnderdampedLangevinInference.infer_diffusion_linear` and
:meth:`~SFI.inference.UnderdampedLangevinInference.compute_diffusion_constant`
take ``stride=<int>``: frames 0, s, 2s, ... are read (masks and extras
follow; the localisation noise is still estimated on every frame).  The
default is ``stride=1``.

.. code-block:: python

   inf.compute_diffusion_constant(stride="auto")   # constant D first: the scan's metric
   inf.infer_force_linear(basis, stride="auto")

``stride="auto"`` (**experimental in 2.1**, opt-in) subsamples the frames and
chooses the stride from the data: it fits strides 1, 2, 4, ... and keeps the
finest one whose predicted error (variance plus the extrapolated
finite-:math:`\Delta t` bias) is as small as the best one's, among the strides
whose estimates agree with the finer ones.  It costs about two to ten stride-1
fits, and on clean data it keeps stride 1.  The scan needs a positive
definite diffusion constant; when the constant itself is dominated by noise,
estimate it first with ``compute_diffusion_constant(stride="auto")``.  A
warning explains any selection above stride 1.  The result is recorded
in the metadata: ``force_stride`` and ``force_stride_scan`` for the force,
``diffusion_constant_stride`` and ``diffusion_constant_stride_scan`` for the
constant, ``diffusion_stride`` and ``diffusion_stride_scan`` for the field
(the stride used, and the scan with the predicted error of each stride).
The entropy production does not yet accept a strided fit.


Velocity-reconstruction pitfalls
--------------------------------

Reconstructing :math:`\mathbf{v}` from positions is what makes
underdamped inference harder than overdamped, and it concentrates the
failure modes:

**Measurement noise is amplified twice.**  A localization error of
covariance :math:`\Lambda` adds variance
:math:`\sim 2\Lambda/\Delta t^2` to secant velocities and even
more to finite-difference accelerations.  At video rates this easily
dominates: noise that is invisible in the trajectory plot can wreck a
naive velocity histogram.  The ULI moment estimators are constructed
to cancel the leading noise-induced biases, and the diagnostics
(below) tell you when that correction is no longer enough — at which
point switch to the parametric estimator, which models
:math:`\Lambda` explicitly (see
:doc:`/inference/noise_and_sampling`).

**Coarse sampling aliases oscillations.**  You need several frames per
oscillation/relaxation period for the secant velocity to track the
true one; below that the dynamics alias and no estimator can recover
the force.  If :math:`\Delta t` is marginal (but above the aliasing
threshold), the parametric estimator's RK4 flow step extends the
usable range compared to the linear estimators.

**Masked frames cost wide stencils.**  The default ``"model-free"``
design reads four consecutive frames for its force terms and eight for
its per-frame diffusion (the Itô and smoothing terms, and the default
diffusion estimators); the legacy presets read three.  A masked frame
invalidates every row whose stencil covers it.  Each term is averaged
over the rows that observe its own frames, which stays unbiased when
frames are missing independently of the motion.  The trajectory layer
handles this bookkeeping automatically, but heavily gapped tracks lose
proportionally more rows in underdamped than in overdamped inference.


Parametric underdamped inference
--------------------------------

The parametric estimators work in the underdamped regime with the same
call signature, including multi-particle interacting systems (see
:ref:`choosing-an-estimator`):

.. code-block:: python

   inf = UnderdampedLangevinInference(coll)
   inf.infer_force(B_xv)          # Basis or PSF over (x, v); profiles (D, Λ)
   inf.infer_diffusion(B_D)       # optional: D(x, v)

Reach for it when measurement noise is significant, sampling is
coarse, or the model is nonlinear in its parameters — the same regime
table as for overdamped data applies.


Underdamped diagnostics
-----------------------

:func:`SFI.diagnostics.assess` works unchanged on a ULI fit.  Under
the hood the residual is the symmetric finite-difference acceleration
minus the fitted force, whitened by the proper :math:`\tfrac23\,(2\bar
D)/\Delta t` variance, with every second index kept so the pooled
innovations are serially independent — see :doc:`/diagnostics` for the
construction and the interpretation guide.  The flags mean the same
thing as in the overdamped case: autocorrelation → missing dynamics;
variance mismatch → wrong diffusion or unmodelled noise; MSE
inconsistency → a bias floor (usually measurement noise).


Worked examples
---------------

- :doc:`/gallery/van_der_pol_demo` — 1D Van der Pol oscillator from
  position-only data; nonlinear velocity-dependent force.
- :doc:`/gallery/velocity_dependent_noise_demo` — velocity-dependent
  noise amplitude :math:`D(v)` recovered jointly with the force.
- :doc:`/gallery/advanced/flocking_3d_demo` — 3D underdamped flocking:
  multi-particle parametric inference with trap, cohesion, and
  velocity-alignment forces.


.. seealso::

   - :ref:`dynamics-order-classifier` — the experimental
     overdamped/underdamped detector.
   - :ref:`choosing-an-estimator` — linear vs. parametric regime table.
   - :doc:`/inference/noise_and_sampling` — measurement noise and
     coarse sampling, where the parametric estimators take over.
   - :doc:`/physics_reference` — SDE conventions and estimator
     definitions.
   - :doc:`/inference/stochastic_thermodynamics` — time-reversal parity
     (:math:`x` even, :math:`v` odd), the
     :meth:`~SFI.inference.UnderdampedLangevinInference.time_reversal_split`
     decomposition, and entropy production from positions only
     (:meth:`~SFI.inference.UnderdampedLangevinInference.compute_entropy_production`).
