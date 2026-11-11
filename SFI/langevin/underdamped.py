# underdamped.py
"""
Underdamped Langevin simulator (velocity-Verlet-like, generic F(x,v) and D(x[,v])).

This mirrors :mod:`overdamped` as closely as possible, but simulates the
phase-space SDE

    dx = v dt
    dv = F(x, v) dt + sqrt(2 D(x, v)) dW

where diffusion acts on *velocity* increments. The returned
:class:`~SFI.trajectory.collection.TrajectoryCollection` stores **positions
only** by design.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
from jax import lax, random

from SFI.statefunc import PSF, SF
from SFI.utils.maths import as_default_float

from .base import Array, DiffusionKind, LangevinBase


@dataclass
class UnderdampedProcess(LangevinBase):
    """Underdamped Langevin simulator.

    Parameters
    ----------
    F : PSF | SF
        Force model with `rank=vector`, `needs_v=True`, and `pdepth∈{0,1}`.
        If a PSF is provided, bind parameters via :meth:`set_params` prior to
        simulation.
    D : float | Array | PSF | SF
        Diffusion model acting on velocities: scalar σ (interpreted as σ·I),
        constant (d×d) matrix, or a PSF/SF with `rank=matrix`.
        If provided as PSF/SF, it may depend on (x) or (x, v), controlled by
        its `needs_v` flag.

    Notes
    -----
    This class does **not** insert particle axes; it follows the `pdepth`
    convention of the statefunc objects, similarly to :class:`OverdampedProcess`.
    """

    # Whether the (state-dependent) diffusion SF requires v.
    _D_needs_v: bool = False
    # Bound diffusion callable (only used for eager structural-extras preparation).
    _D_sf: Optional[SF] = None

    # ------------------------------- API --------------------------------
    def initialize(self, x0: Array, v0: Optional[Array] = None) -> None:
        """Initialize the process state.

        Parameters
        ----------
        x0 : Array
            Initial position. Must satisfy:
              - If `F.pdepth == 0`: shape (d,), or (B, d) for B independent
                replicas of the same process (output ``(T, B, d)``)
              - If `F.pdepth == 1`: shape (P, d)
        v0 : Array, optional
            Initial velocity. Must have the same shape as `x0`. Defaults to 0.
        """
        self._normalize_basis_to_psf()
        self._assert_force_contract(self.F)

        # Canonicalize dtype (single normalization point; see
        # OverdampedProcess.initialize for rationale).
        x0 = as_default_float(x0)
        v0 = as_default_float(v0)

        # Deduce (P, d) from x0
        if x0.ndim == 1:
            d = int(x0.shape[0])
            P = None
        elif x0.ndim == 2:
            P = int(x0.shape[0])
            d = int(x0.shape[1])
        else:
            raise ValueError("x0 must have shape (d,), (P, d) or (B, d).")

        f_pdepth = getattr(self.F, "pdepth", None)
        if f_pdepth not in (0, 1):
            raise ValueError("F.pdepth must be 0 or 1 for underdamped simulations.")
        if f_pdepth == 0 and P == 1:
            # A single replica is a plain single-particle run (see
            # OverdampedProcess.initialize); keep the (T, d) output shape.
            x0 = x0[0]
            P = None
            if v0 is not None and v0.ndim == 2 and v0.shape[0] == 1:
                v0 = v0[0]
        # pdepth=0 with P > 1: B independent replicas, integrated in one batch.
        if f_pdepth == 1 and x0.ndim != 2:
            raise ValueError("F expects a particle axis (pdepth=1): x0 must be (P, d).")

        if v0 is None:
            v0 = jnp.zeros_like(x0)
        if v0.shape != x0.shape:
            raise ValueError(f"v0.shape must match x0.shape; got v0={v0.shape}, x0={x0.shape}.")

        # Bind models
        self._F_sf = self._bind_force()
        if isinstance(self.D, (PSF, SF)):
            if isinstance(self.D, SF):
                self._D_sf = self.D
            else:
                if self.theta_D is None:
                    raise ValueError("Diffusion PSF not bound: call set_params(theta_D=...).")
                self._D_sf = self.D.bind(self.theta_D)  # type: ignore[attr-defined]
            self._D_needs_v = bool(getattr(self.D, "needs_v", False))
        else:
            self._D_sf = None
            self._D_needs_v = False

        # Prepare structural extras once for all bound expressions.
        # (The base helper caches preparation globally; pass the full list here.)
        self._invalidate_prepared_extras()
        exprs = [self._F_sf] + ([self._D_sf] if self._D_sf is not None else [])
        extras = self._prepare_model_extras(x_probe=x0, v_probe=v0, exprs=exprs)

        # Validate force output shape
        f_out = self._F_sf(x0, v=v0, extras=extras)
        if f_out.shape != x0.shape:
            raise ValueError(f"Force output shape {f_out.shape} does not match input shape {x0.shape}.")

        # Diffusion (constant vs state-dependent)
        self._check_diffusion_contract(self.D, d=d, f_pdepth=int(f_pdepth))
        self._setup_diffusion(d=d, with_v=self._D_needs_v)

        from SFI.langevin.noise import NoiseModel

        if isinstance(self.D, NoiseModel) and f_pdepth == 0 and P is not None:
            # Replica batches need a noise model that follows the state shape
            # (grid-based models draw a fixed (n_sites, d) field).
            probe = self.D.sample(random.PRNGKey(0), x0, self._model_extras() or {})
            if tuple(probe.shape) != tuple(x0.shape):
                raise ValueError(
                    f"Replica batch x0 of shape {tuple(x0.shape)} needs a NoiseModel whose "
                    f"sample() follows the state shape; got {tuple(probe.shape)}."
                )

        # Persist runtime state/metadata basics
        self._x = x0
        self._v = v0
        self._run_cache.clear()  # compiled runs captured the previous binding
        num_particles = int(P) if P is not None else 1
        self.metadata.clear()
        self.metadata.update(
            dict(
                kind="underdamped",
                dimension=d,
                pdepth=int(f_pdepth),
                num_particles=num_particles,
                x0=x0,
                v0=v0,
            )
        )

    def simulate(
        self,
        dt: float,
        Nsteps: int,
        key: Array,
        *,
        oversampling: int = 4,
        prerun: int = 0,
        jit_compile: bool = True,
        compute_observables: bool = False,
    ):
        r"""Run the integrator and return a :class:`TrajectoryCollection` of positions.

        Parameters
        ----------
        dt
            Time step between recorded frames.
        Nsteps
            Number of recorded time steps.
        key
            PRNG key for the simulation.
        oversampling
            Number of velocity-Verlet substeps between recorded frames.
            The effective substep size is ``dt / oversampling``.  The noise
            of a substep has the exact free-particle covariance (see the
            integrator below), so the recorded increments carry no
            integrator noise artefact; ``oversampling`` controls the
            discretization error of the drift only.  The default of 4 is a
            safe minimum for typical use; increase it when ``dt`` is large or
            the process varies rapidly.
        prerun
            Number of recorded steps to discard as burn-in.
        jit_compile
            If True, compile the whole run once and cache it on the process.
            Array-valued extras are traced arguments, so replacing one with a
            same-shaped array (e.g. a rebuilt, padded neighbour list) reuses
            the compiled run instead of recompiling.
        compute_observables
            If True, accumulate the information and entropy-production
            observables along the run using the **true internal velocities**
            (which live in the integrator carry even though they are not
            recorded), and store them in the dataset metadata under the
            ``"observables"`` key.  Costs three extra force evaluations per
            substep.

        .. physics:: Information functional & entropy production (underdamped)
           :label: info-entropy-underdamped
           :category: Observable

           With :math:`F^{\pm}(x,v) = \tfrac12[F(x,v) \pm F(x,-v)]` the
           time-reversal even/odd parts of the acceleration field
           (:math:`x` even, :math:`v` odd),

           .. math::

              I \approx \tfrac{1}{4}\sum_t
                \mathrm{d}v_t^\top\, D^{-1}\, F(x_t, v_t)

           .. math::

              S \approx \sum_t
                \bigl[\mathrm{d}v_t - \bar F^{+}_t\,\mathrm{d}t\bigr]^\top
                D^{-1}\, \bar F^{-}_t ,
              \qquad
              \bar F^{\pm}_t = \tfrac12\bigl[F^{\pm}(x_t,v_t)
                + F^{\pm}(x_{t+1},v_{t+1})\bigr]

           :math:`S` is the Stratonovich log path-probability ratio
           (trajectory vs its time reverse): the entropy produced along the
           run, in units of :math:`k_B`.  The trapezoid (Stratonovich)
           evaluation of :math:`\bar F^{\pm}` is essential: it realises the
           exact cancellation
           :math:`\langle F^-\!\cdot D^{-1} F^-\rangle
           + \langle \nabla_v\!\cdot F^-\rangle = 0` at equilibrium.

        Returns
        -------
        TrajectoryCollection
            A collection with a single dataset containing the positions only
            (velocities are not stored by design).  The underlying dataset has:

            - ``X`` of shape ``(Nsteps, d)`` or ``(Nsteps, P, d)``,
            - metadata combining model info (kind, dimension, pdepth, etc.)
              and run info (dt, Nsteps, oversampling, prerun).
        """
        if self._F_sf is None:
            raise RuntimeError("Call initialize(x0, v0=...) before simulate().")

        # Split extras into static values and per-frame schedules.
        static_extras, schedules, eg_out, el_out = self._materialize_step_extras(dt=dt, Nsteps=Nsteps)

        # Carry is (x, v) — plus (I, S) accumulators when observables are on —
        # but we record positions only.
        if compute_observables:
            zero = jnp.zeros((), dtype=self._x.dtype)
            initial_state = (self._x, self._v, zero, zero)

            def _reset_observables(st):
                z = jnp.zeros((), dtype=st[2].dtype)
                return (st[0], st[1], z, z)

        else:
            initial_state = (self._x, self._v)
            _reset_observables = None

        scan_kw = dict(
            dt=dt, Nsteps=Nsteps, oversampling=oversampling, prerun=prerun, reset_state_fn=_reset_observables
        )
        if jit_compile:
            # One cached executable per configuration: array extras (e.g. a
            # rebuilt neighbour list) are traced arguments, not constants.
            def make_run(ex):
                step = self._make_step(ex, compute_observables=compute_observables)
                return lambda st0, k, sched: self._scan_positions(
                    st0, step_fn=step, key=k, schedules=sched or None, **scan_kw
                )[:2]

            tag = ("underdamped", bool(compute_observables), float(dt), int(Nsteps), int(oversampling), int(prerun))
            traj_x, final_state = self._compiled_run(tag, make_run, static_extras, initial_state, key, schedules)
            info = self._scan_info(Nsteps, oversampling, prerun)
        else:
            step = self._make_step(static_extras, compute_observables=compute_observables)
            traj_x, final_state, info = self._scan_positions(
                initial_state, step_fn=step, key=key, schedules=schedules or None, **scan_kw
            )

        self._x, self._v = final_state[0], final_state[1]

        run_meta: Dict[str, Any] = dict(self.metadata)
        run_meta.update(dict(dt=float(dt), **info))
        if schedules:
            run_meta["time_dependent_extras"] = sorted(schedules)
        if compute_observables:
            run_meta["observables"] = {
                "information": float(final_state[2]),
                "entropy": float(final_state[3]),
            }

        return self._traj_to_collection(
            traj_x, dt=dt, meta=run_meta, extras_global_out=eg_out, extras_local_out=el_out
        )

    # ----------------------------- Internals -----------------------------
    def _make_step(self, extras=None, *, compute_observables: bool = False):
        r"""Create the substep function (kick–drift–kick, velocity-Verlet-like).

        .. physics:: Velocity-Verlet integrator (underdamped)
           :label: velocity-verlet-underdamped
           :category: Simulation

           Stochastic splitting (kick–drift–kick) whose two half-kicks share
           one Gaussian (:math:`\xi_a, \xi_b` independent standard normals,
           both noise amplitudes taken at the substep start):

           .. math::

              v_{1/2} &= v + \tfrac{1}{2}\mathrm{d}t\, F(x,v)
                + \sqrt{\mathrm{d}t/2}\; B(x,v)\,\epsilon_1 \\
              x' &= x + \mathrm{d}t\, v_{1/2} \\
              \tilde v &= v_{1/2} + \sqrt{\mathrm{d}t/2}\; B(x,v)\,\epsilon_2 ,
              \qquad v' = \tilde v + \tfrac{1}{2}\mathrm{d}t\, F(x', \tilde v),
              \qquad \epsilon_{1,2} = \frac{\xi_a}{\sqrt 2} \pm \frac{\xi_b}{\sqrt 6}

           For frozen drift :math:`(\mathrm{d}x, \mathrm{d}v)` has the exact
           free-particle covariance
           :math:`2D\,[[\mathrm{d}t^3/3, \mathrm{d}t^2/2], [\mathrm{d}t^2/2, \mathrm{d}t]]`,
           and a velocity-dependent force acts on both noise halves.
           Preserves the symplectic structure of the deterministic part.
        """
        F = self._F_sf
        if extras is None:
            extras = self._model_extras()
        static_extras = extras
        kind = self._D_kind
        Bc = self._B_const
        Bf = self._B_fn
        D_needs_v = self._D_needs_v

        if F is None:
            raise RuntimeError("Force not bound. Did you call initialize() after set_params()?")

        def _eval_B(x: Array, v: Array, ex) -> Array:
            if kind is DiffusionKind.STATE_FUNC:
                if Bf is None:
                    raise RuntimeError("State-dependent diffusion not initialized.")
                return Bf(x, v, extras=ex) if D_needs_v else Bf(x, extras=ex)
            if Bc is None:
                raise RuntimeError("Constant diffusion not initialized.")
            return Bc

        def _apply(B: Array, xi: Array) -> Array:
            # Be permissive: if B happens to be (d,d), treat it as constant.
            return self._apply_B(B, xi, state_dependent=(B.ndim > 2))

        noise_model = self._noise_model

        def _kick(k: Array, x: Array, v: Array, ex) -> Array:
            """Noise of one half-kick, ``sqrt(2 D) xi`` (a NoiseModel's sample has the same scaling)."""
            if kind is DiffusionKind.NOISE_MODEL:
                assert noise_model is not None
                return noise_model.sample(k, x, ex)
            return _apply(_eval_B(x, v, ex), self._noise(k, v))

        def _advance(x, v, ddt: float, key: Array, ex):
            k1, k2 = random.split(key)

            # Two draws at the substep start (Itô), recombined so that the
            # half-kicks share one Gaussian: (dx, dv) gets the exact
            # free-particle covariance (position variance (2/3) D ddt^3).
            n_a = _kick(k1, x, v, ex)
            n_b = _kick(k2, x, v, ex)
            e1 = n_a / jnp.sqrt(2.0) + n_b / jnp.sqrt(6.0)
            e2 = n_a / jnp.sqrt(2.0) - n_b / jnp.sqrt(6.0)

            # --- First half-kick
            a0 = F(x, v=v, extras=ex)
            v_half = v + 0.5 * ddt * a0 + jnp.sqrt(ddt / 2.0) * e1

            # --- Drift
            x_new = x + ddt * v_half

            # --- Second half-kick: its noise enters before the force is
            # evaluated, so a velocity-dependent force acts on the whole
            # substep's noise (else the velocity variance is off by O(gamma ddt)).
            v_mid = v_half + jnp.sqrt(ddt / 2.0) * e2
            v_new = v_mid + 0.5 * ddt * F(x_new, v=v_mid, extras=ex)

            return x_new, v_new, a0

        def _Dinv_at(x, v, ex) -> Array:
            # D = ½ B Bᵀ (B = sqrt(2D)); pinv tolerates singular D.
            if kind is DiffusionKind.NOISE_MODEL:
                assert noise_model is not None
                return jnp.linalg.pinv(noise_model.effective_D_per_site(ex))
            B = _eval_B(x, v, ex)
            if B.ndim > 2:
                return jnp.linalg.pinv(0.5 * jnp.einsum("...mk,...nk->...mn", B, B))
            return jnp.linalg.pinv(0.5 * B @ B.T)

        def _contract(a: Array, Dinv: Array, b: Array) -> Array:
            # aᵀ · D⁻¹ · b summed over components and (if present) particles.
            if Dinv.ndim > 2:
                return jnp.einsum("...m,...mn,...n->", a, Dinv, b)
            return jnp.einsum("...m,mn,...n->", a, Dinv, b)

        if not compute_observables:

            def step(state, ddt: float, key: Array, sched=None):
                x, v = state
                # Both half-kicks use the frame's scheduled value (zeroth-order
                # hold: the protocol is piecewise constant by definition).
                ex = static_extras if sched is None else {**(static_extras or {}), **sched}
                x_new, v_new, _ = _advance(x, v, ddt, key, ex)
                return (x_new, v_new)

            return step

        def step_obs(state, ddt: float, key: Array, sched=None):
            x, v, acc_I, acc_S = state
            ex = static_extras if sched is None else {**(static_extras or {}), **sched}
            x_new, v_new, a0 = _advance(x, v, ddt, key, ex)

            # Time-reversal parity split of the true acceleration field,
            # trapezoid (Stratonovich) evaluation over the substep — essential
            # for the equilibrium cancellation (see the physics block above).
            F_flip0 = F(x, v=-v, extras=ex)
            F_new = F(x_new, v=v_new, extras=ex)
            F_flip1 = F(x_new, v=-v_new, extras=ex)
            F_even_avg = 0.25 * (a0 + F_flip0 + F_new + F_flip1)
            F_odd_avg = 0.25 * (a0 - F_flip0 + F_new - F_flip1)

            dv = v_new - v
            x_mid = 0.5 * (x + x_new)
            v_mid = 0.5 * (v + v_new)
            Dinv = _Dinv_at(x_mid, v_mid, ex)

            acc_S = acc_S + _contract(dv - F_even_avg * ddt, Dinv, F_odd_avg)
            acc_I = acc_I + 0.25 * _contract(dv, Dinv, a0)

            return (x_new, v_new, acc_I, acc_S)

        return step_obs

    @staticmethod
    def _scan_positions(
        initial_state,
        *,
        step_fn,
        dt: float,
        Nsteps: int,
        oversampling: int,
        prerun: int,
        key: Array,
        schedules=None,
        reset_state_fn=None,
    ):
        """Scan loop that records positions only (carry contains (x,v)).

        ``schedules`` follows the same per-frame contract as
        :meth:`LangevinBase._scan`.  ``reset_state_fn`` (optional) is applied
        to the carry state once after the pre-run — used to zero observable
        accumulators so they cover the recorded window only.
        """
        if oversampling < 1:
            raise ValueError("oversampling must be >= 1")

        ddt = dt / float(oversampling)
        scheduled = bool(schedules)

        if scheduled:
            sched0 = {k: v[0] for k, v in schedules.items()}

            def one_substep_at(sched):
                def one_substep(carry, _):
                    st, k = carry
                    k, sub = random.split(k)
                    st = step_fn(st, ddt, sub, sched)
                    return (st, k), None

                return one_substep

            def one_recorded_step(carry, sched_t):
                st, k = carry
                (st, k), _ = lax.scan(one_substep_at(sched_t), (st, k), None, length=oversampling)
                return (st, k), st[0]

            if prerun > 0:
                (state, key), _ = lax.scan(
                    lambda c, _: one_recorded_step(c, sched0), (initial_state, key), None, length=prerun
                )
                if reset_state_fn is not None:
                    state = reset_state_fn(state)
            else:
                state = initial_state

            if Nsteps > 0:
                xs = LangevinBase._shift_schedules(schedules)
                (state, key), traj_x = lax.scan(one_recorded_step, (state, key), xs, length=Nsteps)
            else:
                x_example = initial_state[0]
                traj_x = jax.tree_util.tree_map(lambda a: a[None, ...][:0], x_example)

        else:

            def one_substep(carry, _):
                st, k = carry
                k, sub = random.split(k)
                st = step_fn(st, ddt, sub)
                return (st, k), None

            def one_recorded_step_plain(carry, _):
                st, k = carry
                (st, k), _ = lax.scan(one_substep, (st, k), None, length=oversampling)
                # record positions only
                return (st, k), st[0]

            if prerun > 0:
                (state, key), _ = lax.scan(one_recorded_step_plain, (initial_state, key), None, length=prerun)
                if reset_state_fn is not None:
                    state = reset_state_fn(state)
            else:
                state = initial_state

            if Nsteps > 0:
                (state, key), traj_x = lax.scan(one_recorded_step_plain, (state, key), None, length=Nsteps)
            else:
                x_example = initial_state[0]
                traj_x = jax.tree_util.tree_map(lambda a: a[None, ...][:0], x_example)

        return traj_x, state, LangevinBase._scan_info(Nsteps, oversampling, prerun)

    # --------------------------- Validations -----------------------------
    @staticmethod
    def _assert_force_contract(F: PSF | SF) -> None:
        """Validate force has the right rank/dim flags for underdamped use."""
        needs_v = getattr(F, "needs_v", False)
        if not needs_v:
            raise ValueError("Underdamped force must require velocity (needs_v=True).")
        rank = getattr(F, "rank", None)
        if rank != 1:
            raise ValueError("Force must have rank=vector.")
        dim = getattr(F, "dim", None)
        if dim is None or not isinstance(dim, int):
            raise ValueError("Force must declare an integer `dim` attribute.")
        pdepth = getattr(F, "pdepth", None)
        if pdepth not in (0, 1):
            raise ValueError("Force `pdepth` must be 0 or 1 for underdamped simulations.")

    @staticmethod
    def _check_diffusion_contract(D, *, d: int, f_pdepth: int) -> None:
        """Validate diffusion against the force contract, allowing benign broadcast."""
        from SFI.langevin.noise import NoiseModel

        if isinstance(D, NoiseModel):
            if D.dim != d:
                raise ValueError(f"NoiseModel n_fields={D.dim} must match force dim={d}.")
            return
        if isinstance(D, (int, float)):
            return
        if isinstance(D, jnp.ndarray) and D.ndim == 2:
            if D.shape != (d, d):
                raise ValueError(f"Constant diffusion must be shape (d,d)={(d, d)}, got {D.shape}.")
            return

        if not isinstance(D, (PSF, SF)):
            raise TypeError("Diffusion must be a float, (d×d) array, PSF/SF, or NoiseModel.")

        rank = getattr(D, "rank", None)
        if rank != 2:
            raise ValueError("Diffusion PSF/SF must have rank=matrix.")
        dim = getattr(D, "dim", None)
        if dim != d:
            raise ValueError(f"Diffusion dim={dim} must match force dim={d}.")
        d_pdepth = getattr(D, "pdepth", None)
        if d_pdepth not in (0, 1):
            raise ValueError("Diffusion `pdepth` must be 0 or 1.")
        if not (d_pdepth == f_pdepth or d_pdepth == 0):
            raise ValueError(
                f"Incompatible pdepth: force pdepth={f_pdepth}, diffusion pdepth={d_pdepth}. "
                "Only equal depths or diffusion depth=0 (broadcast) are allowed."
            )
