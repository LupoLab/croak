"""L-BFGS retrieval with **automatic-differentiation** gradients (``lbfgs-ad``).

The most feature-complete solver in the package. It shares the NLopt ``LD_LBFGS``
optimiser and the amplitude/phase parameterisation with :class:`croak.lbfgs.LBFGS`, but
takes its gradient from :external+jax:func:`jax.value_and_grad` of the JAX forward model
and error metric (:mod:`croak.forward_jax`, :mod:`croak.metrics_jax`) rather than from
the hand-derived adjoint (:meth:`croak.forward.ForwardModel.adjoint_single` +
:meth:`croak.pulses.Pulse.ew_vjp`).

Differentiating the model automatically is what makes the extras possible, and
they are only available here and on the other autodiff solvers:

* ``smearing`` — the geometric time-smearing kernel (:mod:`croak.smearing`),
* ``fit_thickness`` / ``fit_tau0`` / ``fit_smearing`` — extra fitted scalars
  alongside the field,
* ``phase_basis="bspline"`` — the low-dimensional spline phase basis,
* ``reg_time`` / ``time_window`` — the temporal energy penalty.

Everything the plain ``lbfgs`` supports (phase-only, ``R_omega`` adaptive scaling,
amplitude/phase/spectral regularisation, thin or dispersive propagation) works
here too, so the two can also be run head-to-head on the same trace. The
gradients themselves are compared directly in ``tests/test_ad_vs_analytic.py``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import nlopt
import numpy as np
from numpy.typing import NDArray

from . import metrics_jax as mj
from ._jax_pulse import (
    ExtraParamSpec,
    augment,
    build_parameterisation,
    time_window_mask,
)
from .delay_blocks import blocked_value_and_grad, resolve_threads
from .delay_origin import DELAY_ORIGINS, recentring
from .focal import FocalMixture
from .forward_jax import make_param_trace_fn
from .result import RetrievalResult
from .smearing import SmearingKernel
from .solver import (
    Retriever,
    assemble_result,
    guard_nonfinite,
    resolve_reg,
    spectral_target_amplitude,
    split_smear_value,
    warn_nlopt_salvage,
)

__all__ = ["LBFGSAD"]

Complex = NDArray[np.complex128]


class LBFGSAD(Retriever):
    r"""NLopt L-BFGS solver with JAX automatic-differentiation gradients.

    The forward model and FROG error are evaluated with the JAX twins
    (:mod:`croak.forward_jax`, :mod:`croak.metrics_jax`) and the gradient comes from
    :external+jax:func:`jax.value_and_grad`. That makes this the most capable solver in
    the package: geometric smearing, the fitted extras (``fit_thickness``, ``fit_tau0``,
    ``fit_smearing``), the B-spline phase basis and the temporal penalty are all
    reachable here and not from the analytic-gradient solvers.

    The optimiser, parameterisation and objective otherwise match
    :class:`croak.lbfgs.LBFGS`, so the two solvers can be compared directly on
    the same trace.

    Parameters
    ----------
    maxiters : int, optional
        Maximum number of objective evaluations (default ``300``).
    material, thickness, npoints, omega0, quadrature
        Dispersive-slab parameters, identical to :class:`croak.lbfgs.LBFGS`;
        ``material=None`` (default) is a thin medium. See
        :class:`croak.forward.ForwardModel`.
    smearing : SmearingKernel or None, optional
        Geometric time-smearing kernel of a non-collinear BOXCARS geometry
        (default ``None`` = off). PG (TG) and SD only. See :mod:`croak.smearing`
        and :doc:`/howto/geometric_smearing`.
    focal : FocalMixture or None, optional
        Chromatic focal mixture (:mod:`croak.focal`) in place of ``smearing``:
        the focal average is carried explicitly, each node applying its own
        wavelength-dependent amplitude filter, where the reduced kernel
        evaluates a single :math:`|A|^6` weight at the carrier. Mutually
        exclusive with ``smearing``, and incompatible with ``fit_smearing``
        (an explicit mixture has no kernel width to scale).

        Worth its cost for a broadband pulse. The reduced kernel's widths scale
        as :math:`\sigma\propto\lambda`, so freezing them at the carrier is a
        -16 %/+24 % spread of width across a 1 fs deep-UV band; in our earlier
        instrument scans that cost a mean 12 % of retrieved duration there,
        against 3.5 % at 2 fs. The mixture needs one field build per focal node
        rather than per Gauss-Hermite node, so it is one to two orders of
        magnitude slower; check quadrature convergence for the chosen pulse and
        geometry.
    depth_weight : array_like or None, optional
        Optional longitudinal weighting for crossing beams -- focal-spot evolution,
        beamlet walk-through and Gouy phase -- as a smooth per-depth factor on the
        generated signal; needed only when the slab is not much thinner than the beams'
        Rayleigh range. See :func:`croak.forward_jax.make_param_trace_fn`.
    depth_transverse : bool, optional
        Model the transverse decoherence of the depth integral (default
        ``False``): each depth node's signal carries its own transverse phase
        :math:`[k_z(\omega,k_\perp)-k_z(\omega,0)](L-z_q)` at the collection
        aperture's wavevectors before the coherent depth sum. Parameter-free.
        Requires ``focal`` with a ``collection`` and a dispersive slab. See
        :func:`croak.forward_jax.make_param_trace_fn` and
        :doc:`/howto/collection_aperture`.
    phase_only : bool, optional
        Retrieve only the spectral phase, holding the guess amplitude fixed.
    phase_basis : {"pointwise", "bspline"}, optional
        Phase parameterisation. ``"pointwise"`` (default) optimises one phase
        value per frequency bin. ``"bspline"`` optimises the ``n_nodes`` control
        points of a cubic B-spline over the spectral support, a strong
        low-dimensional regulariser that implies phase-only retrieval (the
        amplitude is held at the guess). See
        :func:`croak._jax_pulse.make_spline_phase_basis`.
    n_nodes : int, optional
        Number of B-spline control points when ``phase_basis="bspline"``
        (default ``20``); ignored otherwise.
    R_omega : bool, optional
        Use per-frequency adaptive scaling factors instead of a single scalar.
    reg_amp : float or None, optional
        Amplitude second-difference smoothness weight. ``None`` (default)
        resolves to the package default weight ``0.03``
        (:data:`croak.solver.REG_DEFAULTS`); pass ``0`` to disable.
    reg_phase : float, optional
        Phase second-difference smoothness weight (default ``0``).
        See :doc:`/howto/regularisation`.
    reg_spectrum : float or None, optional
        Weight of the spectral-match penalty pulling the retrieved spectral
        amplitude towards ``spectrum_target`` (full mode only). ``None``
        (default) resolves to the default ``0.01`` and is inert without a
        ``spectrum_target``; pass ``0`` to disable.
    spectrum_target : array_like or None, optional
        Measured spectral **intensity** on the retrieval grid (centred order,
        e.g. ``TraceData.Iomega``) used by ``reg_spectrum``; ``None`` disables it.
    reg_time : float, optional
        Weight of a **temporal** penalty on the fraction of pulse energy falling
        outside ``time_window`` (``0`` = off). Suppresses spurious satellite
        pulses and pedestals far from the main feature. Not available in
        :class:`croak.lbfgs.LBFGS`.
    time_window : tuple of float or None, optional
        ``(t_lo, t_hi)`` in seconds bounding the region kept free of penalty for
        ``reg_time``. ``None`` (default) uses ``(delays.min(), delays.max())``.
        The window edges are Planck-tapered. See
        :func:`croak._jax_pulse.time_window_mask`.
    reltol, abstol : float, optional
        NLopt relative / absolute function tolerances (defaults ``1e-4`` /
        ``1e-8``).
    tau0 : float, optional
        Starting delay-zero offset :math:`\tau_0` in seconds (default ``0``) —
        the centre ``fit_tau0`` optimises around, e.g. the previous fit's value
        when warm-starting. Held at this value when ``fit_tau0`` is off.
    smear_scale : float, optional
        Starting multiplier on the smearing-kernel widths (default ``1.0`` = the
        kernel as supplied) — the centre ``fit_smearing`` optimises around. Held
        at this value when ``fit_smearing`` is off.
    fit_thickness : bool, optional
        Also fit the dispersive-slab **thickness** as an extra parameter
        (default ``False``). Requires a dispersive slab (``material`` set,
        ``thickness > 0``) — only meaningful for PG/SD, where the depth-resolved
        interaction makes the trace depend on thickness beyond a pure input
        spectral phase. The prior ``thickness`` is the starting value. See
        :doc:`/howto/fitting_thickness_tau0`.
    fit_tau0 : bool, optional
        Also fit a **delay-zero offset** :math:`\tau_0` (default ``False``),
        correcting a mis-set experimental time zero. Works for every
        interaction; enters the forward model as ``exp(iω(τ − τ₀))``.
    fit_smearing : bool, optional
        Also fit the geometric-smearing **strength** as an extra parameter
        (default ``False``): a dimensionless multiplier on both kernel widths,
        equivalently the mask ratio ``d/D``. Requires ``smearing``. Do not enable
        it together with ``fit_thickness`` — the smearing width is a nuisance
        parameter that can absorb dispersion-model error. See
        :doc:`/howto/geometric_smearing`.
    fit_smearing_split : bool, optional
        Fit the gate-shape (``p``) and delay (``delta``) kernel widths as two
        independent multipliers instead of one joint one (default ``False``) —
        a diagnostic for which channel deviates from the geometric prediction.
        Requires ``fit_smearing``; the fitted values land in ``smear_scale``
        (p) and ``smear_scale_delta`` (delta) on the result.
    smear_scale_delta : float, optional
        Starting delay-channel multiplier for a split fit (default ``1.0``);
        used only when ``fit_smearing_split`` is set.
    polish : bool, optional
        Two-phase polish (default ``False``): first retrieve the pulse with the
        extra parameters held fixed, then free them for a joint final phase.
        Only meaningful when ``fit_thickness`` or ``fit_tau0`` is set.
    delay_origin : {"coincidence", "marginal_peak"}, optional
        Where the model's delay zero sits. ``"coincidence"`` (default): gate--probe
        coincidence, the forward model's native convention. ``"marginal_peak"``:
        every model trace is re-centred on its own delay-marginal peak by the same
        sub-sample rule the preprocessing applies to the data, so the two sides
        share one convention with no free parameter (:mod:`croak.delay_origin`).
        Use it when the data were centred by their marginal peak, as for
        coherently collected single-cycle traces, where the marginal peak sits
        tens of attoseconds from coincidence and a fixed origin cost ~10 % of
        duration in our earlier instrument scans; unlike ``fit_tau0`` it stays
        put on chirped pulses. Requires uniform delays; the row-gain weighting
        of the centring is differentiated through.
    tau0_bound : float, optional
        Box bound on the fitted delay offset, ``|tau0| <= tau0_bound`` (s); ``0``
        (default) leaves it unbounded. Only meaningful with ``fit_tau0``.
    threads : int or None, optional
        Number of threads over which one evaluation of the objective and its
        gradient is split, each taking a block of the delays
        (:mod:`croak.delay_blocks`). ``None`` (default) chooses: every logical
        core for a large full model (``focal``; see
        :data:`croak.delay_blocks.AUTO_MIN_ELEMENTS`) on a CPU, where JAX alone
        keeps about two cores busy, and ``1`` otherwise. ``1`` is the single
        compiled program, which is what a GPU wants. The objective and its
        gradient are the same up to rounding, so the iterates of two settings
        can differ in their last digits. Not available with ``smearing``, whose
        kernel couples the delays. Use ``1`` when several retrievals share the
        machine.
    targeterr : float, optional
        Stop early when the FROG error drops below this value. Two
        robustness guards apply during optimisation: a non-finite objective or
        gradient is replaced by a large finite penalty so the line search
        backtracks (``guard_nonfinite``), and an internal
        NLopt failure (line-search breakdown, roundoff limit) returns the best
        iterate found instead of raising; both warn once.
    verbose : bool, optional
        Print per-evaluation progress.
    """

    name = "lbfgs-ad"

    def __init__(
        self,
        *,
        maxiters: int = 300,
        material: str | None = None,
        thickness: float = 0.0,
        npoints: int = 20,
        omega0: float = 0.0,
        quadrature: str = "gausslegendre",
        smearing: SmearingKernel | None = None,
        focal: FocalMixture | None = None,
        depth_weight=None,
        depth_transverse: bool = False,
        phase_only: bool = False,
        phase_basis: str = "pointwise",
        n_nodes: int = 20,
        R_omega: bool = False,
        reg_amp: float | None = None,
        reg_phase: float = 0.0,
        reg_spectrum: float | None = None,
        spectrum_target=None,
        reg_time: float = 0.0,
        time_window: tuple[float, float] | None = None,
        tau0: float = 0.0,
        smear_scale: float = 1.0,
        smear_scale_delta: float = 1.0,
        fit_thickness: bool = False,
        fit_tau0: bool = False,
        fit_smearing: bool = False,
        fit_smearing_split: bool = False,
        polish: bool = False,
        delay_origin: str = "coincidence",
        tau0_bound: float = 0.0,
        reltol: float = 1e-4,
        abstol: float = 1e-8,
        threads: int | None = None,
        targeterr: float = 0.0,
        verbose: bool = False,
    ):
        """Configure the JAX-AD L-BFGS retriever; see the class docstring."""
        super().__init__(maxiters=maxiters, verbose=verbose)
        self.material = material
        self.thickness = float(thickness)
        self.npoints = int(npoints)
        self.omega0 = float(omega0)
        self.quadrature = quadrature
        self.smearing = smearing
        self.focal = focal
        self.depth_weight = depth_weight
        self.depth_transverse = bool(depth_transverse)
        self.phase_only = bool(phase_only)
        self.phase_basis = str(phase_basis)
        self.n_nodes = int(n_nodes)
        self.R_omega = bool(R_omega)
        self.reg_spectrum, self.reg_amp = resolve_reg(reg_spectrum, reg_amp, "gradient")
        self.reg_phase = float(reg_phase)
        self._spectral_target = spectral_target_amplitude(spectrum_target)
        self.reg_time = float(reg_time)
        self.time_window = time_window
        self.tau0 = float(tau0)
        self.smear_scale = float(smear_scale)
        self.smear_scale_delta = float(smear_scale_delta)
        self.fit_thickness = bool(fit_thickness)
        self.fit_tau0 = bool(fit_tau0)
        self.fit_smearing = bool(fit_smearing)
        self.fit_smearing_split = bool(fit_smearing_split)
        self.polish = bool(polish)
        if delay_origin not in DELAY_ORIGINS:
            raise ValueError(
                f"delay_origin must be one of {DELAY_ORIGINS}, got {delay_origin!r}"
            )
        self.delay_origin = str(delay_origin)
        if tau0_bound < 0.0:
            raise ValueError(
                f"tau0_bound must be >= 0 (0 = unbounded), got {tau0_bound!r}"
            )
        self.tau0_bound = float(tau0_bound)
        if threads is not None and threads < 1:
            raise ValueError(
                f"threads must be a positive integer or None (automatic), "
                f"got {threads!r}"
            )
        self.threads = None if threads is None else int(threads)
        self.reltol = float(reltol)
        self.abstol = float(abstol)
        self.targeterr = float(targeterr)

    def _solve(
        self, grid, t_meas, delays, interaction, ew0, weights, rng=None, callback=None
    ) -> RetrievalResult:
        def build_trace(trace_delays):
            """Forward model on ``trace_delays``, before any re-centring.

            Differentiable in the extra parameters (thickness/tau0); with both
            flags off it reduces exactly to the standard trace map.
            """
            return make_param_trace_fn(
                grid.omega,
                trace_delays,
                interaction,
                depth_weight=self.depth_weight,
                material=self.material,
                thickness=self.thickness,
                npoints=self.npoints,
                omega0=self.omega0,
                quadrature=self.quadrature,
                smearing=self.smearing,
                focal=self.focal,
                depth_transverse=self.depth_transverse,
                fit_thickness=self.fit_thickness,
                fit_tau0=self.fit_tau0,
                fit_smearing=self.fit_smearing,
            )

        # One block of delays per thread (croak.delay_blocks); 1 = one program.
        # The automatic choice goes by the size of the focal batch; a slab of
        # zero thickness has the single thin-medium depth node.
        depth_nodes = 1 if self.thickness == 0.0 else self.npoints
        n_threads = resolve_threads(
            self.threads,
            delays.size,
            focal_elements=0
            if self.focal is None
            else delays.size * self.focal.nodes * grid.omega.size * depth_nodes,
            smearing=self.smearing is not None,
        )
        if n_threads > 1:
            block_traces = [build_trace(d) for d in np.array_split(delays, n_threads)]

            def trace_raw(*args):
                """Return the complete trace, block after block (for snapshots)."""
                return jnp.concatenate([b(*args) for b in block_traces], axis=1)

        else:
            block_traces = []
            trace_raw = build_trace(delays)
        # Delay origin: with "marginal_peak" every model trace is re-centred on
        # its own marginal peak, the convention the preprocessing gave the data,
        # so no delay offset is left for the pulse to absorb (croak.delay_origin).
        # It acts on the complete trace, so it is kept apart from the model:
        # the blocks of a threaded evaluation are joined before it is applied.
        recentre = recentring(lambda t: t, delays, self.delay_origin, t_meas=t_meas)

        def trace_param(*args):
            return recentre(trace_raw(*args))

        # Temporal-penalty mask (None when disabled); window defaults to the
        # measurement delay range.
        time_mask = None
        if self.reg_time > 0:
            lo, hi = self.time_window or (float(delays.min()), float(delays.max()))
            time_mask = time_window_mask(grid.t, lo, hi, grid.dt)
        par = build_parameterisation(
            ew0,
            grid.omega,
            phase_only=self.phase_only,
            phase_basis=self.phase_basis,
            n_nodes=self.n_nodes,
            spectral_target=self._spectral_target,
            time_mask=time_mask,
        )
        spectrum_fn, u0_pulse, pen = par.spectrum_fn, par.u0, par.penalties

        # Extra fitted scalars (slab thickness / delay-zero), appended to u.
        scale_tau = (
            float(np.median(np.abs(np.diff(delays)))) if delays.size > 1 else 1.0
        )
        spec = ExtraParamSpec(
            fit_thickness=self.fit_thickness,
            thickness0=self.thickness,
            fit_tau0=self.fit_tau0,
            tau0_0=self.tau0,
            scale_tau=scale_tau,
            fit_smearing=self.fit_smearing,
            smear_scale0=self.smear_scale,
            fit_smearing_split=self.fit_smearing_split,
            smear_delta0=self.smear_scale_delta,
        )
        aug = augment(u0_pulse, spec)
        # Optional box bound on the fitted delay offset, |tau0| <= tau0_bound: a
        # free tau0 on a chirped trace wanders by hundreds of attoseconds and trades
        # against the chirp; the physical offset is tens.
        upper_bounds = np.full(aug.u0.size, np.inf)
        lower_bounds_aug = np.array(aug.lower_bounds, dtype=float, copy=True)
        if self.tau0_bound > 0.0 and aug.idx_tau0 is not None:
            scale_tau_fit = aug.scales[1]
            lower_bounds_aug[aug.idx_tau0] = (
                -self.tau0_bound - self.tau0
            ) / scale_tau_fit
            upper_bounds[aug.idx_tau0] = (self.tau0_bound - self.tau0) / scale_tau_fit

        tm = jnp.asarray(t_meas)
        wj = jnp.asarray(weights)
        reg_amp, reg_phase, reg_spectrum, reg_time, R_omega = (
            self.reg_amp,
            self.reg_phase,
            self.reg_spectrum,
            self.reg_time,
            self.R_omega,
        )

        def make_model(trace_fn, unpack):
            """Build ``u -> trace`` (not re-centred) for a parameter unpacking."""

            def model(u):
                u_pulse, thickness, tau0, smear = unpack(u)
                return trace_fn(spectrum_fn(u_pulse), thickness, tau0, smear)

            return model

        def make_score(unpack):
            """Build ``(trace, u) -> (total, R)``: the objective given the trace."""

            def score(t_raw, u):
                u_pulse = unpack(u)[0]
                ferr = mj.frog_error(tm, recentre(t_raw), wj, R_omega=R_omega)
                total = ferr
                # Penalties self-gate by mode/basis (return 0 where N/A); they act
                # on the pulse block only, so the extra scalars are unpenalised.
                if reg_amp > 0:
                    total = total + reg_amp * pen.amplitude(u_pulse)
                if reg_phase > 0:
                    total = total + reg_phase * pen.phase(u_pulse)
                if reg_spectrum > 0:
                    total = total + reg_spectrum * pen.spectral(u_pulse)
                if reg_time > 0:
                    total = total + reg_time * pen.temporal(u_pulse)
                return total, ferr

            return score

        err_log: list[float] = []
        nan_state: dict = {}

        def make_snapshot(u_pulse, thickness, tau0, smear) -> RetrievalResult:
            """Assemble an in-progress result from current params (live preview).

            Recomputes the spectrum and simulated trace for the current parameter
            vector and feeds them through the shared :func:`assemble_result`, so a
            live snapshot and the final result are built identically. Reused for
            the final return below.
            """
            smear_p, smear_d = split_smear_value(smear)
            spectrum = np.asarray(spectrum_fn(jnp.asarray(u_pulse)), dtype=complex)
            t_sim = np.asarray(
                trace_param(jnp.asarray(spectrum), thickness, tau0, smear),
                dtype=float,
            )
            return assemble_result(
                spectrum=spectrum,
                t_sim=t_sim,
                grid=grid,
                t_meas=t_meas,
                delays=delays,
                weights=weights,
                interaction=interaction,
                algorithm=self.name,
                errors=err_log,
                R_omega=self.R_omega,
                thickness=thickness if self.fit_thickness else None,
                tau0=tau0 if self.fit_tau0 else 0.0,
                smear_scale=smear_p if self.fit_smearing else None,
                smear_scale_delta=smear_d if self.fit_smearing else None,
                omega0=self.omega0,
            )

        # One thread per block; no pool means the one program. Threads start on
        # first use and are joined after the last L-BFGS pass.
        pool = ThreadPoolExecutor(n_threads) if n_threads > 1 else None

        def run_lbfgs(unpack, u_start, lower_bounds, upper=None):
            """Run one NLopt L-BFGS pass over ``u_start``; logs into ``err_log``.

            The best iterate is tracked so that an internal NLopt failure
            (line-search breakdown, roundoff limit) salvages the progress made
            instead of aborting the retrieval.
            """
            score = make_score(unpack)
            if pool is None:
                model = make_model(trace_raw, unpack)
                value_and_grad = jax.jit(
                    jax.value_and_grad(lambda u: score(model(u), u), has_aux=True)
                )
            else:
                value_and_grad = blocked_value_and_grad(
                    [make_model(block, unpack) for block in block_traces],
                    score,
                    pool,
                )
            best_err = np.inf
            best_u = np.array(u_start, dtype=float, copy=True)

            def evaluate(u, grad):
                (total, ferr), g = value_and_grad(jnp.asarray(u))
                g_np = np.asarray(g, dtype=float)
                # A line-search step can probe an iterate where the jitted
                # objective goes non-finite; trap it so NLopt backtracks
                # instead of aborting (see solver.guard_nonfinite).
                penalty = guard_nonfinite(float(total), g_np, grad, nan_state)
                if penalty is not None:
                    return penalty
                ferr = float(ferr)
                err_log.append(ferr)
                nonlocal best_err, best_u
                if ferr < best_err:
                    best_err = ferr
                    best_u = np.array(u, dtype=float, copy=True)
                if self.verbose:
                    print(f"  eval {len(err_log):4d}: R = {ferr:.6e}")
                if callback is not None:
                    callback(
                        len(err_log),
                        ferr,
                        min(err_log),
                        snapshot=lambda: make_snapshot(*unpack(u)),
                    )
                if grad is not None and grad.size > 0:
                    grad[:] = g_np
                return float(total)

            opt = nlopt.opt(nlopt.LD_LBFGS, u_start.size)
            opt.set_min_objective(evaluate)
            opt.set_maxeval(self.maxiters)
            opt.set_ftol_rel(self.reltol)
            opt.set_ftol_abs(self.abstol)
            if np.any(np.isfinite(lower_bounds)):
                opt.set_lower_bounds(lower_bounds)
            if upper is not None and np.any(np.isfinite(upper)):
                opt.set_upper_bounds(upper)
            if self.targeterr > 0:
                opt.set_stopval(self.targeterr)
            try:
                return opt.optimize(u_start)
            except (nlopt.RoundoffLimited, nlopt.runtime_error) as err:
                # NLopt's internal line search can fail outright (observed for
                # ~1 in 6 random starts on large dispersive grids); salvage the
                # best iterate rather than aborting the whole retrieval.
                warn_nlopt_salvage(err, best_err)
                return best_u

        # Pulse-only unpack (extras held at their prior): used both when nothing
        # extra is fitted and as phase 1 of the two-phase polish.
        no_bounds = np.full(u0_pulse.size, -np.inf)

        def pulse_unpack(u):
            # Extras held at their centres, matching augment's unpack: a warm-started
            # or explicitly-set tau0/smear_scale still shifts the model here.
            smear0 = (
                np.array([self.smear_scale, self.smear_scale_delta])
                if self.fit_smearing_split
                else self.smear_scale
            )
            return u, float(self.thickness), self.tau0, smear0

        try:
            if spec.any and self.polish:
                # Phase 1: pulse with extras fixed. Phase 2: free the extras jointly.
                u_pulse = run_lbfgs(pulse_unpack, u0_pulse, no_bounds)
                u_seed = np.concatenate([u_pulse, np.zeros(aug.u0.size - u_pulse.size)])
                u = run_lbfgs(aug.unpack, u_seed, lower_bounds_aug, upper_bounds)
            elif spec.any:
                u = run_lbfgs(aug.unpack, aug.u0, lower_bounds_aug, upper_bounds)
            else:
                u = run_lbfgs(pulse_unpack, u0_pulse, no_bounds)
        finally:
            if pool is not None:
                pool.shutdown()

        # Resolve the final pulse vector and fitted extras, then assemble exactly
        # as the live snapshots (shared :func:`make_snapshot` / `assemble_result`).
        if spec.any:
            u_pulse_final = u[: aug.n_pulse]
            thickness_fit, tau0_fit, smear_fit = aug.physical(u)
        else:
            u_pulse_final = u
            thickness_fit, tau0_fit, smear_fit = (
                self.thickness,
                self.tau0,
                self.smear_scale,
            )

        return make_snapshot(u_pulse_final, thickness_fit, tau0_fit, smear_fit)
