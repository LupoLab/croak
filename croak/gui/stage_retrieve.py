"""Retrieve — run the retrieval (threaded) and show it live on the overview.

Post-retrieval λ/τ filtering can be toggled on the result pane and re-plots the
stored result without re-running the retrieval.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from .. import crystals, materials, plotting, smearing
from ..constants import C
from ..plotting.screen import convergence_view
from ..processing import (
    ProcessedResult,
    peak_wavelength,
    post_filter,
    process_result,
    resolve_time_direction,
)
from ..retrieve import ALGORITHMS, algorithm_params
from ..session.params import reg_defaults, reg_family
from ..session.pipeline import (
    beam_geometry,
    crystal_setup,
    extra_param_centres,
    pulse_wavelength,
    retrieval_npoints,
    smearing_kernel,
)
from ..truth_metrics import truth_errors
from .base import RunControls, Stage
from .controls import check, combo, dspin, group, spin
from .display import current as current_display
from .readout import DASH, RetrievalReadout
from .retrieval_views import RetrievalPanels
from .view_panel import ViewPanel
from .widgets import SciSpinBox
from .worker import RetrievalWorker

if TYPE_CHECKING:
    from ..preprocess import TraceData

#: The height of the numbers and convergence strip under the plots (logical px).
_STRIP_HEIGHT = 150
#: How often the elapsed-time read-out ticks during a run (ms).
_ELAPSED_TICK_MS = 500
#: Shortest interval (ms) between redraws of the convergence curve during a run: a
#: fast solver can report thousands of iterations a second, and ten frames a
#: second is all the eye needs.
_CONVERGENCE_REDRAW_MS = 100

#: The crystal settings' labels in the GUI and their values in RetrieveParams.
_ANGLE_MODES = {
    "Phase-matched wavelength": "phase-match",
    "External tilt": "tilt",
}
_POLARIZATIONS = {
    "In the crossing plane": "parallel",
    "Perpendicular to the crossing plane": "perpendicular",
}
_DELAYED_BEAMS = {
    "Toward the optic axis": "toward_axis",
    "Away from the optic axis": "away_from_axis",
}


def _label(labels: dict[str, str], value: str) -> str:
    """Return the GUI label of a stored setting ``value``, or ``value`` if unknown.

    An unknown value (from an edited session file) is then shown as it is, and the
    crystal read-out reports why the settings give no crystal.
    """
    return next((k for k, v in labels.items() if v == value), value)


_INITIAL_GUESSES = {
    "Automatic (centroid phase)": None,
    "Transform-limited measured spectrum": "tl_init",
    "Random initial phase": "random_init",
    "Perfect guess (TL Gaussian)": "perfect_init",
    "Truth (known complex field)": "truth_init",
    "Reuse previous result": "reuse_result",
}


class StageRetrieve(RunControls, Stage):
    HELP_TITLE = "Retrieve"
    HELP_INTRO = (
        "Run the phase-retrieval algorithm on the preprocessed trace. The live "
        "overview shows the traces, the pulse and its spectrum as it converges; "
        "the full pages of panels (Traces, Pulse, Diagnostics) are under Analyse, "
        "where each can be exported or popped out. Save… writes the twelve-panel "
        "overview. Post-retrieval λ/τ filtering re-plots the stored result "
        "without re-running the retrieval."
    )
    HELP = [
        (
            "Solver",
            [
                (
                    "Solver",
                    "Retrieval algorithm. COPRA is a fast, robust general-purpose "
                    "solver; LBFGS is analytic-gradient gradient descent; "
                    "LBFGS-HAND is its jitted JAX twin (same analytic gradient, "
                    "vmapped/JIT, no autodiff); LBFGS-AD is the JAX autodiff twin; "
                    "LM is Levenberg–Marquardt least-squares (strong near "
                    "convergence).",
                ),
                ("Max iters", "Maximum number of optimiser iterations."),
                (
                    "reltol 10^",
                    "Relative function tolerance as a power of ten (10^n): stop "
                    "when the FROG error improves by less than this fraction.",
                ),
                (
                    "abstol 10^",
                    "Absolute target/step tolerance as a power of ten; for COPRA "
                    "this enables early stopping.",
                ),
            ],
        ),
        (
            "Mode",
            [
                (
                    "Retrieve",
                    "Retrieve both amplitude and phase, or the phase only with the "
                    "spectral amplitude held fixed.",
                ),
                (
                    "Phase basis",
                    "Phase parameterisation (AD/global solvers): Pointwise (one "
                    "value per frequency) or a reduced cubic B-spline over the "
                    "spectrum support — far fewer parameters, ideal for the global "
                    "search. B-spline implies phase-only (amplitude held fixed).",
                ),
                (
                    "Phase nodes",
                    "Number of B-spline control points for the phase (typically "
                    "20–30); only used when the phase basis is B-spline.",
                ),
                (
                    "Rω support",
                    "Use a per-frequency error weighting (Rω) restricted to the "
                    "spectral support, rather than a single global error.",
                ),
                (
                    "Initial guess",
                    "Choose exactly one starting field. Truth uses the known "
                    "complex ModelPNPS/synthetic field and is available only "
                    "when the loaded truth contains a complex spectrum. Reuse "
                    "warm-starts from the previous compatible retrieval.",
                ),
                (
                    "Perfect FWHM (fs)",
                    "Intensity FWHM of the transform-limited Gaussian initial guess.",
                ),
                (
                    "Live full-plot preview",
                    "Redraw the overview (traces, pulse and spectrum) as the "
                    "retrieval converges, up to four times a second and less "
                    "often when drawing is slow, instead of only the convergence "
                    "curve. Useful for long LM runs. Pressing Stop keeps the "
                    "latest full plot on screen. Turn off for the cheaper "
                    "convergence-only curve.",
                ),
            ],
        ),
        (
            "Dispersive propagation",
            [
                (
                    "Enable dispersive propagation",
                    "Model propagation through a dispersive medium during "
                    "retrieval, for thick/DUV media where the thin-medium "
                    "approximation fails.",
                ),
                ("Material", "Dispersive material modelled in the forward map."),
                (
                    "Thickness (µm)",
                    "Medium thickness used by the dispersive forward model. Editing "
                    "it holds Δz fixed and grows Npoints to keep the node density "
                    "constant.",
                ),
                (
                    "Δz step (µm)",
                    "Nominal depth step used to pick Npoints: Npoints = round("
                    "thickness / Δz). Tied to the thickness and Npoints — editing "
                    "Δz recomputes Npoints (thickness held). The actual nodes are "
                    "non-uniform Gauss–Legendre abscissae, so Δz is nominal.",
                ),
                (
                    "Npoints",
                    "Number of quadrature slabs integrated through the medium "
                    "thickness (more = more accurate, slower). Tied to Δz: editing "
                    "Npoints back-computes the displayed Δz step.",
                ),
            ],
        ),
        (
            "Nonlinear crystal",
            [
                (
                    "Model the crystal",
                    "Model the SHG crystal in the forward map: phase matching, "
                    "group-velocity mismatch and the generation prefactor, for "
                    "crystals thick enough that the ideal-SHG model fails. The "
                    "retrieved field is the field at the crystal's entrance face.",
                ),
                ("Crystal", "Uniaxial crystal (Type I, oo→e)."),
                (
                    "Thickness (µm)",
                    "Crystal thickness along its face normal. The depth nodes are "
                    "the number the phase mismatch needs (CrystalSetup."
                    "depth_points; read-out below).",
                ),
                (
                    "Cut angle θc (°)",
                    "The manufacturer's cut: the angle between the optic axis and "
                    "the face normal.",
                ),
                (
                    "Angle set by",
                    "Phase-matched wavelength: the crystal is tilted to phase-match "
                    "the wavelength below (the tilt is solved and shown). External "
                    "tilt: the tilt you set, measured outside the crystal.",
                ),
                (
                    "Phase-matched λ (nm)",
                    "Fundamental wavelength the crystal is tuned to phase-match.",
                ),
                ("External tilt γ (°)", "Tilt of the crystal from normal incidence."),
                (
                    "Polarisation",
                    "The fundamental's polarisation relative to the plane in which "
                    "the beams cross. In the crossing plane, the beams cross "
                    "perpendicular to the crystal's principal plane and the trace "
                    "stays symmetric in delay. Perpendicular to it, they cross in "
                    "the principal plane: the signal's tilt then makes the trace "
                    "asymmetric, and the delayed beam's side matters.",
                ),
                (
                    "Delayed beam",
                    "With the beams crossing in the principal plane: whether the "
                    "delayed beam is on the optic axis's side of the bisector. A "
                    "crystal's markings do not show it; the two choices mirror the "
                    "model trace in delay, so retrieve with both and keep the "
                    "better fit.",
                ),
            ],
        ),
        (
            "Beam geometry",
            [
                (
                    "Beam separation (mm)",
                    "Distance between the two beams at the focusing optic. With the "
                    "focal length it sets the crossing half-angle atan(d / 2f), "
                    "which enters the phase matching. 0 models collinear beams.",
                ),
                (
                    "Focal length (mm)",
                    "Focal length of the optic that crosses the beams (the same "
                    "value as the focal mixture's).",
                ),
                (
                    "Beam diameter (mm)",
                    "1/e² diameter of each beam at the focusing optic. It sets the "
                    "focal spot, across which the two beams' relative delay varies: "
                    "the delay smearing (read-out below).",
                ),
                (
                    "Model the delay smearing",
                    "Blur the model trace along delay by the spread of the two "
                    "beams' relative delay across the focus (Gaussian beams, the "
                    "signal collected over the whole beam). Autodiff solvers only.",
                ),
            ],
        ),
        (
            "Geometrical smearing",
            [
                (
                    "Enable geometrical smearing",
                    "Model the temporal smearing of a non-collinear BOXCARS "
                    "geometry: the tilted pulse fronts make the relative arrival "
                    "time between arms vary across the focal spot, and the detector "
                    "averages over it. Thickness-independent, so it is separable "
                    "from dispersion. PG (TG) / SD only.\n\n"
                    "Available on the autodiff solvers, which model it "
                    "throughout, and on COPRA-jax, which can only apply it in "
                    "its GLOBAL stage: the local projection replaces one "
                    "signal's modulus per delay, and a smeared trace is an "
                    "incoherent mixture with no single such signal. COPRA "
                    "therefore runs a hybrid — unsmeared projection, smeared "
                    "descent — which on the Gaussian control is the most "
                    "robust option tried across transform-limited and both "
                    "chirp signs, but is not the identical algorithm to "
                    "unsmeared COPRA.",
                ),
                (
                    "Hole diameter (mm)",
                    "Diameter of the boxcar mask holes. It sets the focal spot "
                    "size, so a larger hole means a smaller spot and less smearing.",
                ),
                (
                    "Hole spacing (mm)",
                    "Edge-to-edge gap between adjacent mask holes. Together with "
                    "the diameter this fixes the mask ratio d/D — the only physical "
                    "lever on the effect. Widening the mask increases the smearing "
                    "roughly linearly.",
                ),
                (
                    "σ delay (fs)",
                    "RMS spread of the delay offset the kernel applies, derived "
                    "from the geometry at the measured carrier wavelength. Tied to "
                    "the two fields above: editing it back-computes the hole "
                    "spacing (holding the diameter), so it can be dialled in "
                    "directly. It has a floor at zero spacing.",
                ),
                (
                    "Quadrature nodes",
                    "Gauss–Hermite nodes across the gate-splitting parameter (the "
                    "delay integral is exact and needs none). The cost is about "
                    "(nodes + 1) / 2 times the unsmeared model; 5 is ample.",
                ),
            ],
        ),
        (
            "Extra fit parameters",
            [
                (
                    "Fit medium thickness",
                    "Also fit the dispersive-slab thickness as a retrieval "
                    "parameter (lbfgs-ad / lm / lm-optx / cma-es). Needs "
                    "dispersive propagation enabled, and is PG/SD only: an SHG "
                    "crystal's thickness is not fitted yet. Starts from the "
                    "Thickness value above.",
                ),
                (
                    "Fit τ₀ delay offset",
                    "Also fit a delay-zero offset, correcting a mis-set "
                    "experimental time zero (works for every interaction). Removes "
                    "the characteristic red/blue residual tilt of a timing error.",
                ),
                (
                    "Two-phase polish",
                    "Retrieve the pulse first with the extra parameters held "
                    "fixed, then free them for a joint final phase — robust when "
                    "starting from a good prior.",
                ),
            ],
        ),
        (
            "Regularisation",
            [
                (
                    "λ amp",
                    "Weight of the spectral-amplitude smoothness penalty "
                    "(suppresses noisy amplitude).",
                ),
                (
                    "λ phase",
                    "Weight of the spectral-phase smoothness penalty (suppresses "
                    "noisy phase).",
                ),
                (
                    "λ spectrum",
                    "Pull the retrieved spectrum towards the measured independent "
                    "spectrum (full mode; needs a loaded spectrum).",
                ),
                (
                    "λ time",
                    "Penalise pulse energy falling outside the time window below "
                    "(suppresses low-lying temporal pedestal). A self-consistent "
                    "alternative to the temporal post-filter — applied during "
                    "retrieval, so it introduces no spectral artefacts. Works in "
                    "every mode (LBFGS-AD / cma-es).",
                ),
                (
                    "τ window lo (fs)",
                    "Lower edge of the time window kept by the λ time penalty; "
                    "energy outside it is penalised. Typically the measurement τm "
                    "range.",
                ),
                (
                    "τ window hi (fs)",
                    "Upper edge of the time window kept by the λ time penalty; "
                    "energy outside it is penalised. Typically the measurement τm "
                    "range.",
                ),
            ],
        ),
        (
            "Global search (cma-es)",
            [
                (
                    "Strategy",
                    "Evolution strategy for the cma-es retriever: CMA-ES (best for "
                    "the low-dimensional B-spline basis), Separable CMA-ES or "
                    "Differential Evolution (scale better to full dimension).",
                ),
                (
                    "Population (0=auto)",
                    "Population size per generation (0 uses the evosax default ≈ "
                    "4+⌊3 ln N⌋). The whole population is evaluated in one device "
                    "call.",
                ),
                (
                    "Init σ",
                    "Initial search spread (CMA mean std / DE population scatter).",
                ),
            ],
        ),
        (
            "Post-filter (applied to result)",
            [
                (
                    "Spectral (λ window)",
                    "Mask the retrieved result outside the measurement λ window — "
                    "applied to the stored result, no re-run.",
                ),
                (
                    "Temporal (τ window)",
                    "Mask the retrieved result outside the delay window — applied "
                    "to the stored result, no re-run.",
                ),
            ],
        ),
    ]

    def __init__(self, state):
        # The longest form: offer "Find a setting" over it.
        super().__init__(state, find=True)
        # The numbers beneath the plots say how a run goes, so the form has no
        # ready line; what else the page has to say is a notice (set_status).
        self.status_label.hide()
        p = state.retrieve
        self._worker = None
        self._base_result = None  # unfiltered retrieval, for post-filter toggles
        self._elapsed = None  # wall-clock time of the last retrieval (s)
        # The interaction of the last trace shown, to tell when the trace changes
        # kind (_switch_off_carried_models); none yet.
        self._shown_interaction: str | None = None
        # Last regularisation weights used with each solver family, so switching
        # solver to compare and back does not throw away hand-tuned values. The
        # families are kept apart because the same number does not mean the same
        # thing to them; see croak.session.params.REG_DEFAULTS.
        self._reg_by_family = {reg_family(p.solver): (p.reg_spectrum, p.reg_amp)}
        # Live elapsed clock for the read-out. The worker keeps its own t0 (and its
        # value is the authoritative one reported on completion); this one only has
        # to tick while the run is in flight, so the few-ms offset is immaterial.
        self._t0 = 0.0
        self._conv_timer = QTimer(self)
        self._conv_timer.setSingleShot(True)
        self._conv_timer.setInterval(_CONVERGENCE_REDRAW_MS)
        self._conv_timer.timeout.connect(self._draw_convergence)
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(_ELAPSED_TICK_MS)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        box, form = group("Solver")
        # Single source of truth: the registry of every retrieval algorithm.
        self.solver_combo = combo(
            sorted(ALGORITHMS),
            p.solver,
            self._on_solver_changed,
        )
        self.solver_combo.setToolTip(
            "Retrieval algorithm. warm-lbfgs is the default: L-BFGS on the full "
            "extended model, started from COPRA's local projection sweep rather "
            "than from the raw initial guess. It costs one extra COPRA run and "
            "makes the result much less sensitive to that guess -- on chirped "
            "traces the spread in retrieved duration over starting points is "
            "five to twelve times tighter. Pick lbfgs-ad for the same model "
            "without the warm-up, or copra-jax for COPRA alone."
        )
        form.addRow("Solver", self.solver_combo)
        self.maxiters_spin = spin(
            1, 10000, p.maxiters, lambda v: setattr(p, "maxiters", v)
        )
        form.addRow("Max iters", self.maxiters_spin)
        # Convergence tolerances, entered as base-10 exponents (reltol = 10**n).
        # reltol is the optimiser relative function tolerance; abstol the
        # absolute target / step tolerance (for COPRA they enable early stopping).
        self.reltol_spin = spin(
            -12, 0, round(math.log10(p.reltol)), lambda v: setattr(p, "reltol", 10.0**v)
        )
        form.addRow("reltol 10^", self.reltol_spin)
        self.abstol_spin = spin(
            -14, 0, round(math.log10(p.abstol)), lambda v: setattr(p, "abstol", 10.0**v)
        )
        form.addRow("abstol 10^", self.abstol_spin)
        self.controls.addWidget(box)

        self.mode_box, form = group("Mode")
        box = self.mode_box
        self.mode_combo = combo(
            ["Amp. + phase", "Phase only"],
            "Amp. + phase" if p.full else "Phase only",
            lambda v: setattr(p, "full", v == "Amp. + phase"),
        )
        form.addRow("Retrieve", self.mode_combo)
        self.basis_combo = combo(
            ["Pointwise", "B-spline"],
            "B-spline" if p.phase_basis == "bspline" else "Pointwise",
            self._on_basis_changed,
        )
        form.addRow("Phase basis", self.basis_combo)
        self.nodes_spin = spin(4, 200, p.n_nodes, lambda v: setattr(p, "n_nodes", v))
        form.addRow("Phase nodes", self.nodes_spin)
        self.romega_check = check(
            "Rω support", p.R_omega, lambda v: setattr(p, "R_omega", v)
        )
        form.addRow(self.romega_check)
        self.guess_combo = combo(
            list(_INITIAL_GUESSES),
            self._initial_guess_label(),
            self._on_initial_guess_changed,
        )
        form.addRow("Initial guess", self.guess_combo)
        self.perfect_fwhm_spin = dspin(
            1,
            1e5,
            p.perfect_init_fs,
            lambda v: setattr(p, "perfect_init_fs", v),
            decimals=0,
        )
        form.addRow("Perfect FWHM (fs)", self.perfect_fwhm_spin)
        self._on_initial_guess_changed(self.guess_combo.currentText())
        #: COPRA local-only. Its two stages behave very differently: the local
        #: sweep is a per-delay projection, the global stage a gradient
        #: descent. Never handing over to the global stage is better on five of
        #: six test cases, and the resulting spectrum is a good seed for a
        #: gradient solver -- run COPRA local-only, then re-run with a gradient
        #: solver and "Reuse previous result" as the initial guess.
        self.copra_local_check = check(
            "COPRA: local projection only",
            p.copra_stall_patience > 1000,
            lambda v: setattr(p, "copra_stall_patience", 10**9 if v else 5),
        )
        self.copra_local_check.setToolTip(
            "Never hand over from COPRA's local projection sweep to its global "
            "gradient descent.\n\nThe local sweep replaces each delay's signal "
            "modulus with the measured one, injecting far more measured "
            "information per iteration than a gradient step. Staying in it is "
            "better on five of six test cases (20-35% in complex error).\n\n"
            "Also the recommended way to warm start: run this, then switch to "
            "L-BFGS-AD with 'Reuse previous result' selected. On chirped pulses "
            "that cuts the start-to-start spread in retrieved duration by five "
            "to twelve times, and improves accuracy on the harder cases."
        )
        form.addRow(self.copra_local_check)
        self.live_check = check(
            "Live full-plot preview",
            p.live_preview,
            lambda v: setattr(p, "live_preview", v),
        )
        form.addRow(self.live_check)
        self.controls.addWidget(box)

        self.disp_box, form = group("Dispersive propagation")
        box = self.disp_box
        self.dispersive_check = check(
            "Enable dispersive propagation",
            p.dispersive,
            self._on_dispersive_changed,
        )
        form.addRow(self.dispersive_check)
        self.material_combo = combo(
            list(materials.MATERIALS),
            p.material,
            lambda v: setattr(p, "material", v),
        )
        form.addRow("Material", self.material_combo)
        # Thickness, depth step Δz and Npoints are tied: npoints = thickness/Δz.
        # Editing the thickness or Δz grows npoints to hold the step fixed;
        # editing npoints back-computes Δz. Only npoints reaches the forward model.
        self.thickness_spin = dspin(
            0, 1000, p.thickness_um, self._on_thickness_changed, decimals=1
        )
        form.addRow("Thickness (µm)", self.thickness_spin)
        self.dz_spin = dspin(
            0.001, 1000, p.delta_z_um, self._on_dz_changed, decimals=3, step=0.1
        )
        form.addRow("Δz step (µm)", self.dz_spin)
        self.npoints_spin = spin(1, 10000, p.npoints, self._on_npoints_changed)
        form.addRow("Npoints", self.npoints_spin)
        self.controls.addWidget(box)
        self._build_crystal_groups()

        self.smear_box, form = group("Geometrical smearing")
        box = self.smear_box
        self.smearing_check = check(
            "Enable geometrical smearing",
            p.smearing,
            self._on_smearing_changed,
        )
        form.addRow(self.smearing_check)
        # Hole diameter, edge-to-edge spacing and the delay-offset width sigma are
        # tied, exactly as thickness/Δz/Npoints above: sigma is proportional to the
        # mask ratio d/D with d = (spacing + D)/2, so editing either geometry field
        # updates sigma and editing sigma back-computes the spacing. Only the
        # geometry is stored as truth and reaches the forward model.
        self.hole_diameter_spin = dspin(
            0.01,
            100,
            p.smear_hole_diameter_mm,
            self._on_hole_diameter_changed,
            decimals=3,
            step=0.1,
        )
        self.hole_diameter_spin.setToolTip("Diameter D of one mask aperture (mm).")
        form.addRow("Hole diameter (mm)", self.hole_diameter_spin)
        self.hole_spacing_spin = dspin(
            0.0,
            100,
            p.smear_hole_spacing_mm,
            self._on_hole_spacing_changed,
            decimals=3,
            step=0.1,
        )
        self.hole_spacing_spin.setToolTip(
            "EDGE-TO-EDGE gap between adjacent apertures (mm), not their "
            "centre-to-centre distance. The kernel widths scale with the beam "
            "offset d = (spacing + D)/2, so equal spacing and diameter give "
            "d/D = 1 and a centre-to-centre distance of 2d."
        )
        form.addRow("Hole spacing (mm)", self.hole_spacing_spin)
        # Four decimals: sub-femtosecond kernels are the interesting regime, and a
        # finer display keeps the sigma -> spacing round-trip tight.
        self.smear_sigma_spin = dspin(
            0.0,
            1000,
            p.smear_sigma_delay_fs,
            self._on_smear_sigma_changed,
            decimals=4,
            step=0.01,
        )
        form.addRow("σ delay (fs)", self.smear_sigma_spin)
        self.smear_layout_combo = combo(
            ["boxcars", "sd2"],
            p.smear_layout,
            lambda v: setattr(p, "smear_layout", str(v)),
        )
        self.smear_layout_combo.setToolTip(
            "Aperture layout the kernel is built from.\n\n"
            "boxcars — the four-hole BOXCARS mask (TG/PG, and a three-hole "
            "SD in which the two unconjugated arms come from separate holes).\n\n"
            "sd2 — a genuine TWO-beam self-diffraction: two collinear "
            "apertures, the probe entering the nonlinearity twice and the gate "
            "once with conjugation. Here the two unconjugated arms are the SAME "
            "beam, so the gate-shape parameter p — proportional to the "
            "difference of their tilts — is identically zero and the smearing "
            "becomes a pure convolution along the delay axis, with sigma_theta "
            "= 0.49135 (d/D) lambda/c.\n\n"
            "Choosing the wrong one is not cosmetic: on a two-beam SD "
            "measurement the boxcars form attaches a p channel of order 0.4 fs "
            "that the experiment does not have."
        )
        form.addRow("Aperture layout", self.smear_layout_combo)
        # Fixed width multiplier. Separate from "Fit kernel width" below, which
        # optimises the same quantity: this one is applied and held.
        self.smear_scale_spin = dspin(
            0.0,
            5.0,
            p.smear_scale,
            lambda v: setattr(p, "smear_scale", float(v)),
            decimals=3,
            step=0.05,
        )
        self.smear_scale_spin.setToolTip(
            "Multiplier on the kernel widths from the hole geometry. 1.0 is "
            "the parameter-free geometric value and is correct for the "
            "apertured instrument: scanning the width against a 3D simulation "
            "at the known input pulse puts the optimum at 0.85-1.00, at both "
            "9.5 and 20 um substrates and at both d/D = 1.0 and 1.5.\n\n"
            "Lower it only with reason. Gaussian-beam traces (no aperture "
            "diffraction) want about 0.5, because the three-beam overlap "
            "concentrates the generation more than the single-beam focal "
            "weight alone predicts; at 1.0 the kernel over-broadens the model "
            "and the retrieval compensates with a pulse SHORTER than the "
            "truth. This knob exists because the geometry alone cannot express "
            "it: d/D = (spacing + D)/2D is at least 0.5 for any physical gap."
        )
        form.addRow("Kernel scale", self.smear_scale_spin)
        self.smear_nodes_spin = spin(
            1, 99, p.smear_nodes, lambda v: setattr(p, "smear_nodes", int(v))
        )
        form.addRow("Quadrature nodes", self.smear_nodes_spin)
        self.controls.addWidget(box)

        self.focal_box, form = group(
            "Chromatic focal mixture (advanced)",
            folded=True,
            settings_key="retrieve/open_focal",
        )
        box = self.focal_box
        self.focal_check = check(
            "Enable focal mixture",
            p.focal,
            self._on_focal_changed,
        )
        self.focal_check.setToolTip(
            "Replace the reduced smearing kernel by the explicit chromatic "
            "focal-plane mixture (croak.focal): each focal node carries the "
            "chromatic Airy filter A(r, ω) and its own definite (p, θ). With "
            "a collection model this is the full instrument model needed "
            "for quantitative single-cycle GDD retrieval. Uses the mask "
            "geometry above; mutually exclusive with the reduced kernel; "
            "autodiff solvers only; ~40× the cost per iteration."
        )
        form.addRow(self.focal_check)
        self.focal_f_spin = dspin(
            1.0,
            10000,
            p.focal_f_mm,
            self._on_focal_f_changed,
            decimals=1,
            step=10.0,
        )
        self.focal_f_spin.setToolTip(
            "Focusing focal length (mm). The reduced kernel never needs it "
            "(it cancels between spot size and tilt); the explicit mixture "
            "does. Read from the scan file's geometry for simulated data "
            "written after 2026-08-26."
        )
        form.addRow("Focal length (mm)", self.focal_f_spin)
        self.collection_combo = combo(
            ["off", "file", "manual"],
            p.collection,
            self._on_collection_changed,
        )
        self.collection_combo.setToolTip(
            "Collection model riding on the mixture.\n\n"
            "off — incoherent sum over the focal plane: exact only when the "
            "whole signal beam is collected (Parseval). A tightly apertured "
            "instrument sits far from that limit and the mixture over-blurs "
            "without a collection model.\n\n"
            "file — rebuild the collection aperture from a simulated scan's "
            "own window_def record (exact geometry, no typing).\n\n"
            "manual — a hard-edged hole of the given diameter at the "
            "phase-matched BOXCARS corner (−d, −d), d = (gap + D)/2; for "
            "experimental data, where the aperture is a physical pinhole "
            "set by hand."
        )
        form.addRow("Collection", self.collection_combo)
        self.collection_mode_combo = combo(
            ["integrated", "reimaged"],
            p.collection_mode,
            lambda v: setattr(p, "collection_mode", str(v)),
        )
        self.collection_mode_combo.setToolTip(
            "integrated — a spectrometer collecting all light through the "
            "hole (|field|² integrated over the aperture).\n"
            "reimaged — the on-axis re-imaged pixel, the fully coherent limit."
        )
        form.addRow("Collection mode", self.collection_mode_combo)
        self.collection_diam_spin = dspin(
            0.01,
            100,
            p.collection_diam_mm,
            lambda v: setattr(p, "collection_diam_mm", float(v)),
            decimals=3,
            step=0.1,
        )
        form.addRow("Hole diameter (mm)", self.collection_diam_spin)
        self.frame_p_spin = dspin(
            -2.0,
            4.0,
            p.spectrum_frame_p,
            lambda v: setattr(p, "spectrum_frame_p", float(v)),
            decimals=2,
            step=0.25,
        )
        self.frame_p_spin.setToolTip(
            "Spectral-frame exponent p: the measured spectrum (initial guess "
            "and reg-spectrum target) is reweighted by (ω/ω₀)^{2p} in "
            "intensity. The mixture's field is the ON-AXIS one, bluer than "
            "an integrated spectrum by ω² for an aperture-diffraction "
            "beamlet; the collection-effective exponent is smaller — "
            "measured ≈1.0 at a 0.5 mm hole with gap 0.5 mm, ≈0.5 at gap "
            "1.0 mm, →0 as the hole opens. Leave 0 for the "
            "reduced kernel. GDD is insensitive to it; durations move by a "
            "few %."
        )
        form.addRow("Spectrum frame p", self.frame_p_spin)
        # Auto frame: p = p_model − p_source, where the mixture's field is the
        # on-axis one (p_model = 1), a 1-D model's the collection-weighted one
        # (p_model ≈ 0.5 at the production geometry, App D), and the loaded
        # reference spectrum is either transverse-integrated (p_source = 0) or,
        # for pnps files, the on-axis beamlet (p_source = 1).
        self.frame_auto_check = check(
            "Auto frame from model + spectrum source",
            False,
            lambda v: self._apply_frame_auto(),
        )
        self.frame_auto_check.setToolTip(
            "Set p automatically: chromatic mixture → on-axis frame (p = 1 for an "
            "integrated reference spectrum, 0 for a 'beamlet_reimaged' one); "
            "1-D kernels → the collection-weighted frame (p ≈ 0.5 at the "
            "production geometry; geometry-dependent, see App. D)."
        )
        form.addRow(self.frame_auto_check)
        self.focal_check.toggled.connect(lambda _v: self._apply_frame_auto())
        self.collection_diam_spin.setEnabled(p.collection == "manual")
        self.controls.addWidget(box)

        self.extra_box, form = group(
            "Extra fit parameters", folded=True, settings_key="retrieve/open_extra"
        )
        box = self.extra_box
        self.fit_thickness_check = check(
            "Fit medium thickness",
            p.fit_thickness,
            lambda v: setattr(p, "fit_thickness", v),
        )
        form.addRow(self.fit_thickness_check)
        self.fit_tau0_check = check(
            "Fit τ₀ delay offset",
            p.fit_tau0,
            lambda v: setattr(p, "fit_tau0", v),
        )
        form.addRow(self.fit_tau0_check)
        self.fit_smearing_check = check(
            "Fit smearing width",
            p.fit_smearing,
            lambda v: setattr(p, "fit_smearing", v),
        )
        form.addRow(self.fit_smearing_check)
        self.polish_check = check(
            "Two-phase polish",
            p.polish_two_phase,
            lambda v: setattr(p, "polish_two_phase", v),
        )
        form.addRow(self.polish_check)
        self.tau0_bound_spin = dspin(
            0.0,
            5000.0,
            p.tau0_bound_fs * 1e3,
            lambda v: setattr(p, "tau0_bound_fs", float(v) * 1e-3),
            decimals=0,
            step=10.0,
        )
        self.tau0_bound_spin.setToolTip(
            "Box bound on the fitted τ₀, |τ₀| ≤ bound (attoseconds); 0 = free. "
            "A free τ₀ on a chirped pulse wanders by hundreds of as and trades "
            "against the chirp; the physical collection offset is tens of as."
        )
        form.addRow("τ₀ bound (as)", self.tau0_bound_spin)
        self.delay_origin_combo = combo(
            ["coincidence", "marginal_peak"],
            p.delay_origin,
            lambda v: setattr(p, "delay_origin", str(v)),
        )
        self.delay_origin_combo.setToolTip(
            "Model delay zero. 'coincidence': gate–probe coincidence (native). "
            "'marginal_peak': every model trace is re-centred on its own "
            "delay-marginal peak, exactly as the preprocessing centres the data — "
            "one convention on both sides, no free parameter. Use for coherently "
            "collected single-cycle traces (their peak sits tens of as from "
            "coincidence); it replaces 'Fit τ₀' and stays put on chirped pulses."
        )
        form.addRow("Delay origin", self.delay_origin_combo)
        self.controls.addWidget(box)

        self.reg_box, form = group(
            "Regularisation", folded=True, settings_key="retrieve/open_regularisation"
        )
        box = self.reg_box
        # Scientific-notation spin boxes (decade-aware stepping) so weights well
        # below 0.001 — common with LM — can be entered, e.g. 5e-4.
        self.reg_amp_spin = SciSpinBox(
            0.0, 1.0, p.reg_amp, lambda v: setattr(p, "reg_amp", v), sigfigs=2
        )
        form.addRow("λ amp", self.reg_amp_spin)
        self.reg_phase_spin = SciSpinBox(
            0.0, 1.0, p.reg_phase, lambda v: setattr(p, "reg_phase", v), sigfigs=2
        )
        form.addRow("λ phase", self.reg_phase_spin)
        self.reg_spectrum_spin = SciSpinBox(
            0.0, 1.0, p.reg_spectrum, lambda v: setattr(p, "reg_spectrum", v), sigfigs=2
        )
        form.addRow("λ spectrum", self.reg_spectrum_spin)
        self.reg_time_spin = SciSpinBox(
            0.0, 1.0, p.reg_time, lambda v: setattr(p, "reg_time", v), sigfigs=2
        )
        form.addRow("λ time", self.reg_time_spin)
        self.reg_time_lo_spin = dspin(
            -1e5,
            1e5,
            p.reg_time_lo_fs,
            lambda v: setattr(p, "reg_time_lo_fs", v),
            decimals=0,
            step=10,
        )
        form.addRow("τ window lo (fs)", self.reg_time_lo_spin)
        self.reg_time_hi_spin = dspin(
            -1e5,
            1e5,
            p.reg_time_hi_fs,
            lambda v: setattr(p, "reg_time_hi_fs", v),
            decimals=0,
            step=10,
        )
        form.addRow("τ window hi (fs)", self.reg_time_hi_spin)
        self.controls.addWidget(box)

        self.global_box, form = group(
            "Global search (cma-es)", folded=True, settings_key="retrieve/open_global"
        )
        box = self.global_box
        self.strategy_combo = combo(
            ["cma", "sep-cma", "de"],
            p.cma_strategy,
            lambda v: setattr(p, "cma_strategy", v),
        )
        form.addRow("Strategy", self.strategy_combo)
        self.popsize_spin = spin(
            0, 100000, p.cma_popsize, lambda v: setattr(p, "cma_popsize", v)
        )
        form.addRow("Population (0=auto)", self.popsize_spin)
        self.std_init_spin = dspin(
            0.01,
            100.0,
            p.cma_std_init,
            lambda v: setattr(p, "cma_std_init", v),
            decimals=2,
            step=0.1,
        )
        form.addRow("Init σ", self.std_init_spin)
        self.controls.addWidget(box)

        # post-retrieval cleanup (applied to the stored result, no re-run)
        box, form = group("Post-filter (applied to result)")
        self.pf_lam = check(
            "Spectral (λ window)", p.post_filter_lam, self._on_post_filter
        )
        self.pf_tau = check(
            "Temporal (τ window)", p.post_filter_tau, self._on_post_filter
        )
        self.pf_lam.setEnabled(False)
        self.pf_tau.setEnabled(False)
        form.addRow(self.pf_lam)
        form.addRow(self.pf_tau)
        self.controls.addWidget(box)

        # Retrieve, Stop and Save are the top bar's primary action and Save
        # session; only what has no place there stays in the form.
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Restore the default retrieval settings.")
        self.reset_btn.clicked.connect(self._reset_defaults)
        self.controls.addWidget(self.reset_btn)

        # Retarget: rerun this exact session on a different dataset folder (same
        # file names, calibration kept fixed). On its own row so the label fits.
        self.retarget_btn = QPushButton("Retarget to new dataset…")
        self.retarget_btn.setToolTip(
            "Point this session at a different dataset folder (same file names "
            "and calibration) and rerun load → preprocess → retrieve."
        )
        self.retarget_btn.clicked.connect(self._retarget)
        self.retarget_btn.setEnabled(False)
        self.controls.addWidget(self.retarget_btn)
        self.controls.addStretch(1)

        # The live overview on top (it takes every spare pixel; see
        # croak.gui.retrieval_views); beneath it, the run's numbers beside its
        # convergence, which on a slow retrieval says whether to wait. The full
        # pages of panels are on Analyse.
        self.pages = RetrievalPanels()
        self.readout = RetrievalReadout()
        self.convergence = ViewPanel("line")
        strip = QWidget()
        strip.setFixedHeight(_STRIP_HEIGHT)
        row = QHBoxLayout(strip)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(24)
        row.addWidget(self.readout, stretch=3)
        row.addWidget(self.convergence, stretch=2)
        self.set_plot_area(self.pages, strip)
        self._update_extras_readout(None)

        # every group exists now: show the slab or the crystal (none loaded yet)
        self._update_medium_groups()
        self.apply_help()
        # Remember the Retrieve combo's help tooltip so the B-spline lock can
        # swap in an explanation and restore it afterwards.
        self._mode_tip = self.mode_combo.toolTip()
        self._update_solver_caps()

    def _on_solver_changed(self, value):
        p = self.state.retrieve
        was = reg_family(p.solver)
        p.solver = value
        now = reg_family(value)
        if now != was:
            # The families minimise different objectives (R + lambda*P against
            # R^2 + lambda*P), so a weight carried across is off by about 1/2R
            # — three orders of magnitude at a good trace error, which shows up
            # as an LM run that is visibly over-regularised for no stated
            # reason. Remember what was in use, restore this family's own.
            self._reg_by_family[was] = (p.reg_spectrum, p.reg_amp)
            p.reg_spectrum, p.reg_amp = self._reg_by_family.get(
                now, reg_defaults(value)
            )
            for w, v in (
                (self.reg_spectrum_spin, p.reg_spectrum),
                (self.reg_amp_spin, p.reg_amp),
            ):
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
            self.set_status(
                f"Regularisation rescaled for the {now} objective: "
                f"λ spectrum {p.reg_spectrum:.3g}, λ amp {p.reg_amp:.3g}."
            )
        self._update_solver_caps()

    def _on_basis_changed(self, text):
        self.state.retrieve.phase_basis = (
            "bspline" if text == "B-spline" else "pointwise"
        )
        self._update_solver_caps()

    def _initial_guess_label(self) -> str:
        """Return the one GUI label represented by the stored guess flags."""
        p = self.state.retrieve
        enabled = [
            label
            for label, attr in _INITIAL_GUESSES.items()
            if attr is not None and bool(getattr(p, attr))
        ]
        # Old session files could persist several independent checkboxes. Keep
        # the first stored choice visible; selecting any combo entry immediately
        # rewrites the state into the new mutually-exclusive representation.
        return enabled[0] if enabled else next(iter(_INITIAL_GUESSES))

    def _on_initial_guess_changed(self, label: str) -> None:
        """Store one initial condition and clear every competing condition."""
        selected = _INITIAL_GUESSES[label]
        p = self.state.retrieve
        for attr in (
            "tl_init",
            "random_init",
            "perfect_init",
            "truth_init",
            "reuse_result",
        ):
            setattr(p, attr, attr == selected)
        self.perfect_fwhm_spin.setEnabled(selected == "perfect_init")

    # -- the SHG crystal and the beam geometry --------------------------------
    # For an SHG trace these two groups replace "Dispersive propagation": the
    # crystal shares its on/off switch and thickness with the slab of PG/SD, and
    # "Beam geometry" is the one place the crossing angle is set.
    def _build_crystal_groups(self) -> None:
        p = self.state.retrieve
        self.crystal_box, form = group("Nonlinear crystal")
        self.crystal_check = check(
            "Model the crystal", p.dispersive, self._on_crystal_enabled
        )
        form.addRow(self.crystal_check)
        self.crystal_combo = combo(
            list(crystals.CRYSTALS), p.crystal, self._crystal_setter("crystal", str)
        )
        form.addRow("Crystal", self.crystal_combo)
        # the same ranges as the slab's thickness and the focal mixture's focal
        # length, which drive the same settings
        self.crystal_thickness_spin = dspin(
            0, 1000, p.thickness_um, self._on_crystal_thickness_changed, decimals=1
        )
        form.addRow("Thickness (µm)", self.crystal_thickness_spin)
        self.cut_angle_spin = dspin(
            0,
            90,
            p.cut_angle_deg,
            self._crystal_setter("cut_angle_deg", float),
            decimals=2,
        )
        form.addRow("Cut angle θc (°)", self.cut_angle_spin)
        self.angle_mode_combo = combo(
            list(_ANGLE_MODES),
            _label(_ANGLE_MODES, p.angle_mode),
            self._on_angle_mode_changed,
        )
        form.addRow("Angle set by", self.angle_mode_combo)
        self.phase_match_spin = dspin(
            200,
            5000,
            p.phase_match_nm,
            self._crystal_setter("phase_match_nm", float),
            decimals=1,
        )
        form.addRow("Phase-matched λ (nm)", self.phase_match_spin)
        self.tilt_spin = dspin(
            -60,
            60,
            p.tilt_deg,
            self._crystal_setter("tilt_deg", float),
            decimals=2,
            step=0.1,
        )
        form.addRow("External tilt γ (°)", self.tilt_spin)
        self.polarization_combo = combo(
            list(_POLARIZATIONS),
            _label(_POLARIZATIONS, p.polarization),
            self._on_polarization_changed,
        )
        form.addRow("Polarisation", self.polarization_combo)
        self.delayed_beam_combo = combo(
            list(_DELAYED_BEAMS),
            _label(_DELAYED_BEAMS, p.delayed_beam),
            lambda v: self._set_crystal("delayed_beam", _DELAYED_BEAMS[v]),
        )
        form.addRow("Delayed beam", self.delayed_beam_combo)
        self.crystal_readout = QLabel()
        self.crystal_readout.setWordWrap(True)
        form.addRow(self.crystal_readout)
        self.controls.addWidget(self.crystal_box)

        self.geometry_box, form = group("Beam geometry")
        self.separation_spin = dspin(
            0,
            1000,
            p.beam_separation_mm,
            self._crystal_setter("beam_separation_mm", float),
            decimals=2,
            step=0.5,
        )
        form.addRow("Beam separation (mm)", self.separation_spin)
        self.geometry_f_spin = dspin(
            1, 10000, p.focal_f_mm, self._on_geometry_f_changed, decimals=1
        )
        form.addRow("Focal length (mm)", self.geometry_f_spin)
        self.beam_diameter_spin = dspin(
            0.01,
            100,
            p.beam_diameter_mm,
            self._crystal_setter("beam_diameter_mm", float),
            decimals=2,
            step=0.1,
        )
        form.addRow("Beam diameter (mm)", self.beam_diameter_spin)
        self.shg_smearing_check = check(
            "Model the delay smearing", p.smearing, self._on_shg_smearing_changed
        )
        form.addRow(self.shg_smearing_check)
        self.geometry_readout = QLabel()
        self.geometry_readout.setWordWrap(True)
        form.addRow(self.geometry_readout)
        self.controls.addWidget(self.geometry_box)

    def _crystal_setter(self, name: str, kind):
        """Return a handler that stores ``kind(value)`` as ``name`` and refreshes."""
        return lambda v: self._set_crystal(name, kind(v))

    def _set_crystal(self, name: str, value) -> None:
        setattr(self.state.retrieve, name, value)
        self._refresh_crystal()

    def _on_crystal_enabled(self, value) -> None:
        self.dispersive_check.blockSignals(True)
        self.dispersive_check.setChecked(bool(value))
        self.dispersive_check.blockSignals(False)
        self._on_dispersive_changed(value)
        self._refresh_crystal()

    def _on_crystal_thickness_changed(self, value: float) -> None:
        # the slab's thickness control drives the same parameter; keep it in step
        self.thickness_spin.blockSignals(True)
        self.thickness_spin.setValue(value)
        self.thickness_spin.blockSignals(False)
        self._on_thickness_changed(value)
        self._refresh_crystal()

    def _on_angle_mode_changed(self, label: str) -> None:
        self._set_crystal("angle_mode", _ANGLE_MODES[label])

    def _on_polarization_changed(self, label: str) -> None:
        self._set_crystal("polarization", _POLARIZATIONS[label])

    def _on_geometry_f_changed(self, value: float) -> None:
        self.state.retrieve.focal_f_mm = float(value)
        self.focal_f_spin.blockSignals(True)
        self.focal_f_spin.setValue(value)
        self.focal_f_spin.blockSignals(False)
        self._refresh_crystal()

    def _on_shg_smearing_changed(self, value) -> None:
        self._on_smearing_changed(value)
        self._refresh_crystal()

    def _gate_shg_smearing(self, params: set[str]) -> None:
        """Enable SHG smearing for crossing beams and a solver (``params``) for it."""
        crossing = self.state.retrieve.beam_separation_mm > 0
        self.shg_smearing_check.setEnabled(crossing and "smearing" in params)

    def _on_focal_f_changed(self, value: float) -> None:
        self.state.retrieve.focal_f_mm = float(value)
        self.geometry_f_spin.blockSignals(True)
        self.geometry_f_spin.setValue(value)
        self.geometry_f_spin.blockSignals(False)
        self._refresh_crystal()

    def _is_shg(self) -> bool:
        td = self.state.tracedata
        return td is not None and getattr(td, "interaction", "") == "shg"

    def _update_medium_groups(self) -> None:
        """Show the crystal and beam geometry for SHG, the material slab otherwise."""
        shg = self._is_shg()
        # set_applicable, so that a search in the form does not bring them back
        self.disp_box.set_applicable(not shg)
        self.smear_box.set_applicable(not shg)  # SHG's smearing is in Beam geometry
        self.focal_box.set_applicable(not shg)  # the focal mixture is PG/SD's
        self.crystal_box.set_applicable(shg)
        self.geometry_box.set_applicable(shg)
        self._switch_off_carried_models(shg)
        if shg:
            # thickness, focal length and the switch are shared with the slab and
            # the focal mixture, which may have changed them
            p = self.state.retrieve
            for spinbox, value in (
                (self.crystal_thickness_spin, p.thickness_um),
                (self.geometry_f_spin, p.focal_f_mm),
                (self.beam_diameter_spin, p.beam_diameter_mm),
            ):
                spinbox.blockSignals(True)
                spinbox.setValue(value)
                spinbox.blockSignals(False)
            for checkbox, flag in (
                (self.crystal_check, p.dispersive),
                (self.shg_smearing_check, p.smearing),
            ):
                checkbox.blockSignals(True)
                checkbox.setChecked(flag)
                checkbox.blockSignals(False)
            self._refresh_crystal()

    def _switch_off_carried_models(self, shg: bool) -> None:
        """Switch off a model set up for the other kind of trace, and say so.

        The focal mixture is PG/SD's: left on for SHG data it would fail the
        run, and its box is hidden. The smearing switch is shared, but PG/SD
        build the kernel from the mask and SHG from the beams, so a switch
        carried from one kind of trace to the other would model a blur from
        settings the user never entered for it: it is switched off when the
        trace changes kind (with no trace, the PG/SD group is the one shown).
        """
        td = self.state.tracedata
        if td is None:
            return  # keep the last trace's kind until the next one arrives
        was_shg = self._shown_interaction == "shg"
        self._shown_interaction = td.interaction
        p = self.state.retrieve
        if shg and p.focal:
            self.focal_check.setChecked(False)
            self.set_status(
                "The focal mixture is for PG/SD; switched off for this SHG trace.",
                "warn",
            )
        if p.smearing and shg != was_shg:
            self._on_smearing_changed(False)
            self.set_status(
                "The smearing was set up for SHG's beams; switched off for this "
                "PG/SD trace (set the mask under Geometrical smearing)."
                if was_shg
                else "The smearing was set up for a PG/SD mask; switched off for "
                "this SHG trace (tick Model the delay smearing under Beam "
                "geometry to model the two beams' blur).",
                "warn",
            )

    def _refresh_crystal(self) -> None:
        """Enable the controls the settings use and describe the crystal they give.

        Only while the crystal groups are shown (SHG data); showing them refreshes
        them.
        """
        td = self.state.tracedata
        if td is None or td.interaction != "shg":
            return
        p = self.state.retrieve
        tilt_mode = p.angle_mode == "tilt"
        self.tilt_spin.setEnabled(tilt_mode)
        self.phase_match_spin.setEnabled(not tilt_mode)
        crossing = p.beam_separation_mm > 0
        self.polarization_combo.setEnabled(crossing)
        self.delayed_beam_combo.setEnabled(
            crossing and p.polarization == "perpendicular"
        )
        self._update_solver_caps()  # the smearing controls depend on the beams
        self.geometry_readout.setText(self._geometry_summary(td))
        self.crystal_readout.setText(self._crystal_summary())

    def _geometry_summary(self, td: TraceData) -> str:
        """Describe the beams' crossing and delay smearing, or why there are none."""
        try:
            geometry = beam_geometry(self.state.retrieve)
        except ValueError as err:
            return f"No valid geometry: {err}"
        if geometry is None:
            return "Collinear beams: no delay smearing"
        # the same kernel the run builds (session.pipeline.smearing_kernel)
        kernel = smearing.shg_two_beam_kernel(geometry, pulse_wavelength(td))
        alpha = math.degrees(geometry.crossing_half_angle)
        return (
            f"Crossing half-angle α = {alpha:.3f}°\n"
            f"Delay smearing σ = {kernel.sigma_delta * 1e15:.2f} fs rms "
            f"({kernel.delay_fwhm * 1e15:.2f} fs FWHM)"
        )

    def _crystal_summary(self) -> str:
        """Describe the crystal the settings give, or why they give none."""
        p = self.state.retrieve
        td = self.state.tracedata
        if td is None and p.angle_mode == "tilt":
            # the refraction, and so the internal angle and the path, depend on
            # the carrier; the phase-matched wavelength is not used in this mode
            return "The internal angle and path need a trace's carrier."
        try:
            setup = crystal_setup(p)
            # without a trace, the wavelength the crystal is tuned to
            omega0 = (
                td.omega0_pulse
                if td is not None
                else 2.0 * math.pi * C / (p.phase_match_nm * 1e-9)
            )
            thickness = p.thickness_um * 1e-6
            lines = [
                f"θ inside = {math.degrees(setup.internal_angle(omega0)):.3f}°, "
                f"external tilt γ = {math.degrees(setup.external_tilt(omega0)):.3f}°",
                f"path = {setup.path_length(thickness, omega0) * 1e6:.2f} µm",
            ]
            if td is not None and thickness > 0:
                nodes = retrieval_npoints(p, td, setup, thickness)
                lines.append(f"depth nodes = {nodes}")
        except ValueError as err:
            return f"No valid crystal: {err}"
        return "\n".join(lines)

    def _on_dispersive_changed(self, value):
        # Thickness fitting is only available with dispersive propagation, so
        # refresh the capability gating when this toggles.
        self.state.retrieve.dispersive = bool(value)
        self.crystal_check.blockSignals(True)
        self.crystal_check.setChecked(bool(value))
        self.crystal_check.blockSignals(False)
        self._update_solver_caps()

    # -- coupled thickness / Δz / Npoints -----------------------------------
    # The slab integral uses ``npoints`` quadrature nodes over the thickness; a
    # constant depth step Δz means ``npoints = round(thickness / Δz)``. Holding Δz
    # while the thickness changes therefore grows npoints. Each handler updates
    # the stored param and the *derived* widget signal-safely (no feedback loop).
    def _set_npoints(self, npoints: int) -> None:
        """Store and display ``npoints`` (clamped to the spin range), signal-safe."""
        npoints = max(1, min(self.npoints_spin.maximum(), int(npoints)))
        self.state.retrieve.npoints = npoints
        self.npoints_spin.blockSignals(True)
        self.npoints_spin.setValue(npoints)
        self.npoints_spin.blockSignals(False)

    def _set_delta_z(self, delta_z_um: float) -> None:
        """Store and display Δz (clamped to the spin range), signal-safe."""
        delta_z_um = max(
            self.dz_spin.minimum(), min(self.dz_spin.maximum(), delta_z_um)
        )
        self.state.retrieve.delta_z_um = delta_z_um
        self.dz_spin.blockSignals(True)
        self.dz_spin.setValue(delta_z_um)
        self.dz_spin.blockSignals(False)

    def _on_thickness_changed(self, value: float) -> None:
        # New thickness, Δz held fixed -> grow npoints to keep the step constant.
        self.state.retrieve.thickness_um = value
        dz = self.state.retrieve.delta_z_um
        if value > 0 and dz > 0:
            self._set_npoints(round(value / dz))

    def _on_dz_changed(self, value: float) -> None:
        # New step, thickness held fixed -> recompute npoints.
        self.state.retrieve.delta_z_um = value
        thickness = self.state.retrieve.thickness_um
        if value > 0 and thickness > 0:
            self._set_npoints(round(thickness / value))

    def _on_npoints_changed(self, value: int) -> None:
        # Explicit npoints override, thickness held fixed -> back-compute Δz so the
        # displayed step matches the actual node spacing.
        self.state.retrieve.npoints = int(value)
        thickness = self.state.retrieve.thickness_um
        if value > 0 and thickness > 0:
            self._set_delta_z(thickness / value)

    def _on_smearing_changed(self, value):
        # Fitting the smearing width is only available once the kernel is modelled.
        self.state.retrieve.smearing = bool(value)
        # one switch shown in two groups (the mask's for PG/SD, Beam geometry's
        # for SHG): keep both boxes in step whichever changed it
        for box in (self.smearing_check, self.shg_smearing_check):
            box.blockSignals(True)
            box.setChecked(bool(value))
            box.blockSignals(False)
        # The reduced kernel and the explicit focal mixture are two models of
        # the same physics — never both. Enabling one disarms the other.
        if bool(value) and self.state.retrieve.focal:
            self.focal_check.setChecked(False)
        self._update_solver_caps()

    def _on_focal_changed(self, value):
        self.state.retrieve.focal = bool(value)
        if bool(value) and self.state.retrieve.smearing:
            self._on_smearing_changed(False)
        self._update_solver_caps()

    def _on_collection_changed(self, value):
        self.state.retrieve.collection = str(value)
        # The manual hole diameter only matters in manual mode.
        self.collection_diam_spin.setEnabled(str(value) == "manual")

    def _scan_path(self) -> str | None:
        """Loaded scan file, for a collection model rebuilt from its record.

        Simulated sessions carry their file on ``state.simulated`` (the
        experimental loader's ``state.load.frog_path`` stays empty), so fall
        through to it — otherwise ``collection="file"`` cannot resolve.
        """
        path = (
            getattr(self.state.load, "frog_path", "")
            or getattr(self.state.simulated, "frog_path", "")
            or None
        )
        return path

    def _apply_frame_auto(self) -> None:
        """Set the spectral-frame exponent from the model and the spectrum source.

        ``p = p_model - p_source``: the mixture's field is on-axis (1), a 1-D
        kernel's the collection-weighted effective one (≈0.5 at the production
        geometry); an integrated reference spectrum sits at 0, the on-axis
        ``beamlet_reimaged`` one at 1. Only acts while the auto box is checked;
        the spin is greyed out then so the rule is visible.
        """
        auto = self.frame_auto_check.isChecked()
        self.frame_p_spin.setEnabled(not auto)
        if not auto:
            return
        p = self.state.retrieve
        source = getattr(self.state.simulated, "spectrum_source", "beamlet")
        p_source = 1.0 if source == "beamlet_reimaged" else 0.0
        p_model = 1.0 if p.focal else 0.5
        p.spectrum_frame_p = p_model - p_source
        self.frame_p_spin.setValue(p.spectrum_frame_p)

    def _scan_window(self) -> str | None:
        """Which collection hole of a multi-window simulated scan is loaded.

        Forwarded with the scan path so ``collection="file"`` rebuilds the
        aperture of the window actually retrieved (``Iω_win_5`` is a 2.0 mm
        hole on the campaign files, ``Iω_win`` the 0.5 mm one); ``None`` for
        experimental sessions.
        """
        if getattr(self.state.load, "frog_path", ""):
            return None
        return getattr(self.state.simulated, "window_key", None) or None

    # -- coupled hole diameter / spacing / σ delay ---------------------------
    # The delay-offset width of a square BOXCARS mask is proportional to the mask
    # ratio d/D with d = (spacing + D)/2 (see :mod:`croak.smearing`), so the three
    # controls are one degree of freedom viewed three ways. The geometry is the
    # stored truth; σ is a derived readout that can also be edited to drive the
    # spacing, mirroring the Δz ↔ Npoints coupling above.
    def _smear_interaction(self) -> str:
        """Interaction the kernel is built for; PG unless the data says otherwise."""
        td = self.state.tracedata
        return getattr(td, "interaction", "pg") if td is not None else "pg"

    def _smear_wavelength(self) -> float:
        """Carrier wavelength (m) for the kernel: the measurement's when loaded."""
        td = self.state.tracedata
        if td is not None and getattr(td, "omega0_pulse", 0.0):
            return 2.0 * math.pi * C / td.omega0_pulse
        return 260e-9  # deep-UV default, matching the reference instrument

    def _refresh_smear_sigma(self) -> None:
        """Recompute and display σ from the current geometry, signal-safe."""
        p = self.state.retrieve
        if self._smear_interaction() == "shg":
            # the mask geometry describes PG/SD's three arms; SHG's two beams are
            # in Beam geometry, which shows their width
            return
        sigma_fs = (
            smearing.square_boxcars_delay_width(
                self._smear_interaction(),
                hole_diameter=p.smear_hole_diameter_mm * 1e-3,
                hole_spacing=p.smear_hole_spacing_mm * 1e-3,
                wavelength=self._smear_wavelength(),
            )
            * 1e15
        )
        p.smear_sigma_delay_fs = sigma_fs
        self.smear_sigma_spin.blockSignals(True)
        self.smear_sigma_spin.setValue(sigma_fs)
        self.smear_sigma_spin.blockSignals(False)

    def _on_hole_diameter_changed(self, value: float) -> None:
        self.state.retrieve.smear_hole_diameter_mm = value
        self._refresh_smear_sigma()

    def _on_hole_spacing_changed(self, value: float) -> None:
        self.state.retrieve.smear_hole_spacing_mm = value
        self._refresh_smear_sigma()

    def _on_smear_sigma_changed(self, value: float) -> None:
        # Explicit width override -> back-compute the edge-to-edge spacing, holding
        # the hole diameter fixed. Widths below the geometric floor (holes touching)
        # are unreachable, so the spacing clamps at zero and σ is re-displayed.
        p = self.state.retrieve
        p.smear_sigma_delay_fs = value
        try:
            spacing = smearing.square_boxcars_spacing(
                self._smear_interaction(),
                hole_diameter=p.smear_hole_diameter_mm * 1e-3,
                sigma_delta=value * 1e-15,
                wavelength=self._smear_wavelength(),
            )
        except ValueError:
            return
        spacing_mm = max(
            self.hole_spacing_spin.minimum(),
            min(self.hole_spacing_spin.maximum(), spacing * 1e3),
        )
        p.smear_hole_spacing_mm = spacing_mm
        self.hole_spacing_spin.blockSignals(True)
        self.hole_spacing_spin.setValue(spacing_mm)
        self.hole_spacing_spin.blockSignals(False)
        self._refresh_smear_sigma()

    # -- geometry from the simulated file -----------------------------------
    def apply_simulated_geometry(self, geom) -> str:
        """Adopt a simulated scan's recorded geometry; return what changed.

        Called when a simulated scan is loaded interactively (not on session
        restore, where the saved settings win). It sets the slab thickness to
        the propagation distance of the selected slice, and the smearing mask
        to the one the simulation actually used.

        These are the two settings a user cannot check by looking at the trace,
        and getting them wrong is quiet: a kernel built from the wrong hole
        spacing cost ~2% of retrieved duration in one sweep while *improving*
        the trace error, and a thickness that does not match the slice mis-fits
        the dispersion in the same undetectable way. Where the file does not
        record the mask (anything written before the simulator stored it), the
        returned message says so rather than leaving the impression that the
        displayed numbers came from the file.
        """
        if geom is None:
            return ""
        p = self.state.retrieve
        parts = []
        if geom.thickness_um is not None and geom.thickness_um > 0:
            if abs(geom.thickness_um - p.thickness_um) > 1e-6:
                self._on_thickness_changed(geom.thickness_um)  # also sets npoints
                parts.append(f"thickness {geom.thickness_um:.3g} µm")
        if geom.has_mask:
            changed = (
                abs(geom.mask_diameter_mm - p.smear_hole_diameter_mm) > 1e-9
                or abs(geom.mask_spacing_mm - p.smear_hole_spacing_mm) > 1e-9
            )
            p.smear_hole_diameter_mm = geom.mask_diameter_mm
            p.smear_hole_spacing_mm = geom.mask_spacing_mm
            if changed:
                parts.append(
                    f"mask D = {geom.mask_diameter_mm:.3g} mm, "
                    f"gap {geom.mask_spacing_mm:.3g} mm"
                )
        if geom.layout is not None and geom.layout != p.smear_layout:
            p.smear_layout = geom.layout
            parts.append(f"kernel layout {geom.layout}")
        if geom.f_foc_mm is not None and geom.f_foc_mm > 0:
            if abs(geom.f_foc_mm - p.focal_f_mm) > 1e-6:
                parts.append(f"focal length {geom.f_foc_mm:.4g} mm")
            p.focal_f_mm = geom.f_foc_mm
        self._seed_widgets()
        self._refresh_smear_sigma()
        if not geom.has_mask:
            note = (
                "the file does not record the mask geometry — check the hole "
                "diameter and spacing by hand"
            )
            return (
                f"From the scan: {', '.join(parts)}; {note}."
                if parts
                else (f"Note: {note}.")
            )
        return f"From the scan: {', '.join(parts)}." if parts else ""

    def _update_solver_caps(self):
        """Grey out option groups the selected algorithm cannot use.

        Capabilities come from the solver's constructor signature (see
        :func:`croak.retrieve.algorithm_params`) — e.g. COPRA/COPRA-jax take no
        regularisation, and only the AD/global solvers take a phase basis or the
        global-search settings.
        """
        try:
            params = algorithm_params(self.state.retrieve.solver)
        except ValueError:
            return
        self.reg_box.setEnabled(
            bool({"reg_amp", "reg_phase", "reg_spectrum", "reg_time"} & params)
        )
        # The temporal penalty is only on the build_parameterisation solvers
        # (LBFGS-AD / cma-es); grey just those controls where unsupported.
        has_time = "reg_time" in params
        self.reg_time_spin.setEnabled(has_time)
        self.reg_time_lo_spin.setEnabled(has_time)
        self.reg_time_hi_spin.setEnabled(has_time)
        self.disp_box.setEnabled("material" in params)
        self.crystal_box.setEnabled("material" in params)
        # Geometrical smearing needs the incoherent quadrature sum. COPRA's LOCAL
        # projection cannot represent it — there is no single signal whose
        # modulus the measurement constrains — but its GLOBAL stage is a descent
        # and can, so copra-jax accepts the kernel and applies it there only
        # (the NumPy copra and the hand-written adjoints do not take it at all).
        # Capability comes from the constructor signature, so this follows
        # automatically.
        self.smear_box.setEnabled("smearing" in params)
        self._gate_shg_smearing(params)
        # The explicit chromatic focal mixture rides the same capability
        # mechanism: only solvers whose constructors take `focal` can model it.
        self.focal_box.setEnabled("focal" in params)
        # COPRA-only: the local/global split does not exist for the others.
        self.copra_local_check.setEnabled("stall_patience" in params)
        # Extra fitted parameters: the AD/LM solvers (lbfgs-ad, lm, lm-optx) and
        # the global cma-es accept them. Thickness
        # fitting additionally needs dispersive propagation enabled, through a
        # PG/SD slab. The smearing width likewise needs a kernel to scale.
        has_fit_thickness = "fit_thickness" in params
        has_fit_tau0 = "fit_tau0" in params
        has_fit_smearing = "fit_smearing" in params
        self.extra_box.setEnabled(has_fit_thickness or has_fit_tau0 or has_fit_smearing)
        # A crystal's thickness is not fitted yet (issue #26). Untick the box
        # rather than leave it greyed and ticked: the session would warn that the
        # ticked fit is not applied.
        crystal = self._is_shg() and self.state.retrieve.dispersive
        if crystal:
            self.fit_thickness_check.setChecked(False)
        self.fit_thickness_check.setEnabled(
            has_fit_thickness and self.state.retrieve.dispersive and not crystal
        )
        self.fit_tau0_check.setEnabled(has_fit_tau0)
        # the width needs a kernel: for SHG, crossing beams
        has_kernel = self.state.retrieve.smearing and (
            not self._is_shg() or self.state.retrieve.beam_separation_mm > 0
        )
        self.fit_smearing_check.setEnabled(has_fit_smearing and has_kernel)
        # Two-phase polish is a local-solver option; the global cma-es frees the
        # extras from the start, so it has no `polish` argument.
        self.polish_check.setEnabled(
            "polish" in params
            and (has_fit_thickness or has_fit_tau0 or has_fit_smearing)
        )
        self.tau0_bound_spin.setEnabled("tau0_bound" in params and has_fit_tau0)
        self.delay_origin_combo.setEnabled("delay_origin" in params)
        self.romega_check.setEnabled("R_omega" in params)
        # Reduced phase basis (AD + global solvers); nodes only matter for B-spline.
        has_basis = "phase_basis" in params
        self.basis_combo.setEnabled(has_basis)
        is_spline = has_basis and self.state.retrieve.phase_basis == "bspline"
        self.nodes_spin.setEnabled(is_spline)
        # The B-spline basis is inherently phase-only (amplitude held fixed), so
        # lock the Retrieve control to "Phase only" while it is active — without
        # touching the stored amp+phase choice, which is restored on switch-back.
        self.mode_combo.blockSignals(True)
        if is_spline:
            self.mode_combo.setCurrentText("Phase only")
            self.mode_combo.setEnabled(False)
            self.mode_combo.setToolTip(
                "Locked to phase-only: the B-spline basis parameterises the phase "
                "and holds the amplitude fixed. Switch Phase basis to Pointwise to "
                "retrieve the amplitude too."
            )
        else:
            self.mode_combo.setCurrentText(
                "Amp. + phase" if self.state.retrieve.full else "Phase only"
            )
            self.mode_combo.setEnabled("phase_only" in params)
            self.mode_combo.setToolTip(getattr(self, "_mode_tip", ""))
        self.mode_combo.blockSignals(False)
        # Global-search settings only apply to the evolution-strategy retriever.
        self.global_box.setEnabled("popsize" in params)

    def _seed_widgets(self):
        """Push every retrieval parameter into its widget (signal-safe)."""
        p = self.state.retrieve
        combos = {
            self.solver_combo: p.solver,
            self.mode_combo: "Amp. + phase" if p.full else "Phase only",
            self.basis_combo: "B-spline" if p.phase_basis == "bspline" else "Pointwise",
            self.material_combo: p.material,
            self.strategy_combo: p.cma_strategy,
            self.smear_layout_combo: p.smear_layout,
            self.collection_combo: p.collection,
            self.collection_mode_combo: p.collection_mode,
            self.delay_origin_combo: p.delay_origin,
            self.guess_combo: self._initial_guess_label(),
        }
        for w, val in combos.items():
            w.blockSignals(True)
            w.setCurrentText(str(val))
            w.blockSignals(False)
        # Also normalise older sessions that stored several independent guess
        # checkboxes before this control became a single exclusive selector.
        self._on_initial_guess_changed(self.guess_combo.currentText())
        self.collection_diam_spin.setEnabled(p.collection == "manual")
        checks = {
            self.romega_check: p.R_omega,
            self.copra_local_check: p.copra_stall_patience > 1000,
            self.live_check: p.live_preview,
            self.dispersive_check: p.dispersive,
            self.fit_thickness_check: p.fit_thickness,
            self.fit_tau0_check: p.fit_tau0,
            self.fit_smearing_check: p.fit_smearing,
            self.smearing_check: p.smearing,
            self.focal_check: p.focal,
            self.polish_check: p.polish_two_phase,
            self.pf_lam: p.post_filter_lam,
            self.pf_tau: p.post_filter_tau,
        }
        for w, val in checks.items():
            w.blockSignals(True)
            w.setChecked(bool(val))
            w.blockSignals(False)
        self._update_solver_caps()
        spins = {
            self.maxiters_spin: p.maxiters,
            self.reltol_spin: round(math.log10(p.reltol)),
            self.abstol_spin: round(math.log10(p.abstol)),
            self.perfect_fwhm_spin: p.perfect_init_fs,
            self.thickness_spin: p.thickness_um,
            self.dz_spin: p.delta_z_um,
            self.npoints_spin: p.npoints,
            self.hole_diameter_spin: p.smear_hole_diameter_mm,
            self.hole_spacing_spin: p.smear_hole_spacing_mm,
            self.smear_sigma_spin: p.smear_sigma_delay_fs,
            self.smear_scale_spin: p.smear_scale,
            self.smear_nodes_spin: p.smear_nodes,
            self.focal_f_spin: p.focal_f_mm,
            self.collection_diam_spin: p.collection_diam_mm,
            self.frame_p_spin: p.spectrum_frame_p,
            self.tau0_bound_spin: p.tau0_bound_fs * 1e3,
            self.reg_amp_spin: p.reg_amp,
            self.reg_phase_spin: p.reg_phase,
            self.reg_spectrum_spin: p.reg_spectrum,
            self.reg_time_spin: p.reg_time,
            self.reg_time_lo_spin: p.reg_time_lo_fs,
            self.reg_time_hi_spin: p.reg_time_hi_fs,
            self.nodes_spin: p.n_nodes,
            self.popsize_spin: p.cma_popsize,
            self.std_init_spin: p.cma_std_init,
        }
        for w, val in spins.items():
            w.blockSignals(True)
            w.setValue(val)
            w.blockSignals(False)
        self._seed_crystal_widgets()
        self._update_solver_caps()

    def _seed_crystal_widgets(self) -> None:
        """Push the crystal and beam-geometry settings into their widgets."""
        p = self.state.retrieve
        values = {
            self.crystal_check: p.dispersive,
            self.crystal_combo: p.crystal,
            self.crystal_thickness_spin: p.thickness_um,
            self.cut_angle_spin: p.cut_angle_deg,
            self.angle_mode_combo: _label(_ANGLE_MODES, p.angle_mode),
            self.phase_match_spin: p.phase_match_nm,
            self.tilt_spin: p.tilt_deg,
            self.polarization_combo: _label(_POLARIZATIONS, p.polarization),
            self.delayed_beam_combo: _label(_DELAYED_BEAMS, p.delayed_beam),
            self.separation_spin: p.beam_separation_mm,
            self.geometry_f_spin: p.focal_f_mm,
            self.beam_diameter_spin: p.beam_diameter_mm,
            self.shg_smearing_check: p.smearing,
        }
        for w, val in values.items():
            w.blockSignals(True)
            if isinstance(val, bool):
                w.setChecked(val)
            elif isinstance(val, str):
                w.setCurrentText(val)
            else:
                w.setValue(val)
            w.blockSignals(False)
        self._update_medium_groups()

    def _reset_defaults(self):
        """Restore the default retrieval settings (as if re-initialised)."""
        from .state import RetrieveParams

        defaults = RetrieveParams()
        for f in RetrieveParams.__dataclass_fields__:
            setattr(self.state.retrieve, f, getattr(defaults, f))
        self._seed_widgets()
        self.set_status("Retrieval settings reset to defaults.")

    def on_enter(self):
        if self.state.tracedata is None:
            self.set_status("Preprocess a trace first.")
            return
        # The smearing width depends on the measurement's carrier, which is only
        # known once a trace is loaded — refresh the readout so it always shows the
        # width the forward model will actually use.
        self._refresh_smear_sigma()
        self._update_medium_groups()
        self._update_solver_caps()
        # If a result already exists (navigated back/forward, or a restored
        # session) but this stage hasn't drawn it, restore the view so it is
        # clear the retrieval is still valid — no re-run needed to proceed.
        if self.state.result is not None and self._base_result is None:
            self._base_result = self.state.result
            self.retarget_btn.setEnabled(True)
            self.pf_lam.setEnabled(True)
            self.pf_tau.setEnabled(True)
            self._update_view()

    # -- retrieval ----------------------------------------------------------
    def _seeded_extras(self, seed) -> str:
        """Describe the extra parameters warm-started from ``seed`` (may be empty).

        Reports only what actually changes: an extra is warm-started when it is
        being fitted again *and* the previous run fitted it, so the rule lives
        once in :func:`~croak.session.pipeline.extra_param_centres` and this
        compares its warm centres against the cold (nominal) ones.
        """
        p = self.state.retrieve
        nominal = extra_param_centres(p, None)
        warm = extra_param_centres(p, seed)
        parts = []
        if warm[0] != nominal[0]:
            parts.append(f"thickness {warm[0] / 1e-6:.2f} µm")
        if warm[1] != nominal[1]:
            parts.append(f"τ₀ {warm[1] / 1e-15:.2f} fs")
        if warm[2] != nominal[2]:
            parts.append(f"smearing ×{warm[2]:.3f}")
        return ", ".join(parts)

    def _run(self):
        td = self.state.tracedata
        if td is None:
            self.set_status("No trace to retrieve.")
            return
        p = self.state.retrieve
        truth = self.state.truth
        if p.truth_init and (truth is None or truth.Eomega is None):
            self.set_status(
                "Truth initialisation needs a known complex field; load a "
                "ModelPNPS file containing the complex Eω datasets."
            )
            return
        # "Reuse previous result" warm-starts the run from the last result: its
        # spectrum as the initial guess, and the extras it fitted as their
        # starting centres (see session.pipeline.extra_param_centres).
        guess_override = extras_seed = None
        if p.reuse_result:
            r = self.state.result
            if r is not None and r.spectrum.shape[0] == td.grid.n:
                guess_override, extras_seed = r.spectrum, r
                seeded = self._seeded_extras(r)
                if seeded:
                    self.set_status(f"Reusing the previous result; seeded {seeded}.")
            else:
                self.set_status(
                    "No compatible previous result to reuse; using the default guess."
                )
        self.set_running(True)
        self.retarget_btn.setEnabled(False)
        self._conv_timer.stop()
        self.advice.clear()
        self.pages.clear()
        self.convergence.show_view(convergence_view([]))
        self._worker = RetrievalWorker(
            td,
            p,
            guess_override=guess_override,
            extras_seed=extras_seed,
            truth=truth,
            preview=p.live_preview,
            scan_path=self._scan_path(),
            scan_window=self._scan_window(),
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.preview.connect(self._on_preview)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.stopped.connect(self._on_stopped)
        self._worker.failed.connect(self._on_failed)
        self._worker.notice.connect(lambda text: self.set_status(text, "warn"))
        self._errors: list[float] = []
        # Blank the read-out rather than leaving the previous run's numbers on
        # screen; the extras block shows what this run starts from.
        self.readout.clear()
        self.readout.set_scalars({"iteration": "0", "elapsed": "0.0 s"})
        self._update_extras_readout(None)
        self._elapsed = None
        self._t0 = time.perf_counter()
        self._elapsed_timer.start()
        self._worker.start()

    def _stop(self):
        if self._worker is not None:
            self._worker.request_stop()

    def act(self, kind: str) -> bool:
        """Retrieve or stop from the window's primary action (never moves on)."""
        if kind == "retrieve":
            self._run()
            return False
        if kind == "stop":
            self._stop()
            return False
        return super().act(kind)

    def _on_progress(self, iteration, R, best_R):
        self._errors.append(R)
        # Cheap: this fires every iteration and has no processed result to draw on.
        self.readout.set_scalars({"iteration": str(iteration), "error": f"{R:.4%}"})
        # Animate the convergence curve at most every _CONVERGENCE_REDRAW_MS,
        # however fast the iterations come.
        if not self._conv_timer.isActive():
            self._conv_timer.start()

    def _draw_convergence(self) -> None:
        """Show the run's error history so far (debounced by ``_conv_timer``)."""
        if self._errors:
            self.convergence.show_view(convergence_view(self._errors))

    def _on_preview(self, result):
        """Show a throttled in-progress result on the pages.

        Mirrors :meth:`_update_view` but for a transient snapshot: no post-filter,
        and the result is not stored as the session result. ``process_result``
        divides by the wavelength axis, which has a zero crossing on the centred
        grid — harmless for the live panels, so the divide warning is suppressed.
        The processed result is built here and shared with the pages and the
        read-out instead of being derived twice.
        """
        td = self.state.tracedata
        if td is None:
            return
        energy = self.state.load.energy_j or None
        started = time.perf_counter()
        with np.errstate(divide="ignore", invalid="ignore"):
            pr = process_result(
                result, measured=td.trace, Iomega_meas=td.Iomega, energy=energy
            )
        # Snapshots carry the extras the solver has reached, so they move live too.
        self._show(result, pr)
        if self._worker is not None:
            # Processing and presenting ran on the GUI thread (holding the GIL):
            # tell the worker what it cost so the cadence keeps within its duty.
            self._worker.report_preview_cost(time.perf_counter() - started)

    def _on_finished(self, result, elapsed):
        self._finalise(result, elapsed)

    def _on_stopped(self, result, elapsed):
        """Adopt the partial result captured at the user's Stop and show it.

        The retrieval was aborted mid-run, so the snapshot is a legitimate (if
        non-converged) result: store it, enable Save/post-filters, and keep its
        full plot on screen, saying that it is a stopped run's.
        """
        self._finalise(result, elapsed)
        self.set_status("Stopped: the run's latest result is kept.")

    def _finalise(self, result, elapsed):
        """Shared completion path for a finished or stopped retrieval."""
        # An SHG trace is invariant under E(t) -> E*(-t), so the solver returns
        # whichever of the two branches it landed in. When the session carries a
        # known pulse (synthetic or simulated), settle the ambiguity in its favour
        # here — before anything derives from the result — so the plot overlay,
        # the read-out and the reported GDD/TOD sign all describe the same branch.
        if self.state.truth is not None:
            result, _ = resolve_time_direction(result, self.state.truth)
        self._base_result = result
        # The worker timed the run itself; prefer its value over the ticking clock.
        self._elapsed = float(elapsed)
        self._elapsed_timer.stop()
        self.set_running(False)
        self.retarget_btn.setEnabled(True)
        self.pf_lam.setEnabled(True)
        self.pf_tau.setEnabled(True)
        self._update_view()

    def _on_post_filter(self, _=None):
        self.state.retrieve.post_filter_lam = self.pf_lam.isChecked()
        self.state.retrieve.post_filter_tau = self.pf_tau.isChecked()
        self._update_view()

    def overview(self) -> plotting.RetrievalPlotData | None:
        """The current retrieval as the overview's plot data (``None`` before one)."""
        if self.state.result is None:
            return None
        return self._plot_data(self.state.result, self.state.processed)

    def _plot_data(self, result, pr) -> plotting.RetrievalPlotData:
        """Bundle ``result`` and its processed form for the panels.

        Draws against the session's trace data (measured trace, independent
        spectrum, wavelength window), the known truth if any, and the pulse energy,
        with the display settings' spectral axis and logarithmic range, which the
        figures drawn from it (Analyse's pages, the saved ``retrieval.pdf``) follow.
        """
        td = self.state.tracedata
        if td is None:
            raise RuntimeError("no trace data to plot the retrieval against")
        display = current_display()
        return plotting.retrieval_plot_data(
            result,
            measured=td.trace,
            Iomega_meas=td.Iomega,
            lam_min=td.lam_min,
            lam_max=td.lam_max,
            truth=self.state.truth,
            energy=self.state.load.energy_j or None,
            processed=pr,
            spectral_axis="wavelength" if display.axis == "wavelength" else "frequency",
            tracedb=display.db_range,
        )

    def _show(self, result, pr) -> None:
        """Show ``result`` on the pages and refresh the numeric read-out from ``pr``."""
        self.pages.set_data(self._plot_data(result, pr))
        self._update_pulse_readout(pr)
        self._update_extras_readout(result)
        self._update_truth_error_readout(result, self.state.truth)

    def _update_view(self):
        """(Re)apply the post-filters to the stored result and redraw — no re-run."""
        if self._base_result is None:
            return
        td = self.state.tracedata
        if td is None:
            return
        # window to the measurement λm/τm ranges (not the full grid/trace extent)
        lam_lims = td.lamm_lims if self.pf_lam.isChecked() else None
        tau_lims = td.tau_lims if self.pf_tau.isChecked() else None
        if lam_lims is None and tau_lims is None:
            result = self._base_result
        else:
            result = post_filter(
                self._base_result, lam_lims=lam_lims, tau_lims=tau_lims
            )
        energy = self.state.load.energy_j or None
        pr = process_result(
            result, measured=td.trace, Iomega_meas=td.Iomega, energy=energy
        )
        self.state.set_result(result, pr)
        self._show(result, pr)
        # The whole history, with the hand-overs between a solver's stages; a
        # result read back from a file has none.
        self.convergence.show_view(
            convergence_view(result.errors, result.stage_boundaries)
        )
        # A result rehydrated from file carries no error history, so there is no
        # honest iteration count to show.
        self.readout.set_scalars(
            {
                "iteration": str(len(result.errors)) if result.errors else DASH,
                "error": f"{result.error:.4%}",
                "elapsed": DASH if self._elapsed is None else f"{self._elapsed:.2f} s",
            }
        )

    def _smear_width_fs(self, smear_scale: float, td) -> float | None:
        """The modelled smearing delay width (fs) at ``smear_scale``, or ``None``.

        ``None`` when there is no kernel to measure (smearing switched off, or
        collinear SHG beams), so the read-out can fall back to reporting the bare
        multiplier or nothing.
        """
        kernel = smearing_kernel(self.state.retrieve, td)
        if kernel is None:
            return None
        return kernel.sigma_delta * smear_scale / 1e-15

    # -- numeric read-out ---------------------------------------------------
    def _tick_elapsed(self):
        """Advance the live elapsed clock while a retrieval is in flight."""
        self.readout.set_scalars({"elapsed": f"{time.perf_counter() - self._t0:.1f} s"})

    @staticmethod
    def _nm(value_m: float | None) -> str:
        """Format a wavelength/width in nm, or the en dash when undefined."""
        if value_m is None or not np.isfinite(value_m):
            return DASH
        return plotting.sig3(value_m / 1e-9)

    @staticmethod
    def _fs(value_s: float | None) -> str:
        """Format a duration in fs, or the en dash when undefined."""
        if value_s is None or not np.isfinite(value_s):
            return DASH
        return plotting.sig3(value_s / 1e-15)

    def _update_pulse_readout(self, pr: ProcessedResult) -> None:
        """Show the retrieved spectrum's peak wavelength and the pulse's FWHM."""
        # The wavelength axis is descending and can hold a zero crossing; the
        # spectral helper masks that off (see croak.processing.peak_wavelength).
        with np.errstate(divide="ignore", invalid="ignore"):
            lam_peak = self._nm(peak_wavelength(pr.wavelength, pr.Ilam))
        fwhm = self._fs(pr.fwhm_retr)
        self.readout.set_scalars(
            {
                "lam_peak": lam_peak if lam_peak == DASH else f"{lam_peak} nm",
                "fwhm": fwhm if fwhm == DASH else f"{fwhm} fs",
            }
        )

    def _update_truth_error_readout(self, result, truth) -> None:
        """Show the known-truth errors, or dashes when there is no known pulse.

        These answer a different question from the ``R`` beside them: ``R`` says
        how well the forward model fits the *trace*, the ε's say how close the
        answer is to the true *pulse*. A FROG trace does not determine the pulse
        uniquely, so a small ``R`` can sit on a wrong answer, and reading the two
        together is the point of showing them on one strip.

        The spectral pair needs the truth's complex field, so an intensity-only
        load shows ε(Iₜ) alone rather than a number derived from something else.
        """
        values: dict[str, str] = dict.fromkeys(("eps_It", "eps_Iw", "eps_Ew"), DASH)
        if result is not None and truth is not None:
            # score in the measurement frame: undo any spectrum_frame_p
            # reweighting the retrieval ran with, so a phase-only retrieval
            # reads eps_Iw = 0 rather than the frame factor's footprint
            errors = truth_errors(
                result, truth, frame_p=self.state.retrieve.spectrum_frame_p
            )
            for key, value in (
                ("eps_It", errors.eps_It),
                ("eps_Iw", errors.eps_Iw),
                ("eps_Ew", errors.eps_Ew),
            ):
                if value is not None:
                    # `.3g`: these span decades — a good retrieval near 1e-3, a
                    # truth-seeded forward-model check near 1e-8.
                    values[key] = f"{value:.3g}"
        self.readout.set_scalars(values)

    def _update_extras_readout(self, result):
        """Show τ₀ / thickness / smearing, each named ``fit`` or ``fixed``.

        ``result`` is the retrieval to report (``None`` before any run, which shows
        the nominal values the forward model would use). A fitted extra is one the
        solver was free to move: the result records it (``thickness`` and
        ``smear_scale`` are ``None`` when held fixed, ``tau0`` is ``0.0``), and the
        fixed values are the same starting centres the run would use, from
        :func:`~croak.session.pipeline.extra_param_centres`.
        """
        p = self.state.retrieve
        td = self.state.tracedata
        thickness_m, _tau0, smear_scale, _smear_delta = extra_param_centres(p, None)

        if result is not None and result.thickness is not None:
            thickness = (f"{result.thickness / 1e-6:.2f} µm", "fit")
        elif p.dispersive:
            thickness = (f"{thickness_m / 1e-6:.2f} µm", "fixed")
        else:
            thickness = (DASH, "")  # no slab is modelled at all

        # A fitted τ₀ that lands exactly on zero is indistinguishable from a fixed
        # one in the result; the status line makes the same trade.
        if result is not None and result.tau0:
            tau0 = (f"{result.tau0 / 1e-15:.2f} fs", "fit")
        else:
            tau0 = ("0.00 fs", "fixed")

        smear = (DASH, "")
        if result is not None and result.smear_scale is not None:
            smear_scale, fitted = result.smear_scale, True
            smear = (f"×{smear_scale:.3f}", "fit")
        else:
            fitted = False
        if p.smearing and td is not None:
            sigma_fs = self._smear_width_fs(smear_scale, td)
            if sigma_fs is not None:
                marker = "fit" if fitted else "fixed"
                smear = (f"{sigma_fs:.2f} fs", f"×{smear_scale:.3f} {marker}")

        shown = {"tau0": tau0, "thickness": thickness, "smearing": smear}
        self.readout.set_scalars({key: value for key, (value, _) in shown.items()})
        self.readout.set_notes({key: note for key, (_, note) in shown.items()})

    def _on_failed(self, message):
        self.set_running(False)
        self._elapsed_timer.stop()
        self._conv_timer.stop()
        # Blank the numbers, which would otherwise be silently stale.
        self.readout.clear()
        self._update_extras_readout(None)
        if message == "stopped":
            self.set_status("Stopped.")
        else:
            self.set_status(f"Failed: {message}", "error")

    def set_status(self, text: str, state: str = "ok") -> None:
        """Say ``text`` at the foot of the window; a failure also over the plots.

        Retrieve has no ready line (its numbers say how a run goes), so what it
        has to say is a passing notice, and a failed retrieval stays in the
        advice box until the next run starts.
        """
        self.message.emit(text)
        if state == "error":
            self.advice.say("The retrieval failed", text)

    def _retarget(self):
        """Ask for a new dataset folder and hand off to the window to replay it.

        The window rewrites the dataset-folder load paths (keeping calibration
        fixed) and reruns load → preprocess → retrieve with the current settings.
        """
        folder = QFileDialog.getExistingDirectory(self, "Select new dataset folder")
        if not folder:
            return
        self.set_status(f"Retargeting to {folder} …")
        self.state.retarget_requested.emit(folder)
