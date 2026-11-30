"""Tests for the Retrieve stage (:mod:`croak.gui.stage_retrieve`).

The coupled controls, the capability gating, the geometry adopted from a
simulated file, and the completion / read-out / save paths. One short COPRA
retrieval of the synthetic experimental trace (computed once per module) stands
in for a real run; the threaded worker itself is exercised in
``test_wizard_flow.py``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QFileDialog

from croak.gui import stage_retrieve
from croak.gui.stage_load import seed_preproc_defaults
from croak.gui.stage_retrieve import StageRetrieve
from croak.gui.state import WizardState
from croak.session.params import RetrieveParams
from croak.session.pipeline import assemble_load_data, build_tracedata, run_retrieval

DASH = stage_retrieve.DASH


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """``(load_data, preproc, tracedata, result)`` for a short COPRA run."""
    from conftest import make_synthetic_experiment, write_experiment_h5

    exp = make_synthetic_experiment()
    path = write_experiment_h5(tmp_path_factory.mktemp("retrieve") / "f.h5", exp)
    state = WizardState()
    p = state.load
    p.frog_path = path
    p.ifrog_name, p.lam_name, p.scan_name = "trace", "wavelength", "delay"
    p.lam_unit, p.scan_unit, p.scan_type = "nm", "fs", "delay"
    p.interaction = exp.interaction
    state.set_load_data(assemble_load_data(p))
    seed_preproc_defaults(state)
    td = build_tracedata(state.preproc, state.load_data)
    params = RetrieveParams(solver="copra", maxiters=5)
    result = run_retrieval(params, td, rng=np.random.default_rng(0))
    return state.load_data, state.preproc, td, result


@pytest.fixture
def stage(qtbot):
    s = StageRetrieve(WizardState())
    qtbot.addWidget(s)
    # What the page says goes out as notices; keep them to read back.
    s.said = []
    s.message.connect(s.said.append)
    return s


@pytest.fixture
def with_trace(stage, run):
    stage.state.tracedata = run[2]
    return stage


# -- coupled controls and gating -----------------------------------------------
def test_stage_retrieve_bspline_basis_locks_phase_only(stage):
    stage.solver_combo.setCurrentText("lbfgs-ad")
    stage.basis_combo.setCurrentText("B-spline")
    assert stage.state.retrieve.phase_basis == "bspline"
    assert stage.mode_combo.currentText() == "Phase only"
    assert not stage.mode_combo.isEnabled()
    assert stage.nodes_spin.isEnabled()
    stage.basis_combo.setCurrentText("Pointwise")
    assert stage.state.retrieve.phase_basis == "pointwise"
    assert stage.mode_combo.isEnabled()
    assert stage.mode_combo.toolTip() == stage._mode_tip


def test_stage_retrieve_dispersive_toggle_gates_thickness_fitting(stage):
    stage.solver_combo.setCurrentText("lbfgs-ad")
    stage._on_dispersive_changed(False)
    assert not stage.fit_thickness_check.isEnabled()
    stage._on_dispersive_changed(True)
    assert stage.state.retrieve.dispersive is True
    assert stage.fit_thickness_check.isEnabled()


def test_stage_retrieve_unknown_solver_leaves_the_gating_alone(stage):
    enabled = stage.reg_box.isEnabled()
    stage.state.retrieve.solver = "no-such-solver"
    stage._update_solver_caps()
    assert stage.reg_box.isEnabled() is enabled


def test_stage_retrieve_zero_values_do_not_recouple_npoints(stage):
    p = stage.state.retrieve
    npoints, dz = p.npoints, p.delta_z_um
    stage._on_thickness_changed(0.0)
    stage._on_dz_changed(0.0)
    stage._on_npoints_changed(0)
    assert p.thickness_um == 0.0 and p.delta_z_um == 0.0 and p.npoints == 0
    assert stage.npoints_spin.value() == npoints  # derived widgets untouched
    assert stage.dz_spin.value() == pytest.approx(dz)


def test_stage_retrieve_smearing_and_focal_are_mutually_exclusive(stage):
    stage.focal_check.setChecked(True)
    assert stage.state.retrieve.focal
    stage.smearing_check.setChecked(True)
    assert not stage.focal_check.isChecked() and not stage.state.retrieve.focal
    stage.focal_check.setChecked(True)
    assert not stage.smearing_check.isChecked()
    assert not stage.state.retrieve.smearing
    stage.focal_check.setChecked(False)
    assert not stage.state.retrieve.focal


def test_stage_retrieve_collection_manual_enables_the_diameter(stage):
    stage._on_collection_changed("manual")
    assert stage.state.retrieve.collection == "manual"
    assert stage.collection_diam_spin.isEnabled()
    stage._on_collection_changed("file")
    assert not stage.collection_diam_spin.isEnabled()


@pytest.mark.parametrize(
    ("focal", "source", "expected"),
    [
        (False, "beamlet", 0.5),
        (True, "beamlet", 1.0),
        (True, "beamlet_reimaged", 0.0),
        (False, "beamlet_reimaged", -0.5),
    ],
)
def test_stage_retrieve_frame_auto_follows_model_and_source(
    stage, focal, source, expected
):
    stage.state.retrieve.focal = focal
    stage.state.simulated.spectrum_source = source
    stage.frame_auto_check.setChecked(True)
    stage._apply_frame_auto()
    assert not stage.frame_p_spin.isEnabled()
    assert stage.state.retrieve.spectrum_frame_p == pytest.approx(expected)


def test_stage_retrieve_manual_frame_is_left_alone(stage):
    stage.frame_auto_check.setChecked(False)
    stage.state.retrieve.spectrum_frame_p = 0.3
    stage._apply_frame_auto()
    assert stage.frame_p_spin.isEnabled()
    assert stage.state.retrieve.spectrum_frame_p == 0.3


def test_stage_retrieve_unreachable_smear_width_keeps_the_spacing(stage, monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError("below the geometric floor")

    monkeypatch.setattr(stage_retrieve.smearing, "square_boxcars_spacing", refuse)
    spacing = stage.state.retrieve.smear_hole_spacing_mm
    stage._on_smear_sigma_changed(0.01)
    assert stage.state.retrieve.smear_sigma_delay_fs == 0.01
    assert stage.state.retrieve.smear_hole_spacing_mm == spacing


# -- geometry from a simulated file --------------------------------------------
def _geom(**kw):
    base = dict(
        thickness_um=None,
        has_mask=True,
        mask_diameter_mm=None,
        mask_spacing_mm=None,
        layout=None,
        f_foc_mm=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_stage_retrieve_geometry_none_changes_nothing(stage):
    assert stage.apply_simulated_geometry(None) == ""


def test_stage_retrieve_geometry_reports_each_change(stage):
    p = stage.state.retrieve
    note = stage.apply_simulated_geometry(
        _geom(
            thickness_um=p.thickness_um,  # unchanged: not reported
            mask_diameter_mm=p.smear_hole_diameter_mm,
            mask_spacing_mm=p.smear_hole_spacing_mm,
            layout="no-such-layout" if p.smear_layout != "x" else "y",
            f_foc_mm=p.focal_f_mm + 100.0,
        )
    )
    assert note.startswith("From the scan: kernel layout ")
    assert f"focal length {p.focal_f_mm:.4g} mm" in note
    # the same geometry again reports nothing new
    assert (
        stage.apply_simulated_geometry(
            _geom(
                mask_diameter_mm=p.smear_hole_diameter_mm,
                mask_spacing_mm=p.smear_hole_spacing_mm,
                layout=p.smear_layout,
                f_foc_mm=p.focal_f_mm,
            )
        )
        == ""
    )


def test_stage_retrieve_geometry_without_mask_says_so(stage):
    p = stage.state.retrieve
    note = stage.apply_simulated_geometry(_geom(has_mask=False))
    assert note == (
        "Note: the file does not record the mask geometry — check the hole "
        "diameter and spacing by hand."
    )
    note = stage.apply_simulated_geometry(
        _geom(has_mask=False, thickness_um=p.thickness_um + 5.0)
    )
    assert note.startswith("From the scan: thickness ")
    assert note.endswith("check the hole diameter and spacing by hand.")


# -- running -------------------------------------------------------------------
def test_stage_retrieve_run_without_a_trace(stage):
    stage._run()
    assert stage.said == ["No trace to retrieve."]
    assert stage.status_label.isHidden()  # Retrieve has no ready line


def test_stage_retrieve_truth_init_needs_a_complex_truth(with_trace):
    with_trace.state.retrieve.truth_init = True
    with_trace._run()
    assert with_trace.said[-1].startswith(
        "Truth initialisation needs a known complex field"
    )
    assert with_trace._worker is None


class _Signal:
    def connect(self, _slot):
        pass


class _Worker:
    """A stand-in for the threaded worker that records its arguments."""

    def __init__(self, td, p, **kwargs):
        self.kwargs = kwargs
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True

    def report_preview_cost(self, seconds):
        self.cost = seconds

    def __getattr__(self, name):
        return _Signal() if name != "start" else (lambda: None)


def test_stage_retrieve_reuse_without_a_compatible_result(with_trace, monkeypatch, run):
    monkeypatch.setattr(stage_retrieve, "RetrievalWorker", _Worker)
    with_trace.state.retrieve.reuse_result = True
    with_trace._run()
    assert with_trace.said[-1] == (
        "No compatible previous result to reuse; using the default guess."
    )
    assert with_trace._worker.kwargs["guess_override"] is None
    # a result on the same grid but with nothing extra to seed says nothing
    with_trace.state.result = run[3]
    with_trace.said.clear()
    with_trace._run()
    assert with_trace._worker.kwargs["extras_seed"] is run[3]
    assert with_trace.said == []
    with_trace._stop()
    assert with_trace._worker.stop_requested


def test_stage_retrieve_stop_without_a_worker_is_a_no_op(stage):
    stage._stop()
    assert stage._worker is None


def test_stage_retrieve_seeded_extras_names_thickness_and_smearing(stage, run):
    p = stage.state.retrieve
    p.dispersive = p.fit_thickness = True
    p.smearing = p.fit_smearing = True
    seed = replace(run[3], thickness=33e-6, smear_scale=1.25)
    text = stage._seeded_extras(seed)
    assert "thickness 33.00 µm" in text
    assert "smearing ×1.250" in text


# -- completion, preview and read-out ------------------------------------------
def test_stage_retrieve_preview_without_trace_is_ignored(stage, run):
    stage._on_preview(run[3])
    assert stage.pages.mode == "empty"


def test_stage_retrieve_preview_without_worker_still_shows(with_trace, run):
    with_trace._worker = None
    with_trace._on_preview(run[3])
    assert with_trace.pages.mode == "panels"


def test_stage_retrieve_preview_reports_its_cost_to_the_worker(with_trace, run):
    with_trace._worker = _Worker(None, None)
    with_trace._on_preview(run[3])
    assert with_trace._worker.cost >= 0.0


def test_stage_retrieve_convergence_waits_for_errors(stage, monkeypatch):
    shown = []
    monkeypatch.setattr(
        stage.convergence,
        "show_view",
        lambda view: shown.append(list(view.curves[0].y)),
    )
    stage._errors = []
    stage._draw_convergence()  # nothing to plot yet
    assert shown == []
    stage._errors = [0.1, 0.05]
    stage._draw_convergence()
    assert shown == [[0.1, 0.05]]


def test_stage_retrieve_stopped_run_is_kept_and_labelled(with_trace, run):
    with_trace._on_stopped(run[3], 1.25)
    assert with_trace.state.result is not None
    assert not with_trace.busy()
    assert with_trace.said[-1] == "Stopped: the run's latest result is kept."


def test_stage_retrieve_update_view_needs_result_and_trace(stage, run):
    stage._update_view()  # no result yet
    stage._base_result = run[3]
    stage._update_view()  # no trace either
    assert stage.state.result is None
    with pytest.raises(RuntimeError, match="no trace data"):
        stage._plot_data(run[3], None)


def test_stage_retrieve_smear_width_is_none_without_a_kernel(stage):
    stage.state.retrieve.smearing = False  # switched off after the run
    td = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    assert stage._smear_width_fs(1.1, td) is None


def test_stage_retrieve_smear_width_for_shg_is_the_two_beams_blur(stage):
    from croak.session.pipeline import beam_geometry
    from croak.smearing import shg_two_beam_kernel

    p = stage.state.retrieve
    p.smearing = True
    td = SimpleNamespace(interaction="shg", omega0_pulse=2.35e15, Iomega=None)
    sigma = shg_two_beam_kernel(beam_geometry(p), 2 * np.pi * 299792458.0 / 2.35e15)
    assert stage._smear_width_fs(2.0, td) == pytest.approx(
        2.0 * sigma.sigma_delta / 1e-15
    )
    # collinear beams have no smearing to show
    p.beam_separation_mm = 0.0
    assert stage._smear_width_fs(1.0, td) is None


def test_stage_retrieve_elapsed_clock_ticks(stage, monkeypatch):
    seen = {}
    monkeypatch.setattr(stage.readout, "set_scalars", seen.update)
    monkeypatch.setattr(stage_retrieve.time, "perf_counter", lambda: 12.34)
    stage._t0 = 10.0
    stage._tick_elapsed()
    assert seen == {"elapsed": "2.3 s"}


@pytest.mark.parametrize("value", [None, float("nan")])
def test_stage_retrieve_formatters_show_a_dash_when_undefined(value):
    assert StageRetrieve._nm(value) == DASH
    assert StageRetrieve._fs(value) == DASH


def test_stage_retrieve_pulse_readout_dashes_what_is_undefined(
    with_trace, run, monkeypatch
):
    with_trace._on_finished(run[3], 0.5)
    pr = replace(with_trace.state.processed, fwhm_retr=float("nan"))
    monkeypatch.setattr(stage_retrieve, "peak_wavelength", lambda *a: None)
    with_trace._update_pulse_readout(pr)
    assert with_trace.readout.text("lam_peak") == DASH
    assert with_trace.readout.text("fwhm") == DASH


def test_stage_retrieve_extras_readout_marks_fitted_values(with_trace, run):
    p = with_trace.state.retrieve
    p.smearing = True
    readout = with_trace.readout

    def shown(key):
        return readout.text(key), readout.name(key)

    fitted = replace(run[3], thickness=12e-6, tau0=2e-15, smear_scale=1.1)
    with_trace._update_extras_readout(fitted)
    assert shown("thickness") == ("12.00 µm", "Thickness · fit")
    assert shown("tau0") == ("2.00 fs", "τ₀ · fit")
    assert readout.text("smearing").endswith(" fs")
    assert readout.name("smearing") == "Smearing · ×1.100 fit"
    # without a kernel (SHG with collinear beams) it falls back to the bare factor
    with_trace.state.tracedata = replace(run[2], interaction="shg")
    p.beam_separation_mm = 0.0
    with_trace._update_extras_readout(fitted)
    assert shown("smearing") == ("×1.100", "Smearing · fit")
    # nothing fitted, no slab: dashes and the nominal fixed values
    p.dispersive = False
    p.smearing = False
    with_trace._update_extras_readout(None)
    assert shown("thickness") == (DASH, "Thickness")
    assert shown("tau0") == ("0.00 fs", "τ₀ · fixed")
    assert shown("smearing") == (DASH, "Smearing")


# -- retarget and save ---------------------------------------------------------
def test_stage_retrieve_retarget_emits_the_chosen_folder(stage, monkeypatch, qtbot):
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    stage._retarget()
    assert stage.said == []
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a, **k: "/data/next"
    )
    with qtbot.waitSignal(stage.state.retarget_requested) as blocker:
        stage._retarget()
    assert blocker.args == ["/data/next"]
    assert stage.said == ["Retargeting to /data/next …"]


@pytest.mark.parametrize(
    ("message", "status", "advised"),
    [("stopped", "Stopped.", False), ("diverged", "Failed: diverged", True)],
)
def test_stage_retrieve_failure_ends_the_run(
    with_trace, monkeypatch, message, status, advised
):
    with_trace.set_running(True)
    with_trace._on_failed(message)
    assert not with_trace.busy()
    assert with_trace.said[-1] == status
    # a failure stays over the plots until the next run starts
    assert with_trace.advice.isHidden() is not advised
    monkeypatch.setattr(stage_retrieve, "RetrievalWorker", _Worker)
    with_trace._run()
    assert with_trace.advice.isHidden()


def test_retrieve_form_finds_a_setting_by_name_or_help(qtbot):
    stage = StageRetrieve(WizardState())
    qtbot.addWidget(stage)
    stage.show()
    assert stage.form.find is not None
    stage.form.find.setText("regularisation")
    shown = [s.section_title for s in stage.form.sections if not s.isHidden()]
    assert "Regularisation" in shown and "Solver" not in shown
    regularisation = next(
        s for s in stage.form.sections if s.section_title == "Regularisation"
    )
    assert not regularisation.body.isHidden()  # unfolded to show the matches
    stage.form.find.setText("")
    assert regularisation.folded and regularisation.body.isHidden()


# -- the SHG crystal and the beam geometry ----------------------------------------
def _shg_trace(stage):
    """A stand-in SHG trace: what the crystal controls read from the data."""
    from croak.grid import Grid

    stage.state.tracedata = SimpleNamespace(
        interaction="shg", grid=Grid(64, dt=3e-15), omega0_pulse=2.3546e15, Iomega=None
    )
    stage.on_enter()
    return stage


@pytest.mark.parametrize(
    ("interaction", "query", "hidden"),
    [
        # the review of #37: on PG data a search for "thickness" brought back the
        # crystal and geometry groups once cleared, and on SHG data a search for
        # "material" brought back the slab, whose material is then ignored
        ("pg", "thickness", ("crystal_box", "geometry_box")),
        ("shg", "material", ("disp_box",)),
        # and the PG/SD smearing and focal mixture, hidden for SHG since #38
        ("shg", "focal", ("smear_box", "focal_box")),
    ],
)
def test_retrieve_form_search_keeps_the_other_mediums_groups_hidden(
    qtbot, interaction, query, hidden
):
    from croak.grid import Grid

    stage = StageRetrieve(WizardState())
    qtbot.addWidget(stage)
    stage.show()
    stage.state.tracedata = SimpleNamespace(
        interaction=interaction,
        grid=Grid(64, dt=3e-15),
        omega0_pulse=2.3546e15,
        Iomega=None,
    )
    stage.on_enter()
    assert stage.form.find is not None
    for text in (query, ""):
        stage.form.find.setText(text)
        for name in hidden:
            assert getattr(stage, name).isHidden(), (name, text)


def test_stage_retrieve_shows_the_crystal_for_shg_and_the_slab_otherwise(stage):
    stage.state.tracedata = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    stage.on_enter()
    assert not stage.disp_box.isHidden()
    assert stage.crystal_box.isHidden() and stage.geometry_box.isHidden()
    _shg_trace(stage)
    assert stage.disp_box.isHidden()
    assert not stage.crystal_box.isHidden() and not stage.geometry_box.isHidden()


def test_stage_retrieve_crystal_switch_and_thickness_drive_the_slab_settings(stage):
    _shg_trace(stage)
    stage.crystal_check.setChecked(True)
    assert stage.state.retrieve.dispersive is True
    assert stage.dispersive_check.isChecked()
    stage.crystal_thickness_spin.setValue(55.0)
    assert stage.state.retrieve.thickness_um == 55.0
    assert stage.thickness_spin.value() == 55.0
    stage.dispersive_check.setChecked(False)
    assert not stage.crystal_check.isChecked()


def test_stage_retrieve_crystal_controls_store_their_settings(qtbot, stage):
    _shg_trace(stage)
    p = stage.state.retrieve
    stage.crystal_combo.setCurrentText("BBO")
    stage.cut_angle_spin.setValue(33.4)
    stage.angle_mode_combo.setCurrentText("External tilt")
    stage.tilt_spin.setValue(-1.5)
    stage.polarization_combo.setCurrentText("Perpendicular to the crossing plane")
    stage.delayed_beam_combo.setCurrentText("Away from the optic axis")
    stage.separation_spin.setValue(8.0)
    stage.geometry_f_spin.setValue(250.0)
    assert (p.crystal, p.cut_angle_deg, p.angle_mode, p.tilt_deg) == (
        "BBO",
        33.4,
        "tilt",
        -1.5,
    )
    assert (p.polarization, p.delayed_beam) == ("perpendicular", "away_from_axis")
    assert (p.beam_separation_mm, p.focal_f_mm) == (8.0, 250.0)
    assert stage.focal_f_spin.value() == 250.0  # one focal length for both groups
    assert stage.tilt_spin.isEnabled() and not stage.phase_match_spin.isEnabled()
    stage.angle_mode_combo.setCurrentText("Phase-matched wavelength")
    stage.phase_match_spin.setValue(780.0)
    assert (p.angle_mode, p.phase_match_nm) == ("phase-match", 780.0)
    assert not stage.tilt_spin.isEnabled()


def test_stage_retrieve_delayed_beam_matters_only_in_the_principal_plane(stage):
    _shg_trace(stage)
    stage.polarization_combo.setCurrentText("In the crossing plane")
    assert not stage.delayed_beam_combo.isEnabled()
    stage.polarization_combo.setCurrentText("Perpendicular to the crossing plane")
    assert stage.delayed_beam_combo.isEnabled()
    stage.separation_spin.setValue(0.0)  # collinear: no crossing plane at all
    assert not stage.polarization_combo.isEnabled()
    assert not stage.delayed_beam_combo.isEnabled()
    assert stage.geometry_readout.text() == "Collinear beams: no delay smearing"
    assert not stage.shg_smearing_check.isEnabled()


def test_stage_retrieve_crystal_readout_describes_the_crystal(stage):
    _shg_trace(stage)
    stage.separation_spin.setValue(5.0)
    stage.geometry_f_spin.setValue(100.0)
    # d = 5 mm, D = 3 mm, f = 100 mm at 800 nm: sigma = lambda d / (sqrt2 pi D c)
    assert stage.geometry_readout.text() == (
        "Crossing half-angle α = 1.432°\nDelay smearing σ = 1.00 fs rms (2.36 fs FWHM)"
    )
    stage.crystal_thickness_spin.setValue(100.0)
    text = stage.crystal_readout.text()
    assert "θ inside" in text and "path =" in text and "depth nodes =" in text
    # a cut the wavelength cannot phase-match at any tilt is explained, not raised
    stage.cut_angle_spin.setValue(80.0)
    assert stage.crystal_readout.text().startswith("No valid crystal:")


def test_stage_retrieve_crystal_readout_without_a_trace(stage):
    stage.state.tracedata = None
    assert "depth nodes" not in stage._crystal_summary()
    assert "θ inside" in stage._crystal_summary()


def test_stage_retrieve_tilt_mode_without_a_trace_has_no_carrier(stage):
    # the phase-matched wavelength is disabled in tilt mode, so it is not used
    # as a stand-in carrier
    stage.state.tracedata = None
    stage.state.retrieve.angle_mode = "tilt"
    assert stage._crystal_summary() == (
        "The internal angle and path need a trace's carrier."
    )


def test_stage_retrieve_zero_focal_length_is_explained(stage):
    # a session can hold focal_f_mm = 0, which the spin box cannot reach; the
    # read-outs explain it instead of raising ZeroDivisionError in the slot
    _shg_trace(stage)
    stage.state.retrieve.focal_f_mm = 0.0
    stage._refresh_crystal()
    assert stage.geometry_readout.text().startswith("No valid geometry:")
    assert stage.crystal_readout.text().startswith("No valid crystal:")


def test_stage_retrieve_thickness_fit_is_off_for_a_crystal(stage):
    _shg_trace(stage)
    stage.solver_combo.setCurrentText("lbfgs-ad")
    stage.fit_thickness_check.setChecked(True)
    assert stage.state.retrieve.fit_thickness
    stage.crystal_check.setChecked(True)
    # greyed and unticked, so the session has no ignored fit to warn about
    assert not stage.fit_thickness_check.isEnabled()
    assert not stage.fit_thickness_check.isChecked()
    assert not stage.state.retrieve.fit_thickness


def test_stage_retrieve_seeds_the_crystal_widgets_from_the_settings(stage):
    stage.state.retrieve = RetrieveParams(
        dispersive=True,
        cut_angle_deg=31.0,
        angle_mode="tilt",
        tilt_deg=2.0,
        polarization="perpendicular",
        delayed_beam="away_from_axis",
        beam_separation_mm=6.0,
    )
    stage._seed_widgets()
    assert stage.crystal_check.isChecked()
    assert stage.cut_angle_spin.value() == 31.0
    assert stage.angle_mode_combo.currentText() == "External tilt"
    assert stage.tilt_spin.value() == 2.0
    assert stage.polarization_combo.currentText() == (
        "Perpendicular to the crossing plane"
    )
    assert stage.delayed_beam_combo.currentText() == "Away from the optic axis"
    assert stage.separation_spin.value() == 6.0


def test_stage_retrieve_without_a_trace_shows_the_slab_only(qtbot):
    fresh = StageRetrieve(WizardState())
    qtbot.addWidget(fresh)
    assert not fresh.disp_box.isHidden()
    assert fresh.crystal_box.isHidden() and fresh.geometry_box.isHidden()


def test_stage_retrieve_crystal_shows_settings_changed_through_the_slab(stage):
    # thickness, focal length and the switch are shared; changing them on a PG
    # trace must show when SHG data arrives
    stage.state.tracedata = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    stage.on_enter()
    stage.thickness_spin.setValue(77.0)
    stage.focal_f_spin.setValue(333.0)
    stage.dispersive_check.setChecked(True)
    _shg_trace(stage)
    assert stage.crystal_thickness_spin.value() == 77.0
    assert stage.geometry_f_spin.value() == 333.0
    assert stage.crystal_check.isChecked()


def test_stage_retrieve_focal_length_is_one_setting_for_both_groups(stage):
    _shg_trace(stage)
    stage.separation_spin.setValue(5.0)
    stage.focal_f_spin.setValue(200.0)
    assert stage.geometry_f_spin.value() == 200.0
    assert stage.geometry_readout.text().startswith("Crossing half-angle α = 0.716°")


def test_stage_retrieve_unknown_stored_crystal_setting_is_explained(stage):
    stage.state.retrieve = RetrieveParams(dispersive=True, angle_mode="bogus")
    stage._seed_widgets()
    _shg_trace(stage)
    assert stage.crystal_readout.text().startswith("No valid crystal: angle_mode")


def test_stage_retrieve_shg_smearing_lives_in_beam_geometry(stage):
    _shg_trace(stage)
    assert stage.smear_box.isHidden()  # the mask geometry is PG/SD's
    stage.separation_spin.setValue(5.0)
    stage.shg_smearing_check.setChecked(True)
    assert stage.state.retrieve.smearing is True
    assert stage.smearing_check.isChecked()  # one switch for both groups
    stage.beam_diameter_spin.setValue(1.5)
    assert stage.state.retrieve.beam_diameter_mm == 1.5
    # half the diameter, twice the focal spot and the blur
    assert "σ = 2.00 fs rms" in stage.geometry_readout.text()
    stage.state.tracedata = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    stage.on_enter()
    assert not stage.smear_box.isHidden()


def test_stage_retrieve_smearing_switch_is_one_setting_for_both_groups(stage):
    stage.state.retrieve.beam_diameter_mm = 4.0
    _shg_trace(stage)
    stage.shg_smearing_check.setChecked(True)
    # the mask group's box, hidden for SHG, shows the same switch
    assert stage.smearing_check.isChecked()
    assert stage.beam_diameter_spin.value() == 4.0


def test_stage_retrieve_shg_smearing_needs_a_capable_solver_and_crossing_beams(stage):
    _shg_trace(stage)
    stage.separation_spin.setValue(5.0)
    stage.solver_combo.setCurrentText("copra")
    assert not stage.shg_smearing_check.isEnabled()
    stage.solver_combo.setCurrentText("lbfgs-ad")
    assert stage.shg_smearing_check.isEnabled()
    stage.shg_smearing_check.setChecked(True)
    assert stage.fit_smearing_check.isEnabled()
    stage.separation_spin.setValue(0.0)  # collinear: no kernel to fit
    assert not stage.shg_smearing_check.isEnabled()
    assert not stage.fit_smearing_check.isEnabled()


def test_stage_retrieve_focal_mixture_is_hidden_for_shg_and_unticks_smearing(stage):
    _shg_trace(stage)
    assert stage.focal_box.isHidden()
    stage.shg_smearing_check.setChecked(True)
    stage._on_focal_changed(True)
    assert stage.state.retrieve.smearing is False
    assert not stage.shg_smearing_check.isChecked()
    assert not stage.smearing_check.isChecked()


def test_stage_retrieve_switches_off_a_focal_mixture_left_from_pg_data(stage):
    stage.state.tracedata = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    stage.on_enter()
    stage.focal_check.setChecked(True)
    assert stage.state.retrieve.focal is True
    _shg_trace(stage)
    # its box is hidden for SHG, where it cannot be modelled: off, and said so
    assert stage.state.retrieve.focal is False
    assert not stage.focal_check.isChecked()
    assert any("focal mixture is for PG/SD" in text for text in stage.said)


def test_stage_retrieve_switches_off_smearing_when_the_trace_changes_kind(stage):
    # The review of #38 (decision 3): a PG/SD smearing switch carried over to SHG
    # data became a blur from beam settings never entered, so it is switched off
    # and said, as the focal mixture is; and the same the other way.
    stage.state.tracedata = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    stage.on_enter()
    stage.smearing_check.setChecked(True)
    _shg_trace(stage)
    assert stage.state.retrieve.smearing is False
    assert not stage.smearing_check.isChecked()
    assert not stage.shg_smearing_check.isChecked()
    assert "set up for a PG/SD mask; switched off" in stage.said[-1]
    # ticked again for the SHG trace, it stays on while the trace stays SHG
    stage.shg_smearing_check.setChecked(True)
    stage.on_enter()
    assert stage.state.retrieve.smearing is True
    stage.state.tracedata = SimpleNamespace(interaction="sd", omega0_pulse=2.35e15)
    stage.on_enter()
    assert stage.state.retrieve.smearing is False
    assert "set up for SHG's beams; switched off" in stage.said[-1]


def test_stage_retrieve_keeps_smearing_set_before_the_first_pg_trace(stage):
    # with no trace the PG/SD group is the one shown, so its switch is PG/SD's
    stage.smearing_check.setChecked(True)
    stage.state.tracedata = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    stage.on_enter()
    assert stage.state.retrieve.smearing is True
    stage.state.tracedata = None  # a trace cleared keeps the last one's kind
    stage.on_enter()
    stage.state.tracedata = SimpleNamespace(interaction="pg", omega0_pulse=2.35e15)
    stage.on_enter()
    assert stage.state.retrieve.smearing is True
