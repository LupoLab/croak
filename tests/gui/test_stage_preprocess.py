"""Tests for the Preprocess stage (:mod:`croak.gui.stage_preprocess`).

Driven directly on a :class:`WizardState`; the off-thread worker path is
exercised with real :class:`~croak.gui.worker.PreprocessWorker` threads.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

import shiboken6

from croak.gui import stage_preprocess
from croak.gui.stage_load import seed_preproc_defaults
from croak.gui.stage_preprocess import StagePreprocess
from croak.gui.state import WizardState
from croak.session.pipeline import assemble_load_data, build_tracedata


@pytest.fixture
def stage(qtbot):
    s = StagePreprocess(WizardState())
    qtbot.addWidget(s)
    return s


@pytest.fixture
def loaded(stage, experiment_h5, experiment):
    """The stage with the synthetic experimental trace loaded and seeded."""
    p = stage.state.load
    p.frog_path = experiment_h5
    p.ifrog_name, p.lam_name, p.scan_name = "trace", "wavelength", "delay"
    p.lam_unit, p.scan_unit, p.scan_type = "nm", "fs", "delay"
    p.interaction = experiment.interaction
    stage.state.set_load_data(assemble_load_data(p))
    seed_preproc_defaults(stage.state)
    return stage


def test_stage_preprocess_without_data_asks_for_a_trace(stage):
    for action in (
        stage.on_enter,
        stage.apply,
        stage._reset_defaults,
        stage._auto_tau_exclude,
    ):
        stage.set_status("")
        action()
        assert stage.status_label.text() == "Load a trace first."
    assert stage.state.tracedata is None


def test_stage_preprocess_range_handlers_store_values_and_schedule(stage):
    handlers = {
        stage._on_lam_range: ("lam_min_nm", "lam_max_nm"),
        stage._on_tau_range: ("tau_min_fs", "tau_max_fs"),
        stage._on_lamm_range: ("lamm_min_nm", "lamm_max_nm"),
        stage._on_taum_range: ("taum_min_fs", "taum_max_fs"),
    }
    p = stage.state.preproc
    for handler, (lo_attr, hi_attr) in handlers.items():
        stage._timer.stop()
        handler(1.0, 2.0)
        assert (getattr(p, lo_attr), getattr(p, hi_attr)) == (1.0, 2.0)
        assert stage._timer.isActive()


def test_stage_preprocess_schedule_is_silent_while_seeding(stage):
    stage._timer.stop()
    stage._seeding = True
    stage._schedule()
    assert not stage._timer.isActive()


def test_stage_preprocess_fringe_removers_are_mutually_exclusive(stage):
    stage.fringes_check.setChecked(True)
    stage.defringe_check.setChecked(True)
    assert not stage.fringes_check.isChecked()
    assert stage.state.preproc.defringe and not stage.state.preproc.filter_fringes
    stage.fringes_check.setChecked(True)
    assert not stage.defringe_check.isChecked()
    assert stage.state.preproc.filter_fringes and not stage.state.preproc.defringe
    # unticking with the other already off leaves it off
    stage.fringes_check.setChecked(False)
    assert not stage.defringe_check.isChecked()


def test_stage_preprocess_auto_tau_exclude_reports_failure(loaded, monkeypatch):
    def refuse(trace, tau):
        raise ValueError("flat marginal")

    monkeypatch.setattr(stage_preprocess, "suggested_tau_exclude", refuse)
    before = loaded.baseline_tauex_spin.value()
    loaded._auto_tau_exclude()
    assert loaded.status_label.text() == (
        "Could not set the hold-out automatically: flat marginal"
    )
    assert loaded.baseline_tauex_spin.value() == before


def test_stage_preprocess_auto_tau_exclude_converts_position_scans(loaded, monkeypatch):
    seen = {}

    def record(trace, tau):
        seen["tau"] = tau
        return 30e-15

    monkeypatch.setattr(stage_preprocess, "suggested_tau_exclude", record)
    data = dict(loaded.state.load_data)
    data["input_unit"] = "position"
    data["scanaxis"] = data["scanaxis"] * 0 + 1.5e-6  # 1.5 µm of stage travel
    loaded.state.load_data = data
    loaded._auto_tau_exclude()
    # τ = 2z/c, so 1.5 µm of travel is 10 fs of delay
    assert seen["tau"][0] == pytest.approx(10.007e-15, rel=1e-3)
    assert loaded.baseline_tauex_spin.value() == pytest.approx(30.0)


def test_stage_preprocess_blocking_apply_reports_failure(loaded, monkeypatch):
    def broken(params, data, **kw):
        raise RuntimeError("bad window")

    monkeypatch.setattr(stage_preprocess.pipeline, "build_tracedata", broken)
    loaded.apply(block=True)
    assert loaded.status_label.text() == "Preprocess failed: bad window"
    assert loaded.state.tracedata is None


def test_stage_preprocess_on_enter_computes_once(loaded):
    loaded.on_enter()
    td = loaded.state.tracedata
    assert td is not None
    assert loaded.status_label.text().startswith("Regridded to")
    loaded.on_enter()  # a trace exists: re-seeds the widgets, no recompute
    assert loaded.state.tracedata is td
    # a recompute redraws the same six maps
    plots = [view.plot for view in loaded.views.values()]
    assert all(plot.data is not None for plot in plots)
    loaded.apply(block=True)
    assert loaded.state.tracedata is not td
    assert [view.plot for view in loaded.views.values()] == plots
    titles = [view.title.text() for view in loaded.views.values()]
    assert titles[0] == "Measured (dB)" and titles[-1] == "Regridded (lin)"


def test_stage_preprocess_reset_restores_defaults(loaded):
    loaded.state.preproc.tau_min_fs += 5.0
    loaded._reset_defaults()
    assert loaded.state.preproc.tau_min_fs == loaded.state.preproc_defaults.tau_min_fs
    assert loaded.state.tracedata is not None


def test_stage_preprocess_async_preview_then_exact_refine(loaded, qtbot):
    loaded.apply()
    assert loaded.status_label.text() == "Preprocessing…"
    # the fast preview is drawn, then the exact refinement replaces the trace
    qtbot.waitUntil(lambda: not loaded._workers, timeout=20000)
    td = loaded.state.tracedata
    assert td is not None
    exact = build_tracedata(loaded._pending[0], loaded._pending[1])
    assert td.trace.shape == exact.trace.shape


def test_stage_preprocess_ignores_superseded_and_reports_failed_results(loaded):
    loaded._req_id = 5
    loaded._generation = loaded.state.tracedata_generation  # as apply() records
    loaded._on_preprocess_done(object(), 4, True)  # stale: ignored
    loaded._on_preprocess_failed("old error", 4)
    assert loaded.state.tracedata is None
    assert loaded.status_label.text() == ""
    loaded._on_preprocess_failed("new error", 5)
    assert loaded.status_label.text() == "Preprocess failed: new error"
    assert loaded.numbers.values["Grid"].text() == "–"  # no grid to describe


def test_stage_preprocess_drops_a_run_started_before_the_trace_was_dropped(
    loaded, qtbot
):
    # The review of #39: toggling the correction on Check (or editing the crystal
    # on Data) while a Prepare runs drops the trace, but the run then stored one
    # built from the old settings, and on_enter kept it.
    loaded.apply()
    assert loaded._workers
    loaded.state.invalidate_tracedata()
    qtbot.waitUntil(lambda: not loaded._workers, timeout=20000)
    assert loaded.state.tracedata is None
    # and its failure is not reported either
    loaded._on_preprocess_failed("old error", loaded._req_id)
    assert loaded.status_label.text() == "Preprocessing…"
    # a run started after the drop is stored as usual
    loaded.apply()
    qtbot.waitUntil(lambda: not loaded._workers, timeout=20000)
    assert loaded.state.tracedata is not None


def test_stage_preprocess_fast_result_without_pending_does_not_refine(loaded):
    td = build_tracedata(loaded.state.preproc, loaded.state.load_data)
    loaded._pending = None
    loaded._generation = loaded.state.tracedata_generation  # as apply() records
    loaded._on_preprocess_done(td, loaded._req_id, True)
    assert loaded.state.tracedata is td
    assert loaded._workers == []


def test_stage_preprocess_discard_worker_tolerates_destroyed_workers(loaded):
    worker = stage_preprocess.PreprocessWorker(
        loaded.state.preproc, loaded.state.load_data, 1, parent=loaded
    )
    loaded._workers.append(worker)
    shiboken6.delete(worker)  # destroyed with its stage before the queued slot ran
    loaded._discard_worker(worker)
    assert loaded._workers == []
    # a worker no longer tracked (and still alive) is just scheduled for deletion
    other = stage_preprocess.PreprocessWorker(
        loaded.state.preproc, loaded.state.load_data, 2, parent=loaded
    )
    loaded._discard_worker(other)
    assert shiboken6.isValid(other)


def test_stage_preprocess_baseline_toggle_gates_its_controls(stage):
    dependents = (
        stage.baseline_smooth_spin,
        stage.baseline_ratio_spin,
        stage.baseline_tauex_spin,
        stage.baseline_tauex_auto,
        stage.baseline_clip_check,
    )
    initial = stage.baseline_check.isChecked()
    for checked in (not initial, initial):  # each a real toggle
        stage.baseline_check.setChecked(checked)
        assert stage.state.preproc.baseline is checked
        assert all(w.isEnabled() is checked for w in dependents)


def test_stage_preprocess_advises_when_the_grid_clips_the_trace(loaded):
    from dataclasses import replace

    loaded.on_enter()
    td = loaded.state.tracedata
    assert loaded.advice.isHidden()  # the seeded grid leaves room to spare
    # Just over the library's own warning level: the page says so too.
    clipped = replace(td, taper_loss=stage_preprocess.TAPER_ADVICE_LEVEL + 0.6)
    loaded._show_tracedata(clipped)
    assert loaded.status_label.state == "warn"
    assert not loaded.advice.isHidden()
    assert loaded.advice.title.text() == "The λ grid removes 61% of the trace"
    assert "λ range (nm)" in loaded.advice.text.text()
    loaded._show_tracedata(td)  # widened again: the advice goes
    assert loaded.advice.isHidden()
    assert loaded.status_label.text().endswith("Proceed to Retrieve.")


def test_stage_preprocess_numbers_describe_the_grid(loaded):
    from dataclasses import replace

    loaded.on_enter()
    td = loaded.state.tracedata
    numbers = loaded.numbers.values
    assert numbers["Grid"].text() == f"{td.grid.n} × {td.delays.size}"
    assert numbers["Δt"].text() == f"{td.grid.dt / 1e-15:.3g} fs"
    window = float(numbers["Time window"].text().removesuffix(" fs"))
    # .4g formatting: equal to four significant figures
    assert window == pytest.approx(td.grid.n * td.grid.dt / 1e-15, rel=1e-3)
    assert numbers["λ span"].text().endswith(" nm")
    assert numbers["Taper loss"].property("warn") is not True
    loaded._show_tracedata(replace(td, taper_loss=0.25))
    assert numbers["Taper loss"].text() == "25.0%"
    assert numbers["Taper loss"].property("warn") is True
    loaded._show_tracedata(replace(td, taper_loss=0.0))
    assert numbers["Taper loss"].text() == "< 0.1%"


# -- the marginal correction's crystal ------------------------------------------
def _correct_through_a_crystal(stage):
    """Ask for the marginal correction of an SHG trace through a 50 µm crystal."""
    state = stage.state
    state.load_data = {**state.load_data, "interaction": "shg"}
    state.preproc.marginal_correct = True
    state.retrieve.dispersive = True
    state.retrieve.thickness_um = 50.0


def test_stage_preprocess_corrects_through_the_data_stages_crystal(
    loaded, monkeypatch, qtbot
):
    from croak.crystals import CrystalSetup

    _correct_through_a_crystal(loaded)
    seen = []

    def build(params, data, *, material=None, thickness=0.0, fast_baseline=False):
        seen.append((material, thickness))
        raise ValueError("stop after the call")

    monkeypatch.setattr(stage_preprocess.pipeline, "build_tracedata", build)
    loaded.apply(block=True)
    assert loaded.status_label.text() == "Preprocess failed: stop after the call"
    # the threaded path snapshots the same crystal with the parameters
    loaded.apply()
    qtbot.waitUntil(lambda: not loaded._workers, timeout=20000)
    assert len(seen) == 2
    for material, thickness in seen:
        assert isinstance(material, CrystalSetup)
        assert thickness == pytest.approx(50e-6)
    assert loaded._pending[2:] == seen[1]


def test_stage_preprocess_reports_an_invalid_crystal(loaded):
    _correct_through_a_crystal(loaded)
    loaded.state.retrieve.angle_mode = "bogus"
    loaded.apply()
    text = loaded.status_label.text()
    assert text.startswith(
        "Preprocess failed: the crystal set on the Data stage is not valid"
    )
    assert "angle_mode" in text
    assert loaded.state.tracedata is None
    assert loaded._workers == []
