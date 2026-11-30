"""WizardState properties."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from croak.gui.state import WizardState


def test_geometry_and_truth_come_from_the_load():
    state = WizardState()
    assert state.geometry is None and state.truth is None
    state.load_data = {"geometry": "g", "truth": "t"}
    assert state.geometry == "g" and state.truth == "t"


def test_invalidate_tracedata_drops_the_trace_and_what_was_built_on_it(qtbot):
    state = WizardState()
    emitted = []
    state.tracedata_changed.connect(lambda: emitted.append(True))
    state.invalidate_tracedata()  # nothing prepared: nothing to drop or announce
    assert emitted == []
    state.load_data = {"trace": 1}
    state.tracedata, state.result, state.processed = "td", "result", "processed"
    state.invalidate_tracedata()
    assert (state.tracedata, state.result, state.processed) == (None, None, None)
    assert state.load_data == {"trace": 1}
    assert emitted == [True]


def test_dropping_the_trace_starts_a_new_generation(qtbot):
    # The review of #39: a Prepare worker still running when the trace is dropped
    # must be able to tell that its result is stale, also before any trace exists.
    state = WizardState()
    start = state.tracedata_generation
    state.invalidate_tracedata()  # no trace yet, but a Prepare may be in flight
    assert state.tracedata_generation == start + 1
    state.tracedata = "td"
    state.invalidate_tracedata()
    assert state.tracedata_generation == start + 2
    state.set_load_data({"trace": 1})  # a new trace supersedes one in flight too
    assert state.tracedata_generation == start + 3
    state.set_tracedata("td")  # storing a trace is not a drop
    assert state.tracedata_generation == start + 3
