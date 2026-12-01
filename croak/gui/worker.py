"""Background workers: run the session pipeline off the GUI thread.

These ``QThread`` wrappers add only threading, progress signals and cancellation
on top of the Qt-free stage mappings in :mod:`croak.session.pipeline`; the GUI and
the headless engine therefore run identical computations.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QThread, Signal

from ..crystals import TILT_ERROR_WARN
from ..session import pipeline

__all__ = [
    "RetrievalWorker",
    "PreprocessWorker",
    "UncertaintyWorker",
    "StopRetrieval",
]


class StopRetrieval(Exception):
    """Raised inside the progress callback to abort retrieval cleanly."""


class PreprocessWorker(QThread):
    """Run :func:`croak.session.pipeline.build_tracedata` off the GUI thread.

    Preprocessing is cheap (a few ms) but the *redraw* it triggers is not, and
    both used to block the UI thread, making slider drags laggy. This runs the
    filtering/regridding in a thread and hands the result back via a signal; the
    (main-thread) caller does the plotting. ``params`` is a snapshot the caller
    takes (so later slider changes can't mutate an in-flight run) and ``data``
    holds read-only arrays. ``material`` and ``thickness`` (m) are the SHG crystal
    the marginal correction targets
    (:func:`croak.session.pipeline.correction_medium`), resolved by the caller with
    the snapshot. ``request_id`` lets the caller ignore superseded results.
    ``fast`` selects the coarse, interactive-preview baseline (the caller then
    refines to the exact baseline once the user settles).

    Signals
    -------
    finished_ok : (object, int, bool)
        The :class:`~croak.preprocess.TraceData`, the originating ``request_id``,
        and whether this was the ``fast`` (preview) computation.
    failed : (str, int)
        An error message and the originating ``request_id``.
    """

    finished_ok = Signal(object, int, bool)
    failed = Signal(str, int)

    def __init__(
        self,
        params,
        data,
        request_id,
        parent=None,
        *,
        material=None,
        thickness=0.0,
        fast=False,
    ):
        super().__init__(parent)
        self._params = params
        self._data = data
        self._material = material
        self._thickness = thickness
        self._id = int(request_id)
        self._fast = bool(fast)

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            td = pipeline.build_tracedata(
                self._params,
                self._data,
                material=self._material,
                thickness=self._thickness,
                fast_baseline=self._fast,
            )
        except Exception as exc:
            self.failed.emit(str(exc), self._id)
            return
        self.finished_ok.emit(td, self._id, self._fast)


class RetrievalWorker(QThread):
    """Run :func:`croak.session.pipeline.run_retrieval` in a thread, emitting progress.

    For solvers that can cheaply build one, the per-iteration callback also
    carries a *snapshot* — a zero-argument builder of the current in-progress
    :class:`~croak.result.RetrievalResult`. This worker throttles those to at most
    one every :attr:`preview_interval` seconds — :attr:`PREVIEW_MIN_INTERVAL` at
    first, stretched by :meth:`report_preview_cost` so that presenting them never
    takes more than :attr:`PREVIEW_DUTY` of the wall-clock time — building them
    off the GUI thread and emitting them via :attr:`preview` so the stage can show
    the full plot page live (not just the convergence curve). A user Stop captures
    one final snapshot at the exact stopping point so the full plot stays on screen.

    Signals
    -------
    progress : (int, float, float)
        ``(iteration, R, best_R)`` after each iteration (cheap; every iteration).
    preview : object
        A throttled in-progress :class:`~croak.result.RetrievalResult` for the
        live full-plot view (only for snapshot-capable solvers).
    finished_ok : (object, float)
        The :class:`~croak.result.RetrievalResult` and the wall-clock time taken
        (seconds) on success.
    stopped : (object, float)
        The partial result captured at the stopping point, and the elapsed time,
        when the user pressed Stop and a snapshot was available.
    failed : str
        An error message on failure (or a bare Stop with no snapshot available).
    notice : str
        A caution about a finished result, after ``finished_ok``: what an SHG
        crystal's first-order tilt model leaves out, when it is more than
        :data:`croak.crystals.TILT_ERROR_WARN`.
    """

    #: Shortest wall-clock interval (s) between live previews. Presenting one costs
    #: a process_result and an in-place page update on the GUI thread — tens of
    #: milliseconds — so four a second is smooth without being wasteful.
    PREVIEW_MIN_INTERVAL = 0.25
    #: Largest fraction of wall-clock time the GUI may spend presenting previews.
    #: The stage reports what each one cost and the interval stretches to
    #: ``cost / PREVIEW_DUTY``, so a slow laptop or a heavy page backs off by
    #: itself while a fast machine keeps the minimum interval. Presenting runs on
    #: the GUI thread but holds the GIL, so this also bounds how much it slows a
    #: Python-heavy solver.
    PREVIEW_DUTY = 0.25

    progress = Signal(int, float, float)
    preview = Signal(object)
    finished_ok = Signal(object, float)
    stopped = Signal(object, float)
    failed = Signal(str)
    notice = Signal(str)

    def __init__(
        self,
        tracedata,
        params,
        parent=None,
        guess_override=None,
        extras_seed=None,
        truth=None,
        preview=True,
        scan_path=None,
        scan_window=None,
    ):
        super().__init__(parent)
        self._td = tracedata
        self._p = params
        self._guess_override = guess_override
        self._extras_seed = extras_seed
        self._truth = truth
        self._preview = bool(preview)
        # Loaded scan file, forwarded so a focal-mixture retrieval with
        # collection="file" can rebuild the aperture from the file's own record.
        self._scan_path = scan_path
        # ... and which collection hole of a multi-window scan the trace came from.
        self._scan_window = scan_window
        self._stop = False
        self._t0 = 0.0
        self._last_preview = 0.0
        self._preview_interval = float(self.PREVIEW_MIN_INTERVAL)
        self._stop_result = None

    def request_stop(self) -> None:
        self._stop = True

    @property
    def preview_interval(self) -> float:
        """Current shortest interval (s) between live previews."""
        return self._preview_interval

    def report_preview_cost(self, seconds: float) -> None:
        """Stretch the preview interval so presenting stays within the duty cycle.

        Called on the GUI thread after each preview is on screen with the time it
        took to process and present. A plain float assignment read by the solver
        thread, so it needs no lock.
        """
        self._preview_interval = max(
            float(self.PREVIEW_MIN_INTERVAL), float(seconds) / self.PREVIEW_DUTY
        )

    @staticmethod
    def _build(snapshot):
        """Materialise a snapshot, swallowing failures.

        A live preview is best-effort cosmetics: a transient build failure (e.g. a
        degenerate early-iteration field) must never abort the real retrieval, and
        the authoritative final result is built on the normal, must-succeed path.
        """
        try:
            return snapshot()
        except Exception:
            return None

    def _callback(self, iteration: int, R: float, best_R: float, snapshot=None) -> None:
        self.progress.emit(int(iteration), float(R), float(best_R))
        # Throttled live full-plot preview (snapshot-capable solvers only).
        if snapshot is not None and self._preview:
            now = time.perf_counter()
            if (
                self._last_preview == 0.0
                or now - self._last_preview >= self._preview_interval
            ):
                result = self._build(snapshot)
                if result is not None:
                    self._last_preview = now
                    self.preview.emit(result)
        if self._stop:
            # Capture the exact stopping state so the full plot stays on screen,
            # even when periodic previews were disabled.
            if snapshot is not None:
                self._stop_result = self._build(snapshot)
            raise StopRetrieval

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            self._t0 = time.perf_counter()
            result = pipeline.run_retrieval(
                self._p,
                self._td,
                guess_override=self._guess_override,
                extras_seed=self._extras_seed,
                truth=self._truth,
                rng=np.random.default_rng(),
                callback=self._callback,
                scan_path=self._scan_path,
                scan_window=self._scan_window,
                # warnings are process-wide state, not safe to capture in a
                # thread: the tilt estimate is reported as a notice instead
                check_tilt=False,
            )
        except StopRetrieval:
            elapsed = time.perf_counter() - self._t0
            if self._stop_result is not None:
                self.stopped.emit(self._stop_result, elapsed)
            else:
                self.failed.emit("stopped")
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.finished_ok.emit(result, time.perf_counter() - self._t0)
            self._check_tilt(result)

    def _check_tilt(self, result) -> None:
        """Report what the crystal's first-order tilt model leaves out, as a notice.

        After ``finished_ok``, so a failure here is reported as a notice about
        the finished result, never as ``failed``.
        """
        try:
            error = pipeline.crystal_tilt_error(self._p, self._td, result)
        # anything raised here would otherwise end the thread unseen; the user
        # is told, and the finished result stands
        except Exception as exc:
            self.notice.emit(f"The crystal's tilt check could not run: {exc}")
            return
        if error is not None and error > TILT_ERROR_WARN:
            self.notice.emit(
                f"The crystal model keeps the signal's tilt to first order "
                f"only; what it leaves out changes the signal by {error:.1%} "
                f"for this pulse."
            )


class UncertaintyWorker(QThread):
    """Run an FWHM-uncertainty bootstrap in a thread, emitting per-replicate progress.

    Signals
    -------
    progress : (int, int, float)
        ``(done, total, R)`` after each bootstrap replicate.
    finished_ok : object
        The :class:`~croak.uncertainty.UncertaintyResult` on success.
    failed : str
        An error message on failure (excluding a user Stop).
    """

    progress = Signal(int, int, float)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(
        self, result, tracedata, retrieve_params, uparams, dispersion=None, parent=None
    ):
        super().__init__(parent)
        self._result = result
        self._td = tracedata
        self._rp = retrieve_params
        self._up = uparams
        self._dispersion = dispersion
        self._stop = False

    def request_stop(self) -> None:
        self._stop = True

    def _callback(self, done: int, total: int, error: float) -> None:
        self.progress.emit(int(done), int(total), float(error))
        if self._stop:
            raise StopRetrieval

    def run(self) -> None:  # noqa: D401 - QThread entry point
        try:
            uresult = pipeline.run_uncertainty(
                self._up,
                self._rp,
                self._result,
                self._td,
                dispersion=self._dispersion,
                rng=np.random.default_rng(),
                callback=self._callback,
            )
            self.finished_ok.emit(uresult)
        except StopRetrieval:
            self.failed.emit("stopped")
        except Exception as exc:
            self.failed.emit(str(exc))
