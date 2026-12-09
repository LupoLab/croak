"""The objective and gradient with the delay axis split over threads.

:mod:`croak.delay_blocks` must give the objective and gradient of the single
compiled program; the tests compare the two at the solver's own evaluation, for
every model feature that reaches the full model, and check the thread choice.
"""

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import nlopt
import numpy as np
import pytest

from croak import delay_blocks, lbfgs_ad
from croak.collection import mask_hole_aperture
from croak.delay_blocks import blocked_value_and_grad, resolve_threads
from croak.focal import focal_mixture
from croak.forward_jax import make_param_trace_fn
from croak.lbfgs_ad import LBFGSAD
from croak.smearing import square_boxcars_kernel
from croak.warm_lbfgs import WarmLBFGS

C_LIGHT = 299_792_458.0
LAMBDA0 = 260e-9
OMEGA0 = 2.0 * np.pi * C_LIGHT / LAMBDA0
#: 1 mm holes at 1 mm gap, f = 100 mm; signal hole of 0.5 mm at the corner.
MASK = dict(hole_diameter=1.0e-3, hole_spacing=1.0e-3, f_foc=0.1)
HOLE = dict(
    hole_x=-1.0e-3,
    hole_y=-1.0e-3,
    hole_diameter=0.5e-3,
    z_mask=0.1,
    apod="tanh",
    apod_param=1.0e-4,
)
THICKNESS = 5e-6


def _mixture(collect: bool):
    """A coarse BOXCARS mixture, optionally with the collection hole."""
    aperture = mask_hole_aperture(n_radial=2, n_azimuth=4, **HOLE) if collect else None
    return focal_mixture(
        wavelength=LAMBDA0,
        n_radial=3,
        n_azimuth=4,
        r_max_units=3.0,
        collection=aperture,
        **MASK,
    )


@pytest.fixture(scope="module")
def problem():
    """A 32-point grid, 11 delays (three uneven blocks) and a chirped 2 fs pulse."""
    omega = np.fft.fftshift(np.fft.fftfreq(32, d=0.5e-15)) * 2.0 * np.pi
    delays = np.linspace(-5e-15, 5e-15, 11)
    width = 2.0 * np.sqrt(2.0 * np.log(2.0)) / 2.0e-15
    ew = np.exp(-((omega / width) ** 2)) * np.exp(1j * 1e-30 * omega**2)
    return omega, delays, ew


def _trace(omega, delays, ew, **model):
    fn = make_param_trace_fn(omega, delays, "pg", omega0=OMEGA0, **model)
    return np.asarray(fn(ew, model.get("thickness", 0.0), 0.0), dtype=float)


class _RecordingOpt:
    """Stand-in for ``nlopt.opt``: one evaluation off the start, then return."""

    def __init__(self, real, records):
        self._real = real
        self._records = records
        self._objective = None

    def __getattr__(self, name):
        return getattr(self._real, name)

    def set_min_objective(self, f):
        self._objective = f

    def optimize(self, u0):
        # Away from the start, so that the fitted extras are not at their
        # centres and no term of the gradient vanishes by symmetry.
        rng = np.random.default_rng(7)
        u = np.asarray(u0, dtype=float) + 0.05 * rng.standard_normal(np.size(u0))
        grad = np.empty(u.size)
        self._records.append((self._objective(u, grad), grad))
        return u


def _evaluations(monkeypatch, problem, threads, **solver):
    """``(value, gradient)`` of each L-BFGS pass of a solve, evaluated once."""
    omega, delays, ew = problem
    model = {k: solver[k] for k in solver if k in _MODEL_KEYS}
    trace = _trace(omega, delays, ew, **model)
    records: list[tuple[float, np.ndarray]] = []
    real_opt = nlopt.opt
    monkeypatch.setattr(nlopt, "opt", lambda *a: _RecordingOpt(real_opt(*a), records))
    LBFGSAD(omega0=OMEGA0, threads=threads, **solver).run(
        trace, omega, delays, "pg", guess=0.9 * np.abs(ew), omega0=OMEGA0
    )
    return records


_MODEL_KEYS = ("material", "thickness", "npoints", "focal", "depth_transverse")
_SLAB = dict(material="SiO2", thickness=THICKNESS, npoints=3)


@pytest.mark.parametrize(
    "solver",
    [
        pytest.param(
            dict(focal=_mixture(True), R_omega=True, **_SLAB), id="collection"
        ),
        pytest.param(
            dict(
                focal=_mixture(True),
                R_omega=True,
                fit_tau0=True,
                delay_origin="marginal_peak",
                reg_phase=1e-3,
                reg_time=0.1,
                reg_spectrum=0.03,
                spectrum_target=np.ones(32),
                **_SLAB,
            ),
            id="recentred-with-penalties",
        ),
        pytest.param(
            dict(focal=_mixture(False), fit_tau0=True, polish=True),
            id="incoherent-thin-polish",
        ),
        pytest.param(
            dict(
                focal=_mixture(True),
                depth_transverse=True,
                fit_thickness=True,
                **_SLAB,
            ),
            id="depth-transverse-thickness",
        ),
        pytest.param(dict(R_omega=True, **_SLAB), id="no-mixture"),
    ],
)
def test_split_evaluation_matches_the_single_program(monkeypatch, problem, solver):
    """Three uneven blocks give the objective and gradient of one program."""
    single = _evaluations(monkeypatch, problem, 1, **solver)
    split = _evaluations(monkeypatch, problem, 3, **solver)
    assert len(split) == len(single) == (2 if solver.get("polish") else 1)
    for (value, grad), (value_1, grad_1) in zip(split, single, strict=True):
        # Rounding only: the two forms add the same terms in a different order
        # (observed: 3e-16 to 2e-14 of the largest component).
        assert value == pytest.approx(value_1, rel=1e-12)
        np.testing.assert_allclose(
            grad, grad_1, rtol=0.0, atol=1e-11 * np.max(np.abs(grad_1))
        )
        assert np.max(np.abs(grad_1)) > 0.0


def test_split_retrieval_reaches_the_same_field(problem):
    """A complete fit on two threads ends at the field of the single program."""
    omega, delays, ew = problem
    model = dict(focal=_mixture(True), **_SLAB)
    trace = _trace(omega, delays, ew, **model)
    fits = [
        LBFGSAD(maxiters=40, omega0=OMEGA0, threads=threads, **model).run(
            trace, omega, delays, "pg", guess=np.abs(ew), omega0=OMEGA0
        )
        for threads in (1, 2)
    ]
    assert fits[1].error == pytest.approx(fits[0].error, rel=1e-6)
    # Rounding differences of the gradient grow through 40 quasi-Newton steps;
    # observed 1e-7 of the peak at most, far below any retrieval tolerance.
    np.testing.assert_allclose(
        fits[1].spectrum,
        fits[0].spectrum,
        rtol=0.0,
        atol=1e-4 * np.max(np.abs(fits[0].spectrum)),
    )


def test_warm_lbfgs_takes_threads(problem):
    """The warm-started solver hands ``threads`` to its final L-BFGS stage."""
    omega, delays, ew = problem
    trace = _trace(omega, delays, ew)
    res = WarmLBFGS(maxiters=5, warmup_iters=3, threads=2).run(
        trace, omega, delays, "pg", guess=np.abs(ew)
    )
    assert np.isfinite(res.error)


def test_automatic_choice_splits_a_large_full_model(monkeypatch, problem):
    """``threads=None`` uses the cores when the focal batch is large enough."""
    omega, delays, ew = problem
    model = dict(focal=_mixture(True), **_SLAB)
    trace = _trace(omega, delays, ew, **model)
    seen = []
    real = lbfgs_ad.blocked_value_and_grad

    def spy(block_models, score, pool):
        seen.append(len(block_models))
        return real(block_models, score, pool)

    monkeypatch.setattr(lbfgs_ad, "blocked_value_and_grad", spy)
    monkeypatch.setattr(delay_blocks.os, "process_cpu_count", lambda: 2)

    def run():
        LBFGSAD(maxiters=2, omega0=OMEGA0, **model).run(
            trace, omega, delays, "pg", guess=np.abs(ew), omega0=OMEGA0
        )

    run()
    assert seen == []  # 11 delays x 12 nodes x 32 frequencies x 3 depths: small
    elements = delays.size * model["focal"].nodes * omega.size * 3
    monkeypatch.setattr(delay_blocks, "AUTO_MIN_ELEMENTS", elements)
    run()
    assert seen == [2]


@pytest.mark.parametrize(
    ("threads", "n_delays", "elements", "smearing", "expected"),
    [
        (4, 480, 0, False, 4),  # an explicit request holds for any model
        (4, 3, 10**8, False, 3),  # at most one block per delay
        (1, 480, 0, True, 1),  # one program is always allowed
        (None, 480, 0, False, 1),  # no focal mixture
        (None, 480, 0, True, 1),  # reduced kernel
        (None, 480, delay_blocks.AUTO_MIN_ELEMENTS - 1, False, 1),  # small
        (None, 480, delay_blocks.AUTO_MIN_ELEMENTS, False, 6),  # every core
        (None, 4, delay_blocks.AUTO_MIN_ELEMENTS, False, 4),
    ],
)
def test_resolve_threads(monkeypatch, threads, n_delays, elements, smearing, expected):
    monkeypatch.setattr(delay_blocks.os, "process_cpu_count", lambda: 6)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    chosen = resolve_threads(
        threads, n_delays, focal_elements=elements, smearing=smearing
    )
    assert chosen == expected


def test_resolve_threads_keeps_one_program_on_a_gpu(monkeypatch):
    monkeypatch.setattr(delay_blocks.os, "process_cpu_count", lambda: 6)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert resolve_threads(None, 480, focal_elements=10**9, smearing=False) == 1


def test_resolve_threads_without_a_core_count(monkeypatch):
    """``os.process_cpu_count`` may return ``None``: fall back to one program."""
    monkeypatch.setattr(delay_blocks.os, "process_cpu_count", lambda: None)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    assert resolve_threads(None, 480, focal_elements=10**9, smearing=False) == 1


def test_threads_rejected_with_the_reduced_kernel(problem):
    omega, delays, ew = problem
    kernel = square_boxcars_kernel(
        "pg", hole_diameter=1.0e-3, hole_spacing=1.0e-3, wavelength=LAMBDA0
    )
    with pytest.raises(ValueError, match="threads=2 cannot be used with the reduced"):
        resolve_threads(2, 480, focal_elements=0, smearing=True)
    with pytest.raises(ValueError, match="blocks of delays are not independent"):
        LBFGSAD(maxiters=1, smearing=kernel, threads=2).run(
            _trace(omega, delays, ew), omega, delays, "pg", guess=np.abs(ew)
        )


@pytest.mark.parametrize("threads", [0, -3])
def test_threads_must_be_positive(threads):
    with pytest.raises(ValueError, match="threads must be a positive integer"):
        LBFGSAD(threads=threads)


def test_blocked_value_and_grad_matches_autodiff():
    """Uneven blocks and a score that also depends on ``u`` directly."""
    rng = np.random.default_rng(3)
    a = jnp.asarray(rng.standard_normal((5, 7, 4)))
    target = jnp.asarray(rng.standard_normal((5, 7)))
    u = jnp.asarray(rng.standard_normal(4))

    def model(u, columns=slice(None)):
        return jnp.tanh(a[:, columns] @ u) ** 2

    def score(trace, u):
        # a gain per row couples the columns, as the gain per frequency does
        gain = jnp.sum(trace * target, axis=1) / jnp.sum(trace * trace, axis=1)
        resid = target - gain[:, None] * trace
        return jnp.sum(resid**2) + 0.1 * jnp.sum(u**4), jnp.max(trace)

    blocks = [slice(0, 3), slice(3, 4), slice(4, 7)]
    with ThreadPoolExecutor(3) as pool:
        value_and_grad = blocked_value_and_grad(
            [lambda u, c=c: model(u, c) for c in blocks], score, pool
        )
        (total, aux), grad = value_and_grad(u)
    (total_1, aux_1), grad_1 = jax.value_and_grad(
        lambda u: score(model(u), u), has_aux=True
    )(u)
    # rounding only (float64)
    assert float(total) == pytest.approx(float(total_1), rel=1e-13)
    assert float(aux) == pytest.approx(float(aux_1), rel=1e-13)
    np.testing.assert_allclose(grad, grad_1, rtol=1e-11, atol=1e-13)
