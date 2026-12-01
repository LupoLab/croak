"""SHG in a Type I crystal through the forward models.

The reference throughout is the exact double sum over component pairs: the signal at
grid bin ``k`` is ``sum_j E(j) E_tau(k - j) * amp(k) * H_jk`` with the depth integral
``H_jk = exp(i beta_sig(k) P) * int_0^P exp(i a_jk z) dz`` done analytically
(``a_jk = beta_in(j) + beta_in(k - j) - beta_sig(k)``, ``P`` the path). The models
evaluate the same sum by FFTs and Gauss-Legendre quadrature, so they must agree to the
quadrature's accuracy (:meth:`croak.crystals.CrystalSetup.depth_points`). A crystal
absorbs outside its transparency range: pairs with a fundamental there contribute
nothing, and signal bins there are not generated.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.fft
from test_crystals import BBO, W0

from croak import crystals
from croak.constants import C
from croak.crystals import CrystalApproximationWarning, CrystalSetup
from croak.forward import ForwardModel
from croak.forward_jax import (
    make_forward_adjoint_fns,
    make_param_trace_fn,
    make_trace_fn,
)
from croak.geometry import TwoBeamGeometry
from croak.grid import Grid
from croak.maths import wlfreq

GRID = Grid(64, dt=3.0e-15)  # about 560-1440 nm around 800 nm
GEOMETRY = TwoBeamGeometry(beam_separation=5e-3, focal_length=0.1)  # 1.43 degrees


def _pulse(g, fwhm=12e-15, gdd=30e-30):
    """A chirped Gaussian at the carrier, peak-normalised spectrum."""
    et = np.exp(-0.5 * (g.t / (fwhm / 2.3548)) ** 2).astype(complex)
    ew = g.fft(et) * np.exp(0.5j * gdd * g.omega**2)
    return ew / np.max(np.abs(ew))


def _setup(**kw) -> CrystalSetup:
    return CrystalSetup(BBO, math.radians(29.2), phase_match_wavelength=800e-9, **kw)


def _model(setup, thickness, delays, **kw):
    npoints = kw.pop("npoints", setup.depth_points(GRID.omega, W0, thickness))
    return ForwardModel(
        GRID.omega,
        delays,
        "shg",
        material=setup,
        thickness=thickness,
        npoints=npoints,
        omega0=W0,
        **kw,
    )


def _depth_integral(a, path):
    """int_0^path exp(i a z) dz, exactly."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (np.exp(1j * a * path) - 1.0) / (1j * a)
    return np.where(np.abs(a * path) < 1e-12, path, out)


def _reference(setup, thickness):
    """The pair sum's constants, written out from the crystal's index functions.

    Independent of ``CrystalSetup.propagation``, ``_group_delay`` and
    ``arm_shift``: the fundamental's wavevector along the bisector, the signal's
    extraordinary index, the frame's group delay, the prefactor, the drift rate and
    the transparency are each spelled out here, with finite differences in place of
    the library's derivatives. Only the internal angle and the effective path come
    from the library (each tested on its own in ``test_crystals.py``). Returns, in
    DFT-bin order, ``(w, b_in, t_in, b_sig, amp, kappa, path, theta, beta1)``, with
    ``t_in`` the fundamentals' transmission (0 where absorbed) and ``amp`` zero at
    absorbed signal bins.
    """
    crystal = setup.crystal
    theta = setup.internal_angle(W0)
    sin_a = math.sin(setup.crossing_half_angle)

    def lam(om):
        return 2 * np.pi * C / om

    def k_fund(om):
        # ordinary wave whose transverse wavevector is om sin(alpha) / c
        return om / C * np.sqrt(crystal.n_o(lam(om)) ** 2 - sin_a**2)

    lo, hi = crystal.transparency or (0.0, math.inf)

    def inside(om):
        # the crystal absorbs outside its range; the grid here has no om <= 0
        return ((lam(om) >= lo) & (lam(om) <= hi)).astype(float)

    def n_sig(om, angle):
        no, ne = crystal.n_o(lam(om)), crystal.n_e(lam(om))
        return 1 / np.sqrt(np.cos(angle) ** 2 / no**2 + np.sin(angle) ** 2 / ne**2)

    # central differences: error ~h^2 times the third derivative, ~1e-10 relative
    h = 1e-4 * W0
    beta1 = float(
        (k_fund(np.array([W0 + h])) - k_fund(np.array([W0 - h])))[0] / (2 * h)
    )
    dtheta = 1e-6
    ws0 = np.array([2 * W0])
    slope = float(
        (n_sig(ws0, theta + dtheta) - n_sig(ws0, theta - dtheta))[0]
        / (2 * dtheta)
        / n_sig(ws0, theta)[0]
    )
    sign = 1.0 if setup.delayed_beam == "toward_axis" else -1.0
    kappa = sign * slope * sin_a / C if setup.in_principal_plane else 0.0
    w = scipy.fft.ifftshift(GRID.omega)
    ws = w + 2 * W0
    b_in = k_fund(w + W0) - beta1 * w
    b_sig = ws / C * n_sig(ws, theta) - beta1 * w
    amp = (ws / n_sig(ws, theta)) / (2 * W0 / n_sig(ws0, theta)[0]) * inside(ws)
    path = setup.path_length(thickness, W0)
    return w, b_in, inside(w + W0), b_sig, amp, kappa, path, theta, beta1


def _pair_sum(setup, thickness, ew, tau, beta_sig_pair=None, drift=True):
    """Exact double sum over pairs, centred order; ``beta_sig_pair(j, m, k)`` may
    replace the signal's propagation constant per pair. ``drift`` references the
    first-order drift to mid-depth (off for a model without the drift)."""
    w, b_in, t_in, b_sig, amp, kappa, path, _, _ = _reference(setup, thickness)
    n = GRID.n
    # an absorbed fundamental takes part in no pair, in either arm
    e = scipy.fft.ifftshift(ew) * t_in
    e_tau = e * np.exp(1j * w * tau)
    j = np.arange(n)
    psi = np.zeros(n, dtype=complex)
    for k in range(n):
        m = (k - j) % n
        # the model: the signal along the bisector, plus the arms' delay drift
        model = b_sig[k] + kappa * (w[j] - w[m])
        bs = model if beta_sig_pair is None else beta_sig_pair(j, m, k)
        a = b_in[j] + b_in[m] - bs
        # the first-order drift is referenced to mid-depth, as in the model
        # (CrystalSetup.arm_shift); the rest of a pair's mismatch is not
        mid = np.exp(-0.5j * kappa * (w[j] - w[m]) * path) if drift else 1.0
        h = np.exp(1j * bs * path) * mid * _depth_integral(a, path)
        psi[k] = amp[k] * np.sum(e[j] * e_tau[m] * h)
    return scipy.fft.fftshift(psi)


# -- agreement with the exact pair sum ------------------------------------------
# The geometries: out of the principal plane, and in it with the arms' delay drift.
GEOMETRIES = {
    "parallel": dict(geometry=GEOMETRY, polarization="parallel"),
    "principal": dict(
        geometry=GEOMETRY, polarization="perpendicular", delayed_beam="toward_axis"
    ),
}


@pytest.mark.parametrize("plane", GEOMETRIES)
@pytest.mark.parametrize("thickness", [10e-6, 100e-6])
@pytest.mark.parametrize("tau", [-15e-15, 0.0, 8e-15])
def test_signal_matches_the_exact_pair_sum(thickness, tau, plane):
    setup = _setup(**GEOMETRIES[plane])
    ew = _pulse(GRID)
    model = _model(setup, thickness, np.array([tau]))
    psi = model.signal_single(ew, tau)
    exact = _pair_sum(setup, thickness, ew, tau)
    # depth_points promises 1e-6 of the path per pair; summed over at most 64 pairs
    # of unit-normalised amplitudes, against a peak of order 10 path lengths.
    np.testing.assert_allclose(psi, exact, atol=1e-5 * np.max(np.abs(exact)))


def test_too_few_depth_points_are_refused():
    setup = _setup()
    needed = setup.depth_points(GRID.omega, W0, 100e-6)
    with pytest.raises(ValueError, match=f"npoints >= {needed}"):
        _model(setup, 100e-6, np.array([0.0]), npoints=needed - 1)


def test_frequency_marginal_is_the_sum_of_pair_sinc_squares():
    # Over a full period of delays (the grid's own time axis), Parseval turns the
    # delay sum of |psi|^2 into N * sum_j |E_j E_m amp H_jk|^2 exactly: the
    # pair-resolved phase-matching response sinc^2(a P / 2) (P^2 sinc^2 = |H|^2).
    setup = _setup()
    thickness = 50e-6
    ew = _pulse(GRID)
    model = _model(setup, thickness, GRID.t)
    marginal = model.trace(ew, normalize=False).sum(axis=1)
    prop = setup.propagation(GRID.omega, W0, thickness)
    path = prop.path_length
    e = scipy.fft.ifftshift(ew)
    b_in = scipy.fft.ifftshift(prop.beta_in)
    b_sig = scipy.fft.ifftshift(prop.beta_sig)
    amp = scipy.fft.ifftshift(prop.sig_amp)
    j = np.arange(GRID.n)
    expected = np.zeros(GRID.n)
    for k in range(GRID.n):
        m = (k - j) % GRID.n
        a = b_in[j] + b_in[m] - b_sig[k]
        sinc = np.sinc(a * path / (2 * np.pi))  # np.sinc(x) = sin(pi x) / (pi x)
        expected[k] = (
            GRID.n * amp[k] ** 2 * np.sum(np.abs(e[j] * e[m]) ** 2 * (path * sinc) ** 2)
        )
    expected = scipy.fft.fftshift(expected)
    # quadrature accuracy as above, squared into intensity
    np.testing.assert_allclose(marginal, expected, rtol=0, atol=1e-5 * expected.max())


def test_zero_thickness_is_the_ideal_trace_times_the_prefactor():
    setup = _setup()
    ew = _pulse(GRID)
    delays = np.linspace(-30e-15, 30e-15, 11)
    crystal = _model(setup, 0.0, delays).trace(ew, normalize=False)
    ideal = ForwardModel(GRID.omega, delays, "shg").trace(ew, normalize=False)
    amp = setup.propagation(GRID.omega, W0, 0.0).sig_amp
    np.testing.assert_allclose(crystal, ideal * amp[:, None] ** 2, rtol=1e-12)


def test_phase_mismatch_narrows_the_trace_band():
    # A thick crystal tuned to 800 nm passes less of the wings than a thin one.
    setup = _setup()
    ew = _pulse(GRID, fwhm=6e-15, gdd=0.0)
    delays = np.linspace(-20e-15, 20e-15, 9)

    def width(thickness):
        m = _model(setup, thickness, delays).trace(ew, normalize=False).sum(axis=1)
        m = m / m.sum()
        mean = np.sum(GRID.omega * m)
        return np.sqrt(np.sum((GRID.omega - mean) ** 2 * m))

    assert width(200e-6) < 0.9 * width(1e-6)


# -- the neglected signal tilt ---------------------------------------------------
def _tilted_signal(setup, thickness):
    """Per-pair signal constant including its tilt in the principal plane."""
    w, *_, theta, beta1 = _reference(setup, thickness)
    sin_a = math.sin(setup.crossing_half_angle)

    def beta_sig_pair(j, m, k):
        w1, w2 = w[j] + W0, w[m] + W0
        ws = w[k] + 2 * W0
        lam = 2 * np.pi * C / ws
        n_o, n_e = BBO.n_o(np.array([lam])), BBO.n_e(np.array([lam]))
        k0 = ws / C
        sign = 1.0 if setup.delayed_beam == "toward_axis" else -1.0
        k_x = sign * (w1 - w2) * sin_a / C

        # Self-consistent direction psi: k0 n_e(theta + psi) sin(psi) = k_x, solved
        # by bisection over +-10 mrad (independently of the library's Newton).
        def f(p):
            return (
                k0 * crystals.extraordinary_index(n_o, n_e, theta + p) * np.sin(p) - k_x
            )

        lo, hi = np.full_like(k_x, -1e-2), np.full_like(k_x, 1e-2)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = f(mid) < 0
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        psi = 0.5 * (lo + hi)
        n_psi = crystals.extraordinary_index(n_o, n_e, theta + psi)
        return k0 * n_psi * np.cos(psi) - beta1 * w[k]

    return beta_sig_pair


DELAYS = np.linspace(-24e-15, 24e-15, 9)
PRINCIPAL = dict(geometry=GEOMETRY, polarization="perpendicular")


def _worst(setup, thickness, amp, beta_sig_pair, drift=True):
    """Largest |model - reference| over DELAYS, relative to the reference's peak."""
    reference = _tilted_signal(setup, thickness)
    pairs = [
        (
            _pair_sum(setup, thickness, amp, t, beta_sig_pair, drift),
            _pair_sum(setup, thickness, amp, t, reference),
        )
        for t in DELAYS
    ]
    worst = max(np.max(np.abs(a - b)) for a, b in pairs)
    return worst / max(np.max(np.abs(b)) for _, b in pairs)


@pytest.mark.parametrize("side", ["toward_axis", "away_from_axis"])
def test_arm_drift_captures_the_signal_tilt(side):
    # 12 fs in 100 um crossing at 1.43 degrees in the principal plane. Against each
    # pair's signal in its own self-consistent direction: with the arms' drift the
    # model is within 0.1 % (the residual is second order in the tilt); without it,
    # about 1.6 % off (the drift referenced to mid-depth, so no shift of time zero).
    setup = _setup(**PRINCIPAL, delayed_beam=side)
    amp = np.abs(_pulse(GRID, gdd=0.0))
    with_drift = _worst(setup, 100e-6, amp, None)
    b_sig = _reference(setup, 100e-6)[3]
    without = _worst(setup, 100e-6, amp, lambda j, m, k: b_sig[k], drift=False)
    assert with_drift < 1e-3
    assert without > 0.01


@pytest.mark.parametrize("side", ["toward_axis", "away_from_axis"])
def test_arm_drift_keeps_the_trace_time_zero(side):
    # Pins the convention that the drift is referenced to mid-depth, so that the
    # trace keeps its delay origin, as a full-field simulation collecting the
    # whole beam finds (CrystalSetup.arm_shift; issue #28). Referenced to the exit
    # face, the delay marginal's centroid sits at +kappa P (kappa P is -0.57 fs
    # toward the axis, +0.57 fs away from it). The tolerance is set by this 12 fs
    # pulse with 30 fs^2: its shape asymmetry leaves the centroid at 0.02 kappa P
    # (a strongly chirped 5 fs pulse reaches about 0.2 kappa P).
    setup = _setup(**PRINCIPAL, delayed_beam=side)
    delays = GRID.dt * np.arange(-12, 13)
    trace = _model(setup, 100e-6, delays).trace(_pulse(GRID), normalize=False)
    marginal = trace.sum(axis=0)
    centroid = np.sum(delays * marginal) / np.sum(marginal)
    kappa_path = setup.arm_shift(W0) * setup.path_length(100e-6, W0)
    assert abs(kappa_path) > 0.5e-15
    assert abs(centroid) < 0.1 * abs(kappa_path)


def test_the_wrong_side_is_the_delay_mirror():
    # Flipping the side is the same as mirroring the delay axis (swapping the arms
    # of SHG); the two sides differ, so the data can tell. On delays that are whole
    # multiples of the grid step the identity is exact to rounding: off them, pairs
    # whose sum wraps round the grid pick up a phase that differs between tau and
    # -tau, which breaks it at the 5e-5 level.
    delays = GRID.dt * np.arange(-10, 11)
    ew = _pulse(GRID, fwhm=8e-15, gdd=40e-30)
    toward = _model(_setup(**PRINCIPAL, delayed_beam="toward_axis"), 100e-6, delays)
    away = _model(_setup(**PRINCIPAL, delayed_beam="away_from_axis"), 100e-6, delays)
    a = toward.trace(ew, normalize=False)
    b = away.trace(ew, normalize=False)
    np.testing.assert_allclose(a, b[:, ::-1], rtol=0, atol=1e-10 * a.max())
    assert np.max(np.abs(a - b)) > 0.03 * a.max()


def test_tilt_field_error_is_the_pair_sum_difference():
    # The library's residual estimate against this module's own reference.
    setup = _setup(**PRINCIPAL, delayed_beam="toward_axis")
    amp = np.abs(_pulse(GRID, gdd=0.0))
    expected = _worst(setup, 100e-6, amp, None)
    error = crystals.tilt_field_error(setup, GRID.omega, W0, 100e-6, amp, DELAYS)
    # two independent root solves (Newton here, bisection in the test) agree to
    # about 1e-15 rad; the differences they leave are far below the residual
    assert error == pytest.approx(expected, rel=1e-6)


def test_tilt_field_error_vanishes_out_of_the_principal_plane():
    amp = np.abs(_pulse(GRID))
    parallel = _setup(geometry=GEOMETRY, polarization="parallel")
    args = (GRID.omega, W0, 100e-6, amp, DELAYS)
    assert crystals.tilt_field_error(parallel, *args) == 0.0
    assert crystals.tilt_field_error(_setup(), *args) == 0.0


def test_check_tilt_warns_above_one_percent():
    # A 5 fs pulse, 300 um, crossing at 2.86 degrees: the second-order residual
    # reaches about 2 %.
    setup = _setup(
        geometry=TwoBeamGeometry(beam_separation=10e-3, focal_length=0.1),
        polarization="perpendicular",
        delayed_beam="toward_axis",
    )
    amp = np.abs(_pulse(GRID, fwhm=5e-15, gdd=0.0))
    with pytest.warns(CrystalApproximationWarning, match="first order only"):
        error = crystals.check_tilt(setup, GRID.omega, W0, 300e-6, amp, DELAYS)
    assert error > crystals.TILT_ERROR_WARN


def test_check_tilt_is_silent_below_one_percent():
    setup = _setup(**PRINCIPAL, delayed_beam="toward_axis")
    amp = np.abs(_pulse(GRID, gdd=0.0))
    assert crystals.check_tilt(setup, GRID.omega, W0, 100e-6, amp, DELAYS) < 0.01


def test_an_isotropic_slab_cannot_model_shg():
    with pytest.raises(ValueError, match="dispersive propagation in an isotropic"):
        ForwardModel(
            GRID.omega, [0.0], "shg", material="SiO2", thickness=10e-6, omega0=W0
        )


def test_a_crystal_models_shg_only():
    with pytest.raises(ValueError, match="Type I SHG only"):
        ForwardModel(GRID.omega, [0.0], "pg", material=_setup(), omega0=W0)


# -- the JAX models -----------------------------------------------------------------
@pytest.mark.parametrize("plane", GEOMETRIES)
def test_jax_trace_matches_numpy(plane):
    setup = _setup(**GEOMETRIES[plane])
    thickness = 50e-6
    ew = _pulse(GRID)
    delays = np.linspace(-20e-15, 20e-15, 7)
    npoints = setup.depth_points(GRID.omega, W0, thickness)
    expected = _model(setup, thickness, delays).trace(ew, normalize=False)
    kw = dict(material=setup, thickness=thickness, npoints=npoints, omega0=W0)
    jax_trace = np.asarray(make_trace_fn(GRID.omega, delays, "shg", **kw)(ew))
    param = make_param_trace_fn(GRID.omega, delays, "shg", **kw)
    param_trace = np.asarray(param(ew, thickness, 0.0))
    # both evaluate the same FFTs and quadrature in float64
    np.testing.assert_allclose(jax_trace, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(param_trace, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "option", [dict(fit_thickness=True), dict(depth_transverse=True)]
)
def test_jax_crystal_refuses_slab_only_options(option):
    setup = _setup()
    npoints = setup.depth_points(GRID.omega, W0, 50e-6)
    with pytest.raises(ValueError, match="does not support"):
        make_param_trace_fn(
            GRID.omega,
            [0.0],
            "shg",
            material=setup,
            thickness=50e-6,
            npoints=npoints,
            omega0=W0,
            **option,
        )


# -- the hand-derived adjoint ---------------------------------------------------
@pytest.mark.parametrize("plane", GEOMETRIES)
def test_adjoint_matches_finite_differences(plane):
    rng = np.random.default_rng(11)
    setup = _setup(**GEOMETRIES[plane])
    thickness = 50e-6
    ew = _pulse(GRID) + 0.05 * (
        rng.standard_normal(GRID.n) + 1j * rng.standard_normal(GRID.n)
    )
    delays = np.array([-8e-15, 0.0, 8e-15])
    model = _model(setup, thickness, delays)
    weights = rng.standard_normal((GRID.n, 3)) + 1j * rng.standard_normal((GRID.n, 3))

    ew_bar = np.zeros(GRID.n, dtype=complex)
    for col, tau in enumerate(delays):
        model.signal_single(ew, tau, record=True)
        ew_bar += model.adjoint_single(0.5 * weights[:, col], tau)

    def loss(z):
        return sum(
            float(np.real(np.sum(np.conj(weights[:, c]) * model.signal_single(z, t))))
            for c, t in enumerate(delays)
        )

    # central differences on a quadratic form: exact up to rounding (~1e-9 at h=1e-6
    # against losses of order 1e2)
    h = 1e-6
    for idx in rng.choice(GRID.n, size=6, replace=False):
        step = np.zeros(GRID.n, dtype=complex)
        step[idx] = h
        d_re = (loss(ew + step) - loss(ew - step)) / (2 * h)
        d_im = (loss(ew + 1j * step) - loss(ew - 1j * step)) / (2 * h)
        assert 2 * ew_bar[idx].real == pytest.approx(d_re, rel=1e-6, abs=1e-6)
        assert 2 * ew_bar[idx].imag == pytest.approx(d_im, rel=1e-6, abs=1e-6)


def test_a_tilted_crystal_integrates_over_its_effective_path():
    # A 23.2 degree cut tilted by 10 degrees: the path differs from the plate by
    # 1.3 %, a few tenths of a radian of the mismatch phase, so quadrature over the
    # plate instead would miss the pair sum.
    setup = CrystalSetup(BBO, math.radians(23.2), tilt=math.radians(10.0))
    thickness = 100e-6
    assert abs(setup.path_length(thickness, W0) / thickness - 1) > 0.01
    ew = _pulse(GRID)
    model = _model(setup, thickness, np.array([5e-15]))
    exact = _pair_sum(setup, thickness, ew, 5e-15)
    np.testing.assert_allclose(
        model.signal_single(ew, 5e-15), exact, atol=1e-5 * np.max(np.abs(exact))
    )


def test_tilt_field_error_skips_absorbed_signal_frequencies():
    # Signal bins outside the transparency range carry no signal in either sum.
    narrow = crystals.UniaxialCrystal("BBO-like", BBO.n_o, BBO.n_e, (380e-9, 1500e-9))
    setup = CrystalSetup(
        narrow,
        math.radians(29.2),
        phase_match_wavelength=800e-9,
        geometry=GEOMETRY,
        polarization="perpendicular",
        delayed_beam="toward_axis",
    )
    amp = np.abs(_pulse(GRID, gdd=0.0))
    full = crystals.tilt_field_error(
        _setup(
            geometry=GEOMETRY, polarization="perpendicular", delayed_beam="toward_axis"
        ),
        GRID.omega,
        W0,
        100e-6,
        amp,
        DELAYS,
    )
    error = crystals.tilt_field_error(setup, GRID.omega, W0, 100e-6, amp, DELAYS)
    # the absorbed bins lie in the far wings, so the error barely moves
    assert error == pytest.approx(full, rel=0.2)


@pytest.mark.parametrize("plane", GEOMETRIES)
def test_jax_hand_adjoint_matches_numpy(plane):
    # The JAX twin of the hand adjoint, against the NumPy one (which the finite
    # differences above pin), with and without the arms' delay drift.
    rng = np.random.default_rng(5)
    setup = _setup(**GEOMETRIES[plane])
    thickness = 50e-6
    npoints = setup.depth_points(GRID.omega, W0, thickness)
    ew = _pulse(GRID)
    psi_bar = rng.standard_normal(GRID.n) + 1j * rng.standard_normal(GRID.n)
    tau = 6e-15
    model = _model(setup, thickness, np.array([tau]))
    model.signal_single(ew, tau, record=True)
    expected = model.adjoint_single(psi_bar, tau)
    signal_tape, adjoint = make_forward_adjoint_fns(
        GRID.omega,
        [tau],
        "shg",
        material=setup,
        thickness=thickness,
        npoints=npoints,
        omega0=W0,
    )
    _, test, gate = signal_tape(ew, tau)
    got = np.asarray(adjoint(psi_bar, test, gate, tau))
    # the same FFTs and products in float64
    np.testing.assert_allclose(
        got, expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max()
    )


# -- absorption outside the transparency range ------------------------------------
# A range that cuts the band on the red side: the fundamentals beyond 1 um (about a
# third of this grid) are absorbed, as are the signal bins beyond it.
CUT = crystals.UniaxialCrystal("BBO-like", BBO.n_o, BBO.n_e, (0.3e-6, 1.0e-6))


def _cut_setup(**kw) -> CrystalSetup:
    return CrystalSetup(CUT, math.radians(29.2), phase_match_wavelength=800e-9, **kw)


def _short_pulse():
    """A 5 fs pulse whose spectrum reaches well beyond 1 um."""
    ew = _pulse(GRID, fwhm=5e-15, gdd=0.0)
    beyond = wlfreq(GRID.omega + W0) > CUT.transparency[1]
    assert np.max(np.abs(ew[beyond])) > 0.5
    return ew


def test_absorbed_fundamentals_do_not_depend_on_the_node_count():
    # Regression (review of #31): an absorbed fundamental kept its amplitude with a
    # zeroed propagation constant, so every pair it entered had a mismatch of about
    # k_z (1300 rad per 100 um) that depth_points does not resolve, and the trace
    # moved by 6.5 % of its peak between the 18 nodes asked for and 72.
    setup = _cut_setup()
    ew = _short_pulse()
    delays = np.linspace(-20e-15, 20e-15, 9)
    needed = setup.depth_points(GRID.omega, W0, 100e-6)
    assert needed < 72
    few = _model(setup, 100e-6, delays).trace(ew, normalize=False)
    many = _model(setup, 100e-6, delays, npoints=72).trace(ew, normalize=False)
    # The rule bounds each pair's depth integral by 1e-6 of the path; summed over
    # the pairs and squared into intensity that is well under 1e-5 of the peak.
    np.testing.assert_allclose(few, many, rtol=0, atol=1e-5 * many.max())


@pytest.mark.parametrize("plane", GEOMETRIES)
def test_absorbed_fundamentals_match_the_exact_pair_sum(plane):
    setup = _cut_setup(**GEOMETRIES[plane])
    ew = _short_pulse()
    psi = _model(setup, 100e-6, np.array([8e-15])).signal_single(ew, 8e-15)
    exact = _pair_sum(setup, 100e-6, ew, 8e-15)
    # as test_signal_matches_the_exact_pair_sum
    np.testing.assert_allclose(psi, exact, atol=1e-5 * np.max(np.abs(exact)))


def test_tilt_field_error_skips_absorbed_fundamentals():
    # The library's residual estimate drops the absorbed fundamentals' pairs, as the
    # model and this module's reference do.
    setup = _cut_setup(**PRINCIPAL, delayed_beam="toward_axis")
    amp = np.abs(_short_pulse())
    expected = _worst(setup, 100e-6, amp, None)
    error = crystals.tilt_field_error(setup, GRID.omega, W0, 100e-6, amp, DELAYS)
    # as test_tilt_field_error_is_the_pair_sum_difference
    assert error == pytest.approx(expected, rel=1e-6)


def test_tilt_field_error_needs_light_the_crystal_transmits():
    setup = _cut_setup(**PRINCIPAL, delayed_beam="toward_axis")
    amp = np.where(wlfreq(GRID.omega + W0) > 1.05e-6, 1.0, 0.0)
    with pytest.raises(ValueError, match="generates no signal from this spectrum"):
        crystals.tilt_field_error(setup, GRID.omega, W0, 100e-6, amp, DELAYS)
