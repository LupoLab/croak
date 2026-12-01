"""Type I SHG crystal: indices, angles, propagation constants, depth resolution.

The crystal used throughout is a three-term Sellmeier pair with BBO-like
coefficients (Tamošauskas et al., Optical Materials Express 8, 1410 (2018), Eq. (1)),
written out here so the tests do not depend on a material registry. They are a
realistic negative uniaxial crystal; the physics tested does not depend on their
exact values.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.optimize
from numpy.polynomial.legendre import leggauss

from croak import crystals
from croak.constants import C
from croak.crystals import CrystalSetup, UniaxialCrystal
from croak.geometry import TwoBeamGeometry
from croak.grid import Grid
from croak.interactions import get_interaction
from croak.maths import wlfreq
from croak.medium import Medium, Propagation


def _sellmeier(b, c):
    def n(lam):
        l2 = (np.asarray(lam, dtype=float) * 1e6) ** 2
        return np.sqrt(
            1.0 + sum(bi * l2 / (l2 - ci) for bi, ci in zip(b, c, strict=True))
        )

    return n


BBO = UniaxialCrystal(
    "BBO-like",
    _sellmeier((0.90291, 0.83155, 0.76536), (0.003926, 0.018786, 60.01)),
    _sellmeier((1.151075, 0.21803, 0.656), (0.007142, 0.02259, 263.0)),
)
W0 = float(wlfreq(800e-9))
GRID = Grid(256, dt=3.0e-15)  # spans roughly 560-1400 nm around 800 nm


def _tuned(**kw) -> CrystalSetup:
    return CrystalSetup(BBO, math.radians(29.2), phase_match_wavelength=800e-9, **kw)


def _sinc_integral(phi):
    """(1/L) * integral_0^L exp(2 i phi z / L) dz, exactly."""
    return np.where(phi == 0, 1.0, (np.exp(2j * phi) - 1.0) / (2j * phi))


# -- indices and angles ---------------------------------------------------------
def test_extraordinary_index_limits():
    assert crystals.extraordinary_index(1.6, 1.5, 0.0) == pytest.approx(1.6)
    assert crystals.extraordinary_index(1.6, 1.5, np.pi / 2) == pytest.approx(1.5)
    # 1/n^2 is linear in sin^2(theta): halfway at 45 degrees
    n45 = crystals.extraordinary_index(1.6, 1.5, np.pi / 4)
    assert 1 / n45**2 == pytest.approx(0.5 / 1.6**2 + 0.5 / 1.5**2)


def test_dn_dtheta_matches_a_finite_difference():
    theta, h = 0.5, 1e-6
    fd = (
        crystals.extraordinary_index(1.66, 1.55, theta + h)
        - crystals.extraordinary_index(1.66, 1.55, theta - h)
    ) / (2 * h)
    # central difference error ~h^2 * n''' ~ 1e-12; float rounding ~1e-10
    assert crystals._dn_dtheta(1.66, 1.55, theta) == pytest.approx(fd, rel=1e-8)


def test_phase_matching_angle_of_800_nm():
    # Tamosauskas et al. cut their type I crystal at 29.2 degrees for SHG of 800 nm
    # and state their angles within 0.2 degrees of the measured ones (pp. 1413, 1416).
    theta = crystals.phase_matching_angle(BBO, 800e-9)
    assert math.degrees(theta) == pytest.approx(29.2, abs=0.2)
    omega = np.array([W0])
    dk = crystals._k_signal(BBO, 2 * omega, theta) - 2 * crystals._k_fundamental(
        BBO, omega, 0.0
    )
    assert abs(dk[0]) < 1e-6  # rad/m, against k ~ 2.6e7: brentq's xtol


def test_crossing_raises_the_phase_matching_angle():
    # k_z = k_o cos(alpha_int) < k_o, so the signal needs a smaller index: theta grows.
    collinear = crystals.phase_matching_angle(BBO, 800e-9)
    crossed = crystals.phase_matching_angle(BBO, 800e-9, math.radians(2.0))
    assert crossed > collinear


def test_phase_matching_angle_raises_without_a_solution():
    # Below ~410 nm BBO's birefringence cannot cancel its dispersion: no type I SHG.
    with pytest.raises(ValueError, match="cannot phase-match"):
        crystals.phase_matching_angle(BBO, 380e-9)


# -- the setup ------------------------------------------------------------------
def test_setup_needs_exactly_one_angle_specification():
    with pytest.raises(ValueError, match="exactly one of tilt"):
        CrystalSetup(BBO, 0.5)
    with pytest.raises(ValueError, match="exactly one of tilt"):
        CrystalSetup(BBO, 0.5, tilt=0.0, phase_match_wavelength=800e-9)


def test_setup_rejects_a_cut_angle_out_of_range():
    with pytest.raises(ValueError, match="cut_angle"):
        CrystalSetup(BBO, -0.1, tilt=0.0)


@pytest.mark.parametrize("polarization", [None, "vertical"])
def test_setup_with_a_geometry_needs_a_polarization(polarization):
    geometry = TwoBeamGeometry(5e-3, 0.1)
    with pytest.raises(ValueError, match="polarization"):
        CrystalSetup(BBO, 0.5, tilt=0.0, geometry=geometry, polarization=polarization)


def test_explicit_tilt_refracts_with_snell():
    setup = CrystalSetup(BBO, math.radians(29.0), tilt=math.radians(10.0))
    n = float(BBO.n_o(np.array([800e-9]))[0])
    gamma_int = math.asin(math.sin(math.radians(10.0)) / n)
    assert setup.internal_angle(W0) == pytest.approx(math.radians(29.0) + gamma_int)
    assert setup.external_tilt(W0) == math.radians(10.0)


@pytest.mark.parametrize(
    ("cut_deg", "tilt_deg", "wavelength"),
    [(23.2, 10.0, 650e-9), (23.2, 10.0, 600e-9), (29.2, -10.0, 650e-9)],
)
def test_effective_path_matches_the_exact_normal_mismatch(
    cut_deg, tilt_deg, wavelength
):
    # Independent reference: a degenerate collinear pair in a plate tilted by
    # gamma_int. The fundamentals' normal wavevector is 2 k_o cos(gamma_int); the
    # signal keeps their transverse wavevector k_t = 2 k_o sin(gamma_int) and its
    # direction psi to the normal solves K(psi) sin(psi) = k_t, with K the
    # extraordinary wavevector at theta_c + psi; its normal component is
    # K cos(psi). The phase over the plate is (normal mismatch) * L.
    setup = CrystalSetup(BBO, math.radians(cut_deg), tilt=math.radians(tilt_deg))
    gamma_int = setup.internal_tilt(W0)
    omega = float(wlfreq(wavelength))
    lam_s = np.array([wavelength / 2])
    n_o_s, n_e_s = BBO.n_o(lam_s), BBO.n_e(lam_s)
    k_o = omega / C * float(BBO.n_o(np.array([wavelength]))[0])

    def big_k(psi):
        n = crystals.extraordinary_index(n_o_s, n_e_s, setup.cut_angle + psi)[0]
        return 2 * omega / C * n

    k_t = 2 * k_o * math.sin(gamma_int)
    psi = scipy.optimize.brentq(
        lambda p: big_k(p) * math.sin(p) - k_t, gamma_int - 0.1, gamma_int + 0.1
    )
    exact = (big_k(psi) * math.cos(psi) - 2 * k_o * math.cos(gamma_int)) * 100e-6
    # the model: the mismatch along the beams over the effective path
    theta = setup.internal_angle(W0)
    dk = 2 * omega / C * crystals.extraordinary_index(n_o_s, n_e_s, theta)[0] - 2 * k_o
    model = dk * setup.path_length(100e-6, W0)
    # First order in the mismatch (|dk L| ~ 30-55 rad here): the residual is second
    # order, under 0.3 % (the old L / cos(gamma_int) path was off by about 1 %).
    assert model == pytest.approx(exact, rel=3e-3)
    assert dk * 100e-6 / math.cos(gamma_int) != pytest.approx(exact, rel=3e-3)


def test_tuned_setup_solves_the_tilt_consistently():
    setup = _tuned()
    theta = setup.internal_angle(W0)
    gamma = setup.external_tilt(W0)
    # re-tilting by the solved external angle lands on the same internal angle
    again = CrystalSetup(BBO, math.radians(29.2), tilt=gamma)
    n_pm = float(BBO.n_o(np.array([800e-9]))[0])
    assert again.cut_angle + math.asin(math.sin(gamma) / n_pm) == pytest.approx(theta)
    assert setup.internal_tilt(W0) == pytest.approx(theta - math.radians(29.2))


def test_tuning_beyond_total_internal_reflection_raises():
    # An 80-degree cut tuned to 800 nm needs about -51 degrees inside, which no
    # external angle gives (n_o sin(51 degrees) > 1).
    setup = CrystalSetup(BBO, math.radians(80.0), phase_match_wavelength=800e-9)
    with pytest.raises(ValueError, match="total internal reflection"):
        setup.external_tilt(W0)


# -- propagation constants -------------------------------------------------------
def test_crystal_propagation_carries_the_exact_mismatch():
    # beta_sig(O1+O2) - beta_in(O1) - beta_in(O2) must equal the physical mismatch
    # k_s(w1+w2) - k_z(w1) - k_z(w2): the frame terms cancel exactly.
    setup = _tuned(geometry=TwoBeamGeometry(5e-3, 0.1), polarization="parallel")
    prop = setup.propagation(GRID.omega, W0, 10e-6)
    i1, i2 = 128 + 10, 128 - 25  # centred indices of two grid frequencies
    i_s = i1 + i2 - 128  # their sum on the centred grid
    model = prop.beta_sig[i_s] - prop.beta_in[i1] - prop.beta_in[i2]
    w1, w2 = GRID.omega[i1] + W0, GRID.omega[i2] + W0
    theta = setup.internal_angle(W0)
    sin_a = math.sin(setup.crossing_half_angle)
    physical = (
        crystals._k_signal(BBO, np.array([w1 + w2]), theta)
        - crystals._k_fundamental(BBO, np.array([w1]), sin_a)
        - crystals._k_fundamental(BBO, np.array([w2]), sin_a)
    )[0]
    # absolute rounding: three wavevectors ~2.6e7 rad/m at 1e-16 relative
    assert model == pytest.approx(physical, abs=1e-6 * 2.6e7 * 1e-6)
    # and at the carrier pair the tuned crystal is phase-matched
    assert prop.beta_sig[128] - 2 * prop.beta_in[128] == pytest.approx(0.0, abs=1e-6)


def test_crystal_prefactor_is_omega_over_n_normalised_at_the_carrier():
    setup = _tuned()
    prop = setup.propagation(GRID.omega, W0, 10e-6)
    assert prop.sig_amp[128] == pytest.approx(1.0)
    theta = setup.internal_angle(W0)
    ws = GRID.omega[140] + 2 * W0
    lam = wlfreq(ws)
    n_s = crystals.extraordinary_index(BBO.n_o(lam), BBO.n_e(lam), theta)
    lam0 = wlfreq(2 * W0)
    n_0 = crystals.extraordinary_index(BBO.n_o(lam0), BBO.n_e(lam0), theta)
    assert prop.sig_amp[140] == pytest.approx((ws / n_s) / (2 * W0 / n_0), rel=1e-12)


def test_crystal_propagation_zeroes_frequencies_without_light():
    # a grid wide enough to reach negative absolute frequency at its low edge
    grid = Grid(64, dt=0.05e-15)
    prop = _tuned().propagation(grid.omega, W0, 10e-6)
    dark = grid.omega + W0 <= 0
    assert dark.any()
    assert np.all(prop.beta_in[dark] == 0.0)
    assert np.all(prop.in_amp[dark] == 0.0)
    assert np.all(np.isfinite(prop.beta_in) & np.isfinite(prop.beta_sig))


# -- depth resolution ------------------------------------------------------------
@pytest.mark.parametrize("phi", [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0])
def test_depth_rule_resolves_the_oscillation(phi):
    # The rule depth_points uses, n = ceil(phi) + 3, integrates exp(2 i phi x) over
    # [0, 1] to below 1e-6 (the accuracy the docstring promises).
    n = math.ceil(phi) + 3
    x, w = leggauss(n)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    numeric = np.sum(w * np.exp(2j * phi * x))
    assert abs(numeric - _sinc_integral(np.array(phi))) < 1e-6


def test_depth_points_grow_with_thickness():
    setup = _tuned()
    assert setup.depth_points(GRID.omega, W0, 0.0) == 1
    thin = setup.depth_points(GRID.omega, W0, 10e-6)
    thick = setup.depth_points(GRID.omega, W0, 100e-6)
    assert 3 < thin < thick
    # the mismatch scales with L, so phi does too (up to the +3 and the ceiling)
    assert thick - 3 == pytest.approx(10 * (thin - 3), abs=10)


def test_depth_points_subsample_a_fine_grid():
    setup = _tuned()
    fine = Grid(1024, dt=3.0e-15)  # the same band as GRID, four times the points
    assert setup.depth_points(fine.omega, W0, 50e-6) == pytest.approx(
        setup.depth_points(GRID.omega, W0, 50e-6), abs=1
    )


def test_signal_pairs_ignore_the_last_bit_of_the_spacing():
    # Regression: the solver rebuilds the grid from the trace's frequency axis, whose
    # spacing can differ from the session's grid in its last bit. The pairs at the
    # edge of the signal grid then fell either side of a strict comparison, and with
    # the largest mismatch at that edge the solver asked for more depth nodes than
    # the session had counted. Both copies must keep the same pairs.
    setup = _tuned()
    nudged = Grid(GRID.n, domega=float(np.nextafter(GRID.domega, np.inf)))
    dk, *_ = crystals._pair_mismatch(setup, GRID.omega, W0, setup._carrier(W0))
    dk_nudged, *_ = crystals._pair_mismatch(setup, nudged.omega, W0, setup._carrier(W0))
    assert dk_nudged.size == dk.size
    # the spacing differs by one ulp, so the mismatches agree to rounding
    np.testing.assert_allclose(dk_nudged, dk, rtol=1e-9, atol=0)


# -- the arms' delay drift --------------------------------------------------------
def test_arm_shift_is_the_first_order_tilt_rate():
    # kappa = (n_e'/n_s) sin(alpha) / c at the signal carrier, signed by the side of
    # the delayed beam; independent of omega_s (it cancels).
    geometry = TwoBeamGeometry(5e-3, 0.1)
    toward = _tuned(
        geometry=geometry, polarization="perpendicular", delayed_beam="toward_axis"
    )
    away = _tuned(
        geometry=geometry, polarization="perpendicular", delayed_beam="away_from_axis"
    )
    theta = toward.internal_angle(W0)
    lam = np.array([400e-9])
    n_o, n_e = BBO.n_o(lam), BBO.n_e(lam)
    n_s = crystals.extraordinary_index(n_o, n_e, theta)[0]
    expected = (
        crystals._dn_dtheta(n_o, n_e, theta)[0]
        / n_s
        * math.sin(geometry.crossing_half_angle)
        / C
    )
    # abs=0: kappa is ~6e-12 s/m, below pytest.approx's default absolute tolerance
    assert toward.arm_shift(W0) == pytest.approx(expected, rel=1e-12, abs=0)
    assert away.arm_shift(W0) == -toward.arm_shift(W0)
    # BBO at 800 nm, 1.43 degrees: -0.567 fs per 100 um (the explainer's number)
    assert toward.arm_shift(W0) * 100e-6 == pytest.approx(-0.567e-15, abs=0.001e-15)


def test_arm_shift_vanishes_out_of_the_principal_plane():
    geometry = TwoBeamGeometry(5e-3, 0.1)
    assert _tuned(geometry=geometry, polarization="parallel").arm_shift(W0) == 0.0
    assert _tuned().arm_shift(W0) == 0.0


@pytest.mark.parametrize("delayed_beam", [None, "upstream"])
def test_principal_plane_needs_the_delayed_beam_side(delayed_beam):
    with pytest.raises(ValueError, match="delayed_beam"):
        _tuned(
            geometry=TwoBeamGeometry(5e-3, 0.1),
            polarization="perpendicular",
            delayed_beam=delayed_beam,
        )


def test_signal_direction_solves_the_self_consistent_equation():
    # k0 n_e(theta + psi) sin(psi) = k_x, to rounding, for a spread of k_x.
    theta = 0.51
    lam = np.array([400e-9])
    n_o, n_e = BBO.n_o(lam), BBO.n_e(lam)
    n_s = float(crystals.extraordinary_index(n_o, n_e, theta)[0])
    k0 = 2 * W0 / C
    k_x = np.linspace(-0.01, 0.01, 11) * k0 * n_s
    psi = crystals._signal_direction(n_o, n_e, theta, k0, k_x, n_s)
    residual = k0 * crystals.extraordinary_index(n_o, n_e, theta + psi) * np.sin(psi)
    np.testing.assert_allclose(residual, k_x, rtol=0, atol=1e-9 * k0)


def test_crossing_wavevector_matches_internal_refraction():
    # Independent form: an ordinary beam entering at external angle alpha refracts to
    # asin(sin(alpha)/n_o) and its component along the bisector is k_o cos of that.
    alpha = math.radians(2.0)
    omega = np.array([W0])
    n_o = float(BBO.n_o(np.array([800e-9]))[0])
    k_o = W0 / C * n_o
    expected = k_o * math.cos(math.asin(math.sin(alpha) / n_o))
    got = crystals._k_fundamental(BBO, omega, math.sin(alpha))[0]
    assert got == pytest.approx(expected, rel=1e-14)


def test_transparency_limits_the_signal_and_the_depth_count():
    narrow = UniaxialCrystal("BBO-like", BBO.n_o, BBO.n_e, (380e-9, 1500e-9))
    setup = CrystalSetup(narrow, math.radians(29.2), phase_match_wavelength=800e-9)
    prop = setup.propagation(GRID.omega, W0, 50e-6)
    outside = ~narrow.transparent(GRID.omega + 2 * W0)
    assert outside.any()
    assert np.all(prop.sig_amp[outside] == 0.0)
    assert np.all(prop.beta_sig[outside] == 0.0)
    # every fundamental lies inside this range, so all are transmitted
    np.testing.assert_array_equal(prop.in_amp, 1.0)
    # pairs whose signal is absorbed no longer drive the node count
    wide = _tuned().depth_points(GRID.omega, W0, 100e-6)
    assert setup.depth_points(GRID.omega, W0, 100e-6) < wide


@pytest.mark.parametrize(
    ("kwargs", "omega0", "match"),
    [
        (dict(tilt=0.0), 0.0, "omega0 > 0"),
        (dict(tilt=math.radians(60.0)), W0, "outside 0-90 degrees"),
    ],
)
def test_setup_rejects_an_invalid_angle_or_carrier(kwargs, omega0, match):
    setup = CrystalSetup(BBO, math.radians(85.0), **kwargs)
    with pytest.raises(ValueError, match=match):
        setup.internal_angle(omega0)


@pytest.mark.parametrize(
    ("thickness", "quadrature", "match"),
    [
        (-1e-6, "gausslegendre", "finite and >= 0"),
        (math.nan, "gausslegendre", "finite and >= 0"),
        (50e-6, "uniform", "Gauss"),
    ],
)
def test_check_rejects_bad_crystal_inputs(thickness, quadrature, match):
    with pytest.raises(ValueError, match=match):
        _tuned().check(
            get_interaction("shg"), thickness, 99, GRID.omega, W0, quadrature
        )


@pytest.mark.parametrize(
    "transparency", [(2e-6, 1e-6), (0.0, 1e-6), (-1e-6, 1e-6), (1e-7, math.inf)]
)
def test_crystal_rejects_an_invalid_transparency(transparency):
    with pytest.raises(ValueError, match="0 < lo < hi"):
        UniaxialCrystal("BBO-like", BBO.n_o, BBO.n_e, transparency)


@pytest.mark.parametrize("wavelength", [0.0, -800e-9, math.nan, math.inf])
def test_setup_rejects_an_invalid_phase_match_wavelength(wavelength):
    with pytest.raises(ValueError, match="phase_match_wavelength must be"):
        CrystalSetup(BBO, math.radians(29.2), phase_match_wavelength=wavelength)


@pytest.mark.parametrize("thickness", [-100e-6, math.nan, math.inf])
def test_depth_points_rejects_an_invalid_thickness(thickness):
    with pytest.raises(ValueError, match="finite and >= 0"):
        _tuned().depth_points(GRID.omega, W0, thickness)


@pytest.mark.parametrize("thickness", [0.0, 100e-6])
def test_a_grid_the_crystal_is_opaque_over_is_refused(thickness):
    # Every fundamental (about 560-1400 nm) lies outside 1.5-2 um. At zero thickness
    # the model would otherwise return an all-zero trace without a word.
    opaque = UniaxialCrystal("BBO-like", BBO.n_o, BBO.n_e, (1.5e-6, 2e-6))
    setup = CrystalSetup(opaque, math.radians(29.2), phase_match_wavelength=800e-9)
    with pytest.raises(ValueError, match="transparent over 1500-2000 nm"):
        setup.check(get_interaction("shg"), thickness, 999, GRID.omega, W0)
    with pytest.raises(ValueError, match="no pair of grid frequencies"):
        setup.depth_points(GRID.omega, W0, thickness)


def test_a_crystal_without_a_transparency_range_names_the_grid_when_opaque():
    # indices that are nowhere finite: no pair survives, and no range is quoted
    dark = UniaxialCrystal(
        "dark",
        lambda lam: np.full_like(lam, np.nan),
        lambda lam: np.full_like(lam, 1.5),
    )
    setup = CrystalSetup(dark, math.radians(29.2), tilt=0.0)
    with pytest.raises(ValueError, match=r"in dark: the grid spans \d+-\d+ nm"):
        crystals._pair_mismatch(setup, GRID.omega, W0, crystals._Carrier(0.5, 0.0, 0.0))


def test_depth_points_include_the_arms_drift():
    # Crossing in the principal plane, the mismatch the model integrates includes
    # kappa (w1 - w2), which grows with the grid's span. 500 um at a 5.7 degree
    # half-angle on a 1.5 fs grid: the review of PR #31 found the drift adds about
    # 12 rad to phi there, more than the rule's margin of 3 nodes.
    grid = Grid(256, dt=1.5e-15)
    geometry = TwoBeamGeometry(beam_separation=20e-3, focal_length=0.1)  # 5.7 deg
    toward = _tuned(
        geometry=geometry, polarization="perpendicular", delayed_beam="toward_axis"
    )
    parallel = _tuned(geometry=geometry, polarization="parallel")
    carrier = toward._carrier(W0)
    dk, w1, w2 = crystals._pair_mismatch(toward, grid.omega, W0, carrier)
    bisector = dk - toward.arm_shift(W0) * (w1 - w2)
    path = toward.path_length(500e-6, W0)
    phi = float(np.max(np.abs(dk))) * path / 2
    phi_bisector = float(np.max(np.abs(bisector))) * path / 2
    assert phi - phi_bisector > 5.0
    assert toward.depth_points(grid.omega, W0, 500e-6) == math.ceil(phi) + 3
    # out of the principal plane there is no drift to add
    dk_par, *_ = crystals._pair_mismatch(
        parallel, grid.omega, W0, parallel._carrier(W0)
    )
    assert parallel.depth_points(grid.omega, W0, 500e-6) == (
        math.ceil(float(np.max(np.abs(dk_par))) * parallel.path_length(500e-6, W0) / 2)
        + 3
    )


@pytest.mark.parametrize("tilt_deg", [90.0, -100.0])
def test_setup_rejects_a_tilt_beyond_grazing(tilt_deg):
    with pytest.raises(ValueError, match="external tilt"):
        CrystalSetup(BBO, math.radians(29.2), tilt=math.radians(tilt_deg))


def test_tilt_field_error_needs_light():
    setup = _tuned(
        geometry=TwoBeamGeometry(5e-3, 0.1),
        polarization="perpendicular",
        delayed_beam="toward_axis",
    )
    with pytest.raises(ValueError, match="no positive value"):
        crystals.tilt_field_error(setup, GRID.omega, W0, 50e-6, np.zeros(GRID.n), [0.0])


def test_tilt_field_error_needs_a_delay():
    setup = _tuned(
        geometry=TwoBeamGeometry(5e-3, 0.1),
        polarization="perpendicular",
        delayed_beam="toward_axis",
    )
    with pytest.raises(ValueError, match="at least one delay"):
        crystals.tilt_field_error(setup, GRID.omega, W0, 50e-6, np.ones(GRID.n), [])


def test_builtin_bbo_phase_matches_800_nm_at_the_papers_cut():
    # Tamosauskas et al., Opt. Mater. Express 8, 1410 (2018) (optmat's
    # recommended BBO, both rays) give the collinear Type I SHG angle of 800 nm
    # as 29.226 degrees with optmat's air-relative reading of the formula
    # (29.211 read in vacuum); optmat pins 29.226 (TC-1095). Matching the
    # paper's nominal 29.2 degree cut is a consistency check, not an independent
    # one: the formula was fitted partly to phase-matching data of such crystals.
    # The tilt solve converges far below the 1e-3 degree tolerance.
    bbo = crystals.builtin_crystal("BBO")
    setup = CrystalSetup(bbo, math.radians(29.2), phase_match_wavelength=800e-9)
    assert math.degrees(setup.internal_angle(W0)) == pytest.approx(29.226, abs=1e-3)
    # the range both of optmat's formulas hold over: 0.188-5.2 um (stated)
    lo, hi = bbo.transparency
    assert 0.18e-6 < lo < 0.19e-6 and 5.1e-6 < hi < 5.3e-6


def test_builtin_crystal_names_are_case_insensitive_and_cached():
    assert crystals.builtin_crystal("bbo") is crystals.builtin_crystal("BBO")
    assert crystals.builtin_crystal("bbo").name == "BBO"


def test_unknown_builtin_crystal_raises():
    with pytest.raises(ValueError, match="unknown crystal 'KDP'.*BBO"):
        crystals.builtin_crystal("KDP")


def test_a_builtin_crystal_missing_from_optmat_is_a_value_error(monkeypatch):
    # An optmat without the crystal's models raises its own error; croak reports
    # it as a ValueError naming what is missing, which the GUI read-out catches.
    from optmat.exceptions import DataError

    def missing(name, axis):
        raise DataError(f"no dispersion model is recommended for {name} yet")

    monkeypatch.setattr(crystals, "default_model", missing)
    with pytest.raises(ValueError, match="the installed optmat has no indices for BBO"):
        crystals._load_crystal.__wrapped__("BBO")


# -- the medium interface ---------------------------------------------------------
def test_a_crystal_setup_is_a_dispersive_medium():
    setup = _tuned()
    assert isinstance(setup, Medium)
    assert setup.dispersive
    assert isinstance(setup.propagation(GRID.omega, W0, 10e-6), Propagation)


def test_check_accepts_enough_nodes_for_shg():
    setup = _tuned()
    needed = setup.depth_points(GRID.omega, W0, 50e-6)
    setup.check(get_interaction("shg"), 50e-6, needed, GRID.omega, W0)
    with pytest.raises(ValueError, match=f"npoints >= {needed}"):
        setup.check(get_interaction("shg"), 50e-6, needed - 1, GRID.omega, W0)


@pytest.mark.parametrize("interaction", ["pg", "sd"])
def test_check_refuses_an_interaction_other_than_shg(interaction):
    with pytest.raises(ValueError, match="Type I SHG only"):
        _tuned().check(get_interaction(interaction), 0.0, 1, GRID.omega, W0)


@pytest.mark.parametrize("thickness", [-100e-6, math.nan, math.inf])
def test_propagation_and_path_reject_an_invalid_thickness(thickness):
    setup = _tuned()
    with pytest.raises(ValueError, match="finite and >= 0"):
        setup.propagation(GRID.omega, W0, thickness)
    with pytest.raises(ValueError, match="finite and >= 0"):
        setup.path_length(thickness, W0)


@pytest.mark.parametrize("wavelength", [0.0, -800e-9, math.nan, math.inf])
def test_phase_matching_angle_rejects_an_invalid_wavelength(wavelength):
    # refused before any division, so no RuntimeWarning (warnings are errors here)
    with pytest.raises(ValueError, match="finite and > 0 m"):
        crystals.phase_matching_angle(BBO, wavelength)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(polarization="perpendicular"),
        dict(polarization="parallel"),
        dict(delayed_beam="toward_axis"),
        dict(polarization="perpendicular", delayed_beam="away_from_axis"),
    ],
)
def test_setup_refuses_beam_settings_without_a_geometry(kwargs):
    with pytest.raises(ValueError, match="give them with a geometry"):
        _tuned(**kwargs)


def test_setup_validates_the_delayed_beam_whenever_given():
    # out of the principal plane the side is ignored, but a bad value is still caught
    geometry = TwoBeamGeometry(5e-3, 0.1)
    with pytest.raises(ValueError, match="delayed_beam must be"):
        _tuned(geometry=geometry, polarization="parallel", delayed_beam="bogus")
    ignored = _tuned(
        geometry=geometry, polarization="parallel", delayed_beam="toward_axis"
    )
    assert ignored.arm_shift(W0) == 0.0


def test_fundamentals_outside_the_range_are_not_transmitted():
    # a range ending at 1 um: the red third of the fundamentals is absorbed
    cut = UniaxialCrystal("BBO-like", BBO.n_o, BBO.n_e, (0.3e-6, 1.0e-6))
    setup = CrystalSetup(cut, math.radians(29.2), phase_match_wavelength=800e-9)
    prop = setup.propagation(GRID.omega, W0, 50e-6)
    absorbed = wlfreq(GRID.omega + W0) > 1.0e-6
    assert 0.2 < absorbed.mean() < 0.5
    np.testing.assert_array_equal(prop.in_amp, np.where(absorbed, 0.0, 1.0))
