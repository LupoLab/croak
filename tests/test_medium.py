"""The medium interface: the isotropic slab, the conversion and the propagators."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
from test_crystals import BBO, W0

from croak import materials
from croak.crystals import CrystalSetup
from croak.forward import ForwardModel, maketrace
from croak.forward_jax import make_param_trace_fn, make_trace_fn
from croak.grid import Grid
from croak.interactions import get_interaction
from croak.medium import IsotropicSlab, Medium, Propagation, as_medium

GRID = Grid(64, dt=3.0e-15)


def _pulse():
    """A chirped Gaussian at the carrier."""
    et = np.exp(-0.5 * (GRID.t / 6e-15) ** 2).astype(complex)
    return GRID.fft(et) * np.exp(0.5j * 40e-30 * GRID.omega**2)


# -- conversion -------------------------------------------------------------------
@pytest.mark.parametrize("material", ["SiO2", "BK7", None])
def test_as_medium_makes_a_slab_of_a_name_or_none(material):
    assert as_medium(material) == IsotropicSlab(material)


@pytest.mark.parametrize(
    "medium",
    [
        IsotropicSlab("SiO2"),
        CrystalSetup(BBO, math.radians(29.2), phase_match_wavelength=800e-9),
    ],
)
def test_as_medium_passes_a_medium_through(medium):
    assert as_medium(medium) is medium


@pytest.mark.parametrize("material", [3.0, object(), ("SiO2",)])
def test_as_medium_refuses_anything_else(material):
    with pytest.raises(TypeError, match="material must be a material name"):
        as_medium(material)


def test_a_slab_name_must_be_a_string():
    with pytest.raises(TypeError, match="material name or None, got int"):
        IsotropicSlab(5)  # type: ignore[arg-type]


# -- the isotropic slab -----------------------------------------------------------
def test_a_slab_is_a_medium_and_a_string_is_not():
    assert isinstance(IsotropicSlab("SiO2"), Medium)
    assert not isinstance("SiO2", Medium)


def test_a_named_slab_shares_one_beta():
    prop = IsotropicSlab("SiO2").propagation(GRID.omega, W0, 10e-6)
    np.testing.assert_array_equal(prop.beta_in, materials.beta("SiO2", GRID.omega, W0))
    np.testing.assert_array_equal(prop.beta_in, prop.beta_sig)
    np.testing.assert_array_equal(prop.in_amp, 1.0)
    np.testing.assert_array_equal(prop.sig_amp, 1.0)
    assert prop.path_length == 10e-6
    assert prop.arm_shift == 0.0


def test_no_material_is_dispersionless():
    slab = IsotropicSlab()
    assert not slab.dispersive
    assert IsotropicSlab("SiO2").dispersive
    np.testing.assert_array_equal(slab.propagation(GRID.omega, W0, 0.0).beta_in, 0.0)


def test_a_slab_leaves_the_node_count_to_the_caller():
    assert IsotropicSlab("SiO2").depth_points(GRID.omega, W0, 100e-6) is None


def test_a_dispersive_slab_cannot_model_shg():
    shg = get_interaction("shg")
    with pytest.raises(ValueError, match="dispersive propagation in an isotropic"):
        IsotropicSlab("SiO2").check(shg, 10e-6, 5, GRID.omega, W0)


@pytest.mark.parametrize(
    ("name", "interaction", "thickness"),
    [
        ("SiO2", "pg", 10e-6),
        ("SiO2", "sd", 10e-6),
        ("SiO2", "shg", 0.0),  # a thin medium has no propagation to model
        (None, "shg", 10e-6),  # nor has a dispersionless one
    ],
)
def test_a_slab_accepts_what_it_can_model(name, interaction, thickness):
    IsotropicSlab(name).check(get_interaction(interaction), thickness, 5, [0.0], W0)


# -- the propagators ----------------------------------------------------------------
def _propagation(arm_shift):
    rng = np.random.default_rng(3)
    beta = rng.standard_normal(GRID.n) * 1e5
    in_amp = np.where(np.arange(GRID.n) < 5, 0.0, 1.0)  # the first five absorbed
    return Propagation(beta, beta, in_amp, np.ones(GRID.n), 20e-6, arm_shift)


def test_arm_props_are_in_dft_bin_order_and_absorb():
    prop = _propagation(0.0)
    nodes = np.array([0.0, 5e-6, 15e-6])
    test, gate = prop.arm_props(GRID.omega, nodes)
    assert test is gate
    expected = np.fft.ifftshift(prop.in_amp)[:, None] * np.exp(
        1j * np.outer(np.fft.ifftshift(prop.beta_in), nodes)
    )
    np.testing.assert_array_equal(test, expected)
    assert np.all(np.fft.fftshift(test, axes=0)[:5] == 0.0)


def test_arm_props_drift_apart_about_mid_depth():
    # the gate-over-test ratio is exp(-2 i kappa Omega (P/2 - z)): no drift at P/2
    kappa = -5.7e-12  # s/m, BBO's at 1.4 degrees
    prop = _propagation(kappa)
    nodes = np.array([0.0, 10e-6, 20e-6])
    test, gate = prop.arm_props(GRID.omega, nodes)
    base, _ = _propagation(0.0).arm_props(GRID.omega, nodes)
    omega_bin = np.fft.ifftshift(GRID.omega)
    lit = base != 0
    ratio = np.exp(2j * kappa * np.outer(omega_bin, 10e-6 - nodes))
    np.testing.assert_allclose(test[lit], (base * np.sqrt(ratio))[lit], rtol=1e-12)
    np.testing.assert_allclose(test[lit] / gate[lit], ratio[lit], rtol=1e-12)
    np.testing.assert_allclose(test[:, 1], gate[:, 1], rtol=1e-12)


# -- the forward models take any medium --------------------------------------------
def test_a_slab_object_is_the_material_name():
    delays = np.linspace(-20e-15, 20e-15, 5)
    kw = dict(thickness=20e-6, npoints=8, omega0=W0)
    ew = _pulse()
    by_name = maketrace(GRID.omega, delays, ew, "pg", material="SiO2", **kw)
    by_slab = maketrace(
        GRID.omega, delays, ew, "pg", material=IsotropicSlab("SiO2"), **kw
    )
    np.testing.assert_array_equal(by_slab, by_name)
    jax_trace = make_trace_fn(
        GRID.omega, delays, "pg", material=IsotropicSlab("SiO2"), normalize=True, **kw
    )
    # the JAX twin evaluates the same FFTs and quadrature in float64
    np.testing.assert_allclose(np.asarray(jax_trace(ew)), by_name, rtol=1e-10)


@dataclass(frozen=True)
class _Lossy:
    """A medium of its own: dispersionless, absorbing below the carrier."""

    @property
    def dispersive(self) -> bool:
        return True

    def propagation(self, omega, omega0, thickness):
        omega = np.asarray(omega, dtype=float)
        zeros = np.zeros_like(omega)
        in_amp = np.where(omega < 0, 0.0, 1.0)
        return Propagation(zeros, zeros, in_amp, np.ones_like(omega), thickness)

    def check(self, interaction, thickness, npoints, omega, omega0, quadrature="gl"):
        if npoints < 2:
            raise ValueError("the lossy medium needs two nodes")

    def depth_points(self, omega, omega0, thickness):
        return 2


def test_the_forward_models_ask_any_medium():
    # A medium the forward models have never heard of: its check runs, and its
    # transmission removes the red half of the spectrum from both arms.
    medium = _Lossy()
    assert isinstance(medium, Medium)
    delays = np.linspace(-20e-15, 20e-15, 5)
    ew = _pulse()
    with pytest.raises(ValueError, match="two nodes"):
        ForwardModel(GRID.omega, delays, "shg", material=medium, omega0=W0)
    model = ForwardModel(
        GRID.omega, delays, "shg", material=medium, thickness=1e-6, npoints=2, omega0=W0
    )
    assert model.medium is medium
    blue = np.where(GRID.omega < 0, 0.0, ew)
    thin = ForwardModel(GRID.omega, delays, "shg").trace(blue, normalize=False)
    # a dispersionless 1 um slab is the thin model times its path
    expected = thin * 1e-12
    # the same FFTs, the depth sum's rounding relative to the peak
    np.testing.assert_allclose(
        model.trace(ew, normalize=False), expected, rtol=0, atol=1e-12 * expected.max()
    )
    # but the slab-only JAX options refuse it
    with pytest.raises(ValueError, match="_Lossy medium does not support"):
        make_param_trace_fn(
            GRID.omega,
            delays,
            "shg",
            material=medium,
            thickness=1e-6,
            npoints=2,
            omega0=W0,
            fit_thickness=True,
        )


def test_the_forward_model_refuses_what_is_not_a_medium():
    with pytest.raises(TypeError, match="material must be"):
        ForwardModel(GRID.omega, [0.0], "pg", material=3.0)  # type: ignore[arg-type]
