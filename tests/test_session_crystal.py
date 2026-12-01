"""The SHG crystal in a session: settings to CrystalSetup, and into the retrieval."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from croak import crystals
from croak.crystals import CrystalSetup
from croak.grid import Grid
from croak.maths import wlfreq
from croak.medium import IsotropicSlab
from croak.session import pipeline as session_pipeline
from croak.session.options import SessionOptions
from croak.session.params import RetrieveParams
from croak.session.pipeline import (
    bootstrap_solver_kwargs,
    covariance_kwargs,
    crystal_setup,
    fits_thickness,
    retrieval_medium,
    retrieval_npoints,
)

W0 = float(wlfreq(800e-9))


def _td(interaction="shg"):
    """A stand-in for TraceData: the fields the session reads here."""
    return SimpleNamespace(
        interaction=interaction,
        grid=Grid(64, dt=3e-15),
        omega0_pulse=W0,
        Iomega=None,
        marginal_medium=None,
        marginal_thickness=0.0,
        marginal_corrected=False,
    )


def test_crystal_setup_phase_matched_and_crossing_in_the_principal_plane():
    p = RetrieveParams(
        polarization="perpendicular",
        delayed_beam="away_from_axis",
        beam_separation_mm=10.0,
        focal_f_mm=100.0,
    )
    setup = crystal_setup(p)
    assert setup.crystal is crystals.builtin_crystal("BBO")
    assert setup.cut_angle == pytest.approx(math.radians(29.2))
    assert setup.phase_match_wavelength == pytest.approx(800e-9)
    assert setup.tilt is None
    assert setup.crossing_half_angle == pytest.approx(math.atan(10.0 / 200.0))
    assert setup.in_principal_plane
    assert setup.delayed_beam == "away_from_axis"


def test_crystal_setup_with_a_tilt_and_the_polarisation_in_the_crossing_plane():
    p = RetrieveParams(angle_mode="tilt", tilt_deg=2.5, polarization="parallel")
    setup = crystal_setup(p)
    assert setup.tilt == pytest.approx(math.radians(2.5))
    assert setup.phase_match_wavelength is None
    assert not setup.in_principal_plane
    assert setup.delayed_beam is None  # the side matters only in the principal plane


def test_crystal_setup_without_beam_separation_is_collinear():
    setup = crystal_setup(RetrieveParams(beam_separation_mm=0.0))
    assert setup.geometry is None
    assert setup.polarization is None and setup.delayed_beam is None


def test_crystal_setup_refuses_an_unknown_angle_mode():
    with pytest.raises(ValueError, match="angle_mode must be"):
        crystal_setup(RetrieveParams(angle_mode="auto"))


@pytest.mark.parametrize(
    ("dispersive", "interaction", "expected"),
    [
        (False, "shg", IsotropicSlab(None)),
        (True, "pg", IsotropicSlab("BK7")),
        (True, "shg", CrystalSetup),
    ],
)
def test_retrieval_medium_is_a_slab_or_a_crystal(dispersive, interaction, expected):
    p = RetrieveParams(dispersive=dispersive, material="BK7")
    medium = retrieval_medium(p, _td(interaction))
    if isinstance(expected, IsotropicSlab):
        assert medium == expected
    else:
        assert isinstance(medium, expected)


def test_retrieval_npoints_gives_a_crystal_the_nodes_it_needs():
    td = _td()
    p = RetrieveParams(dispersive=True, thickness_um=100.0, npoints=2)
    medium = retrieval_medium(p, td)
    needed = medium.depth_points(td.grid.omega, W0, 100e-6)
    assert needed > 2
    # the crystal's own count, whatever the slab's (GUI-tied) npoints says
    assert retrieval_npoints(p, td, medium, 100e-6) == needed
    many = RetrieveParams(dispersive=True, thickness_um=100.0, npoints=needed + 50)
    assert retrieval_npoints(many, td, medium, 100e-6) == needed
    # a slab keeps the settings' count
    assert retrieval_npoints(p, _td("pg"), IsotropicSlab("BK7"), 100e-6) == 2
    # so does a crystal of zero thickness, which needs no depth integral
    assert retrieval_npoints(p, td, medium, 0.0) == 2


def test_a_crystals_thickness_is_not_fitted_yet():
    p = RetrieveParams(solver="lbfgs-ad", dispersive=True, fit_thickness=True)
    assert fits_thickness(p, IsotropicSlab("BK7")) is True
    assert fits_thickness(p, crystal_setup(p)) is False
    assert fits_thickness(p, IsotropicSlab(None)) is False
    td = _td()
    assert bootstrap_solver_kwargs(p, td)["fit_thickness"] is False
    assert covariance_kwargs(p, td)["fit_thickness"] is False


def test_run_retrieval_does_not_fit_a_crystals_thickness(monkeypatch):
    captured: dict = {}

    def _fake(td, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(spectrum=np.ones(64))

    monkeypatch.setattr(session_pipeline, "retrieve_from_tracedata", _fake)
    p = RetrieveParams(solver="lbfgs-ad", dispersive=True, fit_thickness=True)
    # the ticked fit is not applied, and the user is told so once
    with pytest.warns(UserWarning, match="crystal's thickness is not fitted yet"):
        session_pipeline.run_retrieval(p, _td())
    assert captured["fit_thickness"] is False


def test_run_uncertainty_warns_that_a_crystals_thickness_is_not_fitted(monkeypatch):
    monkeypatch.setattr(
        session_pipeline, "estimate_fwhm_uncertainty", lambda *a, **k: "u"
    )
    rp = RetrieveParams(solver="lbfgs-ad", dispersive=True, fit_thickness=True)
    td = _td()
    td.trace = np.ones((4, 3))
    up = session_pipeline.UncertaintyParams(method="delay")
    with pytest.warns(UserWarning, match="crystal's thickness is not fitted yet"):
        session_pipeline.run_uncertainty(up, rp, SimpleNamespace(omega0=W0), td)


@pytest.mark.parametrize("dispersive", [False, True])
def test_a_slabs_thickness_fit_does_not_warn(monkeypatch, dispersive):
    # without dispersion the fit is off as before, and a slab's is fitted: neither
    # is the crystal's silent drop, so neither warns (warnings are errors here)
    captured: dict = {}

    def _fake(td, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(spectrum=np.ones(64))

    monkeypatch.setattr(session_pipeline, "retrieve_from_tracedata", _fake)
    p = RetrieveParams(solver="lbfgs-ad", dispersive=dispersive, fit_thickness=True)
    session_pipeline.run_retrieval(p, _td("pg"))
    assert captured["fit_thickness"] is dispersive


# The repro of the review of #37: the envelope is evaluated on p.npoints nodes
# (6 here), the crystal needs its own count (10 for this trace), and the solver
# refused the mismatch with "depth_weight must have one entry per quadrature
# node". The session now refuses the combination up front, with the reason.
ENVELOPE_CRYSTAL = RetrieveParams(
    solver="lbfgs-ad",
    dispersive=True,
    thickness_um=30.0,
    npoints=6,
    envelope=True,
    envelope_zr_um=100.0,
    envelope_lw_um=100.0,
    polarization="parallel",
)


def test_run_retrieval_refuses_the_envelope_with_a_crystal(monkeypatch):
    monkeypatch.setattr(
        session_pipeline,
        "retrieve_from_tracedata",
        lambda td, **kw: pytest.fail("the envelope must be refused before solving"),
    )
    with pytest.raises(ValueError, match="generation envelope.*crystal"):
        session_pipeline.run_retrieval(ENVELOPE_CRYSTAL, _td())


@pytest.mark.parametrize("method", ["parametric", "delay", "thickness"])
def test_the_bootstraps_refuse_the_envelope_with_a_crystal(monkeypatch, method):
    # the bootstraps and the thickness bootstrap (whose node count changes per
    # draw) all build on bootstrap_solver_kwargs
    monkeypatch.setattr(
        session_pipeline,
        "estimate_fwhm_uncertainty",
        lambda *a, **k: pytest.fail("the envelope must be refused before running"),
    )
    td = _td()
    td.trace = np.ones((4, 3))
    up = session_pipeline.UncertaintyParams(method=method, noise_source="manual")
    with pytest.raises(ValueError, match="generation envelope.*crystal"):
        session_pipeline.run_uncertainty(
            up, ENVELOPE_CRYSTAL, SimpleNamespace(omega0=W0), td
        )


def test_a_slab_keeps_the_envelope():
    p = replace(ENVELOPE_CRYSTAL, material="BK7")
    weights = bootstrap_solver_kwargs(p, _td("pg"))["depth_weight"]
    assert weights.shape == (p.npoints,)


@pytest.mark.parametrize(
    "method", ["parametric", "delay", "frequency", "thickness", "covariance"]
)
def test_every_uncertainty_method_refuses_a_marginal_corrected_trace(
    monkeypatch, method
):
    # The review of #37: retrieve thin from a corrected trace, tick the crystal,
    # run the uncertainty. Every method used to model the crystal through it.
    for name in ("estimate_fwhm_uncertainty", "covariance_uncertainty"):
        monkeypatch.setattr(
            session_pipeline,
            name,
            lambda *a, **k: pytest.fail("the trace must be refused before running"),
        )
    td = _td()
    td.marginal_corrected = True  # onto the thin marginal
    td.trace = np.ones((4, 3))
    td.Iomega = np.exp(-((td.grid.omega / 2e14) ** 2))
    rp = RetrieveParams(solver="lbfgs-ad", dispersive=True, thickness_um=50.0)
    up = session_pipeline.UncertaintyParams(method=method, noise_source="manual")
    with pytest.raises(ValueError, match="marginal-corrected.*Check stage"):
        session_pipeline.run_uncertainty(up, rp, SimpleNamespace(omega0=W0), td)


def test_a_retrieval_crossing_in_the_principal_plane_checks_the_tilt(monkeypatch):
    # A 5 fs-wide spectrum in 300 um crossing at 2.86 degrees: the first-order
    # tilt model leaves about 2 % (tests/test_forward_crystal.py), so it warns.
    from croak.crystals import CrystalApproximationWarning
    from croak.pulses import gaussian_pulse

    td = _td()
    td.delays = np.linspace(-30e-15, 30e-15, 21)
    td.trace = np.ones((td.grid.n, td.delays.size))
    spectrum = gaussian_pulse(td.grid, 5e-15)
    monkeypatch.setattr(
        session_pipeline,
        "retrieve_from_tracedata",
        lambda td, **kw: SimpleNamespace(spectrum=spectrum),
    )
    p = RetrieveParams(
        solver="lbfgs-ad",
        dispersive=True,
        thickness_um=300.0,
        polarization="perpendicular",
        beam_separation_mm=10.0,
    )
    with pytest.warns(CrystalApproximationWarning, match="first order only"):
        session_pipeline.run_retrieval(p, td)


def test_the_thickness_uncertainty_needs_dispersive_propagation():
    rp = RetrieveParams(solver="lbfgs-ad", dispersive=False)
    up = session_pipeline.UncertaintyParams(method="thickness")
    td = _td()
    td.trace = np.ones((4, 3))
    with pytest.raises(ValueError, match="needs dispersive propagation"):
        session_pipeline.run_uncertainty(up, rp, SimpleNamespace(omega0=W0), td)


def test_run_retrieval_passes_the_crystal_and_its_nodes(monkeypatch):
    captured: dict = {}

    def _fake(td, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(spectrum=np.ones(64))

    monkeypatch.setattr(session_pipeline, "retrieve_from_tracedata", _fake)
    p = RetrieveParams(solver="lbfgs-ad", dispersive=True, thickness_um=50.0)
    td = _td()
    session_pipeline.run_retrieval(p, td)
    assert isinstance(captured["material"], CrystalSetup)
    assert captured["thickness"] == pytest.approx(50e-6)
    assert captured["npoints"] == captured["material"].depth_points(
        td.grid.omega, W0, 50e-6
    )


def test_uncertainty_kwargs_carry_the_crystal():
    p = RetrieveParams(solver="lbfgs-ad", dispersive=True, thickness_um=50.0)
    td = _td()
    for kwargs in (bootstrap_solver_kwargs(p, td), covariance_kwargs(p, td)):
        assert isinstance(kwargs["material"], CrystalSetup)
        assert kwargs["npoints"] >= kwargs["material"].depth_points(
            td.grid.omega, W0, 50e-6
        )


def test_thickness_uncertainty_draws_through_the_crystal(monkeypatch):
    captured: dict = {}

    def _fake(result, measured, **kwargs):
        captured.update(kwargs)
        return "uncertainty"

    monkeypatch.setattr(session_pipeline, "estimate_fwhm_uncertainty", _fake)
    rp = RetrieveParams(solver="lbfgs-ad", dispersive=True, thickness_um=50.0)
    up = session_pipeline.UncertaintyParams(method="thickness")
    td = _td()
    td.trace = np.ones((4, 3))
    result = SimpleNamespace(omega0=W0)
    session_pipeline.run_uncertainty(up, rp, result, td)
    assert isinstance(captured["material"], CrystalSetup)


def test_crystal_settings_round_trip_through_options_toml(tmp_path):
    retrieve = RetrieveParams(
        dispersive=True,
        crystal="BBO",
        cut_angle_deg=33.4,
        angle_mode="tilt",
        tilt_deg=-1.5,
        phase_match_nm=780.0,
        polarization="perpendicular",
        delayed_beam="away_from_axis",
        beam_separation_mm=7.5,
    )
    options = SessionOptions().with_(retrieve=retrieve)
    path = str(tmp_path / "options.toml")
    options.to_toml(path)
    assert SessionOptions.from_toml(path).retrieve == retrieve


def _tilt_case(n=256, dt=1.5e-15):
    """A 6 fs pulse on a wide grid, crossing at 2.86 degrees in the principal plane."""
    from croak.pulses import gaussian_pulse

    grid = Grid(n, dt=dt)
    td = SimpleNamespace(
        interaction="shg",
        grid=grid,
        omega0_pulse=W0,
        delays=np.linspace(-30e-15, 30e-15, 21),
        trace=np.ones((n, 21)),
        Iomega=None,
        marginal_corrected=False,
    )
    p = RetrieveParams(
        dispersive=True,
        thickness_um=300.0,
        polarization="perpendicular",
        beam_separation_mm=10.0,
    )
    return p, td, SimpleNamespace(spectrum=gaussian_pulse(grid, 6e-15))


def test_crystal_tilt_error_on_the_cropped_band_matches_the_full_grid():
    # the crop keeps every pair whose amplitude exceeds 1e-3 of the peak and all
    # their sum frequencies, so it changes the estimate only at that level
    p, td, result = _tilt_case()
    setup = crystal_setup(p)
    delays = np.linspace(td.delays.min(), td.delays.max(), 9)
    full = crystals.tilt_field_error(
        setup, td.grid.omega, W0, 300e-6, np.abs(result.spectrum), delays
    )
    cropped = session_pipeline.crystal_tilt_error(p, td, result)
    assert full > 0.01
    assert cropped == pytest.approx(full, rel=1e-3)


@pytest.mark.parametrize("broken", ["parallel", "zero trace", "nan spectrum"])
def test_crystal_tilt_error_is_none_when_there_is_nothing_to_check(broken):
    p, td, result = _tilt_case(n=64, dt=3e-15)
    if broken == "parallel":
        p = RetrieveParams(dispersive=True, polarization="parallel")
    elif broken == "zero trace":
        td.trace = np.zeros_like(td.trace)
    else:
        result = SimpleNamespace(spectrum=np.full(td.grid.n, np.nan))
    assert session_pipeline.crystal_tilt_error(p, td, result) is None


def test_run_retrieval_can_leave_the_tilt_check_to_the_caller(monkeypatch):
    import warnings

    p, td, result = _tilt_case(n=64, dt=3e-15)
    monkeypatch.setattr(
        session_pipeline, "retrieve_from_tracedata", lambda td, **kw: result
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session_pipeline.run_retrieval(p, td, check_tilt=False)


# -- the two beams' delay smearing (croak.smearing.shg_two_beam_kernel) ---------
def test_beam_geometry_is_one_source_for_the_crystal_and_the_smearing():
    from croak.session.pipeline import beam_geometry

    p = RetrieveParams(beam_separation_mm=8.0, focal_f_mm=150.0, beam_diameter_mm=2.5)
    geometry = beam_geometry(p)
    assert geometry.beam_separation == pytest.approx(8e-3)
    assert geometry.focal_length == pytest.approx(0.15)
    assert geometry.beam_diameter == pytest.approx(2.5e-3)
    assert crystal_setup(p).geometry == geometry
    assert beam_geometry(RetrieveParams(beam_separation_mm=0.0)) is None


def test_shg_smearing_kernel_is_the_two_beam_blur_at_the_pulse_wavelength():
    from croak.session.pipeline import beam_geometry, pulse_wavelength, smearing_kernel
    from croak.smearing import shg_two_beam_kernel

    td = _td()
    p = RetrieveParams(smearing=True, beam_separation_mm=10.0, beam_diameter_mm=2.0)
    kernel = smearing_kernel(p, td)
    assert kernel == shg_two_beam_kernel(beam_geometry(p), pulse_wavelength(td))
    # the mask geometry's fixed multiplier does not apply to the two beams
    scaled = smearing_kernel(RetrieveParams(**{**p.__dict__, "smear_scale": 0.5}), td)
    assert scaled == kernel
    # collinear beams have nothing to smear, and smearing off is off
    assert (
        smearing_kernel(RetrieveParams(smearing=True, beam_separation_mm=0.0), td)
        is None
    )
    assert smearing_kernel(RetrieveParams(smearing=False), td) is None


def test_pulse_wavelength_is_the_spectrum_centroid_else_the_carrier():
    from croak.session.pipeline import pulse_wavelength

    td = _td()
    assert pulse_wavelength(td) == pytest.approx(800e-9, rel=1e-12, abs=0)
    # a spectrum weighted to the blue moves the wavelength the kernel is taken at
    omega_abs = td.grid.omega + W0
    td.Iomega = np.exp(-(((omega_abs - 1.05 * W0) / (0.05 * W0)) ** 2))
    centroid = np.sum(omega_abs * td.Iomega) / np.sum(td.Iomega)
    assert pulse_wavelength(td) == pytest.approx(
        2 * np.pi * 299792458.0 / centroid, rel=1e-12, abs=0
    )
    assert pulse_wavelength(td) < 780e-9
    td.Iomega = np.zeros_like(td.Iomega)  # an empty spectrum: the carrier
    assert pulse_wavelength(td) == pytest.approx(800e-9, rel=1e-12, abs=0)


def test_collinear_shg_with_a_smearing_fit_does_not_fit_a_missing_kernel(monkeypatch):
    from croak.session.pipeline import fits_smearing, smearing_kernel

    captured: dict = {}

    def _fake(td, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(spectrum=np.ones(64))

    monkeypatch.setattr(session_pipeline, "retrieve_from_tracedata", _fake)
    p = RetrieveParams(
        solver="lbfgs-ad",
        smearing=True,
        fit_smearing=True,
        fit_smearing_split=True,
        beam_separation_mm=0.0,
    )
    td = _td()
    assert smearing_kernel(p, td) is None
    assert fits_smearing(p, None) is False
    session_pipeline.run_retrieval(p, td)
    assert captured["smearing"] is None
    assert captured["fit_smearing"] is False and captured["fit_smearing_split"] is False
    for kwargs in (bootstrap_solver_kwargs(p, td), covariance_kwargs(p, td)):
        assert kwargs["fit_smearing"] is False


@pytest.mark.parametrize(
    ("dispersive", "interaction"), [(False, "shg"), (True, "pg"), (True, "sd")]
)
def test_marginal_medium_is_none_without_an_shg_crystal(dispersive, interaction):
    p = RetrieveParams(dispersive=dispersive)
    assert session_pipeline.marginal_medium(p, interaction) is None


def test_marginal_medium_is_the_retrievals_crystal():
    p = RetrieveParams(dispersive=True, thickness_um=40.0)
    assert session_pipeline.marginal_medium(p, "SHG") == crystal_setup(p)


@pytest.mark.parametrize("correct", [False, True])
def test_build_tracedata_hands_the_crystal_to_the_correction_only(monkeypatch, correct):
    seen = {}
    monkeypatch.setattr(
        session_pipeline.preprocess, "load_and_clean", lambda *a, **kw: seen.update(kw)
    )
    data = dict.fromkeys(
        ("trace", "lam", "scanaxis", "interaction", "input_unit", "lam_spec"), None
    ) | {"Ilam_spec": None}
    setup = crystal_setup(RetrieveParams())
    preproc = SessionOptions().preproc
    preproc.marginal_correct = correct
    session_pipeline.build_tracedata(preproc, data, material=setup, thickness=10e-6)
    assert seen["marginal_correct"] is correct
    assert seen["marginal_material"] is (setup if correct else None)
    assert seen["marginal_thickness"] == 10e-6


@pytest.mark.parametrize("correct", [False, True])
def test_the_session_corrects_through_the_retrievals_crystal(monkeypatch, correct):
    from croak.session import engine

    seen = {}
    monkeypatch.setattr(
        engine.pipeline,
        "build_tracedata",
        lambda p, data, *, material, thickness: seen.update(
            material=material, thickness=thickness
        ),
    )
    options = SessionOptions()
    options.retrieve.dispersive = True
    options.retrieve.thickness_um = 25.0
    options.preproc.marginal_correct = correct
    engine._preproc_stage(options, {"interaction": "shg"})
    assert seen["thickness"] == pytest.approx(25e-6, rel=1e-12)
    if not correct:
        assert seen["material"] is None
        return
    assert seen["material"] == crystal_setup(options.retrieve)


def test_pulse_carrier_is_the_retrieval_grids_carrier():
    from croak.grid import gridparams_lambda

    preproc = SessionOptions().preproc
    preproc.lam_min_nm, preproc.lam_max_nm = 600.0, 1100.0
    _, _, omega0 = gridparams_lambda(100e-15, lambda_min=600e-9, lambda_max=1100e-9)
    assert session_pipeline.pulse_carrier(preproc) == pytest.approx(omega0, rel=1e-12)


def test_the_thickness_uncertainty_refuses_a_crystal_corrected_trace():
    # each draw would retrieve at another thickness a trace whose marginal the
    # correction fixed to the central thickness's
    rp = RetrieveParams(solver="lbfgs-ad", dispersive=True)
    up = session_pipeline.UncertaintyParams(method="thickness")
    td = _td()
    td.trace = np.ones((4, 3))
    td.Iomega = np.exp(-((td.grid.omega / 2e14) ** 2))
    td.marginal_corrected = True
    td.marginal_medium = crystal_setup(rp)
    td.marginal_thickness = rp.thickness_um * 1e-6
    with pytest.raises(ValueError, match="marginal-corrected through the crystal"):
        session_pipeline.run_uncertainty(up, rp, SimpleNamespace(omega0=W0), td)


def test_retrieval_and_uncertainty_use_one_shg_kernel_whatever_the_frame(monkeypatch):
    # The review of #38: run_retrieval built the kernel after the spectrum frame
    # reweighted the spectrum, which moves its centroid and so the kernel's
    # wavelength, while the uncertainty and the GUI took the trace as measured.
    from croak.session.pipeline import smearing_kernel

    captured: dict = {}

    def _fake(td, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(spectrum=np.ones(64))

    def _frame(p, td):
        # the frame's effect that matters here: a spectrum weighted to the red
        omega_abs = td.grid.omega + td.omega0_pulse
        return SimpleNamespace(**{**td.__dict__, "Iomega": W0 / omega_abs})

    monkeypatch.setattr(session_pipeline, "retrieve_from_tracedata", _fake)
    monkeypatch.setattr(session_pipeline, "apply_spectrum_frame", _frame)
    p = RetrieveParams(
        solver="lbfgs-ad",
        smearing=True,
        beam_separation_mm=10.0,
        spectrum_frame_p=1.0,
    )
    td = _td()
    td.Iomega = np.ones(64)
    session_pipeline.run_retrieval(p, td)
    kernel = smearing_kernel(p, td)
    assert kernel is not None
    assert captured["smearing"] == kernel
    assert bootstrap_solver_kwargs(p, td)["smearing"] == kernel
    assert covariance_kwargs(p, td)["smearing"] == kernel
    # and the framed spectrum would have given another width
    assert smearing_kernel(p, _frame(p, td)) != kernel


def test_the_session_crystal_helpers_are_public():
    # The review of #37, carried to #39: the helpers the GUI and the generated
    # scripts call were missing from __all__ (and so from the API reference).
    public = set(session_pipeline.__all__)
    assert {
        "crystal_setup",
        "marginal_medium",
        "correction_medium",
        "pulse_carrier",
        "retrieval_medium",
        "retrieval_npoints",
        "fits_thickness",
        "crystal_tilt_error",
        "warn_crystal_tilt",
    } <= public
    assert all(hasattr(session_pipeline, name) for name in public)


@pytest.mark.parametrize("method", ["parametric", "delay", "frequency", "covariance"])
def test_every_uncertainty_method_checks_the_crystal_correction(monkeypatch, method):
    # A trace corrected through the session's crystal passes the entry check of
    # every method; at another thickness every method refuses it.
    ran = []
    for name in ("estimate_fwhm_uncertainty", "covariance_uncertainty"):
        monkeypatch.setattr(session_pipeline, name, lambda *a, **k: ran.append(1))
    rp = RetrieveParams(solver="lbfgs-ad", dispersive=True, thickness_um=50.0)
    td = _td()
    td.trace = np.ones((4, 3))
    td.Iomega = np.exp(-((td.grid.omega / 2e14) ** 2))
    td.marginal_corrected = True
    td.marginal_medium = crystal_setup(rp)
    td.marginal_thickness = 50e-6
    up = session_pipeline.UncertaintyParams(method=method, noise_source="manual")
    result = SimpleNamespace(omega0=W0, grid=td.grid)
    session_pipeline.run_uncertainty(up, rp, result, td)
    assert ran == [1]
    td.marginal_thickness = 40e-6
    with pytest.raises(ValueError, match="onto the marginal of 40 µm of BBO"):
        session_pipeline.run_uncertainty(up, rp, result, td)
