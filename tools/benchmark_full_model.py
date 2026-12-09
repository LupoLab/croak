r"""Time one evaluation of the full model's objective and gradient.

The full model (a focal mixture with a collection aperture, in a dispersive
slab) is the expensive one, and how many cores a CPU run keeps busy decides its
run time (:mod:`croak.delay_blocks`). This script times the ``lbfgs-ad`` solver
on a synthetic problem of a realistic size and needs no data file:

* 231 frequencies over a 120 fs window, centred at 225 nm;
* 480 delays from -40 to 80 fs;
* 12 x 8 focal nodes of a BOXCARS mask (1 mm holes, 1 mm apart, f = 100 mm);
* 6 x 12 nodes of a hard-edged 0.5 mm collection hole;
* 10 depth nodes in 9.5 um of fused silica.

It runs one short fit and takes the time between the solver's progress
callbacks, which follow each evaluation, so that compilation (before the first
callback) and the final result (after the last) drop out. The fitted data are a
thin-medium trace: only the time per evaluation matters here, not the fit.

Run each setting in its own process, since the peak memory is that of the
process::

    uv run python tools/benchmark_full_model.py --threads 1
    uv run python tools/benchmark_full_model.py --threads auto

The resident-memory figure needs the POSIX ``resource`` module.
"""

import argparse
import os
import resource
import sys
import time

import numpy as np

from croak.collection import mask_hole_aperture
from croak.delay_blocks import resolve_threads
from croak.focal import focal_mixture
from croak.forward import maketrace
from croak.lbfgs_ad import LBFGSAD

C_LIGHT = 299_792_458.0
N_OMEGA = 231
T_WINDOW = 120e-15
LAMBDA0 = 225e-9
THICKNESS = 9.5e-6
DEPTH_NODES = 10


def build_problem(n_delays: int) -> dict:
    """Return the grid, the data and the solver options of the benchmark."""
    omega = np.fft.fftshift(np.fft.fftfreq(N_OMEGA, d=T_WINDOW / N_OMEGA)) * 2 * np.pi
    omega0 = 2 * np.pi * C_LIGHT / LAMBDA0
    delays = np.linspace(-40e-15, 80e-15, n_delays)
    # a 1.2 fs Gaussian (intensity FWHM) with a little chirp
    width = 2.0 * np.sqrt(2.0 * np.log(2.0)) / 1.2e-15
    ew = np.exp(-((omega / width) ** 2)) * np.exp(1j * 0.3e-30 * omega**2)
    aperture = mask_hole_aperture(
        hole_x=-1.0e-3,
        hole_y=-1.0e-3,
        hole_diameter=0.5e-3,
        z_mask=0.1,
        apod="hard",
        n_radial=6,
        n_azimuth=12,
    )
    mixture = focal_mixture(
        hole_diameter=1.0e-3,
        hole_spacing=1.0e-3,
        f_foc=0.1,
        wavelength=LAMBDA0,
        n_radial=12,
        n_azimuth=8,
        r_max_units=3.0,
        collection=aperture,
    )
    return {
        "omega": omega,
        "omega0": omega0,
        "delays": delays,
        "trace": maketrace(omega, delays, ew, "pg"),
        "guess": np.abs(ew).astype(complex),
        "mixture": mixture,
    }


def timed_fit(problem: dict, threads: int | None, evaluations: int) -> dict:
    """Run a fit of ``evaluations + 1`` evaluations; return the cost of each."""
    solver = LBFGSAD(
        maxiters=evaluations + 1,
        reltol=0.0,
        abstol=0.0,
        material="SiO2",
        thickness=THICKNESS,
        npoints=DEPTH_NODES,
        omega0=problem["omega0"],
        focal=problem["mixture"],
        R_omega=True,
        fit_tau0=True,
        threads=threads,
    )
    stamps: list[tuple[float, float]] = []

    def stamp(iteration, error, best_error, snapshot=None) -> None:
        cpu = os.times()
        stamps.append((time.perf_counter(), cpu.user + cpu.system))

    start = time.perf_counter()
    solver.run(
        problem["trace"],
        problem["omega"],
        problem["delays"],
        "pg",
        guess=problem["guess"],
        omega0=problem["omega0"],
        callback=stamp,
    )
    timed = len(stamps) - 1
    if timed < 1:
        raise SystemExit(f"the fit stopped after {len(stamps)} evaluation(s)")
    return {
        "wall": (stamps[-1][0] - stamps[0][0]) / timed,
        "cpu": (stamps[-1][1] - stamps[0][1]) / timed,
        "timed": timed,
        "first": stamps[0][0] - start,
    }


def peak_memory_gb() -> float:
    """Peak resident memory of this process in GB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


def main() -> None:
    """Parse the options, run the two fits and print the time per evaluation."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument(
        "--threads",
        default="auto",
        help="threads of the solver: a number, or 'auto' for its own choice",
    )
    parser.add_argument("--delays", type=int, default=480, help="number of delays")
    parser.add_argument(
        "--evaluations",
        type=int,
        default=10,
        help="evaluations timed, after the first",
    )
    args = parser.parse_args()
    threads = None if args.threads == "auto" else int(args.threads)

    problem = build_problem(args.delays)
    nodes = problem["mixture"].nodes
    elements = args.delays * nodes * N_OMEGA * DEPTH_NODES
    blocks = resolve_threads(
        threads, args.delays, focal_elements=elements, smearing=False
    )
    print(
        f"{N_OMEGA} frequencies, {args.delays} delays, {nodes} focal nodes, "
        f"{problem['mixture'].collection.nodes} aperture nodes, "
        f"{DEPTH_NODES} depth nodes: {elements:.2e} elements"
    )
    print(f"threads: {args.threads} -> {blocks} block(s) of delays")

    cost = timed_fit(problem, threads, args.evaluations)
    print(
        f"per evaluation ({cost['timed']} timed): {cost['wall']:.3f} s wall, "
        f"{cost['cpu']:.2f} s CPU, {cost['cpu'] / cost['wall']:.1f} cores busy"
    )
    print(f"first evaluation, with compilation: {cost['first']:.1f} s")
    print(f"peak resident memory: {peak_memory_gb():.1f} GB")


if __name__ == "__main__":
    main()
