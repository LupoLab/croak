# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
semantic versioning.

## [Unreleased]

### Added

- A material registered with a complex refractive index now absorbs in the dispersive forward models: the depth integral attenuates the input fields and the signal with the material's extinction coefficient. `croak.materials.complex_refractive_index` returns the complex index of a built-in material's model, to register under a name of its own, and `croak.materials.attenuation` and `croak.materials.complex_beta` give the attenuation coefficient and the complex propagation constant on a frequency grid. The built-in materials remain lossless.

### Changed

- The software record in `CITATION.cff` and `.zenodo.json` now carries the full name, "croak: Complete Retrieval by Optimisation and Adjoint Kernels", so the Zenodo record of each release takes that title.
- The independent fundamental spectrum is windowed by its own wavelength range, `lams_lims` in `load_and_clean` (λs in the Prepare stage; `lams_min_nm`/`lams_max_nm` in a session), instead of the trace window λm mapped through the interaction's carrier scaling. It defaults to the spectrum's full extent, so an SHG spectrum is no longer cut by twice the trace window, and the spectrum's outer wings now reach the spectral regularisation target and the initial guess unless λs is narrowed. This applies to PG and SD too: `load_and_clean` without `lams_lims` no longer tapers the spectrum at λm. Session files are now `options_version = 3`; a session saved by an earlier croak reads back with λs set to its λm mapped to the fundamental (×2 for SHG), so it prepares its spectrum exactly as before (#23).
- A full-model retrieval (`focal`) with `lbfgs-ad` or `warm-lbfgs` on a CPU now splits each evaluation of the objective over threads, a block of delays each, where JAX alone kept about two cores busy: 0.57 s instead of 2.35 s per evaluation at 480 delays on an 18-core Apple M5 Max. The objective and its gradient are the same up to rounding. The new `threads` option of the two solvers, of `retrieve_from_tracedata` and of `RetrieveParams` sets the number of threads; the default chooses every core for a large full model on a CPU and the single program otherwise, and `threads=1` restores the previous behaviour ([#52](https://github.com/LupoLab/croak/issues/52)).

### Changed (breaking)

- `auto_third_order_exponent` takes `trace_window` (the trace marginal's wavelengths) and `spectrum_window` (the independent spectrum's; default its full range, where `window` used to apply 210-1000 nm to both) in place of the single `window`, and the marginal-check stage has a trust region for each. The spectrum's region in the GUI defaults to the spectrum's full range, measured or not, so a spectrum crossing 1 µm is no longer clipped at 1000 nm; the trace's region still defaults to 190-1000 nm for a measured trace. Replace `window=w` with `trace_window=w`, and pass `spectrum_window=w` as well to reproduce the old behaviour exactly (#23).

### Fixed

- `process_result` no longer misreports GDD, TOD and FOD, and the displayed and saved spectral phase (`phi_w`, its fit `phi_w_fit` and the truth overlay) no longer shows 2π steps, for a pulse that sits far from the centre of the time grid: the mean group delay is removed before the spectral phase is unwrapped, so a steep linear phase can no longer make the unwrapping slip where the spectrum is weak. Results for pulses near the grid centre are unchanged. `normalize_spectral_phase` now raises `ValueError` for a frequency axis that is not uniformly spaced.
- The post-retrieval spectral window no longer removes the whole retrieved field for SHG: the session pipeline and the retrieve stage now window with `TraceData.fundamental_window` (for SHG the spectrum window λs, for PG/SD the trace window λm as before) rather than the trace window, which for SHG lies at the second harmonic (#22).

## [0.4.0] - 2026-11-06

### Added

- Two GUI display settings, at the foot of the window, hold for every plot and are remembered between launches: **Spectral axis** draws every spectral plot, maps and curves, against wavelength or frequency, with the density Jacobian, or keeps each on the axis it was computed on; **Log range** sets how far below its peak every logarithmic map reaches (5–120 dB). A map's colour bar can also be dragged to change that map's scale alone. Retrieve's own Spectrum axis control and Check's marginal axis control give way to them. `croak.plotting.display` does the conversion from a script.
- Every plot and every page of the GUI can be saved as a figure for publication: a plot from its right-click menu (which can also save or copy it as an image), a page with "Export this page as a figure…" (Ctrl+E). Figures are drawn by matplotlib from the data on screen, at a single journal column per plot, as PDF, SVG or PNG; in a vector file the text stays editable and colour maps are rasterized. `croak.plotting.export` draws the same views from a script.
- On Retrieve, once a retrieval is done, the top bar's primary action is **Analyse**, with **Retrieve again** beside it. Beneath the plots the run's numbers (iteration, error, elapsed time, the retrieved peak wavelength and FWHM, the forward-model extras and the truth errors) are shown large, beside the convergence curve, which follows the whole run; the pulse-parameter table is gone. Home's tiles carry drawings, and **Open a session** is a tile of its own.

### Changed

- The contributor workflow follows solprop's. `CONTRIBUTING.md` and the issue forms set
  the standard for issues, labels and pull requests. A notable change now adds a
  `changelog.d/` fragment instead of editing this file, and a rolling draft PR collects
  the fragments after each merge. `poe check` also runs `codespell` and validates the
  fragments. A new test keeps the version records in step, and `.zenodo.json` no longer
  names a stale version. The workflows' actions are pinned by commit, and the release
  checklist they refer to now exists in the Developer's guide.
- The GUI has one way to save: **Save session…** now also writes what Analyse holds, the dispersed pulse (`result_dispersion.h5`, `dispersion.pdf`) when a dispersion is set and the uncertainty figure (`uncertainty.pdf`) when an estimate is on screen, and the Dispersion and Uncertainty pages lose their own Save… buttons. Prepare shows five numbers over its maps: the grid's size, time step, time window, wavelength span and the share of the trace its edge taper removes.
- The GUI runs on PySide6 instead of PyQt6, and the `gui` extra now installs `pyside6-essentials`, `pyqtgraph` and `superqt`. Code that embeds croak's GUI widgets in its own Qt application must create a PySide6 `QApplication`.
- Retrieve no longer has a ready line under its form: the numbers beneath its plots say how a run goes, its other messages are notices at the foot of the window, and a failed retrieval shows in the advice box over the plots. A slider's value box is now as wide as the numbers it takes, so the slider has the rest of the row, and a range has its two ends either side of one slider (TOD on the synthetic pulse page, among others, had a box wider than its slider).

### Changed (breaking)

- The GUI is redesigned as one workflow window in place of the six-step wizard: Home (start from a measured trace, a simulated scan or a synthetic pulse; open a session; recent sessions), then Data (load the trace), Check (its marginal), Prepare, Retrieve and Analyse (Overview, Traces, Pulse, Diagnostics, Dispersion and Uncertainty pages), with a Home button and one primary action in the top bar, an About page (version, links to the manual, GitHub and PyPI, authors and copyright), and the session's settings or a replay script on request. Plots are interactive pyqtgraph views with hover readouts, zoom and figure export through matplotlib; forms fold by section and say what the focused setting does. `croak.gui.run_wizard` is now `croak.gui.run_gui` and `croak.gui.Wizard` is now `croak.gui.MainWindow`; the `croak-gui` command is unchanged.

### Removed

- The matplotlib helpers that only the old GUI's live preview used are gone: `croak.plotting.RetrievalPageView`, `FrogFilterView`, the `update_*` panel functions (and `update_convergence_curve`), `PlotScale`, `plot_scale`, `scaled_rc` and their constants, and `PanelSpec.update`. The GUI draws on screen with pyqtgraph from the new `croak.plotting.screen` view data; the `draw_*` panels, `plot_retrieval`, `plot_retrieval_page`, `plot_frog_filter` and the other figures are unchanged.

### Fixed

- The GUI now says when the retrieval grid's λ range cuts off signal that is still in the trace: Prepare shows the share of the trace the edge taper removes and how to widen the range. The warning used to reach only the terminal.
- The help for Retrieve's "Live full-plot preview" gives its real rate: up to four redraws a second, fewer when drawing is slow (it said about once a second).
- The synthetic generator's spectrum preview is now a wavelength density, as its spectrogram already was.
- A flat phase no longer fills its axis with rounding noise: phase axes span at least ±1 rad, in the GUI and in croak's figures.

## [0.3.1] - 2026-10-20

### Changed

- GitHub Actions runs the complete test suite on Windows and macOS as well as
  Linux. Linux retains the full lint, formatting, type, test, and 100% coverage
  gate; Windows and macOS omit coverage instrumentation. Platform jobs finish
  independently, and the workflow also supports manual runs. The required
  `lint-type-test` check reports success only after all three platforms pass.
- Coding agents use an isolated worktree by default and may create topic branches
  and worktrees without requesting permission.
- Replace the large two-phase LM thickness-polishing convergence tests with a
  small shared delay-offset regression. It checks both optimization phases for
  SciPy and Optimistix LM; separate thickness-recovery tests remain in place.

### Fixed

- Keep a GUI canvas's owning window alive while Matplotlib draws. Garbage
  collection could otherwise delete a discarded stage's canvas during rendering,
  causing a `wrapped C/C++ object ... has been deleted` error.
- `croak script … -o …` writes UTF-8 source explicitly, so exporting scripts
  containing Unicode works with Windows' legacy default text encoding.
- Session-retargeting and GUI-settings tests compare paths independently of the
  platform's directory separator.
- Window-geometry tests compare both windows after exposure, accounting for
  Windows' layout minimums on the small offscreen test display.

## [0.3.0] - 2026-10-16

### Changed

- **Material and gas indices come from [optmat](https://optmat.readthedocs.io)**,
  now a dependency (`optmat[gas]>=0.8.1`, which brings CoolProp for the
  real-gas equations of state; SciPy ≥ 1.18 with it). Each built-in name is
  optmat's recommended, documented model of the material, with absolute (vacuum)
  indices; croak no longer carries its own Sellmeier coefficients or the
  `SiO2-Franta` data file. Values move slightly: fused silica's index rises by
  about 3e-4 at 800 nm, and helium's n−1 at 1 bar is 1.4 % lower (3.43e-5 at
  800 nm, 0 °C; croak's earlier coefficient matched the literature's value at
  1 atm). Results through a slab change accordingly. Beyond a model's stated
  range the index is extrapolated without a warning, as the Sellmeier formulae
  were; a non-positive frequency gives `nan`, which `beta` masks.
- **`SiO2-Franta` is now `SiO2`** (optmat's fused silica is Franta's model refitted
  to absolute refractometry), and the gas **`Helium` is now `He`**. The old names
  still resolve, and sessions that saved them load under the new names; two
  thicknesses of what is now one material add. `RetrieveParams.material` defaults
  to `SiO2`.
- **Gases use the real-gas density**, from each gas's reference equation of state
  (CoolProp), not the ideal-gas law. At 20 °C it changes n−1 by 0.05 % for helium
  and air at 1 bar and 0.5 % at 10 bar, but by 6 % for CO₂ and xenon and 15 % for
  SF₆ at 10 bar. A state where the gas would condense raises `ValueError`.
- `croak.gases.GAS_REFERENCE_PRESSURE_BAR` and `GAS_REFERENCE_TEMPERATURE_K` are
  removed: the gas index is computed at the requested state from optmat's
  polarisability, not scaled from a reference. A negative pressure or a
  non-positive temperature now raises `ValueError`.

### Added

- **More materials and gases.** Sapphire (`Al2O3`, ordinary ray) and silicon
  (`Si`) join the built-in materials; the gases are air and optmat's fifteen
  species (He, Ne, Ar, Kr, Xe, H2, D2, N2, O2, CH4, SF6, N2O, CO2, O3, CO).
- `croak.materials.material_model(name)` and `croak.gases.gas_model(name)` return
  the optmat model behind a name (its source, range and identity), and
  `croak.materials.canonical_name` / `croak.gases.canonical_name` map an earlier
  name to the current one. `croak.materials.DESCRIPTIONS` describes each built-in
  material.

### Fixed

- **`croak.dispersion.material_tod` was noise-limited.** Its nested finite
  difference used steps of 1e-4·ω, which amplify rounding in n as h⁻³: about
  0.4 % error for a Sellmeier formula, and 10 % for optmat's fused silica at
  1030 nm. The steps are now 3e-3·ω, and the TOD agrees with the derivative of
  optmat's analytic GVD to 1e-3. GDD was not affected.

### Removed

- **The refractiveindex.info bridge** (`croak.refractive_db`, the `ridb` extra and
  the dispersion stage's "refractiveindex.info material" group). It downloaded a
  database of hundreds of MB on first use and was not in use. A material croak does
  not ship is registered with `croak.materials.register_material`. The session
  fields `ri_shelf`, `ri_book`, `ri_page` and `ri_thickness_mm` are gone: a saved
  session that applied such a material (a page at non-zero thickness) now fails to
  load with a `ValueError` naming the page, rather than silently losing that
  dispersion; one with a page at zero thickness loads as before.

## [0.2.0] - 2026-10-16

### Added

- **"Reverse delay axis" on the measured loader** (`LoadParams.reverse_trace`;
  GUI Load stage, "Units & interaction"). The simulated loader already had it;
  a measured scan has the same ambiguity — which end of the stage scan is "gate
  late" is a wiring convention no file records — but the only fix was to negate
  the delay dataset outside croak. `assemble_load_data` now negates the scan
  axis before sorting, mirroring the trace about τ = 0. It matters for PG/SD,
  whose kernels fix the direction of time: a wrong convention there
  time-reverses the retrieved pulse and flips the sign of every phase order,
  which is invisible on a symmetric transform-limited pulse. An SHG trace is
  symmetric in delay, so the flip is a no-op for it and cannot settle SHG's
  direction-of-time ambiguity (that remains
  `croak.processing.resolve_time_direction`'s job). Off by default, and
  deliberately outside the trace signature, so toggling it keeps the preprocess
  windowing.
- **Spectrum panel against frequency or wavelength.** `plot_spectral(axis=…)`,
  `retrieval_plot_data(spectral_axis=…)` and `plot_retrieval(spectral_axis=…)`
  take `"frequency"` (PHz, now the default) or `"wavelength"` (nm); both draw
  unit-peak densities in their own variable, so the frequency view is `|E(ω)|²`
  without the λ² Jacobian. The Retrieve stage's new **Display › Spectrum axis**
  control switches the pages and the exported PDF, and is remembered.
- **In-place update API for the retrieval panels.** `update_<panel>(artists,
  data)` for each of the twelve panels, `update_convergence_curve`, and
  `RetrievalPageView`.
- **The Retrieve stage shows three pages of panels.** Traces, Pulse and
  Diagnostics tabs (2×2 each — the twelve panels of `plot_retrieval`) replace the
  single twelve-panel figure, so each axes has room on a 1366×768 display (about
  370×137 px instead of 124×61); only the visible page is drawn on each live
  preview and the others redraw when selected, and until the first preview the
  convergence curve shows on the visible page. **Pop out** opens the current page
  in its own window that follows later results, and the numeric read-out beneath
  the pages folds away with a click and remembers it (`croak.gui.panel_pages`).
- **Per-panel retrieval plotting API.** `croak.plotting.retrieval_plot_data`
  bundles a result's plot inputs once (`RetrievalPlotData`; the spectrogram is
  computed lazily and cached), twelve `draw_<panel>(ax, data)` functions draw
  one panel each and return their artists (`TraceArtists`, `TemporalArtists`, …),
  and `RETRIEVAL_PANELS`, `RETRIEVAL_PAGES` (Traces / Pulse / Diagnostics, 2×2
  each), `RETRIEVAL_OVERVIEW` and `plot_retrieval_page` lay them out.
  `plot_retrieval` is the overview page drawn through the same registry; its
  figure is unchanged apart from the colorbar axes now following the data axes
  in `fig.axes`. `plot_convergence` and `plot_marginal` return their artists.
- **Remembered window layout.** The wizard's un-maximised window geometry and
  the width of its control column persist between launches in an INI `QSettings`
  store (`croak.gui.settings`, organisation `LupoLab`); a restored geometry is
  clamped to the screen it opens on and a first run fits 90 % of the screen. The
  new `croak.gui.canvas.collapsible` helper folds an auxiliary strip beneath a
  plot and can remember its state.
- **`delay_origin="marginal_peak"`: the model trace re-centred on its own
  delay-marginal peak** (`croak.delay_origin`; AD solvers, session params, GUI
  "Delay origin"). The preprocessing centres the data on their marginal peak;
  the forward model puts delay zero at gate–probe coincidence. For coherently
  collected single-cycle traces the two differ by tens of attoseconds, growing
  with the chirp, and a retrieval with a fixed origin pays for the misalignment
  by broadening the pulse (~10 % at the production hole, FROG N101/N102).
  Re-centring the model by the same sub-sample parabolic rule gives both sides
  one convention with no free parameter; unlike `fit_tau0` it does not wander on
  chirped pulses. Exact Fourier translation, two FFTs per evaluation.
- **`tau0_bound`** (`RetrieveParams.tau0_bound_fs`, GUI "τ₀ bound"): a box bound
  on a fitted delay offset — the stopgap for chirped pulses where a free τ₀
  ran to hundreds of attoseconds.
- **GUI "Auto frame"** in the focal group: sets the spectral-frame exponent from
  the model and the loaded spectrum source (mixture → on-axis; 1-D kernel →
  ≈0.5; `beamlet_reimaged` source → 0 for the mixture).
- **pnps collection windows read natively.** `mask_transmission` gains the compact
  raised-cosine edge `"rcos"`, and the window record's `weighting` scalar is
  honoured: `"quadrature"` (pnps) treats the profile as the integration weight over
  a hard hole — it enters the collected energy ONCE and is built at
  `quadrature_hole_diameter()` so it encloses exactly the nominal hole area — where
  `"amplitude"` (ModelPNPS/Luna, and the default for records without the scalar)
  keeps squaring a field filter. `CollectionAperture`, `mask_hole_aperture` and
  `aperture_from_scan` carry `weighting`; `MaskWindowSpec.weighting` records it. Until
  now a pnps file's `rcos` window was refused, and modelling it as the squared tanh
  under-counted a 0.5 mm aperture by a quarter (FROG N101).
- **The on-axis beamlet truth as a source.** pnps files store the on-axis beamlet
  alongside the transverse-integrated one (`Iω_beamlet_reimaged`,
  `Eω_beamlet_reimaged`, `It_beamlet_reimaged`); `SimulatedScan` now carries them and
  `truth_source` / `spectrum_source` accept `"beamlet_reimaged"` (with fallback
  reimaged → beamlet → source). This is the frame the chromatic focal mixture's `ew`
  represents, so with it a focal-mixture retrieval needs no `spectrum_frame_p`
  reweighting and can be seeded (`truth_init`) and scored against the truth it
  actually reconstructs. `read_simulated_truth_keys` lists it when present.
- **fc-z: the depth-resolved chromatic focal mixture** (`focal_mixture(...,
  evolve_profiles=True, material=..., thickness=..., npoints=...)`). Every
  entrance-face model freezes the chromatic beamlet profiles at the slab
  entrance; measurement on the 3-D reference traces localised the dominant
  at-truth residual to exactly that frozen physics. With fc-z each arm at
  each depth node applies its own linearly evolved complex profile — the
  aperture's k-space disc propagated by the transverse part of the in-glass
  `k_z` and evaluated at the arm's walked radius `-z r_j/(f n0)` — in place
  of the single shared entrance filter; the `(p, theta)` arrival offsets stay
  depth-independent (exact). Parameter-free once the geometry is given.
  Cost is ~fc: the focal path already batches the depth axis, so the per-arm
  `(N, Q)` filter slices ride the existing batched FFTs; only a seconds-level
  numpy table build (`croak.focal.evolved_arm_filters`, shape `(3, K, Q, N)`)
  is new. A zero-evolution table is bit-identical to the entrance filter (the
  difference-form build cancels its own quadrature at z = 0) and the trace
  reduces at machine precision; the evolved profiles match an independent
  plane-wave propagator to 1e-6 of peak at 40 um; the evolved three-beam
  moments reproduce the measured beamlet-companion table (walk sign, arm
  order and conjugation pinned by measurement); the Gaussian-control geometry
  is a null, matching the measured absence of the arrival advance there. PG
  only; `fit_thickness` unsupported in v1; the mixture's slab spec must match
  the trace map's (verified loudly). `depth_transverse` composes orthogonally.
- **Depth-resolved transverse dephasing in the collected focal model**
  (`depth_transverse=True` on `croak.forward_jax.make_param_trace_fn`, forwarded
  by `lbfgs-ad` and `retrieve_from_tracedata`; other solvers refuse it loudly).
  croak's depth quadrature adds the signal generated at every depth with the
  same transverse phase — fully coherently in transverse wavevector — which is
  what makes the collection model over-correct on thick slabs. The flag applies
  the missing per-depth phase `[k_z(w, k_perp) - k_z(w, 0)](L - z_q)` at each
  aperture node's absolute wavevector *inside* the collection transform, before
  the coherent depth sum (full square-root `k_z`, full Sellmeier `n(w)`;
  parameter-free). Off (the default) is bit-identical to the previous model.
  Validated against a per-depth dense 2-D FFT reference with the exact
  `k_z(w, k_perp)`: agreement improves 25–91× to 1.4–5.7e-5 of peak, and a
  flipped sign would be worse than no correction — the sign is test-pinned.
  Requires `focal` with a `collection` and a dispersive slab; full collection is
  representable as a window much wider than the signal footprint. Costs ≈2.5×
  the collected trace at 10 depth nodes (one aperture contraction per node), at
  unchanged memory. See "Where it stops being right" in
  `docs/howto/collection_aperture.md`.

### Changed

- **The marginals swapped places**: on the Pulse page and in the twelve-panel
  overview the delay marginal now sits under the time-domain pulse and the
  frequency marginal under the spectrum.
- **The spectrum panel defaults to a frequency axis** in `plot_spectral`,
  `plot_retrieval` and the GUI (previously wavelength); the Dispersion stage keeps
  wavelength to match its applied-phase panel.
- **Live previews arrive up to four times a second** (`PREVIEW_MIN_INTERVAL`
  0.25 s, was 1 s) and back off automatically: the Retrieve stage reports what
  processing and presenting each preview cost and the worker stretches the
  interval so that stays within a quarter of the wall-clock time
  (`RetrievalWorker.PREVIEW_DUTY`, `report_preview_cost`).
- **The Retrieve live preview updates its page in place.** Each page is drawn
  once per run and later snapshots are pushed onto its artists
  (`croak.plotting.RetrievalPageView` and the `update_<panel>` twins of every
  `draw_<panel>`, with constrained layout solved once and then held), so a
  preview costs no layout pass; a page is redrawn only when the result changes
  shape or the canvas's text density changes. The pre-preview convergence curve
  grows in place at most ten times a second however fast the solver iterates,
  and the spectrogram is computed only while the Diagnostics page is showing.
  Retrieval-panel legends now sit in fixed corners (temporal and marginals upper
  left, spectrum and convergence upper right) instead of matplotlib's `"best"`,
  which jumped between frames — this also moves them in `plot_retrieval`
  figures.
- **Save… on the Retrieve stage draws the twelve-panel `retrieval.pdf` afresh**
  from the result at the figure's design size instead of copying the on-screen
  canvas; each tab's toolbar Save writes that page.
- **`plot_temporal` and `plot_spectral` draw the whole truth overlay.** Passing
  `truth=` now overlays the known intensity (labelled with its FWHM) and spectrum
  as well as the known phase; previously the intensity overlay was drawn only by
  `plot_retrieval`.
- **The wizard fits 1366×768 displays.** Plot text (titles, labels, ticks,
  legends and their padding) now scales with its canvas: `croak.plotting.PlotScale`,
  `plot_scale` and `scaled_rc` derive a density from how far a canvas has fallen
  below its figure's design size (down to 70 %), and
  `croak.gui.canvas.MplCanvas.render` applies it around every draw and re-plots
  when a resize crosses a density step. The fixed 315 px control column is a
  collapsible `QSplitter` (minimum 240 px, shared by every stage and remembered),
  plot-area margins are zeroed, and the marginal-check stage's two canvases share
  a vertical splitter. The Retrieve, Dispersion and Uncertainty **Save…** PDFs are
  drawn afresh at the figure's design size (`MplCanvas.save_figure`) rather than
  copying the shrunken on-screen figure, and the Uncertainty stage skips its PDF
  when nothing has been plotted yet. Two absolute `legend(fontsize=7)` calls
  became relative sizes so they scale too.
- **The settled regularisation weights are now the library-wide defaults.**
  The penalty-capable solvers (`lbfgs`, `lbfgs-hand`, `lbfgs-ad`,
  `lbfgs-optx`, `cma-es` with `reg_spectrum=0.01`/`reg_amp=0.03`, and
  `lm`/`lm-optx` with the LM-mapped `1e-5`/`3e-5`) and
  `retrieve_from_tracedata` default `reg_spectrum`/`reg_amp` to ``None`` =
  "use the settled weight", matching the GUI and the companion paper's
  protocol. The spectral-match term is inert unless a target spectrum is
  supplied, so retrievals without an independent spectrum gain only the mild
  amplitude-smoothness term. Pass `reg_amp=0, reg_spectrum=0` for the previous
  unregularised behaviour. `REG_DEFAULTS`/`reg_family`/`reg_defaults` moved
  from `croak.session.params` to `croak.solver` (still re-exported from the
  old location).
- Development: `uv run poe check` is the single definition-of-done gate, and CI
  runs exactly it. The test suite now runs in parallel and in random order, treats
  warnings as errors, executes the docstring examples, and requires 100%
  statement and branch coverage of the whole package, GUI included.
- Sessions without a measured independent spectrum no longer warn that
  `reg_spectrum` is ignored on every run; the default weight is simply inert.
- The NLopt L-BFGS solvers no longer warn that NLopt "stopped early" when the
  trace error had already reached roundoff (R ≤ 1e-10); that stop is convergence.
- Reorganised the manual into five sections: Introduction, User guide, Examples,
  Developer's guide and API. Each User guide chapter opens with an orientation
  page, the Examples gallery executes the example scripts, and contributor
  material has moved to the Developer's guide. Existing page URLs are kept.
- Updated the validation chapter, README and figures to the results of the two
  companion papers in preparation, cited in the bibliography and
  `CITATION.cff`. Corrected the stated definition of the trace error R (the
  peak-normalised error) and of `RetrievalResult.trace` (already scaled by
  `mu`), and reviewed the API docstrings against current behaviour.
- `examples/example_thickness_uncertainty.py` now supplies the fundamental
  spectrum as a target and uses `lbfgs-ad`. Without a target its noisy trace was
  fitted with noise in the grid-edge bins and returned durations from about
  1.9 to 3.2 fs for a 3 fs pulse. `examples/example_geometric_smearing.py` now
  runs every fit to convergence from two starts and reports the trace error and
  rms width as well as the FWHM.

### Removed

- **`croak.plotting.plot_trace`**, which nothing used; the raw-trace previews and
  the retrieval trace panels draw with `signed_pcolormesh`.

### Fixed

- The package quick-start example now converges as stated (it used SHG from an
  unseeded random guess, which can stall at R ≈ 2–4%).
- The Preprocess stage no longer raises when its worker is destroyed with the stage
  as the wizard rebuilds its stages.
- **Back at Stage 1 could silently lose the session.** Pressing Back once too
  often (or Main menu) reached the welcome menu, whose every entry starts a new
  session, so going forward again found the loaded trace and retrieval gone. The
  wizard now asks before leaving a session that holds data, with Cancel as the
  default (`WizardState.has_data`, `Wizard.leave_to_welcome`).
- **Two platform-sensitive numerical CI failures.** The known-truth complex-field
  error now evaluates Geib's overlap through the equivalent least-squares
  projection residual, avoiding the `sqrt(1 - x²)` cancellation that made an
  identical field score either zero or `1.5e-8` depending on floating-point
  rounding. The covariance/bootstrap cross-check now compares sample standard
  deviations rather than bias-corrected interval widths, whose tail percentiles
  were unstable with only 40 bootstrap samples.
- **`delay_origin="marginal_peak"` stopped early.** The data-weighted model
  marginal held its row factors out of the gradient, so the objective and its
  gradient disagreed and L-BFGS terminated on a line-search failure (NLopt
  `runtime_error`) a few dozen iterations in, returning an unconverged
  iterate. The factors are now differentiated through.
- **`collection="file"` on a multi-window scan used the first hole's record for
  every window.** The session and the GUI now forward the loaded `window_key`
  (`run_retrieval(..., scan_window=...)`, `focal_mixture_from_params(...,
  scan_window)`), so retrieving `Iω_win_5` rebuilds the 2.0 mm aperture it was
  recorded through rather than the 0.5 mm one.
- **Calibration curves were applied at the wrong wavelengths** unless both the
  curve and the trace were in nm: a µm FROG or spectrum calibration file gave a
  scale of 2.0 at 800 nm where it should have been 1.5.
- **The Load stage's dataset pickers ignored a match at index 0**, so a file
  holding `trace` and `wavelength` offered the wavelength as the intensity.
- **Restoring a custom-file mirror** in the dispersion stage left the default
  coating's phase and loss applied as well.
- **The dispersion auto-fit's Nelder–Mead search ignored its bounds** (it could
  return −1.5 mm for a ±1 mm box).
- **`marginal_checks.auto_third_order_exponent` returned its lower bound** for
  wide bounds, whose weights underflowed; they are now computed in log space.
- **`read_simulated_scan` raises for an unknown `truth_source`** instead of
  silently falling back to the beamlet truth.
- **`lbfgs-hand` survives an NLopt line-search failure**, returning the best
  iterate as `lbfgs` and `lbfgs-ad` already did, instead of aborting.
- `TruthPulse.from_spectrum` raises a clear `ValueError` for an all-zero
  spectrum.
- The arPLS baseline's stopping rule no longer depends on the last bits of its
  banded solve: residuals within 1e-12 of the baseline count as on it.
- The known-truth intensity errors `eps_It` and `eps_Iw` score a perfect match as
  zero to machine precision, as `eps_Ew` already did. Their `sqrt(1 - x²)` form
  floored it at a platform-dependent ~1.5e-8.

## [0.1.0] - 2026-08-31

First public release.

croak was developed privately before being open-sourced, and that history was
squashed for release, so this changelog starts here. The design rationale worth
keeping lives in the documentation: see [Explanation](docs/explanation/) for
the physics and algorithms, and the [how-to guides](docs/howto/) for the
practical trade-offs.

The Changed and Fixed entries below record changes made in the final weeks
before the release, relative to the private development version.

### Added

The initial release provides:

- **Retrieval.** Nine solvers over one forward model, selected by an `algorithm=`
  string: `copra`, `copra-jax`, `lbfgs`, `lbfgs-hand`, `lbfgs-ad`, `lbfgs-optx`,
  `lm`, `lm-optx` and `cma-es`. Four algorithm families — COPRA, L-BFGS,
  Levenberg–Marquardt and a derivative-free CMA-ES global search — with the rest
  on-device JAX reimplementations.
- **Forward model.** SHG, SD and PG (transient-grating) interactions, thin or
  propagated through a dispersive medium by Gauss–Legendre depth quadrature.
- **Gradients both ways.** A JAX model differentiable end to end, plus a
  hand-derived Wirtinger adjoint for the core model, cross-checked against each
  other to ~1e-6.
- **Geometric time smearing.** The pulse-front-tilt instrument response of a
  non-collinear BOXCARS geometry, as a two-parameter kernel that can be computed
  from the mask or fitted from the data.
- **Materials and dispersion.** Built-in Sellmeier materials, tabulated measured
  index, pressure-scaled gases, seven chirped-mirror designs and five beam-path
  coatings, plus an optional bridge to refractiveindex.info.
- **Workflow.** Loading (HDF5/NPZ/CSV, unit and axis detection, simulated scans),
  preprocessing (fringe and DC filtering, Takeda de-fringing, arPLS baseline
  removal, regridding), marginal consistency checks, post-processing, dispersion
  tuning, plotting and saving.
- **Uncertainty.** Parametric and resampling bootstraps, a substrate-thickness
  systematic, fast Laplace covariance, coverage calibration, and propagation of
  an interval to another point in the beamline.
- **Interfaces.** A library-first API, a PyQt6 wizard GUI, a headless session
  replay engine, and a `croak` CLI that replays a saved session or generates a
  standalone script from it.

Added in the run-up to the release:

- **Companion-paper validation data and examples.** Two reduced datasets from
  the paper's first-principles 3D instrument simulations ship in
  `examples/data/` (the 1 fs fused-silica thickness series and the single-cycle
  RDW pulse), with worked retrievals in `examples/example_paper_thickness.py`
  and `examples/example_paper_rdw.py`, and `tools/reduce_scansave.py` to cut
  such datasets from full `scansave` scans. The documentation's
  [Validation](docs/explanation/validation.md) page now summarises the paper's
  study — model hierarchy, thickness series, geometry and collection results,
  solver protocol and metrics guidance — with its figures.

- **GUI-only install guide.** `docs/getting_started/gui.md` walks a non-Python
  user from nothing to a running wizard, linked from the top of the README.

- **Release metadata.** README badges (tests, coverage, docs, ruff, pyright,
  Python, licence), a `CITATION.cff`, and Codecov upload in CI.

- **Known-truth pulse errors.** New `croak.truth_metrics` scores a retrieval
  against a *known* pulse rather than against the measured trace: `eps_It`
  (temporal intensity), `eps_Iw` (spectral intensity) and `eps_Ew` (Geib's
  complex-field epsilon). Each removes exactly the gauge freedoms a PNPS
  measurement cannot determine — energy scale, absolute phase, delay — and no
  others. The Retrieve stage's numeric read-out shows all three beside the FROG
  error whenever a known pulse is loaded. Read together they localise a failure a
  trace error hides: `eps_Iw` small with `eps_Ew` large is a correct amplitude
  with a wrong phase.

- **Live preview during COPRA.** `copra` and `copra-jax` now hand the GUI an
  in-progress result each iteration, so the full 12-panel preview redraws during
  their sweeps instead of only showing a convergence curve. This matters most
  for `warm-lbfgs`, whose 300-iteration COPRA warm-up previously left the
  preview blank for most of the run. The snapshot reuses the iterate the sweep
  already computed, so it costs no extra forward pass.

- **Complex ModelPNPS truth as a retrieval seed.** Complex source/beamlet fields
  are retained on `TruthPulse`; `initial_guess(..., mode="truth")`,
  `retrieve_from_tracedata(..., guess="truth", truth=...)`, and
  `RetrieveParams(truth_init=True)` route the known solution into the solver for
  direct forward-model residual checks. The Retrieve GUI now has one mutually
  exclusive initial-guess selector (including **Truth** and **Reuse previous**),
  replacing the conflicting independent checkboxes. Known temporal and spectral
  phases are dotted, named in both legends, and saved with the complex truth.

- **Headless install: the GUI is now an extra.** `pyqt6`/`superqt` moved from
  the core dependencies to `croak[gui]`; everything except the wizard —
  retrieval, preprocessing, processing, uncertainty, plotting, the `croak`
  CLI — runs without Qt, so compute nodes install without it (`uv sync
  --no-dev`, or plain `pip install croak`). Launching `croak-gui` without the
  extra raises a message saying how to get it. The dev group still carries Qt
  (the suite includes the GUI tests), so `uv sync` in a checkout is unchanged.

- **Multi-aperture scans: every stored window is selectable.**
  `io.read_simulated_window_keys` now discovers all trace windows in the
  file — the canonical trio first, then the numbered windows of an
  aperture-series scan (`Iω_win_2` … with their `_reimaged` partners, one
  propagation reduced through several collection holes) — so the GUI's
  trace-window selector offers them all.

- **Aperture selection for multi-window scans** (`window=` on
  `aperture_from_scan` / `read_simulated_mask_window`, plus
  `io.window_def_prefix`). An aperture-series scan records one
  `window_def_N_*` record per collection hole; the selector (the trace-window
  dataset name, `_reimaged` accepted, or the bare index) rebuilds that hole's
  aperture, so the focal+collection model can retrieve any window of the
  series against its own recorded geometry.

- **Uniform-delay-core selection at load** (`SimulatedLoadParams.
  uniform_delay_core`, a checkbox on the simulated-load stage, and
  `preprocess.uniform_core_indices`). Campaign scans often extend a uniform
  delay core with coarser wing points (e.g. 1 fs-step wings to ±40 fs for the
  Raman wake); the smearing kernel's delay-axis convolution needs a uniform
  grid, so such scans could not previously be retrieved with the kernel
  modelled. The option keeps the longest uniformly spaced contiguous stretch
  of the axis (off by default — the wings are real data for every
  kernel-free model).

- **`focal=` now reaches the high-level pipeline.** `retrieve_from_tracedata`
  (and therefore `croak.session.pipeline.run_retrieval`, via a new keyword)
  accepts a `FocalMixture`, forwarding it to the solvers that can model it and
  raising for those that cannot — closing the gap where the solver
  constructors accepted a mixture but every session-level entry point silently
  could not pass one.

- **The focal mixture in `RetrieveParams` and the GUI.** New scalar fields
  (`focal`, `focal_n_radial`/`focal_n_azimuth`/`focal_rmax_units`,
  `focal_f_mm`, `collection`, `collection_mode`, `collection_diam_mm`,
  `spectrum_frame_p`) plus `session.pipeline.focal_mixture_from_params` — the
  focal counterpart of `smearing_kernel` — which `run_retrieval` invokes
  automatically when `focal` is set (pass `scan_path` for
  `collection="file"`, which rebuilds the aperture from the scan's own
  `window_def_*` record; `"manual"` builds a hard-edged pinhole at the
  phase-matched corner). `apply_spectrum_frame` reweights the measured
  spectrum (initial guess and `reg_spectrum` target together) by
  `(ω/ω₀)^{2p}` into the mixture's on-axis frame. The GUI's retrieve stage
  gains a *Chromatic focal mixture (advanced)* group, mutually exclusive with
  the reduced kernel, with the focusing focal length adopted from simulated
  scans' geometry records (`io.SimulatedScan` now reads `f_foc`).

- **Finite collection aperture for the focal mixture** (new `croak.collection`,
  reached through `focal_mixture(..., collection=...)`). `croak.focal` sums
  *incoherently* over focal position, which by Parseval is exact only if the
  detector collects the whole signal beam. Most non-collinear instruments pick the
  signal out of the BOXCARS pattern with a hole — a filter in transverse
  wavevector — and a typical DUV instrument's hole is **six times narrower
  than the signal's own k content**, so it sits far closer to the coherent limit
  than to the incoherent one. The new path transforms the focal field to
  transverse k, applies the aperture there and integrates, in either the
  `"integrated"` (spectrometer behind the hole) or `"reimaged"` (on-axis re-imaged
  pixel, the fully coherent limit) model.

  The `(p, theta)` reduction survives intact: croak's per-node build and the exact
  focal-plane signal differ by a rigid time shift, so the incoherent sum discards
  exactly one phase, and after the signal's phase-matched carrier is removed that
  phase is `exp(+i w p)` — *w times one of the two reduced smearing parameters*
  (`-w theta` for SD, which is not yet implemented). Validated against a dense 2-D
  FFT of the focal field built directly from the arm tilts: 3.5e-7 of peak with no
  fitted scale, plus an exact Parseval test on a Cartesian grid. Costs +5 % of
  runtime at production shape, stays differentiable, and reaches every solver that
  already accepted `focal=`. `collection=None` (the default) leaves the existing
  incoherent sum untouched.

- **`aperture_from_scan` / `croak.io.MaskWindowSpec`.** Simulated scans record the
  collection window they were taken through as flattened `/grid/window_def_*`
  scalars; these read it back and rebuild the aperture, resolving the simulator's
  `"default"` apodisation width from the file's own transverse k-grid. That matters:
  for the reference instrument it is a 96.9 µm `tanh` edge on a 500 µm hole — 19 %
  of the diameter — which a top hat does not approximate.

- **`croak.focal.mixture_from_nodes`** builds a mixture on arbitrary focal-plane
  nodes, and `FocalMixture` now records the mask hole positions it was built from
  (`arms`, plus a `signal_position` property). The incoherent sum needed only the
  arm *differences* that make `(p, theta)`; the aperture needs to know where the
  signal actually goes.

- **Faster `lm-optx` linear solve** (`linear_solver` on
  `croak.optimistix_lm.OptxLM`). Each Levenberg–Marquardt iteration solves
  `[J; sqrt(lambda) I] d = [r; 0]`; the new default `"normal"` forms
  `J^T J + lambda I` and takes its Cholesky factor instead of running
  Optimistix's QR on the stacked operator (still available as `"qr"`). The Gram
  matrix is one BLAS `gemm` at near-peak throughput while a tall-skinny
  Householder QR is panel-bound, so a 512-point PG retrieval drops from 2.9 s to
  1.2 s per iteration at an identical final error. Both routes rely on
  `lambda > 0` — the FROG Jacobian is strongly rank-deficient either way — but
  the normal equations square the condition number, so `"qr"` is kept as an
  escape hatch.

- **Complex simulated-scan truth spectra.** `read_simulated_scan` now loads
  the complex vignetted-beamlet spectrum (`Eω_beamlet_re`/`_im`, written by
  newer ModelPNPS runs) and the complex source spectrum onto
  `SimulatedScan.Eomega_beamlet` / `.Eomega` (both `None` for
  intensity-only legacy files). The beamlet phase carries any input chirp
  exactly, enabling complex-field retrieval-error metrics and direct
  truth-GDD measurement instead of intensity-only comparisons.

- **Generation-envelope weights** (`depth_weight` on
  `croak.forward_jax.make_param_trace_fn`, the `lbfgs-ad` solver and
  `retrieve_from_tracedata`, which raises rather than silently dropping it on
  unsupported solvers): optional complex per-node weights multiplying the
  depth quadrature, modelling the transverse geometry a 1D depth integral
  cannot see (focal-spot evolution across the slab, beamlet walk-through, Gouy
  phase). The session layer exposes the analytic Gaussian-crossing form via
  `RetrieveParams.envelope*` and `croak.session.pipeline.generation_envelope`.
  Uniform weights are a verified no-op; the envelope matters only when the
  slab is not much thinner than the beams' effective depth of focus
  (`docs/explanation/forward_model.md`) — note that for aperture-masked
  beamlets that scale is set by diffraction (`~lambda (f/D)^2`), not by the
  imaged-source Rayleigh range.

- **Split-channel smearing fit** (`fit_smearing_split`, AD solvers): fit the
  gate-shape (`p`) and delay (`delta`) widths of the geometric-smearing kernel
  as two independent multipliers instead of the single joint one — the
  diagnostic for *which* channel deviates from the geometric prediction. The
  split is exact (the bivariate kernel scales channel-wise at fixed `rho`);
  the fitted values land in `RetrievalResult.smear_scale` (p) and the new
  `smear_scale_delta` (delta), are saved/reloaded by `croak.save`, and
  `parameter_covariance` reports `sigma_smear_delta` alongside `sigma_smear`.
  Note the `p` multiplier is only identifiable for a chirped gate (a
  transform-limited gate's `p` response is absorbed by the intensity scale).

- **`croak.save.save_result(..., group=…)`** writes the unchanged flat result
  schema into a named HDF5 group instead of the file root, appending rather than
  truncating, so a parameter study (a thickness series, a solver comparison) can
  keep every run in one file — one group each, nesting with `"full/z00"`-style
  names. `force=True` then replaces only that group. `load_result` already
  recurses into subgroups, so such a file reads back as a nested dict.
- **Retrieval-quality diagnostics for spectral energy at the band edges.** The
  outermost frequency bins of the retrieval grid carry no measurement (`regrid`
  tapers them to zero), so the field there is nearly unconstrained and — since
  intensity is bounded below by zero — can only drift upward. Two new measures
  catch it:
  - {func}`croak.processing.edge_energy_fraction`, also carried on
    `ProcessedResult.edge_energy` and printed in the `plot_retrieval` spectrum
    panel (red above `croak.plotting.EDGE_ENERGY_WARN`, 1 %).
  - `TraceData.taper_loss`, the fraction of the measured trace the edge taper
    removed. `load_and_clean`/`regrid` now warn above 1 % (`taper_warn_level`),
    which is the load-time signature of a `lam_min`/`lam_max` band that clips.
- `croak.preprocess.TAPER_COLLAR_BINS` names the taper width, previously an
  unexplained literal `10` in two places.

### Changed

- **`warm-lbfgs` is now the default solver everywhere.** `croak.retrieve`
  (previously `"copra"`), `retrieve_from_tracedata` (previously `"lbfgs"`) and
  the coverage-calibration harness (previously `"copra"`) now default to
  `"warm-lbfgs"`, matching the session pipeline, the GUI and the companion
  paper's production protocol. Pass `algorithm=` explicitly to keep the old
  behaviour.

- **Simulated-scan delay convention is now auto-detected.**
  `SimulatedLoadParams.reverse_trace` defaults to `None` (auto): scansave
  files that carry the new `/grid/delay_convention = "gate"` marker (written
  by ModelPNPS runs that store the trace directly in the gate-delay/paper
  frame) load without delay-axis reversal, while legacy marker-less files are
  negated exactly as before. An explicit `True`/`False` still overrides.
  `SimulatedScan` gained the `delay_convention` attribute.

- `regrid` returns a seventh element, the taper loss.
- **Renamed `ProcessedResult.Iw_photon` to `ProcessedResult.Ilam`.** The
  quantity is the spectral intensity as a *wavelength density* (`|Ẽ(ω)|²ω²`,
  the λ→ω Jacobian applied), not a photon-flux weighting; the new name pairs it
  with `ProcessedResult.wavelength` and matches the saved `Ilam_retr` dataset.
- Documented that `R_omega=True` must not be used without `reg_spectrum` or
  `phase_only`: per-frequency scaling discards the frequency marginal, which is
  what pins the retrieved spectral amplitude, and it *lowers* the reported trace
  error while doing so. On a perfect synthetic PG trace it raises the edge energy
  from 0.02 % to 5.4 %.

### Fixed

- **Three-argument progress callbacks work with every solver.** The documented
  signature is `callback(iteration, R, best_R, snapshot=None)`, but the shorter
  form worked with `copra`/`copra-jax` (which never passed a snapshot) and failed
  with `lbfgs-ad` — so which forms were legal depended on the solver, and giving
  COPRA a snapshot to offer would have broken existing code. `Retriever.run` now
  adapts a callback that cannot receive a snapshot instead of raising.

- **`warm-lbfgs` reported only half of its own convergence.** The COPRA warm-up's
  error log was discarded, so the curve began partway down with no account of the
  work that got it there, and progress restarted from iteration 1 at the
  handover. Both stages are now spliced into one history, with the join recorded
  in the new `RetrievalResult.stage_boundaries` and drawn as a dashed rule —
  necessary because the halves do not count the same unit of work (a COPRA
  iteration is a full local sweep; an L-BFGS step is one function evaluation).
  Its results also identify themselves as `warm-lbfgs` instead of inheriting
  `lbfgs-ad`, which had sent an uncertainty bootstrap off to re-run replicates
  with the cold solver.

- **Native-grid simulated loads quantised time zero to a delay bin.**
  `assemble_simulated_tracedata` located the delay marginal's peak by taking its
  largest *sample*, so a scan whose true zero delay falls between two bins — an
  even, symmetric delay axis does exactly that — was modelled up to half a delay
  step away from where it was measured. It now uses
  `preprocess.marginal_peak_delay`, the sub-sample helper `regrid` already used
  and which its own docstring describes this defect in. A retrieval absorbed the
  shift into a linear spectral phase, so retrieved pulses were unaffected beyond
  a time translation, but any comparison against an un-translated known field
  paid for it in full: the truth-seeded forward-model check floored at `R ~ 5e-3`
  and now reaches `~1e-16`.

- **`make_trace_fn(focal=...)` was silently ignored** when no `smearing` kernel was
  also passed: the single-delay entry point fell through to the unsmeared model and
  said nothing. Retrievals were unaffected (they go through
  `make_param_trace_fn`), but a forward-model call was.

- **NLopt failures no longer abort retrievals.** The `lbfgs` and `lbfgs-ad`
  solvers previously died with a bare `nlopt.runtime_error` when NLopt's
  internal line search failed (observed for roughly one in six random starts
  on large dispersive grids). They now return the best iterate found, with a
  one-time warning; a non-finite objective or gradient is additionally trapped
  and replaced by a large finite penalty (`croak.solver.guard_nonfinite`) so
  the line search backtracks.

- Two docstring examples that did not match their own output
  (`peak_wavelength`, `marginal_peak_delay`).
- A batch of docstring/docs statements that had drifted from the code:
  `croak.processing.edge_energy_fraction` cited a function that does not exist
  (`taper_collar_signal`; the real load-time guard is `regrid`'s
  `taper_warn_level` warning plus `TraceData.taper_loss`); the `croak.lm` module
  docstring opened by claiming the MINPACK `method="lm"` default that the rest
  of the docstring and the code contradict (the default is `"trf"` with the JAX
  Jacobian); `retrieve_from_tracedata` omitted `"copra-jax"` and `"cma-es"`
  from its documented algorithm set and described `R_omega` as L-BFGS-only (all
  solvers support it, as `docs/explanation/retrieval_theory.md` now also
  says); `compute_mu_per_freq`/`mu_per_freq` now document that the weights
  cancel identically (the per-frequency factors are weight-independent; a
  zero-weight row falls back to `1.0`); `croak/__init__.py` and the README
  claimed all three geometries propagate dispersively (dispersive SHG raises —
  PG/SD only); `docs/explanation/forward_model.md` listed only the Sellmeier
  materials (missing `SiO2-Franta`); and `croak.solver`'s docstring described
  `Retriever` as the base of two solvers rather than of all of them.

[Unreleased]: https://github.com/LupoLab/croak/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/LupoLab/croak/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/LupoLab/croak/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/LupoLab/croak/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/LupoLab/croak/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LupoLab/croak/releases/tag/v0.1.0
