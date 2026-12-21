# Stage 2: all-channel pion–argon production

New additive files, intended to be extracted beside the existing `analysis.py`,
`inclusive_topologies.py`, `fsi_definitions.py` and `fsi_validation.py` (Stage 1).
No legacy scripts or caches are overwritten. Requires NumPy, Awkward, Uproot and
Matplotlib in the usual GPVM environment; pypdf for assembly. Python 3.9 compatible.

## Physics definitions

Nine exclusive event categories, based on **unthresholded recorded final states**:

- `absorption`: zero pions; `cex`: exactly one pi0; `dcex`: exactly one pi-;
  `pion_production`: at least two pions (net final-state multiplicity).
- `no_interaction_like`: exactly one pi+ alone, or exactly pi+ plus Ar40,
  with unchanged pion KE and momentum within the follow-up tolerances (0.1 MeV,
  0.1 MeV/c, 1-cos <= 1e-6); for the latter require recoil and balance <=0.1 MeV/c.
- `scatter_light`: changed single pi+, non-intact two-body final state, at least
  one free p/n or A<=4 nuclear ion. `scatter_other`: analogous with no light baryon.
- `elastic_like`: changed pi+ plus exact Ar40 only, recoil >0.1 MeV/c and momentum
  balance <=0.1 MeV/c. This is a kinematic proxy, not proof of microscopic elastic
  scattering; no test of nuclear excitation energy. `single_plus_unresolved`:
  all remaining single-pi+ events (including invalid kinematics and inconsistent
  intact two-body recoil). Combined scattering = scatter_light + scatter_other +
  elastic_like, excluding unresolved events.

Incident beam assumed +z. All input event counts and original fate-code counts
are retained, with joint stored-fate/corrected-channel counts. Noninteracting events
are counted but not histogrammed (to avoid huge trivial spectra). The selection is
conservative and model-independent; nothing is changed in the underlying ROOT files.

The nine-species topology counter contains (p,n,d,t,he3,alpha,pi+,pi0,pi-).
Zero threshold counts identities; positive cuts require strictly T > cut on the
individual baryon (cluster total KE, not KE/A). Pions always have zero threshold.
All thresholds retain the same event denominator. Topology heatmaps project the
three heavier light cluster species together (`cl`); the full counter is retained.
Heavy nuclear fragments, photons, other particles are not included in hadronic KE
or counted hadron multiplicity. PDG counts and unknown-light flags for interacting
categories are retained. `tot_had_ke` includes pions unlike legacy absorption
`tot_had_ke`. No residual-nucleus kinetic energy is included. Visible baryon KE is
p + known charged light clusters, not a detector model.

KE and momentum in MeV and MeV/c. 1D particle-inclusive spectra use one entry per
particle; leading spectra use one per event if the species exists (missing leading
values recorded as nonfinite/undefined, not zero). Totals include zero if a species
is absent. All truth-level angle/momentum and 2D spectra are computed at cut 0.
At positive baryon cuts the cached 1D event-level KE totals and leading baryon KE
are recalculated; pion-only distributions need not be duplicated. Pion KE loss is
incident KE minus the **sum** of final pion KE, not total energy transfer for
multipion events. `pion_E_excess` includes rest masses. Energy-excess anomalies
are retained and counted, not vetoed. Histogram closure includes under/overflow,
nonfinite/undefined or 2D outside counts. 1D KE bins 5 MeV, 2D KE bins 20 MeV.

## Run

```
python test_fsi_analysis.py
python -u fsi_analysis.py --model hA2025 G4 --energy 70 239 --max-events 100000 --out fsi_smoke
python make_fsi_plots.py --source fsi_smoke --out plots/fsi_smoke --model hA2025 G4 --energy 70 239 --allow-partial --channel scattering_combined cex pion_production --threshold 0 30 --kind rates kinematics_1d topologies multiplicities pn_correlation
```

Smoke sample reads the first entries from the exact source metadata file list; not
intended to be representative of the physics. Inspect quality flags, counts and
plots first. Then full sequential scan (six models, five energies, one pass):

```
python -u fsi_analysis.py --source production --rerun-source production_rerun_10M --out fsi_production_v1 > fsi_production.log 2>&1
```

Uses Stage 1 source metadata validation; original hA/hN and regenerated single-file
INCL/G4 only. Full event counts and raw fate counts must match the existing metadata.
Cache signatures include input paths/sizes/mtimes and threshold list; valid caches
are reused, stale caches raise unless --force. Atomic per-sample NPZ output. Errors
are reported and other combinations continue, with nonzero exit status if any fail.
No partial cache is published on read failure. Use separate directories for smoke
and full. `--step '16 MB'` reduces per-chunk memory; no parallelism by default.
Runtime not measured; expect more expensive than topology-only scan due to many
histograms and six threshold passes in memory. Benchmark first.

```
python verify_fsi_absorption.py --source fsi_production_v1 --legacy inclusive_topology_threshold_scan
python make_fsi_plots.py --source fsi_production_v1 --out plots/fsi_v1 --kind rates
python make_fsi_plots.py --source fsi_production_v1 --out plots/fsi_v1 --channel scattering_combined cex dcex pion_production --threshold 0 30 50
python assemble_fsi_plots.py --plots plots/fsi_v1 --out documents/fsi_v1
```

The second plotting command writes a new manifest for its own selection; the PDF
assembler uses only the latest manifest, not arbitrary stale figures. For a complete
set, omit --channel and --threshold. Optional `--all-observables` exports every 1D
observable; `--kinematic-thresholds` additionally exports thresholded baryon KE
spectra. Default exports a targeted set of 1D observables at threshold zero, six
2D correlations, and the topology/multiplicity panels at all cached thresholds.
Use distinct output directories for different normalizations or plot selections.
Every plot is saved and closed; notebooks only load caches. Missing or zero-stat
channels are skipped, not filled with fake zero curves. The manifest records only
figures actually written. Rates/quality/fate joint CSVs and 1D flow CSV available.
PDF order: channel -> plot type -> observable -> energy -> threshold, with bookmarks.

Normalization: per-channel-event density (default), in-range shape density,
per-generated-event density, counts, or provisional differential cross sections.
The last requires explicit `--normalization mb --provisional-scales` for 1D
spectra; `--provisional-scales` alone adds the cross-section overview. Existing
`production_plots.scale()` is used only with explicit opt-in; validate throw areas
and weights independently. Multiplicity plots use binomial MC statistical errors;
threshold points and common random seeds may be correlated. No absolute scattering
claim is made until the production normalization is confirmed.

## Tests / limitations

Run `python test_fsi_analysis.py`. Synthetic NumPy events test every exclusive
channel, positive threshold counts, count closure, combined scattering and
cache-only plotting. Real ROOT integration has not been executed in the assistant's
environment (Uproot/Awkward unavailable); the smoke job is required before full
production. `verify_fsi_absorption.py` verifies exact p/n/d count closure against
legacy caches after full processing. No GHEP/QD-MN tagging is included in Stage 2;
use the existing absorption analysis for that purpose. Exact particle identities
are retained for the nine tracked species only, not full event histories.
