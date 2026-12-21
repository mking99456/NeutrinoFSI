# General pion–argon FSI framework: stage 1 (validation)

Add these files alongside `analysis.py`, `inclusive_topologies.py` and the existing notebooks. No existing files are replaced. The archive's neutrino workflows remain untouched. This stage is deliberately a validation pass, not the full kinematics/topology production.

## Inputs and physics conventions

- Six models: hA2018, hA2025, hN2018, hN2025, INCLv5, G4. Energies: 70, 118, 162, 239, 330 MeV. INCLv6 is excluded.
- Read exact successful ginuke paths from the regular absorption metadata (`production` for hA/hN; `production_rerun_10M` for INCL/G4). No fallback to old hashed INCL/G4 input. Refuse ambiguous/test/partial sources by default. Override directory names via `--source` and `--rerun-source`.
- `probe_fsi` is the stored **converter** code, not necessarily the original GHEP rescatter code. The numerical labels are provisional, and unknown values remain visible.
- Independent categories use unthresholded recorded pion identities: 0π, one π+, one π0, one π−, or ≥2π. The 1π+ group includes possible no-interaction events; 0π is not automatically absorption; ≥2π is a final-state definition, not a microscopic production history. No automatic relabeling of fates.
- The public [GENIE R-3_08_00 gNtpConv.cxx](https://github.com/GENIE-MC/Generator/blob/R-3_08_00/src/Apps/gNtpConv.cxx#L3072-L3117) has two especially relevant branches: the single-particle no-interaction check does not compare with the incoming four-momentum; the multiparticle CEX check precedes explicit DCEX. The [raw hA enum](https://github.com/GENIE-MC/Generator/blob/R-3_08_00/src/Physics/HadronTransport/INukeHadroFates2018.h) is not the converter enum. The actual generation/conversion revision remains to be verified.
- `Eh` and `ke` are GeV in the input; momentum components and `mh` are GeV/c and GeV/c². Convert to MeV. Fixed p/n/cluster masses match the archived `analysis.py`; pion masses are explicit. Momentum is taken from branches, never inferred from E. Deflection means relative to +z, assuming the beam convention is +z; the source record does not store the incident vector in ginuke. `dist` is only a diagnostic proxy, not independent proof of scattering. Photon multiplicities flag possible pi0-decay issues; no automatic pi0 reconstruction.
- Light-ion A<=4 is the legacy proxy, not a physical guarantee of emission origin. Heavy fragments and other PDGs remain in the recorded PDG diagnostic. No absolute cross-section scaling here.
- `fsi_definitions.py` also reserves the future baryon/cluster threshold convention (0 = identity; positive = strict total-particle KE > threshold) and pion thresholds separately. The present validation is threshold-independent. No legacy absorption convention is changed.

## Run locally on GPVM

Use your existing environment (the same one used for `inclusive_topologies.py`). No new dependencies beyond the existing NumPy/Awkward/Uproot/pandas/Matplotlib stack. `test_fsi_validation.py` includes a synthetic ROOT test; if that test is skipped, resolve the import/environment issue before launching the scan.

```bash
python test_fsi_validation.py
```

Smoke test: 100k per selected generator/energy, small report directory:

```bash
python -u fsi_validation.py --model hA2025 G4 --energy 239 \
    --max-events 100000 --out fsi_validation_smoke
python fsi_validation_plots.py --out fsi_validation_smoke \
    --max-events 100000 --plots plots/fsi_validation_smoke
```

Recommended validation: 1M **thrown** events per generator-energy, all 30 combinations. Seeded selection of files for the hashed production; disjoint, evenly distributed entry windows for a partially read file (including the regenerated single-file production). This is not guaranteed to be a representative random event sample; compare with full stored fate fractions and investigate differences. Rare channels may be underpopulated; use a larger cap or `--max-events 0` only if necessary. Full scans read all source entries and require exact fate closure against the NPZ counts.

```bash
python -u fsi_validation.py \
    --source production --rerun-source production_rerun_10M \
    --max-events 1000000 --out fsi_validation_v1 \
    > fsi_validation.log 2>&1
```

`tail -f fsi_validation.log` monitors progress. The script is sequential by default. It writes JSON atomically per completed sample; rerunning the exact command reuses valid caches (signature includes source paths, sizes, mtimes, full fate counts and sampling parameters). No `--force` unless deliberately regenerating. A failed sample is not published and the script continues to the others, returning nonzero if any job fails. If using `--allow-partial`, results describe only successfully processed source files. A separate output folder is advisable.

```bash
python fsi_validation_plots.py --out fsi_validation_v1 \
    --max-events 1000000 --plots plots/fsi_validation_v1 \
    --include-source-metadata
```

The report command can also run with `--include-source-metadata` before scanning, for exact source fate fractions only. Use `--tables-only` to avoid figures. Notebook `11_fsi_validation.ipynb` provides the same functions with explicit configuration; it never loops over ROOT events. It defaults to saving plots and closing figures. Plot output includes row-normalized, count (log color) and all-scanned-event-normalized fate/pion matrices. Missing fate rows are grey, not false zero probabilities; count-mode zero cells are also grey because log(0) is undefined.

## What to check

1. `full_source_fates.csv`: exact stored fate codes and fractions, including zero/unknown codes. `fate_sample_vs_full.csv`: subset coverage and sampling difference in percentage points. Missing reports are explicitly listed.
2. `joint.csv`: stored fate vs recorded pion category (both axes close). `KE_*_row_fate_vs_pions.pdf` shows P(pion category | stored fate); count and generated-normalized companion plots guard against rare-channel misinterpretation.
3. `diagnostics.csv`: counts and **eligible denominators**. Look specifically at code 2 containing a single pi−; code 1 with a wrong pion species, changed pion KE (>0.1 MeV relative to recorded incoming KE, nominal KE fallback if absent), deflection from +z (1−cosθ>1e−6), or nonnegative `dist`; code 3 with emitted p/n/light ions; code 5 with pions. These are flags, not automatic corrections. When an optional branch is absent, that diagnostic is absent or has fewer eligible entries; see schema coverage. `examples.csv`/report JSON give bounded examples with file path, entry, PDGs, energies and optional momentum magnitude/dist for GHEP investigation.
4. `single_plus_breakup.csv`, `dist_joint.csv`, `photons_joint.csv`, `pdg_by_fate.csv` and `pion_multiplicity.csv`: characterize elastic-like topology and neutral pion visibility without imposing a new fate definition.
5. `schema_coverage.csv`, `schemas.csv`, `particle_quality.csv`: verify availability of pxh/pyh/pzh, cth, mh, and incoming quantities across scanned events and compare E−sqrt(p²+m²), negative KE, ph/cth/mh consistency. Vector/angle diagnostics are absent if required components are missing. Nonfinite fields are reported, not repaired. Check `unexpected_probe` and `unexpected_target` before interpreting channels.

## Send back

After the 1M validation, send `plots/fsi_validation_v1` (CSV and PDFs; zip/tar is fine), or the JSON reports from `fsi_validation_v1` if sharing detailed examples is acceptable. Include the log if any jobs failed. Also useful, if available: the actual `gNtpConv.cxx` or git commit/build information used to create the ginuke files, whether π0 is decayed before conversion, and whether the beam is along +z. No large ROOT files needed yet.

The next stage will consume the validated definitions in an all-fate `fsi_analysis.py` streaming processor; then build generalized kinetic energy, pion angular/momentum and multiplicity caches, batch plots, and bookmarked PDFs. This stage does not yet produce those physics histograms, QD/MN tagging, or cross sections. Do not launch the full 2.1B-event scan until the fate and schema checks are reviewed.

## Local development validation

The code was syntax checked. Pure NumPy classification, disjoint range selection, count closure, strict JSON round trip, report tables and representative PDF output passed synthetic tests. Uproot/Awkward were unavailable in the build environment; the included synthetic ROOT integration test was skipped there and must be run in the GPVM environment. No actual production NPZ or ROOT files were in the uploaded tarball; no physical fate fractions are claimed.
