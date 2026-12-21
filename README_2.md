# Pion absorption production (v2)

Copy these files into the existing hadron_studies directory on the GPVM (back up analysis.py first). Keep existing notebooks and results. No new third-party dependencies beyond the existing analysis environment. The new notebooks are 05–07. The old plots.py and lads_table5.txt are included unchanged for compatibility; the new LADS plots use the exact reference dictionaries extracted from the uploaded LADS notebook.

## Benchmark

Use the same environment and seed in both tests. INCLv6 239 MeV is chosen because the prior 10-file test read it; 162 MeV was not readable. Run serial then 4 jobs, not simultaneously; preferably after the audit finishes. Fresh output directories are required. The test uses seven generators at 239 MeV, 20 attempted files each.

```bash
python -u run_samples.py --jobs 1 --energy 239 --max-files 20 --out bench_j1
python -u run_samples.py --jobs 4 --energy 239 --max-files 20 --out bench_j4
```

See timing.csv, wall_seconds.txt and per-sample logs in each output directory. Open 05_benchmark.ipynb. Extrapolations are rough: absorption rates, file sizes, cache effects, load and invalid-file fractions can vary with energy. Repeat in reverse order or test 2/8 workers if needed; comply with GPVM resource policies.

## Production

Use the benchmark results to choose concurrency. Four is an example, not a measured recommendation. For an intermediate-statistics run, add `--max-files 100` and choose a separate output directory, but final full processing avoids repeating the same scan.

```bash
python -u run_samples.py --jobs 4 --out production > production.log 2>&1
```

All 35 combinations are attempted; failed files are skipped and logged by analysis.py. To limit to the six other models, specify `--model hA2018 hN2018 hA2025 hN2025 INCLv5 G4`; separately run INCLv6 after repair in another fresh output directory. The runner reports per-job failure/no-data/partial status. It is not a checkpoint/resume system. To rerun one sample, use a new output directory and merge only reviewed, non-overlapping results manually. Use grid jobs rather than an interactive host if sustained resource use is excessive. Existing output directories are not overwritten by the runner.

## Physics and plotting

Set OUT in notebooks 06 and 07 to production (or bench_j1 for a small test). By default, partial outputs are excluded; use ALLOW_PARTIAL=True only after examining failure patterns. Benchmark subsets are accepted explicitly when pointing OUT at the benchmark directory. Missing samples remain absent, never zero. In 06, compare inclusive projection vs clean, signal vs Table 5 denominator, particle and nucleon-equivalent multiplicity, and absolute XS only after verifying normalization. Table 3 30 MeV data are available at 239 MeV only. The previous covariance model is retained for grouped experimental errors; fraction errors treat denominator fixed. The new v2 metadata retains v1 topologies plus `lads_legacy` with tuple (Np,Nn,Nd,extra_nuclear_products_flag). Inclusive sums the flag; clean requires flag 0. Exact historical prescription allows at most one heavy ion, rejects non-deuteron light ions in clean, and ignores photons/other non-nuclear species in projection. No QD/MN tagging yet.

The 7 nominal KE observables preserve prior processing except histogram range now 0–3000 MeV (2 MeV bins). Flow accounting remains explicit. Negative and nonfinite values are not silently clamped in KE plots. The legacy A*u estimate is for comparison, not a physically accurate residual kinetic energy. Out-of-range tails and nominal versus legacy definitions should be examined separately.

Absolute normalization: prior notebook used pi*(4.2*A^(1/3))^2*10 mb for non-INCL and its geometricCross.h translation for INCL. The new notebook provisionally applies that old INCL prescription to both versions. Verify new generation configuration, weighting, and impact parameter before interpreting absolute plots; the switch is off by default. Shape results require no such normalization but still assume representative accepted files and event weights equal to one.

Validation: code syntax and notebook schemas checked locally. No direct GPVM access or local uproot/awkward in this environment, so test v2 on the benchmark before production.
