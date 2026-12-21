# Supplemental kinematics v2

Replace `kinematics_extra.py`, `kinematics_extra_plots.py`, and `07_ke_production_extended.ipynb` in the analysis directory. Keep your working `TagGHEPAbs.C`, `analysis.py`, and base production files. Notebook outputs were cleared. Existing supplemental v1 files remain readable; new pairs are skipped when unavailable. Do not use the new processor with an old output directory and `--skip-existing` to upgrade its schema: choose a fresh directory.

## Plot existing statistics without reprocessing

In the first notebook cell, set `OUT` to `production` (full inclusive results) or `20M_all`. Set `ENERGY`, `OBSERVABLES`, `THRESHOLD` and `NORMALIZATION` in the following cell. For existing QD/MN and 2D distributions set `EXTRA_OUT` to the actual supplemental directory, e.g. `kin_20M_all`. `XMAX=None` uses incident KE + 400 MeV (old default +200). Set XMAX=1000 or 3000 for tails. The comparison cell at the end loads `REFERENCE_OUT` (default `20M_all`) for side-by-side comparisons with `OUT`. These may share events and are not independent. `compare_base` only asserts closure on identical file lists.

## Accumulate new correlations

Example (replace kin_20M_all with your actual old supplemental output directory):

```
python -u kinematics_extra.py --source 20M_all --model hA2018 hA2025 --energy 239 --max-files 1 --reuse-tags kin_20M_all --out kin_v2_test
python -u kinematics_extra.py --source 20M_all --model hA2018 hA2025 --reuse-tags kin_20M_all --out kin_20M_v2 --skip-existing
python -u kinematics_extra.py --source production --reuse-tags kin_20M_all --out kin_production_v2 --skip-existing
```

`--reuse-tags` is optional. Only fully verified sidecars are reused when ginuke/GHEP paths, absorption entry numbers, event IDs and stable p/n counts all match. Assumes files and tagging definition have not changed; rerun without the option if they have. Missing or incomplete tags are submitted to the working ROOT macro. New ginuke scans are required even when tags can be reused. Missing source samples continue to be skipped. Use distinct output directories for tests and full runs. New histograms increase memory and runtime; start with one file. No ROOT or GPVM integration test was possible here.

## New 2D histograms

- `lead_p_vs_tot_had`: total hadronic KE on x, leading proton KE on y
- `visible_vs_tot_had`: total hadronic KE on x, visible KE on y
- `tot_n_vs_tot_had`: total hadronic KE on x, total neutron KE on y
- `nucleon_mult_vs_tot_had`: total hadronic KE on x, free p+n multiplicity on y

New energy-energy pairs use 5 MeV x bins and 10 MeV y bins; multiplicity pair uses existing 2 MeV x bins and unit integer y bins from 0 to 60. The old three 2D pairs retain 10 MeV bins on both axes. All energy histograms retain the 0–3000 MeV stored range. Nominal total hadronic KE includes free nucleons and emitted light-ion proxies (A<=4); excludes heavy residual nuclei. Threshold 0 or 5 MeV applies to free nucleons and threshold*A to light ions. Multiplicity counts outgoing free nucleons passing the threshold, not primary absorption cluster size. At threshold 0 use the nominal definitions to study energy structure. Common colormap and normalization across each set of panels; shape normalizes each mechanism separately, inclusive_shape retains relative contributions. Leading-particle plots require a qualifying proton. Unknown remains in inclusive closure. Old output schema version 1 accepted by updated loader; new output is extension_version=2 (distinct from inclusive definition_version=2).
