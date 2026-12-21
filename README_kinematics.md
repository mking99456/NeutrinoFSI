# Supplemental kinematics: QD/MN tags and 2D plots

Copy the four extension files into the current `hadron_studies` directory. Do not replace `analysis.py`, `production_plots.py`, or the running production output. `07_ke_production_extended.ipynb` is a copy of the archived 07 with new cells appended; the original source cells are preserved, their saved outputs cleared. The supplement depends on the archived Version 2 `analysis.py` API and existing Python environment.

## 1. Smoke test (one readable file per model at 239 MeV)

Use the configured Apptainer/ROOT/GENIE environment (the archived `setup.sh` uses GENIE v3_08_00). Check `which root` and that the existing `InspectGHEP.C` works. No extra Python packages beyond requirements.txt are needed. Run from the project directory. If `20M_all` is not the directory holding the completed Version 2 results, substitute the correct directory or omit `--source` to discover files directly.

```bash
python -u kinematics_extra.py --model hA2018 hA2025 G4 \
    --energy 239 --max-files 1 --source 20M_all --out kin_test
```

Inspect the `kin_test/hA2025_239_ghep.log`, both hA manifests, and the new notebook's summary and event-tag cells. `--max-files` limits attempted files, not entries. With `--source`, the file list comes from a single completed Version 2 NPZ for that sample. It is acceptable to choose a benchmark source instead. Do not point `--source` at a sample whose main production NPZ has not been published yet. Each output directory must have no previous output for a given sample; use a fresh directory when retesting. No ROOT tagger is called for non-hA models. `--no-ghep` allows inclusive-only tests, but hA tag coverage will be zero.

If tags are not verified, **do not use the QD/MN split yet**. Check the log, file manifest and sidecar status. The expected GHEP tree/branch are `gtree/gmcrec`. The ginuke identifier defaults to `iev`; if the actual equivalent branch has another name use `--event-id-branch NAME` only after confirming its meaning. If IDs are missing, shifted, or counts differ, the code deliberately refuses to assume entry alignment. For a file with a different event ordering, implement an explicitly verified ID join before accepting tags. This version does not automatically remap/reindex mismatching event IDs.

## 2. Benchmark and production

For an exact comparison against the existing 20-file 239 MeV benchmark, process all the files recorded in the benchmark NPZs (no `--max-files`):

```bash
time python -u kinematics_extra.py --source bench_j4 --energy 239 --out kin_bench
```

Set the original notebook `OUT = "bench_j4"` and new `EXTRA_OUT = "kin_bench"`. `compare_base()` checks the inclusive one-dimensional histograms bin by bin against the existing results only for identical successful file sets. All counts should match. For hA, check tag coverage and branch/flow closure. The processor does not overwrite the main outputs. ROOT tag time must be benchmarked independently: a sparse request still may decompress much of a GHEP file. The sample log and shell `time` show actual costs. Avoid competing with the existing production I/O until the smoke test and benchmark are satisfactory.

When production is complete, one sequential command processes the identical successfully processed file lists:

```bash
python -u kinematics_extra.py --source production --out kin_production
```

If an expected source NPZ is missing (e.g. failed INCLv6 sample), select the completed models/energies explicitly. Independent jobs can safely target distinct generator-energy combinations in the same output directory, e.g. with GNU Parallel, after the benchmark and subject to GPVM resource limits:

```bash
parallel -j 2 --joblog kin_jobs.tsv \
  'python -u kinematics_extra.py --source production --model {1} --energy {2} --out kin_production' \
  ::: hA2018 hA2025 hN2018 hN2025 INCLv5 G4 ::: 70 118 162 239 330
python -u kinematics_extra.py --source production --model INCLv6 --energy 239 330 --out kin_production
```

Use a fresh output directory or only launch not-yet-processed samples; no resume for a half-written sample. A hA job caches per-absorption KE values and request/output text temporarily (~1–2 GB per 5M absorption sample, depending on counts). The temporary files are removed at job exit. `--scratch /path/to/large/scratch` places those caches elsewhere. Per-file compressed tag sidecars are retained in the output directory. The hA ROOT macro runs once per sample, not once per input file. No access to a GENIE model configuration is intentionally requested (no event printing, cross-section algorithm initialization, etc.). The actual ROOT/GENIE library compatibility must still be checked on the GPVM.

## 3. Outputs

- `MODEL_KE.npz`: raw 1D and 2D histograms; keys such as `All__0_visible_ke`, `QD__0_visible_ke`, `MN__5_2d_lead_p_vs_visible`. `edges` and `edges2` are in MeV. 2D arrays have shape `[xbin, ybin]`; plotting transposes them. Metadata includes all-absorption denominators, branch counts, status counts and per-observable flow.
- `MODEL_KE_manifest.csv`: one row per attempted ginuke file, successful counts or errors, GHEP match, QD/MN/Unknown. A missing or corrupt GHEP does not remove its ginuke absorptions from the inclusive histograms.
- `MODEL_KE_ghep.log`: ROOT tagger diagnostics for hA.
- `tags/MODEL_KE/NNNNNN.npz`: explicit per-absorption event tags, ginuke file and entry, ginuke ID, GHEP file and header ID, independent p/n counts and status. `tag=0` Unknown, `1` QD, `2` MN. Use the stored path, not the sidecar sequence number, as the file identity. The tagger checks matching file stems (both `.ghep.root` and `.0.ghep.root` supported), equal entry counts, matching event IDs for every selected event, hA absorption flag, valid first-mother chains and stable p/n counts. `status` is defined in `kinematics_extra.STATUS`.

## 4. Physics conventions

Same absorption, masses and threshold definitions as the archived code. No GHEP labels for hN, INCL, G4. Historical `hasCluster` means any nucleon in the GHEP record has a compound nuclear cluster ancestor on its first-mother chain. A verified absorption with that flag is MN; without it is QD. This reproduces the historical notebook definition, not the old integer-tag fallback based on final-state multiplicity. `Unknown` includes unverified records and is not interpreted as QD or MN. Stable p/n count mismatches are intentionally conservative: investigate any systematic discrepancy in how ginuke was constructed before relaxing this check. The code checks event identity and p/n counts, not every four-vector or the full fate distribution in GHEP. The tags do not represent an experimental determination of the microscopic process.

Leading particle values are kept aligned with the same absorption event. No qualifying leading particle means a missing entry (not zero); total KE may be zero. For both 0 and 5 MeV thresholds, the existing `kinematics()` sum definitions are reused without alteration. For the 5 MeV threshold, nucleons require KE > 5 MeV, nominal light ions require KE > 5*A MeV. All 1D and 2D groups close exactly: inclusive = QD + MN + Unknown, including flow. 1D bins are the old 2 MeV bins; 2D bins are 10 MeV, both 0–3000 MeV. The nominal visible KE excludes free neutrons and heavy ions. `inclusive_shape` is the default hA branch normalization to preserve relative contributions, while `shape` compares separately normalized shapes. `per_absorption` uses the total inclusive absorption count for every branch. The 2D common color scale and display zoom do not alter the stored counts or normalization.

Open the appended cells in `07_ke_production_extended.ipynb`. Once verified, the per-event tags also provide a basis for future mechanism-specific exclusive multiplicity response studies; those are not computed by this extension.
