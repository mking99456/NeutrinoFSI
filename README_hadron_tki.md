# Visible and all-hadron TKI extension

Place the three Python modules in the same directory as the **original** `neutrino_kinematics.py`, `neutrino_topology.py` and `neutrino_topology_plots.py`. The original production, plotting driver and caches are unchanged. This is a separate GST pass using the exact completed Notebook 10 manifest. No new GENIE simulation is needed.

## Definitions

- `visible`: vector sum of charged outgoing GST hadrons (including charged pions and kaons) and neutral pions. Proton/antiproton and charged-pion KE thresholds are taken from the existing threshold configuration, separately before and after FSI. Other charged hadrons and neutral pions have no KE cut.
- `allhad`: vector sum of all outgoing GST mesons and baryons, including neutrons and other neutral hadrons. No KE threshold is applied to this sum. The existing threshold-dependent proton/pion topology selections still apply to the cohorts.
- Neither definition includes the residual nucleus, other nuclear ions/fragments, photons, leptons, or partons. Decayed pi0s represented only by photons cannot be recovered from GST here. “Visible” is a truth-level proxy, not a detector/reconstruction simulation.
- No selected hadron => special bin 0 (No h). Undefined angle or other undefined quantity => bin 1. Underflow and overflow are retained. Empty hadron systems are not assigned an ordinary muon-only imbalance value. If the selected vector sum is zero but the system is nonempty, momentum magnitudes and dpt remain defined, angles involving a zero vector do not.
- All existing topology/cohort definitions remain proton/pion based. Thus `stable1p0pi` may contain neutrons and other hadrons.
- The original TKI conventions and binning are preserved: `dpt`, `dalpha`, `dphi`, `dptx`, `dpty`. Four diagnostics per system are `pt`, `pl`, `pz`, `p`. All sums are vector sums, in GeV/c; angles in degrees. No new GKI estimator is introduced.
- Common standard PDGs are recognized internally. Optional Scikit-HEP `particle` handles additional IDs using PDGID classification/charge. Unrecognized or invalid IDs fail the relevant file rather than silently dropping it. The optional package version is recorded in the cache signature and production configuration. Install it in your usual Python environment before starting if available (`python -m pip install particle`). Changing the environment's `particle` version requires a new output directory.
- `pdg_inventory.csv` lists observed particle codes and inclusion flags before KE cuts. Inspect it for unexpected nuclear remnants, photons, or other species. The production checks count and shift closure and, for full reference samples, equality of the old topology matrices and audit counts. It does not check individual event identity beyond reusing the manifest paths and expected entry counts.

## Production

```bash
python -u neutrino_hadron_kinematics.py \
  --reference-run neutrino_outputs/kinematics_full \
  --out neutrino_outputs/hadron_tki_test_001 \
  --max-files 1 --workers 1
```

Run this first; the program defaults to the thresholds/models/flavours in the original production. To use all files (typically 96 per model in your corrected sample):

```bash
nohup python -u neutrino_hadron_kinematics.py \
  --reference-run neutrino_outputs/kinematics_full \
  --out neutrino_outputs/hadron_tki_full \
  --all-files --workers 2 \
  > hadron_tki_production.log 2>&1 &
```

Rerun the same command to reuse completed per-file caches. The production is chunked (`--step-size '50 MB'` by default); reduce the step size or worker count for memory concerns. Output directories must remain separate from the reference run. All counts are unweighted, as in the original analysis; non-unit weights are reported. No original files are overwritten.

## Plotting

```bash
python run_neutrino_hadron_plot_export.py \
  --run-dir neutrino_outputs/hadron_tki_full --dry-run
```

```bash
nohup python -u run_neutrino_hadron_plot_export.py \
  --run-dir neutrino_outputs/hadron_tki_full \
  --batch-size 20 --formats pdf --gain-loss --repair-invalid \
  > hadron_tki_plots.log 2>&1 &
```

Plots are in `RUN_DIR/plots` and `RUN_DIR/plots_breakdowns`. Default is all 18 observables, all cached thresholds and all four cohorts, PDF only. Standard plots compare models (counts, row percentages, reference differences, marginals and shifts). Breakdown plots are per FSI model and include stacked counts and destination/origin probabilities; optional `--gain-loss` uses bin-index shifts. Use `--formats pdf png` to export both, `--breakdown-norms count cohort shape` for extra breakdown normalizations, `--sections standard` for only standard plots, and `--max-figures 20` for a rendering benchmark. Existing valid output files are skipped, invalid files require `--repair-invalid`, and output is published atomically. Workers are sequential, each exiting after at most `--batch-size` figures.

Validation here: syntax, synthetic jagged-array interface, known vector sums and signed TKI angles, no-hadron/empty event handling, threshold and count closure, aggregate loading, and representative subprocess PDF exports. Actual GPVM GST files and the installed Uproot/Awkward runtime were not accessible in the build environment. Validate the one-file sample before full production.
