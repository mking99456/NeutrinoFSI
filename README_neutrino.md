# Neutrino topology migration
Copy the three Python files and notebook into `hadron_samples/`. Existing hadron scripts are unchanged. Requires numpy, awkward, uproot, pandas, matplotlib, Jupyter. `l` = G4BertCasc is inferred from the repeated `j` in the supplied mapping; confirm before interpreting. GST is the reference input because the NUISANCE vertex list includes struck nucleons. Flat mode subtracts matching initial hadrons and is diagnostic only until validated.

Start notebook with one file per model. For batch execution from repository root:

    python -u run_neutrino_samples.py --source gst --flavours numu --max-files 1 --out neutrino_outputs/test_001_files
    python -u run_neutrino_samples.py --source gst --flavours numu --max-files 10 --out neutrino_outputs/test_010_files
    python -u run_neutrino_samples.py --source gst --flavours numu --all-files --out neutrino_outputs/full_production

Set matching MAX_FILES in notebook to reuse those caches. Per-file caches live in each output directory, so different run directories do not reuse each other's cache. For a rerun with code changes, use --force or increment cache version. The runner is serial; benchmark before launching the full production. Missing or failed samples are excluded in strict mode. Non-numu expected event counts are treated as approximate. Only argon CC/NC events are selected. No relative flux normalization or absolute cross section is assumed. This is a first validation implementation; Q2/W and primary-pion KE differential studies are not yet implemented. Input arrays are interpreted as GeV. The neutron and π0 thresholds are zero. Other particle species are inclusive.

## Version 2
GST validation passed on one file per model. Flat validation is optional and disabled. Missing numu GST job IDs are printed in the notebook. `COMMON_JOBS=True` (or CLI `--common-jobs`) explicitly restricts the selected models to their common numeric GST job IDs; it is not an event pairing. Use a separate output directory. Strict full production remains the default. Pre-FSI marginal controls and closure checks are added. No production ROOT files were accessible for testing.
