# CCNp0pi selection and TKI study, v2.0

Superset of the original CC1p0pi package. Copy the four Python files together into a new subdirectory or replace the four original CC1p0pi files as a unit. Notebooks 09/10 and their productions are unaffected. v1.0 selection caches are **not** compatible; always use a fresh `--out` directory. Each GST file is read once, all requested selection profiles and four TKI prescriptions are filled in that pass. Default base and six-model tune mapping are unchanged; edit MODELS in the common module if the replacement tune names change.

## Requirements and quick start

Python 3, numpy, awkward, uproot, particle, matplotlib. Use the same environment as previous analyses. `python -m pip install particle` if missing. Unknown non-ion PDG IDs abort rather than being silently discarded. No GHEP dictionaries required.

```bash
python test_cc1p0pi.py
python -u neutrino_cc1p0pi.py --out neutrino_outputs/ccnp0pi_test --max-files 1 --workers 1 > ccnp0pi_test.log 2>&1
python -u plot_neutrino_cc1p0pi.py --run-dir neutrino_outputs/ccnp0pi_test --qc-only
python -u plot_neutrino_cc1p0pi.py --run-dir neutrino_outputs/ccnp0pi_test --selections p50_pi50_2p p50_pi50_Mp --variables p_p p2_p dpt dalpha dphi --tki-systems leading total visible visible_all --compare-tki --formats pdf
```

The historical samples are useful for software testing only; use replacement samples for physics. `--max-files 1` selects one common numeric job per model (not paired events). Default 200,000 entries/file, override `--expected-entries N` or `0` to disable fixed entry check. Full runs require common jobs 0–99 unless explicitly using `--allow-missing-jobs`; inspect printed IDs. `--jobs 7 8 9` selects specific jobs. Missing/corrupt data abort rather than silently mixing unequal samples. Same configuration resumes via per-file caches; changes to source, selection, dependencies or input file fingerprints require new output directory. Do not write concurrently to a single output directory.

## Production

```bash
nohup python -u neutrino_cc1p0pi.py --base /path/to/replacement/base \
  --out neutrino_outputs/ccnp0pi_reproduced --all-files --workers 2 \
  > ccnp0pi_production.log 2>&1 &
```

Default seven selections:

| Name | Count of selected protons |
|---|---|
| p50_pi50 | exactly 1 |
| p50_pi50_2p | exactly 2 |
| p50_pi50_3p | exactly 3 |
| p50_pi50_4plusp | at least 4 |
| p50_pi50_Np | at least 1 |
| p50_pi50_Mp | at least 2 |
| sbnd_cc1p0pi | exactly 1, SBND momentum phase space |

Use `--all-selections` for all 25 selections (6 multiplicities times 4 KE profiles, plus the SBND 1p selection). Or use `--selections` followed by exact selection names, e.g. `p30_pi50_Mp p50_pi50_Mp p70_pi50_Mp`. The suffixes above work with p30_pi50, p70_pi50, p50_strict0pi as well. The SBND measurement remains an exclusive one-proton selection. Chunk size defaults to `25 MB`; use `--step-size '15 MB' --workers 1` for reduced memory. All variables are filled in production regardless of plotting choices. Work scales with selections/variables, so benchmark first; no GPVM timing has been measured.

## Physics definitions

CC numu on Ar40, primary outgoing muon. Generic selections require recorded muon KE >=50 MeV; count protons with recorded E-Mp >= threshold, veto charged pions with recorded E-Mpi >=50 MeV (all charged pions for strict0pi), all pi0 and heavier mesons, antiprotons, additional muons in GST hadron arrays. Neutrons unrestricted; additional subthreshold p and pi+- allowed. Pre-FSI recorded energy may be off-shell. SBND selection as in v1: p_mu 0.22–1.0 GeV/c, exactly one proton above 0.30 GeV/c and <=1.0 GeV/c, no charged pion >=0.07 GeV/c, no neutral pion/heavier meson; same additional anti-p/muon veto. Inclusive boundaries. Source for SBND phase space: https://arxiv.org/html/2610.39042v1. This is a generator truth proxy, not reconstructed detector acceptance or absolute cross section. Angles are relative to incoming neutrino direction, not necessarily detector z. Bins are study-defined.

All four TKI systems use delta = muT + H_T, delta pT = |delta|, delta alphaT = angle(-muT, delta), delta phiT = angle(-muT,H_T); x = unit(nu) cross unit(muT), y = -unit(muT). Undefined angles are retained in the undefined bin, not assigned zero.

| System CLI | Histogram prefix | H |
|---|---|---|
| leading | none (dpt, dalpha, dphi, dptx, dpty) | highest momentum proton passing stage threshold |
| total | total_ | vector sum of ALL protons passing stage threshold |
| visible | visible_ | vector sum of charged hadrons + pi0; same p/pi+- thresholds as selection; other charged hadrons unthresholded |
| visible_all | visible_all_ | vector sum of charged hadrons + pi0 without p/pi cuts, even if below selection thresholds |

No neutrons, other neutral hadrons, photons, leptons, nuclear fragments or residual nucleus in either visible sum. A pi0 is counted only if stored as such (no recovery from its decay photons). Other charged hadrons are not given a detector-response model. Thresholded visible and total normally coincide in a pionless selection; visible_all is an idealized soft-particle diagnostic, not an assertion of detector visibility. No all-neutron/all-hadron truth sum is introduced here. The topology selection is independent of which H prescription is plotted. Rank protons anew at each stage by |p| descending, stable ties in GST order. Not tracking particle identity. `p_p`, `p_costh` are leading-proton variables; `p2_p`, `p2_costh`, `p3_p`, `p3_costh`, `p4_p`, `p4_costh` are ranked protons; `total_p`, `total_costh` describe the vector-summed selected proton system; `sum_p_ke` is the scalar sum of recorded selected proton KEs. For 4+p the sum includes every proton, not just the first four. Undefined ranks in inclusive selections remain in the denominator for both rate and shape plots; use the exclusive bins or Mp for rank 2 if a guaranteed rank is needed. Impossible rank plots skipped for exclusive selections.

Selections applied independently pre and post. Retained events satisfy both, but proton identity/rank can change. Lost/gained are selection membership, not literal particle production. Inclusive Np/Mp overlap exclusive samples and must not be added to them. Stage-marginal histogram closure is checked for inclusive Np/Mp when corresponding exclusive selections are present, including mode and flow bins; membership states do not themselves sum across exclusive categories because events can migrate between multiplicities. Exactly 1p leading and total TKI checked equal; retained muon histograms checked equal.

## Plotting

First run primary-vertex validation (six pre-QE fingerprints, per-job curves and momentum closure CSV). Require consistent pre-FSI spectra and primary-mode fractions before interpreting post-FSI model differences. These are diagnostics, not an automated equivalence test.

```bash
python -u plot_neutrino_cc1p0pi.py --run-dir neutrino_outputs/ccnp0pi_reproduced --qc-only
python -u plot_neutrino_cc1p0pi.py --run-dir neutrino_outputs/ccnp0pi_reproduced \
  --selections p50_pi50 p50_pi50_2p p50_pi50_3p p50_pi50_4plusp p50_pi50_Np p50_pi50_Mp \
  --variables mu_p mu_costh p_p p_costh dpt dalpha dphi \
  --tki-systems leading total --norms rate --no-stacks --formats pdf
```

`--variables dpt dalpha dphi` expands into these base variables for each requested `--tki-systems` (default leading total visible). Explicitly prefixed names like `--variables total_dpt visible_all_dpt` are exact keys. `--compare-tki` adds direct within-model pre/post comparisons of the requested systems (same event cohorts, no per-system selection). `--tki-systems leading total visible visible_all` requests all four. `--norms rate shape` adds shape normalized plots, `--gain-loss` adds retained/lost/gained, `--no-stacks` skips mechanism stacks; omit that flag for true interaction decomposition. `--out` sets plot directory (use separate plot dirs for different subsets to preserve CSVs). Default plots cover seven core variables, including TKI expanded for three systems, across all produced selections; use selective exports to limit figure count. Multiplicity summary (rates and QE fractions) generated when all four exclusive selections for a profile are requested. Proton threshold scan generated separately for each requested multiplicity with >=2 of p30, p50, p70 profiles. Pre/post + model ratio overlays, interaction stacks and selection gains/losses/feeds are retained from v1. No plot recomputation of GST required.

Rate = 100*N_bin/N_inclusive_CC; shape = 100*N_bin/N_selected (including undefined/out-of-range). Unweighted counts, not cross sections or density per unit x. Nonunit CC weights abort unless explicitly using --allow-nonunit (still unweighted). Ratios to hA2018 match stage, selection, TKI definition and normalization, mask zero reference bins. No MC errors yet. Primary GST flags qel/mec/res/dis/coh/dfr mutually exclusive: other=no flag; multiple=overlap. QE purity is QE flagged exclusively divided by selected events. Feed topology is coarse: e.g. an event in 1p0pi topology can fail muon or upper momentum cuts. No detector smearing.

## Output

`selection.json` records input fingerprints, exact selection profiles/bounds, variable edges, dependency versions and code hash. `manifest.json` lists caches. `MODEL.npz` stores aggregate histograms; `file_cache/` stores per-file ones. Plots under RUN/plots or --out. `selection_yields.csv`, `feed_topologies.csv`, `histogram_flows.csv`, `primary_qe_by_job.csv` retained. Example:

```python
import numpy as np
from cc1p0pi_common import VARIABLES, MODES, STATES
with np.load('neutrino_outputs/ccnp0pi_reproduced/hA2018.npz') as f:
    h = f['p50_pi50_Mp/total_dpt'] # state, mode, bin including flow
    pre_by_mode = h[:2].sum(axis=0)
    post_by_mode = h[2:].sum(axis=0)
    edges = VARIABLES['total_dpt'][1]
    post_physical = post_by_mode[:,2:-1]
```

States pre_lost, pre_retained, post_retained, post_gained. Bin order undefined, underflow, regular, overflow. Tests include masks, ranking, leading/total/visible sums, soft particle handling, no-neutron inclusion, empty chunks, migration between multiplicities, inclusive histogram closure, and rejection of intentionally corrupted histograms. Nine synthetic PDF outputs tested separately. Python syntax verified. No real GST read performed here: awkward/uproot/particle unavailable locally; GPVM one-file test required. Original v1 code and outputs are unchanged.
