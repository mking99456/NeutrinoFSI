"""Rebuild a full common-job numu GST production from successful v2 caches.
Run from the hadron_samples repository. No ROOT files are opened; the input
ROOT paths must still exist with unchanged stat metadata for cache lookup.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from neutrino_topology import cache_path, add, THRESHOLDS, LABELS, EXPECTED_ENTRIES


def job_id(row):
    p = Path(row['path'])
    if not p.parent.name.isdigit():
        raise ValueError(f'Cannot infer job ID: {p}')
    return int(p.parent.name)


def validate(data, entries):
    if int(data['audit'][0]) != entries:
        raise ValueError('Cache entry count mismatch')
    for th in THRESHOLDS:
        selected = 0
        for cur in ('CC', 'NC'):
            root = f'{th}/{cur}'
            n = data[f'{root}/combined/count'].sum()
            selected += n
            for typ, labels in LABELS.items():
                a = data[f'{root}/{typ}/count']
                if a.shape != (len(labels), len(labels)) or np.any(a < 0) or a.sum() != n:
                    raise ValueError(f'Matrix closure failed: {root}/{typ}')
            for stage in ('pre', 'post'):
                if data[f'{root}/pn_{stage}/count'].sum() != n:
                    raise ValueError(f'PN closure failed: {root}/{stage}')
            if data[f'{root}/energy/count'].sum() + data[f'{root}/energy_invalid'].sum() != n:
                raise ValueError(f'Energy closure failed: {root}')
            modes = [v for k, v in data.items() if k.startswith(f'{root}/mode/') and k.endswith('/count')]
            if sum(v.sum() for v in modes) != n:
                raise ValueError(f'Mode closure failed: {root}')
        if selected != data['audit'][1]:
            raise ValueError(f'Selected-event closure failed: {th}')


def rebuild(source, out):
    source, out = Path(source), Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    sel = json.loads((source/'gst_selection.json').read_text())
    rows = json.loads((source/'gst_manifest.json').read_text())
    if not sel['common_jobs'] or sel['max_files'] is not None or sel['flavours'] != ['numu']:
        raise ValueError('This script expects a full common-job numu GST run')
    models = sel['models']
    original = set(sel['selected_common_numu_jobs'])
    if not models or len(models) != len(set(models)) or not original:
        raise ValueError('Invalid original selection')
    successful = {}
    for model in models:
        by_job = {}
        for row in rows:
            if row['model'] != model or row['flavour'] != 'numu':
                continue
            j = job_id(row)
            if j in by_job:
                raise ValueError(f'Duplicate manifest job: {model}/{j}')
            by_job[j] = row
        if set(by_job) != original:
            raise ValueError(f'Manifest job set differs from selection: {model}')
        successful[model] = {j:r for j,r in by_job.items() if r['status']=='ok'}
        print(f'{model}: failed jobs {sorted(original-set(successful[model]))}', flush=True)
    common = sorted(set.intersection(*(set(v) for v in successful.values())))
    if not common:
        raise ValueError('No successful common jobs')
    print(f'Keeping {len(common)} jobs/model; newly excluded {sorted(original-set(common))}', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_rows = []
    # Stage every output before publishing; preserve original production.
    with TemporaryDirectory(prefix='.topology_rebuild_', dir=out.parent) as temp:
        stage = Path(temp)/'result'; stage.mkdir()
        for model in models:
            aggregate = {}
            entries = 0
            for j in common:
                row = successful[model][j]
                n = int(row['entries'])
                if n != EXPECTED_ENTRIES['numu']:
                    raise ValueError(f'Unexpected entries: {model}/{j}: {n}')
                cache = cache_path(Path(row['path']), 'gst', 'numu', source)
                if not cache.is_file():
                    raise FileNotFoundError(f'Missing or stale cache for {model}/{j}: {cache}')
                try:
                    with np.load(cache, allow_pickle=False) as f:
                        data = {k:f[k] for k in f.files}
                    validate(data, n)
                except Exception as e:
                    raise RuntimeError(f'Invalid cache: {model}/{j}: {cache}') from e
                for k,v in data.items():
                    if k in aggregate and aggregate[k].shape != v.shape:
                        raise ValueError(f'Inconsistent array shape: {model}/{j}/{k}')
                    add(aggregate,k,v)
                entries += n
                new_rows.append(row)
            validate(aggregate, entries)
            np.savez_compressed(stage/f'gst_{model}_numu.npz', **aggregate)
            print(f'{model}: {len(common)} caches, {entries:,} events', flush=True)
        new_sel = dict(sel, selected_common_numu_jobs=common, strict=True)
        (stage/'gst_selection.json').write_text(json.dumps(new_sel, indent=2))
        (stage/'gst_manifest.json').write_text(json.dumps(new_rows, indent=2))
        (stage/'reaggregation_provenance.json').write_text(json.dumps(dict(
            original_run=str(source.resolve()), original_common_jobs=sorted(original),
            excluded_failed_jobs=sorted(original-set(common)),
            failed_by_model={m:sorted(original-set(v)) for m,v in successful.items()},
            cache_location=str((source/'cache'/'gst').resolve()),
        ), indent=2))
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    print(f'Complete: {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Original topology run directory')
    parser.add_argument('--out', required=True, help='New output directory (must not exist)')
    args = parser.parse_args()
    rebuild(args.source, args.out)
