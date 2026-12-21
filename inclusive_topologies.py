#!/usr/bin/env python3
"""Inclusive p/n/d topology scan; cache compatible with 06_lads_production_topologies.
Run from the analysis directory in the usual Python environment.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import os
import tempfile
import time

import numpy as np
import analysis as ana

ORIGINAL_MODELS = ('hA2018', 'hA2025', 'hN2018', 'hN2025')
RERUN_MODELS = ('INCLv5', 'G4')
ACTIVE_MODELS = ORIGINAL_MODELS + RERUN_MODELS


def source_metadata(directory, model, energy, allow_partial=False):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = [p for p in (directory/f'{model}_{energy}.npz',
                         directory/f'{model}_{energy}_partial.npz') if p.is_file()]
    paths += sorted(directory.glob(f'{model}_{energy}_test*.npz'))
    if not paths:
        return None
    if len(paths) != 1:
        raise ValueError(f'Ambiguous source outputs: {paths}')
    with np.load(paths[0], allow_pickle=False) as f:
        meta = json.loads(f['metadata'].item())
    if (meta.get('definition_version') != 2 or meta.get('model') != model
            or meta.get('energy') != energy):
        raise ValueError(f'Wrong source metadata: {paths[0]}')
    if meta['n_files_skipped'] and not allow_partial:
        print(f'Excluded partial source: {paths[0]}', flush=True)
        return None
    if '_test' in paths[0].stem:
        raise ValueError(f'Test output is not production: {paths[0]}')
    return meta


def cache_signature(meta, thresholds):
    paths = meta['files']
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Empty or duplicate source file paths')
    records = []
    for p in paths:
        st = Path(p).stat()
        records.append([str(p), st.st_size, st.st_mtime_ns])
    return {'version': 1, 'thresholds': list(thresholds), 'files': records,
            'generated': meta['n_generated'], 'absorption': meta['n_abs']}


def read_cache(meta, cache_dir='inclusive_topology_cache', thresholds=(0, 30)):
    """Load a compatible cache only; return None for missing/stale caches. No ROOT read."""
    path = Path(cache_dir)/f"{meta['model']}_{meta['energy']}.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved['signature'] != cache_signature(meta, thresholds):
        return None
    totals = {int(t): Counter({tuple(map(int, k.split(','))): v
                               for k,v in vals.items()})
              for t,vals in saved['counts'].items()}
    for t in thresholds:
        if t not in totals or sum(totals[t].values()) != meta['n_abs']:
            raise ValueError(f'Invalid cached total: {path}, threshold {t}')
        if any(len(k) != 3 or min(k) < 0 or not isinstance(v, int) or v < 0
               for k,v in totals[t].items()):
            raise ValueError(f'Invalid cached topology: {path}, threshold {t}')
    return totals


def scan(meta, cache_dir='inclusive_topology_cache', thresholds=(0, 30),
         step='64 MB', force=False, progress_seconds=15):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir/f"{meta['model']}_{meta['energy']}.json"
    if not force:
        existing = read_cache(meta, cache_dir, thresholds)
        if existing is not None:
            print(f'CACHED {cache}', flush=True)
            return existing
    signature = cache_signature(meta, thresholds)
    totals = {t: Counter() for t in thresholds}
    nall = nabs = 0
    start = last = time.monotonic()
    paths = meta['files']
    for i, path in enumerate(paths, 1):
        for a in ana.validated_chunks(path, step):
            nall += len(a)
            a = a[a['probe_fsi'] == 5]
            nabs += len(a)
            if len(a):
                p, e = ana.particles(a)
                c = ana.classify_particles(p, e)
                for t in thresholds:
                    pp, nn, dd, _, _, _ = ana.topology(c, t)
                    unique, counts = np.unique(np.stack((pp, nn, dd), axis=1),
                                               axis=0, return_counts=True)
                    totals[t].update({tuple(map(int,k)): int(v)
                                      for k,v in zip(unique,counts)})
            now = time.monotonic()
            if now-last >= progress_seconds:
                print(f"{meta['model']} {meta['energy']} | file {i}/{len(paths)} | "
                      f"{nall:,}/{meta['n_generated']:,} events | {nabs:,} abs | "
                      f"{(now-start)/60:.1f} min", flush=True)
                last = now
        if i % 50 == 0 or i == len(paths):
            print(f"{meta['model']} {meta['energy']} | completed file {i}/{len(paths)} | "
                  f"{nall:,} events | {nabs:,} abs", flush=True)
    if nall != meta['n_generated'] or nabs != meta['n_abs'] or any(
            sum(c.values()) != nabs for c in totals.values()):
        raise ValueError('Inclusive topology scan disagrees with regular production')
    if cache_signature(meta, thresholds) != signature:
        raise ValueError('Input files changed during scan')
    saved = {'signature': signature,
             'counts': {str(t): {','.join(map(str,k)): v for k,v in c.items()}
                        for t,c in totals.items()}}
    # Atomic publish; interrupted jobs cannot leave a partial final JSON.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=cache_dir, prefix=cache.stem+'.',
                                         suffix='.tmp', delete=False) as f:
            tmp = Path(f.name)
            json.dump(saved, f)
        os.replace(tmp, cache)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()
    return totals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='production', help='Original hA/hN NPZ directory')
    ap.add_argument('--rerun-source', default='production_rerun_10M', help='Regenerated INCLv5/G4 NPZ directory')
    ap.add_argument('--out', default='inclusive_topology_cache')
    ap.add_argument('--model', nargs='+', choices=ACTIVE_MODELS, default=ACTIVE_MODELS)
    ap.add_argument('--energy', nargs='+', type=int, choices=ana.ENERGIES, default=ana.ENERGIES)
    ap.add_argument('--threshold',nargs='+',type=int,default=(0, 30),help='Final-state particle KE thresholds in MeV')
    ap.add_argument('--step', default='64 MB')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--allow-partial', action='store_true')
    args = ap.parse_args()
    if any(t < 0 for t in args.threshold):
        ap.error("KE thresholds must be nonnegative")
    thresholds = tuple(sorted(set(args.threshold)))
    jobs = [(m,e) for m in dict.fromkeys(args.model) for e in dict.fromkeys(args.energy)]
    failed, missing = [], []
    start = time.monotonic()
    for i,(model,energy) in enumerate(jobs,1):
        t0 = time.monotonic()
        print(f'[{i}/{len(jobs)}] {model} {energy} MeV', flush=True)
        directory = args.rerun_source if model in RERUN_MODELS else args.source
        try:
            meta = source_metadata(directory, model, energy, args.allow_partial)
            if meta is None:
                print(f'SKIP: no usable source NPZ in {directory}', flush=True)
                missing.append((model,energy))
                continue
            scan(meta, args.out, thresholds, args.step, args.force)
            print(f'DONE {model} {energy} | {(time.monotonic()-t0)/60:.2f} min', flush=True)
        except Exception as exc:
            failed.append((model,energy))
            print(f'FAILED {model} {energy}: {type(exc).__name__}: {exc}', flush=True)
    print(f'Elapsed {(time.monotonic()-start)/60:.2f} min; missing={missing}; failed={failed}', flush=True)
    return 1 if failed or missing else 0


if __name__ == '__main__':
    raise SystemExit(main())
