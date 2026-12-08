#!/usr/bin/env python3
"""Validate and optionally translate compatible legacy terminal checkpoints.

Default mode only writes an import plan; --apply is explicit. No simulation is
run. A separately reviewed equivalence attestation is required for applying a
translation because the recovered source bytes have a different core hash.
Original hashes, metadata, file digests and runtime origins remain visible.
Auxiliary reuse is disabled unless explicitly requested. Source equivalence is
independently checked against recovered original files; source metadata does
not claim that the original software environment was recorded.

Attestation JSON keys (recovered original_models.py and original_solver.py
must be beside the attestation)::

  {"legacy_core_hash": "6d9f6ec39d97c728822e42cb4e0fd6f2d3556e026e68e68b3307a1ff51f910df",
   "source_commit": "1a0d608466d7cf57bb7f2cc4fce0a2174c315e9e",
   "current_core_hash": "<actual current models.py + solver.py digest>",
   "attestation": "<source retrieval and equivalence evidence>",
   "files": {"models.py": {"old_sha256": "...", "current_sha256": "..."},
             "solver.py": {"old_sha256": "...", "current_sha256": "..."}}}

Do not import after analysis has started: analysis caches do not bind particle
payload digests. Imports never replace an existing checkpoint. Production may
still replace a concurrently imported task that was already running; its fresh
checkpoint then takes precedence. This script does not change production code.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from equal_budget_study import (array_hash, auxiliary_count, cache_path, digest,
    json_default, pf_counts, primary_seed, read_cache, source_hash, task_request,
    write_json)
from models import benchmark_cases
from solver import METHOD_SETTINGS


LEGACY_CORE_HASH = '6d9f6ec39d97c728822e42cb4e0fd6f2d3556e026e68e68b3307a1ff51f910df'
LEGACY_SOURCE_COMMIT = '1a0d608466d7cf57bb7f2cc4fce0a2174c315e9e'


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_attestation(path, config, include_auxiliary, required):
    if path is None:
        require(not required, '--apply requires --equivalence-attestation')
        return None
    attestation = json.loads(Path(path).read_text())
    require(attestation.get('legacy_core_hash') == LEGACY_CORE_HASH, 'Attested legacy hash mismatch')
    require(attestation.get('source_commit') == LEGACY_SOURCE_COMMIT, 'Attested source commit mismatch')
    require(attestation.get('current_core_hash') == config['core_hash'] == source_hash(), 'Attested current hash mismatch')
    require(bool(str(attestation.get('attestation', '')).strip()), 'Missing equivalence evidence')
    original_bytes = []
    checks = {}
    for name in ('models.py', 'solver.py'):
        original = Path(path).parent/f'original_{name}'
        current = Path(__file__).resolve().parent/name
        require(original.is_file(), f'Missing recovered original source: {original}')
        old_bytes, current_bytes = original.read_bytes(), current.read_bytes()
        require(hashlib.sha256(old_bytes).hexdigest() == attestation['files'][name]['old_sha256'], 'Original file digest mismatch')
        require(hashlib.sha256(current_bytes).hexdigest() == attestation['files'][name]['current_sha256'], 'Current file digest mismatch')
        require(ast.dump(ast.parse(old_bytes), include_attributes=False) == ast.dump(ast.parse(current_bytes), include_attributes=False), 'Original/current AST mismatch')
        original_bytes.append(old_bytes)
        checks[name] = dict(original_file=str(original.resolve()), original_sha256=file_hash(original), ast_equal=True)
    require(hashlib.sha256(b''.join(original_bytes)).hexdigest() == LEGACY_CORE_HASH, 'Recovered original core digest mismatch')
    return dict(file=str(Path(path).resolve()), sha256=file_hash(path), content=attestation,
                independently_verified_source=checks,
                auxiliary_compatibility='same independent-path EM/control/likelihood/RNG algorithm, seed and metadata; original environment versions unrecorded')


def validate_legacy(z, model, repeat, config):
    meta = json.loads(str(z['meta']))
    request = meta['request']
    expected = dict(model=model, repeat=repeat, seed=primary_seed(model, repeat, config),
                    core_hash=LEGACY_CORE_HASH, dt=config['pf_dt'],
                    sde_dt=config['sde_dt'], proposal=config['proposal'])
    require(digest(request) == digest(expected), f'Legacy physical/protocol request mismatch: {model["name"]}, r{repeat}')
    require(meta.get('request_hash') == digest(request), 'Invalid legacy request digest')
    expected_times = np.asarray([model['T']/4, model['T']/2, model['T']] if model['case'] == 0 else [model['T']])
    require(np.array_equal(z['times'], expected_times), 'Unexpected legacy snapshot times')
    return meta


def validate_component(z, meta, model, repeat, method, N, config, load_payload):
    old_key = method
    info = meta[old_key]
    seed = primary_seed(model, repeat, config) + (2_000_000 if method == 'auxiliary' else 0)
    common = dict(model=model['id'], N=N, seed=seed,
                  dt=config['sde_dt'] if method == 'auxiliary' else config['pf_dt'],
                  particle_clipping=False, boundary_reflection=False,
                  numerical_failure_bound=1_000_000.)
    if method == 'auxiliary':
        checks = dict(method='controlled_IS', integrator='Euler--Maruyama', controlled=True,
            kappa=config['proposal']['kappa'], vs=config['proposal']['v_s'],
            initial_rng='numpy.default_rng', wiener_rng='Numba NumPy MT19937',
            wiener_seed=(seed ^ 0xA5B35705) & 0xffffffff, weights_fixed=False,
            control='kappa/sqrt(T)*tanh(active_coordinate/vs)',
            likelihood_update='-theta_n*dW_n-.5*theta_n^2*dt; same increment as proposal')
    else:
        checks = dict(method=method, grid=model['score_grid'], integrator='RK4',
            score_refresh='every RK4 stage', exact_score=False, weights_fixed=True,
            ESS=float(N), settings=METHOD_SETTINGS,
            field_evaluations=4 * int(round(model['T']/config['pf_dt'])),
            score_reconstruction='full-covariance whitened CIC Gaussian KDE; derivative-of-Gaussian; linear interpolation')
    for key, value in dict(common, **checks).items():
        require(key in info and digest(info[key]) == digest(value), f'Legacy {method} mismatch: {key}')
    require(np.isfinite(info.get('runtime_seconds', np.nan)) and info['runtime_seconds'] >= 0,
            'Invalid original observed runtime')
    if not load_payload:
        return None
    points = z[old_key]
    require(points.dtype == np.dtype('float32'), 'Legacy positions must use original float32 storage')
    require(points.shape == (len(z['times']), N, model['dim']), 'Legacy particle shape mismatch')
    terminal = np.ascontiguousarray(points[-1])
    require(np.isfinite(terminal).all(), 'Nonfinite legacy terminal positions')
    arrays = dict(points=terminal)
    if method == 'auxiliary':
        ell = z['logweights']
        require(ell.dtype == np.dtype('float64') and ell.shape == (len(z['times']), N), 'Legacy weight shape/dtype mismatch')
        require(np.isfinite(ell[-1]).all(), 'Nonfinite legacy log weights')
        arrays['logweights'] = np.ascontiguousarray(ell[-1])
    return arrays


def save_exclusive(path, arrays, meta):
    """Atomic publication without replacing a checkpoint written concurrently."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmpname = tempfile.mkstemp(prefix=path.stem+'.legacy.', suffix='.npz', dir=path.parent)
    os.close(descriptor)
    try:
        np.savez_compressed(tmpname, **arrays, meta=np.asarray(json.dumps(meta, default=json_default)))
        try:
            os.link(tmpname, path)
            return True
        except FileExistsError:
            return False
    finally:
        Path(tmpname).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--legacy', required=True, type=Path, help='Extracted original results/runs directory')
    parser.add_argument('--out', required=True, type=Path, help='Equal-budget output with existing protocol.json')
    parser.add_argument('--equivalence-attestation', type=Path)
    parser.add_argument('--include-auxiliary', action='store_true')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--manifest', type=Path, help='Defaults to output legacy_import_plan.json or legacy_import_manifest.json')
    args = parser.parse_args(argv)
    config = json.loads((args.out/'protocol.json').read_text())
    require(config['core_hash'] == source_hash(), 'Current protocol/source hash mismatch')
    require(not (args.out/'case_metrics').exists(), 'Import must precede reporting; remove affected reporting caches before a reviewed import')
    attestation = checked_attestation(args.equivalence_attestation, config, args.include_auxiliary, args.apply)
    entries = []
    for model in benchmark_cases():
        for repeat in range(config['repeats']):
            source = args.legacy/f'{model["name"]}_r{repeat:02d}.npz'
            require(source.is_file(), f'Missing original run: {source}')
            with np.load(source, allow_pickle=False) as z:
                legacy_meta = validate_legacy(z, model, repeat, config)
                oldN = int(model['Npf'])
                candidates = []
                if oldN in config['budgets']:
                    candidates.append(('conventional', oldN))
                if oldN in pf_counts(config):
                    candidates.append(('peak_tail', oldN))
                if args.include_auxiliary and int(legacy_meta['auxiliary']['N']) == auxiliary_count(config):
                    candidates.append(('auxiliary', auxiliary_count(config)))
                source_sha = file_hash(source) if args.apply and candidates else None
                for method, N in candidates:
                    target = cache_path(args.out, model, repeat, method, N)
                    request = task_request(model, repeat, method, N, config)
                    arrays = validate_component(z, legacy_meta, model, repeat, method, N, config, args.apply)
                    entry = dict(model=model['name'], repeat=repeat, method=method, N=N,
                        source=str(source.resolve()), source_sha256=source_sha,
                        target=str(target.resolve()), legacy_runtime_seconds=legacy_meta[method]['runtime_seconds'],
                        status='eligible_pending_reviewed_apply')
                    if target.exists():
                        read_cache(target, request)
                        entry['status'] = 'skipped_existing_valid'
                    elif args.apply:
                        meta = dict(request_hash=digest(request), request=request, metadata=legacy_meta[method],
                            solver_module='legacy_original_solver', solver_implementation_sha256=None,
                            storage='unchanged legacy float32 terminal positions; float64 log weights',
                            payload_sha256={key: array_hash(value) for key, value in arrays.items()},
                            provenance=dict(kind='reviewed_legacy_request_translation',
                                original_core_hash=LEGACY_CORE_HASH, compatibility_core_hash=config['core_hash'],
                                byte_hashes_equal=False, original_source_commit=LEGACY_SOURCE_COMMIT,
                                source_file=str(source.resolve()), source_sha256=source_sha,
                                original_request_hash=legacy_meta['request_hash'], original_request=legacy_meta['request'],
                                equivalence_attestation=attestation,
                                runtime_origin='observed legacy task on original executor; not measured on current executor',
                                original_solver_file_hash='not available; original core hash is preserved above'))
                        published = save_exclusive(target, arrays, meta)
                        read_cache(target, request)
                        entry['status'] = 'imported' if published else 'skipped_concurrent_valid'
                    entries.append(entry)
    manifest = args.manifest or args.out/('legacy_import_manifest.json' if args.apply else 'legacy_import_plan.json')
    counts = {status: sum(row['status'] == status for row in entries) for status in sorted({row['status'] for row in entries})}
    report = dict(applied=args.apply, include_auxiliary=args.include_auxiliary,
        legacy_core_hash=LEGACY_CORE_HASH, current_core_hash=config['core_hash'], byte_hashes_equal=False,
        attestation=attestation, entries=entries, counts=counts,
        original_task_runtime_seconds=sum(row['legacy_runtime_seconds'] for row in entries),
        timing_note='Historical observed work; not an estimate of current wall time or isolated method runtime.')
    write_json(manifest, report)
    print(json.dumps(dict(manifest=str(manifest.resolve()), candidates=len(entries), counts=counts,
                         applied=args.apply), default=json_default))


if __name__ == '__main__':
    main()
