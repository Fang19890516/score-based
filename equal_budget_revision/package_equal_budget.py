#!/usr/bin/env python3
"""Package numerical checkpoints and reporting outputs; code remains on GitHub."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile


def package(root, output, particle_scope='none'):
    root, output = Path(root), Path(output)
    particles = sorted(p for p in (root/'results/particles').rglob('*.npz') if '.tmp.' not in p.name)
    selection = root/'results/selection.json'
    complete = selection.exists() and json.loads(selection.read_text()).get('production_selection_eligible', False)
    if complete and len(particles) != 2160:
        raise ValueError('Completed results require every declared propagation checkpoint')
    selected = {}
    for folder in ('results', 'input/reference_fields', 'figures', 'report'):
        for path in sorted((root/folder).rglob('*')):
            if path.is_file() and '.tmp' not in path.name and path.suffix in ('.npz', '.json', '.csv', '.pdf', '.svg', '.png', '.txt', '.md', '.tex'):
                name=path.relative_to(root).as_posix()
                is_particle=name.startswith('results/particles/')
                if particle_scope=='none' and is_particle:continue
                if particle_scope not in ('none','all'):
                    if not (is_particle and name.startswith('results/particles/'+particle_scope+'_case')) and name not in ('results/protocol.json','results/legacy_import_manifest.json'):continue
                selected[name] = path
    for name in ('optimization_check.json', 'legacy_source_equivalence.json'):
        selected['provenance/'+name] = root/'tmp'/name
    for name in ('production.log','analysis_watch.log','analysis_finish.log','backfill.log'):
        if (root/name).exists():selected[name]=root/name
    downloads=root/'deliverables/PARTICLE_DOWNLOADS.json'
    if downloads.exists() and particle_scope=='none':selected['PARTICLE_DOWNLOADS.json']=downloads
    included_particles=sum(n.startswith('results/particles/') for n in selected)
    manifest = dict(complete=complete, particle_checkpoints=len(particles), expected_particle_checkpoints=2160,
        particle_scope=particle_scope,included_particle_checkpoints=included_particles,
        expected_scope_particle_checkpoints=(2160 if particle_scope=='all' else 0 if particle_scope=='none' else 540),
        source_url='https://github.com/Fang19890516/score-based/tree/codex/sipf-numerical-results-20261208/equal_budget_revision',
        nonlinear_reference='Prepared terminal fields reconstructed from the saved independent million-path reference ensembles; raw source hashes retained.',
        library_code_policy='Code is maintained in the linked GitHub directory; this archive contains numerical outputs and provenance.', files={})
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp, 'w', allowZip64=True) as archive:
        for name, path in selected.items():
            payload = path.read_bytes()
            manifest['files'][name] = dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
            archive.writestr(name, payload, compress_type=zipfile.ZIP_STORED if path.suffix in ('.npz', '.pdf', '.png') else zipfile.ZIP_DEFLATED)
        archive.writestr('PACKAGE_MANIFEST.json', json.dumps(manifest, indent=2)+'\n', compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr('README_RESULTS.txt', ('COMPLETE STUDY\n' if complete else 'INTERMEDIATE CHECKPOINT — not eligible for scientific selection\n')+
            f"Particle checkpoints: {len(particles)}/2160\n"+
            f"Particle scope in this archive: {particle_scope}; included particle checkpoints: {included_particles}\n"+
            'Code and reproduction instructions: '+manifest['source_url']+'\n'+
            'PF/PT each use B samples; SIPF uses (1-r)B PF particles plus rB IS paths.\n'+
            'The actual shared auxiliary pool is recorded separately; equal sample counts do not imply equal runtime.\n'+
            'Use results/selection.json only when production_selection_eligible is true.\n'+
            'OU references are analytical; nonlinear prepared reference fields are in the main results archive.\n'+
            'Full particle checkpoints are provided in four separate model archives; see PARTICLE_DOWNLOADS.json in the main results archive.\n', compress_type=zipfile.ZIP_DEFLATED)
    temp.replace(output)
    print(json.dumps(dict(output=str(output.resolve()), complete=complete, checkpoints=len(particles), particle_scope=particle_scope,included_particle_checkpoints=included_particles,files=len(selected), bytes=output.stat().st_size)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--particles',choices=('none','all','ou1d','ou2d','rayleigh','bouc_wen'),default='none')
    args = parser.parse_args()
    package(args.root, args.out,args.particles)
