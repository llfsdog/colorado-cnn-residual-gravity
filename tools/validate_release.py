#!/usr/bin/env python3
"""Check source syntax and optionally regenerate all fixed splits. No training."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', action='store_true', help='Use CRG_DATA/sample.csv')
    ap.add_argument('--manifest', action='store_true')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    report = {'python_syntax': 0, 'shell_syntax': 0}
    for p in ROOT.rglob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
        report['python_syntax'] += 1
    for p in ROOT.rglob('*.sh'):
        subprocess.run(['bash', '-n', str(p)], check=True)
        report['shell_syntax'] += 1
    if args.manifest:
        manifest = json.loads((ROOT / 'provenance/files.json').read_text())
        for item in manifest['files']:
            p = ROOT / item['path']
            assert hashlib.sha256(p.read_bytes()).hexdigest() == item['sha256'], str(p)
        report['manifest_files'] = len(manifest['files'])
    if args.data:
        import numpy as np
        from common.paths import DATA
        from common.spatial_split import load_clean_sample, make_split
        sample = DATA / 'sample.csv'
        d = load_clean_sample(sample)
        assert len(d) == 57114, 'The final manuscript uses 57,114 cleaned stations'
        report['sample_sha256'] = hashlib.sha256(sample.read_bytes()).hexdigest()
        report['cleaned_stations'] = len(d)
        report['splits'] = []
        for p in sorted((ROOT / 'splits').glob('*/seed_*.npz')):
            name, seed = p.parent.name, int(p.stem.split('_')[1])
            scheme = 'random' if name == 'random' else 'block'
            block = float(name[6:]) if name.startswith('dist_b') else .75
            buffer = 0 if name.startswith('dist_b') else .3
            expected = make_split(d.longitude, d.latitude, d.res_g, seed,
                                  scheme=scheme, block_deg=block, buffer_deg=buffer)
            with np.load(p) as z:
                arrays = [z['idx_' + k] for k in ('train', 'val', 'test')]
                joined = np.concatenate(arrays)
                assert len(np.unique(joined)) == len(joined), 'Split overlap'
                assert joined.min() >= 0 and joined.max() < len(d)
                for k in expected:
                    np.testing.assert_array_equal(z['idx_' + k], expected[k])
            report['splits'].append({'name': name, 'seed': seed,
                                     'counts': [len(a) for a in arrays], 'exact': True})
        assert len(report['splits']) == 30
    report['passed'] = True
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
