"""Verify the archive, optionally unpack its CSVs or run offline CPU checks."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'evidence'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_files():
    files = {}
    for line in (ROOT / 'SHA256SUMS').read_text('utf-8').splitlines():
        sha, name = line.split('  ', 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or name in files or digest(path) != sha:
            raise ValueError(f'Bad archive entry {name}')
        files[name] = sha
    print('SHA-256 OK', len(files), 'files', flush=True)
    return files


def materialize(files, dest):
    packed = json.loads((ROOT / 'expanded-sha256.json').read_text('utf-8'))
    dest.mkdir(parents=True, exist_ok=False)
    for name in sorted(files):
        p = ROOT / name
        if p.parent != EVIDENCE:
            continue
        if p.suffix == '.gz' and p.stem in packed:
            target = dest / p.stem
            with gzip.open(p, 'rb') as src, target.open('xb') as out:
                shutil.copyfileobj(src, out)
            if digest(target) != packed.pop(p.stem):
                raise ValueError(f'Expanded checksum mismatch for {p.name}')
        else:
            with p.open('rb') as src, (dest / p.name).open('xb') as out:
                shutil.copyfileobj(src, out)
    if packed:
        raise ValueError(f'Missing tables {sorted(packed)}')
    print('Expanded tables verified', flush=True)


def check_pilot():
    with (EVIDENCE / 'actual.csv').open(encoding='utf-8-sig', newline='') as f:
        arms = {r['arm']: r for r in csv.DictReader(f) if r['series'] == 'pilot'}
    for key in ('A', 'B'):
        r = arms[key]
        rate = int(r['tokens']) / float(r['elapsed_s'])
        if abs(rate - float(r['drained_tps'])) > 1e-5:
            raise ValueError('Inconsistent whole-run throughput')
        print(key, r['tokens'], '/', r['elapsed_s'], '=', round(rate, 2),
              'token/s, failed', r['failed'], flush=True)


def cpu(dest):
    import pandas as pd
    tests = [
        ('step_overlap.py', [], ['overlap_events', 'overlap_sessions', 'overlap_sum']),
        ('wire_certificate.py', [], ['ceiling_proof']),
        ('early_verify.py', [], ['front_cuts']),
        ('four_verify.py', ['saved', 'ledger'], ['four_record_check', 'four_clock_check']),
    ]
    # Require fresh outputs in scratch space, keeping the extracted originals intact.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        generated = {key + '.csv' for _, _, names in tests for key in names}
        for p in dest.iterdir():
            if p.name not in generated:
                shutil.copyfile(p, out / p.name)
        for script, args, regenerated in tests:
            outputs = {key + '.csv' for key in regenerated}
            cmd = [sys.executable, '-B', str(ROOT / 'reproduce' / script), str(out), *args]
            subprocess.run(cmd, check=True)
            for name in sorted(outputs):
                pd.testing.assert_frame_equal(pd.read_csv(dest / name), pd.read_csv(out / name),
                                              rtol=1e-9, atol=1e-9)
            print('Regenerated and compared', script, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path, help='New directory for original table names')
    parser.add_argument('--cpu', action='store_true', help='Offline checks with NumPy and pandas')
    args = parser.parse_args()
    files = verify_files()
    check_pilot()
    if args.extract or args.cpu:
        with tempfile.TemporaryDirectory() as td:
            dest = args.extract.resolve() if args.extract else Path(td) / 'evidence'
            materialize(files, dest)
            if args.cpu:
                cpu(dest)


if __name__ == '__main__':
    main()
