"""Recompute the 30-client paired comparison from the archived events."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / 'tailguard-tcp-pilot-1p2d' / 'stream_2p2d'))
import analyze


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O')
    for line in (ROOT / 'SHA256SUMS').read_text(encoding='utf8').splitlines():
        sha, path = line.split('  ', 1)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha, path
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / 'tg-30-20261223-2252'
        analyze.main(ROOT / 'raw', work / 'study', 'HB')
        (work / 'raw').mkdir()
        for arm in 'HB':
            name = arm + '.csv'
            (work / 'raw' / name).write_bytes((ROOT / 'raw' / name).read_bytes())
        subprocess.run([sys.executable, '-B', str(ROOT / 'compare30.py')], cwd=work, check=True)
        for name in ('summary.json', 'requests.csv', 'shards.csv', 'comparison.json'):
            expected = (ROOT / 'study' / name).read_text(encoding='utf8')
            assert (work / 'study' / name).read_text(encoding='utf8') == expected, name
    print('Verified both arms and all four tables')


if __name__ == '__main__':
    verify()
