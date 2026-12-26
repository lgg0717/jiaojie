"""Read-only development split and checkpoint verification. Python 3.9+."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ledger = json.loads((ROOT / 'evidence/baseline.json').read_text('utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    for key in ['neu_train', 'neu_val', 'gc10_train', 'gc10_valid']:
        ds, split = key.split('_')
        data = ROOT / 'data' / ds
        cfg = (ROOT / 'configs' / (ds + '.yaml')).read_text('utf-8-sig').splitlines()
        mode = 'train' if split == 'train' else 'val'
        check('path: ' + data.as_posix() in cfg and f'{mode}: images/{split}' in cfg
              and not any(line.strip().startswith('test:') for line in cfg), f'Check configs/{ds}.yaml')
        rows = []
        count = 0
        for image in sorted((data / 'images' / split).iterdir(), key=lambda x: x.name):
            if image.suffix.lower() not in {'.jpg', '.png', '.jpeg', '.bmp'}:
                continue
            label = data / 'labels' / split / (image.stem + '.txt')
            n = sum(bool(line.strip()) for line in label.read_text('utf8').splitlines()) if label.exists() else 0
            lh = digest(label) if label.exists() else 'MISSING'
            rows.append(f'{image.name}:{digest(image)}:{lh}:{n}')
            count += n
        entry = ledger['splits'][key]
        sha = hashlib.sha256('\n'.join(rows).encode()).hexdigest()
        check(sha == entry['split_manifest_sha256'], key + ' fingerprint mismatch: ' + sha)
        print(key, len(rows), 'images', count, 'boxes OK', flush=True)
    check(len(ledger['weights']) == 13, 'Incomplete checkpoint list')
    for filename, expected in ledger['weights'].items():
        check(digest(ROOT / filename) == expected, filename)
    for ds in ('neu', 'gc10'):
        for seed in (42, 43, 44):
            run = ROOT / 'evidence' / ds / f's{seed}'
            with (run / 'results.csv').open(encoding='utf-8-sig') as f:
                check(len(list(csv.DictReader(f))) == 100, str(run))
            check((run / 'args.yaml').is_file(), str(run))
    print('13 weights and 6 historical runs OK')


if __name__ == '__main__':
    main()
