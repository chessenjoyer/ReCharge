"""Fetch a pinned source snapshot for local research, never pretrained pickles."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

COMMIT = 'c8087c41e2a31831f9f6518fb03858c38e711bee'
ROOT = Path('artifacts/article_sources/pikan')


def main():
    records = []
    for name in ['Model/efficient_kan.py', 'Model/PIKAN_opt.py', 'utils/util.py',
                 'main_our_models_optimize_XJTU.py', 'README.md']:
        url = f'https://raw.githubusercontent.com/USTC-AI4EEE/PIKAN/{COMMIT}/{name}'
        with urlopen(url, timeout=40) as response:
            data = response.read(1_000_001)
        if len(data) > 1_000_000:
            raise ValueError('Unexpected source size')
        dest = ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f'Refusing overwrite: {dest}')
        dest.write_bytes(data)
        records.append(dict(path=name, url=url, sha256=hashlib.sha256(data).hexdigest()))
    (ROOT / 'manifest.json').write_text(json.dumps(dict(commit=COMMIT, files=records), indent=2), encoding='utf-8')
    print('Saved pinned PIKAN sources; no author code executed by downloader.')


if __name__ == '__main__':
    main()
