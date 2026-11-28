"""Fetch a pinned source snapshot for local research, never pretrained pickles."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

COMMIT = 'c8087c41e2a31831f9f6518fb03858c38e711bee'
ROOT = Path('artifacts/article_sources/pikan')
SOURCE_FILES = (
    'Model/efficient_kan.py', 'Model/PIKAN_opt.py', 'utils/util.py',
    'main_our_models_optimize_XJTU.py', 'README.md',
)


def save_sources(read_source):
    records = []
    for name in SOURCE_FILES:
        url = f'https://raw.githubusercontent.com/USTC-AI4EEE/PIKAN/{COMMIT}/{name}'
        data = read_source(name, url)
        if len(data) > 1_000_000:
            raise ValueError('Unexpected source size')
        dest = ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() != data:
            raise ValueError(f'Refusing overwrite: {dest}')
        dest.write_bytes(data)
        records.append(dict(path=name, url=url, sha256=hashlib.sha256(data).hexdigest()))
    (ROOT / 'manifest.json').write_text(json.dumps(dict(commit=COMMIT, files=records), indent=2), encoding='utf-8')
    print('Saved pinned PIKAN sources.')


def download_source(_name, url):
    with urlopen(url, timeout=40) as response:
        return response.read(1_000_001)


def main():
    save_sources(download_source)


if __name__ == '__main__':
    main()
