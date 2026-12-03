"""Download and verify the official CIFAR-10 Python archive."""
from pathlib import Path
import hashlib
import json
import tarfile
import subprocess

ROOT = Path(__file__).resolve().parents[1] / 'data'
URL = 'https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz'
MIRROR = 'https://hf-mirror.com/datasets/liangnanying/cifar-10-python/resolve/main/cifar-10-python.tar.gz'
MD5 = 'c58f30108f718f92721af3b95e74349a'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'md5').hexdigest()


def main():
    raw = ROOT / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / 'cifar-10-python.tar.gz'
    if not archive.exists() or digest(archive) != MD5:
        partial = archive.with_suffix('.gz.part')
        print('Downloading official CIFAR-10 archive...', flush=True)
        subprocess.run(['curl.exe', '--fail', '--location', '--retry', '2',
                        '--connect-timeout', '20', '--max-time', '600',
                        '--output', str(partial), MIRROR], check=True)
        if digest(partial) != MD5:
            raise ValueError('Archive MD5 does not match the official checksum')
        partial.replace(archive)
    print('Official archive MD5 verified.', flush=True)
    with tarfile.open(archive, 'r:gz') as tar:
        tar.extractall(ROOT, filter='data')
    expected = [f'data_batch_{i}' for i in range(1, 6)] + ['test_batch', 'batches.meta']
    # The official archive checksum authenticates all extracted contents.
    files = {name: {'bytes': (ROOT / 'cifar-10-batches-py' / name).stat().st_size,
                    'md5': digest(ROOT / 'cifar-10-batches-py' / name)} for name in expected}
    manifest = {'source': URL, 'download_mirror': MIRROR,
                'archive_md5': MD5, 'archive_bytes': archive.stat().st_size,
                'files': files, 'train_samples': 50000, 'test_samples': 10000}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Extracted to:', ROOT / 'cifar-10-batches-py', flush=True)


if __name__ == '__main__':
    main()
