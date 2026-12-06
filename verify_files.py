"""Check the supplied release files against SHA256SUMS.txt (standard library only)."""
from pathlib import Path
import hashlib


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    checked = 0
    for line in (root / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Missing or invalid release file: {relative}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checksum mismatch: {relative}')
        checked += 1
    print(f'{checked} release files match their SHA-256 checksums.')
