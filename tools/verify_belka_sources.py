"""Verify the offline BELKA source handoff. No model or network access."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def index(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        sha, name = line.split('  ', 1)
        p = PurePosixPath(name)
        check(name and str(p) == name and not p.is_absolute() and '..' not in p.parts, 'unsafe path')
        check(name not in result and len(sha) == 64 and
              all(c in '0123456789abcdef' for c in sha), 'invalid entry')
        result[name] = sha
    check(result, 'empty index')
    return result


def verify(root, expected):
    check(not root.is_symlink() and root.is_dir(), 'need a physical source directory')
    paths = list(root.rglob('*'))
    check(not any(p.is_symlink() for p in paths), 'unexpected symlink')
    check(all(p.is_dir() or p.is_file() for p in paths), 'unexpected special file')
    files = {p.relative_to(root).as_posix() for p in paths if p.is_file()}
    inventory = root/'SHA256SUMS'
    check(digest(inventory) == expected, 'wrong edition or damaged index')
    sums = index(inventory)
    check(files == set(sums) | {'SHA256SUMS'}, 'missing or unexpected files')
    for name, sha in sums.items():
        check(digest(root/name) == sha, f'digest mismatch for {name}')
    inputs = index(root/'BUILD_INPUTS.sha256')
    check(inputs.items() <= sums.items(), 'build inputs not covered')
    prev = root/'provenance/manifests'
    manifest = json.loads((prev/'corpus/H200_CORPUS_MANIFEST.json').read_bytes())
    original = manifest['source_files']
    sft = json.loads((prev/'sft/SFT_BUILD_MANIFEST.json').read_bytes())
    check(len(original) == 17 and len(inputs) == 19 and
          sorted(inputs.values()) == sorted([f['sha256'] for f in original] +
                                          list(sft['input_files'].values())), 'input set changed')
    print(f'OK {len(sums)} checked files plus index, 17 base inputs, 2 SFT inputs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('expected_sha256', help='trusted SHA256 of SHA256SUMS')
    args = parser.parse_args()
    verify(args.sources, args.expected_sha256)
