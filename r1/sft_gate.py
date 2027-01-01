"""Frozen BELKA SFT reference selection only. No tokens or question/answer reads."""
from hashlib import sha256
from pathlib import Path
import importlib.util

ROOT = Path('/home/ubuntu/BELARUSIAN_CORPUS/releases/v2/sft21')
PINS = {
    'reader.py': 'f7b28c7ac46bd957a5ab7f9315380a34dc1cc317ede5f7654f4312393f46bc36',
    'pins.sha256': 'd22bec76c344a3fb8d04d4d9d5e225367deed2e4db5da9e94e210821fd49a8cb',
    'refs.parquet': '5c349d8ef740cb46d98a25311720aabd47ccac1d7599c018cb3ea3683f815888',
}
RECIPES = {'union': (1,2,3), 'giprosvyaz': (1,3), 'vadim': (2,3),
           'vadim_only': (2,), 'both': (3,)}


def select(train, validation, recipe):
    if recipe not in RECIPES:
        raise ValueError('invalid SFT recipe')
    seen, positions, families, result = set(), set(), {}, []
    for split, rows in (('train',train), ('validation',validation)):
        for r in rows:
            m, s, g, i, p = (r[k] for k in ('mask','source','group_id','id','pos'))
            if (r['model'] != 'belka' or r['split'] != split or not g or not i
                or type(m) is not int or type(p) is not int or p < 0
                or (m,s) not in {(1,'Q'),(1,'G'),(1,'alpaca'),(1,'science_qa'),(2,'belka_seed')}
                or r['group_name'] != ('vadim' if m == 2 else 'giprosvyaz')
                or i in seen or p in positions or families.setdefault(g,(split,m)) != (split,m)):
                raise ValueError('SFT route, duplicate or leakage')
            seen.add(i)
            positions.add(p)
            if split == 'train' and m in RECIPES[recipe]:
                result.append(r)
    if not result:
        raise ValueError('empty SFT train selection')
    return sorted(result, key=lambda row: row['pos'])


def train_refs(recipe='union'):
    if recipe not in RECIPES:
        raise ValueError('invalid SFT recipe')
    for name, digest in PINS.items():
        path = ROOT/name
        if path.resolve(strict=True) != path or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('unexpected SFT snapshot')
    spec = importlib.util.spec_from_file_location('sft21.reader', ROOT/'reader.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    train, val = [reader.refs('belka','union',split).to_pylist()
                  for split in ('train','validation')]
    if (len(train),len(val)) != (6295,148):
        raise ValueError('SFT count mismatch')
    return select(train, val, recipe)
