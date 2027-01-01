"""Immutable token views. Admission is the caller's responsibility. No CLI."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import struct
import tempfile
from collections.abc import Sequence

import pack
import refs
from refs import require

SCHEMA = 'belka-view-v1'
SPLITS = ('train', 'validation')
INDEX = struct.Struct('<QIIIH32s32s')
SFT = {'Q', 'G', 'alpaca', 'science_qa', 'belka_seed'}


def _hex(value):
    require(type(value) is str and re.fullmatch('[a-f0-9]{64}', value), 'invalid SHA')
    return bytes.fromhex(value)


def _identity(spec):
    require(0 < spec.vocab <= 65536, 'requires uint16 vocabulary')
    return dict(stage=spec.stage, vocab=spec.vocab, bos=spec.bos, eos=spec.eos,
                pad=spec.pad, assistant=spec.assistant, other_specials=list(spec.other_specials))


def _source(s, stage, recipe):
    require(type(s) is str and re.fullmatch(r'[A-Za-z0-9_./-]{1,256}', s)
            and not any(k in s.lower() for k in ('ru_rb', 'all_groups', 'ru21', 'quarantine',
                                                  'holdout', 'identity', 'control')), 'bad source')
    if stage == 'sft':
        require(s in SFT and (2 if s == 'belka_seed' else 1) in refs.masks(recipe), 'bad SFT route')


def _sync(f):
    f.flush()
    os.fsync(f.fileno())


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _split(path, split, spec, recipe, rows, seen, families):
    offset = targets = nbytes = count = 0
    sources = {}
    stats = {}
    hi, ht = hashlib.sha256(), hashlib.sha256()
    with (path / (split+'.idx')).open('xb') as ix, (path / (split+'.ids')).open('xb') as ids:
        for record, src, component, length, key in rows:
            pack.validate(record, spec)
            _source(src, spec.stage, recipe)
            require(type(length) is int and 0 < length < 2**32, 'invalid target byte count')
            family, content = _hex(component), _hex(key)
            require(content not in seen, 'duplicate content')
            seen.add(content)
            require(families.setdefault(family, split) == split, 'split leakage')
            sid = sources.setdefault(src, len(sources))
            size = len(record.tokens)
            require(size < 2**32 and sid < 65536, 'index overflow')
            answer = record.answer or 0
            goals = size - (answer or 1)
            meta = INDEX.pack(offset, size, answer, length, sid, family, content)
            data = struct.pack(f'<{size}H', *record.tokens)
            ix.write(meta)
            ids.write(data)
            hi.update(meta)
            ht.update(data)
            count += 1
            targets += goals
            offset += size
            nbytes += length
            entry = stats.setdefault(src, dict(rows=0, targets=0, text_bytes=0))
            entry['rows'] += 1
            entry['targets'] += goals
            entry['text_bytes'] += length
        require(count, 'empty split')
        _sync(ix)
        _sync(ids)
    return dict(rows=count, tokens=offset, targets=targets, text_bytes=nbytes,
                sources=list(sources), by_source=stats, idx_sha=hi.hexdigest(), ids_sha=ht.hexdigest())


def write_view(root, spec, train, validation, *, recipe, data_sha, tokenizer_sha):
    """Trusted builders only. Never pass arbitrary external records to this serializer."""
    refs.masks(recipe)
    _hex(data_sha)
    _hex(tokenizer_sha)
    root = Path(root).absolute()
    require(root.resolve()==root, "view alias")
    require(not os.path.lexists(root), 'destination exists')
    splits = {}
    doc = dict(schema=SCHEMA, data_sha=data_sha, tokenizer_sha=tokenizer_sha,
               spec=_identity(spec), recipe=recipe, splits=splits)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix='.view-') as tmp:
        path = Path(tmp)
        seen, families = set(), {}
        for split, rows in zip(SPLITS, (train, validation)):
            splits[split] = _split(path, split, spec, recipe, rows, seen, families)
        raw = json.dumps(doc, sort_keys=True, separators=(',', ':')).encode()
        with (path / 'view.json').open('xb') as f:
            f.write(raw)
            _sync(f)
        _sync_dir(path)
        require(not os.path.lexists(root), 'destination exists')
        path.rename(root)
        _sync_dir(root.parent)
    return hashlib.sha256(raw).hexdigest()


def build_base(root, spec, encode, decisions_path, *, decisions_sha, validation_sha,
               recipe, data_sha, tokenizer_sha):
    """encode takes one exact string and returns ordinary unshifted IDs only."""
    require(spec.stage == 'base', 'not base')
    def convert(stream):
        for r in stream:
            text = r['text']
            t = (spec.bos, *encode(text), spec.eos)
            yield (pack.Record(t), r['source'], r['component'], len(text.encode('utf-8')), r['sha'])
    train = refs.train(decisions_path, decisions_sha, recipe)
    val = refs.validation(decisions_path, decisions_sha, recipe, validation_sha=validation_sha)
    return write_view(root, spec, convert(train), convert(val), recipe=recipe,
                      data_sha=data_sha, tokenizer_sha=tokenizer_sha)


def _map(path, size, digest):
    require(not path.is_symlink() and path.is_file(), 'bad asset path')
    with path.open('rb') as f:
        require(os.fstat(f.fileno()).st_size == size and size > 0, 'size mismatch')
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if hashlib.sha256(data).hexdigest() != digest:
            data.close()
            raise ValueError('changed view asset')
        return data


class _Column(Sequence):
    def __init__(self, index, sources=None):
        self.index, self.names = index, sources

    def __len__(self):
        return len(self.index) // INDEX.size

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        i = range(len(self))[i]
        fields = INDEX.unpack_from(self.index, i * INDEX.size)
        return fields[5].hex() if self.names is None else self.names[fields[4]]


class Split(Sequence):
    def __init__(self, root, split, spec, info):
        self.spec = spec
        self.targets = info['targets']
        self.text_bytes = info['text_bytes']
        self._index = _map(root / (split+'.idx'), info['rows'] * INDEX.size, info['idx_sha'])
        try:
            self._ids = _map(root / (split+'.ids'), info['tokens'] * 2, info['ids_sha'])
        except BaseException:
            self._index.close()
            raise
        self.sources = _Column(self._index, tuple(info['sources']))
        self.components = _Column(self._index)

    def verify_index(self, info):
        stats = {k:dict(rows=0,targets=0,text_bytes=0) for k in info['sources']}
        offset=0
        for start,size,answer,length,sid,_,_ in INDEX.iter_unpack(self._index):
            require(offset==start and size>=3 and length>0 and sid<len(stats),'invalid view index')
            if self.spec.stage=='sft':
                require(5<=answer<size-1 and size-1<=self.spec.context,'invalid SFT length')
            else:
                require(answer==0,'base answer offset')
            offset+=size
            entry=stats[info['sources'][sid]]
            entry['rows']+=1
            entry['targets']+=size-(answer or 1)
            entry['text_bytes']+=length
        require(offset==info['tokens'] and stats==info['by_source'],'index census mismatch')

    def target_count(self,i):
        i=range(len(self))[i]
        _,size,answer,*_=INDEX.unpack_from(self._index,i*INDEX.size)
        return size-(answer or 1)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        i = range(len(self))[i]
        start, size, answer, *_ = INDEX.unpack_from(self._index, i * INDEX.size)
        require(3 <= size and 2*(start+size) <= len(self._ids), 'invalid address')
        row = pack.Record(struct.unpack_from(f'<{size}H', self._ids, 2*start), answer or None)
        pack.validate(row, self.spec)
        return row

    def close(self):
        self._ids.close()
        self._index.close()


def open_split(root, split, spec, expected_sha):
    root = Path(root).absolute()
    require(root.resolve()==root, "view alias")
    require(split in SPLITS, 'invalid split')
    f = root / 'view.json'
    require(not f.is_symlink() and f.is_file(), 'bad view path')
    raw = f.read_bytes()
    require(hashlib.sha256(raw).digest() == _hex(expected_sha), 'unexpected view')
    doc = json.loads(raw)
    require(doc['schema'] == SCHEMA and doc['spec'] == _identity(spec)
            and set(doc['splits']) == set(SPLITS), 'incompatible view')
    refs.masks(doc['recipe'])
    _hex(doc['data_sha'])
    _hex(doc['tokenizer_sha'])
    info = doc['splits'][split]
    for name in info['sources']:
        _source(name, spec.stage, doc['recipe'])
    require(len(info['sources']) == len(info['by_source'])
            and set(info['sources']) == set(info['by_source']), 'source mismatch')
    for key in ('targets', 'rows', 'text_bytes'):
        require(type(info[key]) is int and info[key] > 0 and
                sum(s[key] for s in info['by_source'].values()) == info[key], 'invalid census')
    result=Split(root, split, spec, info)
    try:
        result.verify_index(info)
    except BaseException:
        result.close()
        raise
    return result
