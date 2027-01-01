"""Private, local POSIX storage. Caller holds the run lock and owns the stage lock."""
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import stat
import tempfile

import numpy as np
import torch

_FILES = ('model.pt', 'training.pt', 'state.json')
_RESERVE = 2 << 30


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(s):
    _check(isinstance(s, str) and re.fullmatch('[a-f0-9]{64}', s), 'invalid SHA')
    return s


def _encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(obj):
    return hashlib.sha256(_encode(obj)).hexdigest()


def _dir(path):
    _check(path.resolve(strict=True) == path.absolute() and path.is_dir(), 'unsafe directory')
    return path


def _regular(path):
    s = path.lstat()
    _check(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, 'unsafe checkpoint file')
    return s.st_size


def _identity(path):
    size = _regular(path)
    with path.open('rb') as f:
        h = hashlib.file_digest(f, 'sha256')
    return [size, h.hexdigest()]


def _read(path):
    _check(_regular(path) < 16 << 20, 'metadata too large')
    raw = path.read_bytes()
    obj = json.loads(raw)
    _check(_encode(obj) == raw, 'noncanonical metadata')
    return obj


def _sync(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, obj):
    with path.open('xb') as f:
        if path.suffix == '.pt':
            torch.save(obj, f)
        else:
            f.write(_encode(obj))
        f.flush()
        os.fsync(f.fileno())


def _head(root, lock):
    obj = _read(_dir(root) / 'HEAD.json')
    sha = obj.pop('sha256')
    _check(sha == _digest(obj) and set(obj) == {'lock','latest','previous','best'}
           and obj['lock'] == _sha(lock), 'head identity mismatch')
    _sha(obj['latest'])
    for k in ('previous', 'best'):
        if obj[k] is not None:
            _sha(obj[k])
    return obj


def _verify(root, lock, ref):
    folder = _dir(root / _sha(ref))
    _check({p.name for p in folder.iterdir()} == {*_FILES, 'commit.json'}, 'file set')
    meta = _read(folder / 'commit.json')
    _check(_digest(meta) == ref and meta['schema'] == 'belka-checkpoint-v1'
           and meta['lock'] == _sha(lock) and set(meta['files']) == set(_FILES), 'commit identity')
    for name in _FILES:
        _check(_identity(folder / name) == meta['files'][name], 'file mismatch: ' + name)
    state = _read(folder / 'state.json')
    _check(type(state['step']) is int and state['step'] == meta['step'] >= 0, 'step mismatch')
    return folder, meta, state


def _layout(model, optimizer):
    by_id = {id(p): name for name,p in model.named_parameters()}
    groups = [[by_id[id(p)] for p in g['params']] for g in optimizer.param_groups]
    flat = [name for group in groups for name in group]
    _check(len(flat) == len(by_id) and set(flat) == set(by_id.values()), 'optimizer ownership')
    kind = type(optimizer)
    return dict(optimizer=kind.__module__+'.'+kind.__qualname__, groups=groups)


def _shape(model):
    unique = {id(p): name for name,p in model.named_parameters()}
    return dict(tensors={k:[list(v.shape),str(v.dtype)] for k,v in model.state_dict().items()},
                ties={name:unique[id(p)] for name,p in model.named_parameters(remove_duplicate=False)})


def _cuda(model):
    devices = {p.device for p in model.parameters()}
    _check(len(devices) == 1, 'single device required')
    dev = devices.pop()
    if dev.type == 'cuda':
        _check(torch.cuda.device_count() == 1 and dev.index == 0, 'one visible CUDA device required')
        return True
    _check(dev.type == 'cpu', 'unsupported device')
    return False


def _rng(model):
    key, keys, pos, cached, value = np.random.get_state()
    return dict(python=random.getstate(), numpy=(key,keys.tolist(),pos,cached,value),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if _cuda(model) else [])


def _refs(head):
    return {head[k] for k in ('latest','previous','best') if head[k] is not None}


def save(root, lock, model, optimizer, state, best=False):
    """Call once per increasing step, after zero_grad. Return committed SHA."""
    root = Path(root)
    _sha(lock)
    _check(type(state) is dict and type(state.get('step')) is int and state['step'] >= 0
           and type(best) is bool, 'invalid progress')
    encoded = _encode(state)
    _check(len(encoded) < 16 << 20 and json.loads(encoded) == state, 'non-JSON state')
    _check(all(p.grad is None for p in model.parameters()), 'pending gradients')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    names = {p.name for p in _dir(root).iterdir()}
    head = dict(lock=lock, latest=None, previous=None, best=None)
    shape, layout = _shape(model), _layout(model, optimizer)
    if names:
        head = _head(root, lock)
        _check(names == _refs(head) | {'HEAD.json'}, 'unmanaged files: inspect before writing')
        for ref in _refs(head):
            _, meta, _ = _verify(root, lock, ref)
            _check(meta['step'] < state['step'] and meta['model'] == shape
                   and meta['layout'] == layout, 'stale step or incompatible model')
    # FP32 weights + two AdamW moments, 20% margin, archive overhead and free floor.
    nbytes = sum(t.numel()*t.element_size() for t in model.state_dict().values())
    slot = (18*nbytes + 4)//5 + (64 << 20)
    if shutil.disk_usage(root).free < _RESERVE + slot:
        raise OSError('checkpoint disk reserve')
    stage = Path(tempfile.mkdtemp(dir=root, prefix='.pending-'))
    _write(stage/'model.pt', model.state_dict())
    _write(stage/'training.pt', dict(optimizer=optimizer.state_dict(), rng=_rng(model)))
    _write(stage/'state.json', state)
    files = {name:_identity(stage/name) for name in _FILES}
    if sum(info[0] for info in files.values()) > slot or shutil.disk_usage(root).free < _RESERVE:
        raise OSError('checkpoint storage limit')
    meta = dict(schema='belka-checkpoint-v1', lock=lock, step=state['step'], model=shape,
                layout=layout, files=files)
    _write(stage/'commit.json', meta)
    _sync(stage)
    ref = _digest(meta)
    _check(not os.path.lexists(root/ref), 'duplicate generation')
    stage.rename(root/ref)
    _sync(root)
    _verify(root, lock, ref)
    new = dict(lock=lock, latest=ref, previous=head['latest'], best=ref if best else head['best'])
    pending = root/'.HEAD.tmp'
    _write(pending, dict(new, sha256=_digest(new)))
    os.replace(pending, root/'HEAD.json')
    _sync(root)
    # Only a previously committed generation which just left the retention set.
    for retired in _refs(head) - _refs(new):
        for name in (*_FILES, 'commit.json'):
            (root/retired/name).unlink()
        (root/retired).rmdir()
    _sync(root)
    return ref


def _load(folder, name):
    return torch.load(folder/name, map_location='cpu', weights_only=True)


def restore(root, lock, model, optimizer):
    """Resume latest only. On any failure discard the entire in-memory run."""
    root = Path(root)
    folder, meta, state = _verify(root, lock, _head(root, lock)['latest'])
    _check(meta['model'] == _shape(model) and meta['layout'] == _layout(model, optimizer),
           'resume layout mismatch')
    bundle = _load(folder, 'training.pt')
    rng = bundle['rng']
    _check(len(rng['cuda']) == int(_cuda(model)), 'device mismatch')
    model.load_state_dict(_load(folder, 'model.pt'), strict=True)
    optimizer.load_state_dict(bundle['optimizer'])
    optimizer.zero_grad(set_to_none=True)
    key, keys, pos, cached, value = rng['numpy']
    np.random.set_state((key, np.asarray(keys,dtype=np.uint32), pos, cached, value))
    random.setstate(rng['python'])
    torch.set_rng_state(rng['cpu'])
    if rng['cuda']:
        torch.cuda.set_rng_state_all(rng['cuda'])
    return state


def load_best(root, lock, model):
    """Transfer weights only. Caller compares returned SHA to the frozen parent pin."""
    root = Path(root)
    best = _head(root, lock)['best']
    _check(best is not None, 'no validated parent')
    folder, meta, _ = _verify(root, lock, best)
    _check(meta['model'] == _shape(model), 'parent layout mismatch')
    model.load_state_dict(_load(folder, 'model.pt'), strict=True)
    return best
