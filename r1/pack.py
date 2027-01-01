"""Finite pass over an immutable, independently admitted token index. No I/O."""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import re

IGNORE = -100


@dataclass(frozen=True)
class Spec:
    lock: str  # SHA256 of full run contract including ordering, split and epoch
    context: int
    capacity: int  # max input positions in flat microbatch
    vocab: int
    bos: int
    eos: int
    pad: int
    assistant: int
    stage: str
    other_specials: tuple = ()

    def __post_init__(self):
        if not re.fullmatch('[a-f0-9]{64}', self.lock) or self.stage not in ('base', 'sft'):
            raise ValueError('invalid lock/stage')
        if any(type(n) is not int for n in (self.context, self.capacity, self.vocab)):
            raise ValueError('invalid dimensions')
        if not 1 <= self.context <= self.capacity < 2**31:
            raise ValueError('invalid capacity')
        specials = (self.bos, self.eos, self.pad, self.assistant) + self.other_specials
        if any(type(i) is not int or not 0 <= i < self.vocab for i in specials):
            raise ValueError('bad special')
        if len(set(specials)) != len(specials):
            raise ValueError('aliased special')


@dataclass(frozen=True)
class Record:
    tokens: tuple  # immutable, unshifted, BOS ... EOS
    answer: int | None = None  # index of first answer token, final response only


def validate(record, spec):
    t, a = record.tokens, record.answer
    if not isinstance(t, tuple) or len(t) < 3 or t[0] != spec.bos or t[-1] != spec.eos:
        raise ValueError('invalid boundaries')
    if any(type(i) is not int or not 0 <= i < spec.vocab for i in t):
        raise ValueError('invalid token')
    if any(i in (spec.bos, spec.eos, spec.pad) for i in t[1:-1]):
        raise ValueError('embedded boundary')
    controls = {spec.assistant, *spec.other_specials}
    if spec.stage == 'base':
        if a is not None or any(i in controls for i in t):
            raise ValueError('invalid base record')
    elif (len(t)-1 > spec.context or type(a) is not int or not 2 <= a < len(t)-1
          or t[a-1] != spec.assistant or any(i in controls for i in t[a:-1])):
        raise ValueError('invalid or oversized SFT record')
    else:
        if len(spec.other_specials)!=3:
            raise ValueError('expected system, user and EOT')
        system,user,eot=spec.other_specials
        pos=1
        role=system if t[pos]==system else user
        while pos<a-1:
            if t[pos]!=role:
                raise ValueError('unexpected dialogue role')
            pos+=1
            start=pos
            while pos<a-1 and t[pos] not in controls:
                pos+=1
            if pos==start or pos>=a-1 or t[pos]!=eot:
                raise ValueError('empty or unterminated turn')
            pos+=1
            role=spec.assistant if role==user else user
        if pos!=a-1 or role!=spec.assistant:
            raise ValueError('missing final user question')


class Packs:
    """rows is an indexed, finite sequence. Persist state BEFORE pending prefetch."""
    def __init__(self, rows, spec, state=None):
        self.rows, self.spec = rows, spec
        if not len(rows):
            raise ValueError('empty view')
        self.identity = sha256(json.dumps(
            ['pack-v1', asdict(spec), len(rows)], sort_keys=True).encode()).hexdigest()
        self.index = self.offset = 0
        self.carry = None
        self.current = None
        if state is not None:
            if type(state) is not dict or set(state) != set(self.state_dict()) or state['identity'] != self.identity:
                raise ValueError('incompatible state')
            i, o, c = state['index'], state['offset'], state['carry']
            if type(i) is not int or type(o) is not int or not 0 <= i <= len(rows) or o < 0:
                raise ValueError('invalid cursor')
            if o:
                if i == len(rows) or spec.stage != 'base' or o % spec.context or type(c) is not int:
                    raise ValueError('invalid continuation')
                self.current = rows[i]
                validate(self.current, spec)
                if o >= len(self.current.tokens)-1 or self.current.tokens[o] != c:
                    raise ValueError('invalid carry')
            elif c is not None:
                raise ValueError('unexpected carry')
            self.index, self.offset, self.carry = i, o, c

    def state_dict(self):
        return dict(identity=self.identity, index=self.index, offset=self.offset, carry=self.carry)

    def __iter__(self):
        return self

    def __next__(self):
        x, y, pos, cu = [], [], [], [0]
        while self.index < len(self.rows) and len(x) < self.spec.capacity:
            if self.current is None:
                record = self.rows[self.index]
                validate(record, self.spec)
                self.current = record
            t, a = self.current.tokens, self.current.answer
            start = self.offset
            stop = min(start + self.spec.context, len(t) - 1)
            if len(x) + stop - start > self.spec.capacity:
                break  # do not fragment a sequence merely to fill the batch
            x.extend(t[start:stop])
            y.extend(t[j] if a is None or j >= a else IGNORE for j in range(start+1, stop+1))
            pos.extend(range(stop-start))
            cu.append(len(x))
            if stop == len(t)-1:
                self.index += 1
                self.offset, self.carry, self.current = 0, None, None
            else:
                self.offset, self.carry = stop, t[stop]
        if not x:
            raise StopIteration
        return dict(x=x, y=y, positions=pos, cu_seqlens=cu,
                    targets=sum(i != IGNORE for i in y))
