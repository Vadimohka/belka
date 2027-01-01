"""Synthetic integers only. No tokenizer, model, data or device."""
import unittest
from dataclasses import replace
import json

from pack import Spec, Packs, Record, IGNORE

BASE = Spec('a'*64, 4, 8, 32, 0, 1, 2, 3, 'base', (4,))
SFT = replace(BASE, stage='sft', context=8, other_specials=(15,4,16))
A, B = Record((0,5,6,1)), Record((0,7,1))


class Packing(unittest.TestCase):
    def test_boundaries(self):
        b, = Packs([A,B], BASE)
        self.assertEqual(b, dict(x=[0,5,6,0,7], y=[5,6,1,7,1],
                                 positions=[0,1,2,0,1], cu_seqlens=[0,3,5], targets=5))

    def test_every_pair_once_and_resume(self):
        for size in range(1,26):
            tokens = (0, *range(5,5+size), 1)
            records = [Record(tokens), A, B]
            p = Packs(records, BASE)
            expected = list(p)
            self.assertEqual([(i,j) for b in expected for i,j in zip(b['x'], b['y'], strict=True)],
                             [pair for r in records for pair in zip(r.tokens,r.tokens[1:])])
            p = Packs(records, BASE)
            for k in range(len(expected)+1):
                saved = json.loads(json.dumps(p.state_dict()))
                self.assertEqual(list(Packs(records, BASE, saved)), expected[k:])
                if k < len(expected):
                    next(p)

    def test_corruption(self):
        rows = [Record((0,*range(5,17),1))]
        p = Packs(rows, BASE)
        next(p)
        state = p.state_dict()
        for change in (dict(carry=31), dict(offset=3), dict(index=1), dict(extra=0)):
            with self.assertRaises(ValueError):
                Packs(rows, BASE, state | change)
        for change in (dict(lock='b'*64), dict(vocab=33), dict(context=3)):
            with self.assertRaises(ValueError):
                Packs(rows, replace(BASE, **change), state)

    def test_sft(self):
        r = Record((0,4,8,16,3,9,10,1),5)
        b, = Packs([r], SFT)
        self.assertEqual(b['y'], [IGNORE]*4 + [9,10,1])
        self.assertEqual(b['targets'], 3)
        for bad in (replace(r,answer=3), replace(r,answer=6), replace(r,answer=None),
                    Record((0,4,8,3,9,10,11,12,13,1),4)):
            with self.assertRaises(ValueError):
                next(Packs([bad], SFT))

    def test_reject_controls_and_oov(self):
        for i in (0,1,2,3,4,-1,32,True):
            with self.assertRaises(ValueError):
                next(Packs([Record((0,i,1))], BASE))
