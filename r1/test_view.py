"""Synthetic tests. No model, no real refs, no tokenizer."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pack
import refs
import view

BASE = pack.Spec('a'*64, 8, 8, 256, 1, 2, 0, 3, 'base')
TRAIN = pack.Record((1, 42, 43, 2)), 'wiki', 'b'*64, 4, 'c'*64
VAL = pack.Record((1, 44, 2)), 'wiki', 'd'*64, 2, 'e'*64
KW = dict(data_sha='5'*64, tokenizer_sha='6'*64, recipe='union')


class ViewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'generation'

    def test_roundtrip(self):
        pin = view.write_view(self.root, BASE, [TRAIN], [VAL], **KW)
        rows = view.open_split(self.root, 'train', replace(BASE, lock='9'*64), pin)
        self.addCleanup(rows.close)
        self.assertEqual((len(rows), rows.targets, rows.text_bytes), (1, 3, 4))
        self.assertEqual((rows[0], rows.sources[0], rows.components[-1]), TRAIN[:3])
        self.assertEqual(next(pack.Packs(rows, BASE))['y'], [42, 43, 2])
        with self.assertRaises(ValueError):
            view.write_view(self.root, BASE, [TRAIN], [VAL], **KW)

    def test_sft(self):
        spec = replace(BASE, stage='sft', other_specials=(10,11,12))
        a = (pack.Record((1, 11, 20, 12, 3, 21, 22, 2), 5), 'G', *TRAIN[2:])
        b = (pack.Record((1, 11, 20, 12, 3, 23, 2), 5), 'Q', *VAL[2:])
        pin = view.write_view(self.root, spec, [a], [b], **KW)
        rows = view.open_split(self.root, 'validation', spec, pin)
        self.addCleanup(rows.close)
        self.assertEqual((rows.targets, rows.text_bytes), (2, 2))
        self.assertEqual(next(pack.Packs(rows, spec))['y'], [-100]*4+[23, 2])

    def test_tampering(self):
        pin = view.write_view(self.root, BASE, [TRAIN], [VAL], **KW)
        for split, spec, sha in [('test', BASE, pin), ('train', BASE, '0'*64),
                                 ('train', replace(BASE, vocab=128), pin)]:
            with self.assertRaises(ValueError):
                view.open_split(self.root, split, spec, sha)
        for suffix in ('ids', 'idx'):
            file = self.root / ('train.'+suffix)
            old = file.read_bytes()
            file.write_bytes(bytes([old[0]^1])+old[1:])
            with self.assertRaises(ValueError):
                view.open_split(self.root, 'train', BASE, pin)
            file.write_bytes(old)

    def test_reject(self):
        with self.assertRaises(ValueError):
            refs.validation(None, '1'*64, validation_sha='2'*64)
        for bad in [(*VAL[:2], TRAIN[2], *VAL[3:]), (*VAL[:4], TRAIN[4]),
                    (VAL[0], 'ru_rb/wiki', *VAL[2:]), (pack.Record((1, 999, 2)), *VAL[1:])]:
            with self.assertRaises(ValueError):
                view.write_view(self.root, BASE, [TRAIN], [bad], **KW)
            self.assertFalse(self.root.exists())
        with self.assertRaises(ValueError):
            view.write_view(self.root, BASE, [TRAIN], [VAL], **dict(KW, recipe='all_groups'))
