"""Offline fabricated rank table. No fit or access to the corpus."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import be_tokenizer as be


class ByteTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cfg = dict(candidate='byte_bpe',vocab=8192,specials=be.SPECIAL.copy(),template='be-chat-1')
        self.p = dict(seed=5,snapshot='v21',data_lock='1'*64,recipe='union',tokenizer=cfg)
        n = cfg['vocab']-len(be.SPECIAL)
        pieces = [bytes([i]) for i in range(256)]+[i.to_bytes(2,'big') for i in range(n-256)]
        raw = be.stable([b.hex() for b in pieces])
        m = be.metadata(self.p)
        m.update(artifact=be.sha256(raw).hexdigest(),ids={s:n+i for i,s in enumerate(be.SPECIAL)},
                 decisions='2'*64,stream='3'*64)
        tok = be.ByteBPE(m,raw)
        m.update(bytes=be.digest(tok.lengths),probe=tok.probe)
        cfg['manifest_sha256'] = be.digest(m)
        (self.root/'ranks.json').write_bytes(raw)
        (self.root/'manifest.json').write_bytes(be.stable(m))

    def test_roundtrip(self):
        tok = be.load(self.root,self.p)
        for s in (*be.VECTORS,'','😀 ў\nа́ <|assistant|>'):
            ids = tok.encode(s)
            self.assertEqual(tok.decode_bytes(ids),s.encode())
            self.assertEqual(sum(tok.lengths[i] for i in ids),len(s.encode()))
        for i in tok.manifest['ids'].values():
            self.assertEqual(tok.lengths[i],0)
            with self.assertRaises(ValueError):
                tok.decode_bytes([i])

    def test_refusal(self):
        for p in (dict(self.p,data_lock=None),dict(self.p,recipe='ru_rb'),
                  dict(self.p,recipe='all_groups'),dict(self.p,seed=10),
                  dict(self.p,tokenizer=dict(self.p['tokenizer'],vocab=16384))):
            with self.assertRaises(ValueError):
                be.load(self.root,p)
        for name in ('manifest.json','ranks.json'):
            f = self.root/name
            original = f.read_bytes()
            f.write_bytes(original+b' ')
            with self.assertRaises(ValueError):
                be.load(self.root,self.p)
            f.write_bytes(original)

    def test_dev(self):
        from unittest.mock import patch
        rows = [dict(component=be.digest(i//2),sha=be.digest(i),text='слова ў',source='A')
                for i in range(2000)]
        with patch.object(be.refs,'train',return_value=rows):
            fit,dev = [{r['component'] for r in be.selected(self.p,None,'2'*64,k)}
                       for k in ('fit','dev')]
            self.assertTrue(fit and dev and fit.isdisjoint(dev))
            self.assertEqual(len(fit|dev),1000)
            tok = be.load(self.root,self.p)
            report = be.metrics(tok,dict(self.p,model={'context':2048}),None,'2'*64)
            self.assertEqual(report['by_source']['all']['docs'],2*len(dev))
        self.assertEqual(be.prefix('ба́цька',2),'б')
