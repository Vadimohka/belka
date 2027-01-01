"""Future synthetic CPU-only integration tests. No real data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from decoder import Decoder, groups
from evaluate import evaluate
from pack import Record, Spec, Packs
from update import update
from train import select, order
from scale import check_shape
import checkpoint


class Rows(list):
    sources=('A','B','B')
    targets=9
    text_bytes=6


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.p=json.loads(Path(__file__).with_name('profile.json').read_text())
        self.rows=Rows([Record((0,5,6,7,1)),Record((0,8,1)),Record((0,9,10,1))])
        self.spec=Spec('f'*64,4,4,32,0,1,2,3,'base')
        self.p['model'].update(layers=1,width=64,heads=1,kv_heads=1,ffn=128)
        self.p['tokenizer']['vocab']=32
        self.stage=self.p['base']|dict(batch_targets=5,micro_positions=4)

    def fresh(self):
        m=Decoder(self.p)
        return m,torch.optim.AdamW(groups(m,.1),lr=.0004,foreach=False)

    def test_tail_restart(self):
        m,o=self.fresh()
        stream=Packs(self.rows,self.spec)
        cpu=torch.device('cpu')
        first=update(m,o,stream,self.stage,0,9,cpu)
        self.assertEqual(first['targets'],6)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'states'
            checkpoint.save(root,'b'*64,m,o,dict(step=1,cursor=stream.state_dict()),best=True)
            a=update(m,o,stream,self.stage,6,9,cpu)
            n,q=self.fresh()
            state=checkpoint.restore(root,'b'*64,n,q)
            resumed=Packs(self.rows,self.spec,state['cursor'])
            b=update(n,q,resumed,self.stage,6,9,cpu)
            self.assertEqual(a,b)
            self.assertEqual(b['targets'],3)
            for x,y in zip(m.parameters(),n.parameters(),strict=True):
                self.assertTrue(torch.equal(x,y))
            dev=evaluate(n,self.rows,self.spec,[0]*4+[1]*28,cpu)
            self.assertEqual(dev['bytes'],6)
            self.assertEqual(dev['targets'],9)

    def test_selection(self):
        s=dict(step=1,best=None,anchor=None,patience=0)
        self.assertTrue(select(s,dict(macro=1,bpb=1),'base'))
        s['step']=2
        self.assertFalse(select(s,dict(macro=1,bpb=1),'base'))
        self.assertEqual(s['patience'],1)
        self.assertEqual(sorted(order(self.rows,10,0)),[0,1,2])

    def test_scale(self):
        p=json.loads(Path(__file__).with_name('profile.json').read_text())
        self.assertEqual(check_shape(p,750000000)['params'],71450240)
        self.assertFalse(check_shape(p,300000000)['comparison'])
