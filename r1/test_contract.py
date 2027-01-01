import unittest, json
from pathlib import Path
from contract import bind, digest, dialogue, rate
from pack import Packs

class Contract(unittest.TestCase):
    def setUp(self):
        self.p=p=json.loads(Path(__file__).with_name('profile.json').read_text())
        self.m=m=dict(vocab=16384,ids=dict(zip(p['tokenizer']['specials'],range(7))),
            artifact='c'*64,algorithm='byte_bpe',data='b'*64,fit_split='train',template='be-chat-1')
        p['data_lock']=m['data']
        p['tokenizer']['manifest_sha256']=digest(m)
        self.pins={k:'d'*64 for k in 'runtime model order view bytes backend optimizer schedule parent sft render'.split()}

    def test_exact(self):
        s=bind(self.p,self.m,'sft',0,self.pins)
        r=dialogue(self.m['ids'],[('user',[8])],[9])
        self.assertEqual(next(Packs([r],s))['y'],[-100]*4+[9,1])
        for k in self.pins:
            new=bind(self.p,self.m,'sft',0,self.pins|{k:'e'*64})
            with self.assertRaises(ValueError):
                Packs([r],new,Packs([r],s).state_dict())
        with self.assertRaises(ValueError):
            dialogue(self.m['ids'],[('user',[5])],[9])

    def test_wrong_vocab_and_lock(self):
        for diff in (dict(vocab=16000),dict(vocab=32768),dict(fit_split='validation'),
                     dict(data='f'*64),dict(ids=self.m['ids']|{'pad':0})):
            m=self.m|diff
            self.p['tokenizer']['manifest_sha256']=digest(m)
            with self.assertRaises(ValueError):
                bind(self.p,m,'sft',0,self.pins)
        s=self.p['base']
        self.assertAlmostEqual(rate(s,2,100),s['peak_lr'])
        self.assertAlmostEqual(rate(s,100,100),s['peak_lr']*s['min_frac'])
