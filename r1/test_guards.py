"""No model, tokenizer, training or real data."""
import unittest, tempfile, json, random, math
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import train, view, pack, contract, plan, scale, be_tokenizer as be

IDS=dict(bos=0,eos=1,pad=2,assistant=3,system=4,user=5,eot=6)
S=pack.Spec('a'*64,32,32,64,0,1,2,3,'sft',(4,5,6))
B=replace(S,stage='base')
A=(pack.Record((0,8,7,1)),'wiki','3'*64,2,'4'*64)
V=(pack.Record((0,7,1)),'wiki','5'*64,1,'6'*64)
KW=dict(recipe='union',data_sha='7'*64,tokenizer_sha='8'*64)

class Guards(unittest.TestCase):
    def test_bad_prompt(self):
        for t in [(0,3,7,1),(0,5,6,3,7,1),(0,4,8,6,3,7,1),(0,5,9,3,7,1),
                  (0,5,8,6,5,9,6,3,7,1),(0,5,7,6,3,8,6,3,9,1)]:
            with self.assertRaises(ValueError):
                pack.validate(pack.Record(t,len(t)-2),S)

    def test_multi(self):
        for history in [[('user',[8])],[('system',[8]),('user',[9]),('assistant',[12]),('user',[13])]]:
            r=contract.dialogue(IDS,history,[20,21])
            out=next(pack.Packs([r],S))
            self.assertEqual(out['y'],[-100]*(r.answer-1)+[20,21,1])

    def test_nonfinite_score(self):
        for bad in (float('nan'),float('inf'),-1):
            for k in ('macro','bpb'):
                s=dict(step=1,best=None,anchor=None,patience=0)
                with self.assertRaises(ValueError):
                    train.select(s,dict(macro=1,bpb=1)|{k:bad},'base')
                self.assertIsNone(s['best'])

    def test_directory_alias(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'data'
            h=view.write_view(root,B,[A],[V],**KW)
            alias=root.parent/'link'
            alias.symlink_to(root)
            with self.assertRaises(ValueError):
                view.open_split(alias,'train',B,h).close()

    def test_corrupt_census(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'set'
            view.write_view(root,B,[A],[V],**KW)
            path=root/'view.json'
            m=json.loads(path.read_text())
            x=m['splits']['train']
            x['targets']=x['by_source']['wiki']['targets']=8
            path.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                view.open_split(root,'train',B,plan.sha(path)).close()

    def test_schedule(self):
        cfg=plan.read(Path('profile.json'))['base']
        rates=[contract.rate(cfg,i,1000) for i in range(1,1001)]
        self.assertEqual(rates[:20],sorted(rates[:20]))
        self.assertEqual(rates[19:],sorted(rates[19:],reverse=True))
        self.assertAlmostEqual(rates[-1],cfg['min_frac']*cfg['peak_lr'])

    def test_random_pairs(self):
        rng=random.Random(434)
        for _ in range(500):
            t=rng.randrange(1,50)
            spec=replace(B,context=t,capacity=rng.randrange(t,5*t+1))
            rows=[pack.Record((0,*[rng.randrange(7,64) for _ in range(rng.randrange(1,180))],1))
                  for i in range(rng.randrange(1,9))]
            it=pack.Packs(rows,spec)
            out=[]
            while True:
                try:b=next(it)
                except StopIteration:break
                self.assertLessEqual(len(b['x']),spec.capacity)
                self.assertEqual(b['targets'],len(b['x']))
                out.extend(zip(b['x'],b['y'],strict=True))
                for a,c in zip(b['cu_seqlens'],b['cu_seqlens'][1:]):
                    self.assertLessEqual(c-a,t)
                    self.assertEqual(b['positions'][a:c],list(range(c-a)))
                if rng.randrange(3)==0:
                    it=pack.Packs(rows,spec,it.state_dict())
            self.assertEqual(out,[pair for r in rows for pair in zip(r.tokens,r.tokens[1:])])

    def test_partitions(self):
        rows=[dict(component=contract.digest(i//2)) for i in range(3000)]
        p=dict(seed=1,recipe='union')
        with patch.object(be.refs,'train',return_value=rows):
            fit,dev=[{r['component'] for r in be.selected(p,None,'2'*64,k)} for k in ('fit','dev')]
        self.assertTrue(fit and dev and fit.isdisjoint(dev))
        self.assertEqual(len(fit|dev),1500)

    def test_scales(self):
        for v in (8192,16384,24576,32768):
            rows=list(scale.candidates(750000000,v))
            self.assertEqual(len(rows),7)
            for i,r in enumerate(rows):
                self.assertEqual(r['params']-r['trunk'],r['width']*v)
                self.assertEqual(r['width'],64*r['heads'])
                for delta in (-1,0):
                    q=list(scale.candidates(r['min_unique']+delta,v))[i]
                    self.assertEqual(q['comparison'],delta==0)

    def test_profiles(self):
        for l,d,f in scale.SHAPES:
            p=plan.read(Path('profile.json'))
            p['model'].update(layers=l,width=d,ffn=f,heads=d//64,kv_heads=d//64)
            plan.validate_profile(p)
        for group,key,value in [('base','passes',True),('base','peak_lr',float('nan')),
                                ('base','patience',0),('sft','auto',True),('sft','ignore',-1),
                                ('model','width',384),('model','context',4096),
                                ('optimizer','betas',[.9,1.]),('device','backend','auto')]:
            p=plan.read(Path('profile.json'))
            p[group][key]=value
            with self.assertRaises(ValueError):
                plan.validate_profile(p)

    def test_wrong_vocab_before_read(self):
        p=plan.read(Path('profile.json'))|dict(data_lock='1'*64)
        with tempfile.TemporaryDirectory() as d:
            for v in [16000,8000,32767,16384.0]:
                p['tokenizer']['vocab']=v
                with self.assertRaises(ValueError):
                    be.config(p)

    def test_duplicate_key(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'request'
            for text in ('{"allowed":false,"allowed":true}','{"score":NaN}'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    plan.read(path)

    def test_scoped_tokenizer(self):
        with tempfile.TemporaryDirectory() as d,patch.object(plan,'WORK',Path(d)):
            root=Path(d)/'generation'
            root.mkdir()
            self.assertEqual(plan.tokenizer_location('generation/bpe32768'),root/'bpe32768')
            for n in ('../bpe8192','x/y/bpe16384','/bpe24576','x/../../file','x/bpe1','x/uni8192'):
                with self.assertRaises(ValueError):
                    plan.tokenizer_location(n)
            (root/'bpe16384').symlink_to(root)
            with self.assertRaises(ValueError):
                plan.tokenizer_location('generation/bpe16384')
