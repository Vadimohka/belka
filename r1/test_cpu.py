"""Synthetic CPU controls, no fitting, model execution or tokenization."""
import hashlib, json, os, time, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import torch
import pyarrow.parquet as pq
import pyarrow as pa
import plan, refs, contract, view, train, checkpoint, pack
from evaluate import totals, Subset
from test_guards import A,V,B,KW


class CPU(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.dest=self.root/'views'

    def test_metric_known_sums(self):
        y=torch.tensor([4,1,-100,5,4])
        loss=torch.tensor([2.,3.,1000.,4.,5.])
        sizes=torch.tensor([0,0,0,0,2,3])
        self.assertEqual(totals(loss,y,sizes,1).tolist(),[11,7,3,1,3])
        for bad in (-1,6,0,2,3):
            with self.assertRaises(ValueError):
                totals(loss[:1],torch.tensor([bad]),sizes,1)
        for bad in (float('nan'),float('inf'),-2.):
            with self.assertRaises(ValueError):
                totals(torch.tensor([bad]),y[:1],sizes,1)

    def test_stability(self):
        state=dict(losses=[],spikes=0,clipped=[])
        for _ in range(199):
            train.stability(state,dict(nll=2.,norm=1.1),True,1.)
        with self.assertRaises(ValueError):
            train.stability(state,dict(nll=2.,norm=1.1),True,1.)
        state=dict(losses=[2.]*100,spikes=0,clipped=[])
        for _ in range(2):
            train.stability(state,dict(nll=4.1,norm=0.),False,1.)
        with self.assertRaises(ValueError):
            train.stability(state,dict(nll=4.1,norm=0.),False,1.)

    def test_resume_every_batch(self):
        inputs=[(pack.Record((0,*(7,)*(i+1),1)),'wiki',contract.digest(i),i+1,contract.digest(str(i)))
                for i in range(95)]
        pin=view.write_view(self.dest,B,inputs,[V],**KW)
        rows=view.open_split(self.dest,'train',B,pin)
        self.addCleanup(rows.close)
        for e in range(2):
            stream=pack.Packs(Subset(rows,train.order(rows,42,e)),B)
            n=e*rows.targets
            for batch in stream:
                n+=batch['targets']
                if stream.index<len(rows):
                    state=dict(cursor=stream.state_dict(),consumed=n,epoch=e)
                    train.verify_resume_cursor(rows,B,42,state)
                    with self.assertRaises(ValueError):
                        train.verify_resume_cursor(rows,B,42,state|dict(consumed=n+1))
            self.assertEqual(n,(e+1)*rows.targets)
            train.verify_resume_cursor(rows,B,42,dict(cursor=None,consumed=n,epoch=e+1))

    def test_commit_zero(self):
        m=torch.nn.Linear(1,1)
        o=torch.optim.AdamW(m.parameters())
        state=dict(step=0,cursor=None,epoch=0,consumed=0)
        args=(self.root/'ck','8'*64,m,o)
        checkpoint.save(*args,state)
        self.assertEqual(checkpoint.restore(*args),state)
        with self.assertRaises(ValueError):
            checkpoint.load_best(*args[:3])
        checkpoint.save(*args,dict(step=1),best=True)
        self.assertEqual(checkpoint.restore(*args),dict(step=1))

    def test_double_writer(self):
        with train.exclusive(self.root):
            with self.assertRaises(BlockingIOError):
                with train.exclusive(self.root):
                    self.fail('unexpected second writer')

    def test_requests(self):
        tickets=self.root/'tickets'
        tickets.mkdir(mode=0o700)
        work=self.root/'work'
        path=work/'fixture'
        path.mkdir(parents=True)
        data=dict(recipe='union',refs=refs.PIN,excluded=['ru_rb','derived_ru_rb','quarantine','control'],
                  decisions='1'*64,rights='2'*64,families='3'*64,controls='4'*64,overlaps=0)
        profile=plan.read(Path('profile.json'))|dict(data_lock=contract.digest(data))
        r=dict(profile=profile,data=data,action='measure',name='fixture',runtime='5'*64)
        key=contract.digest(r)
        (path/'request.json').write_text(json.dumps(r))
        ticket=tickets/key
        permit=dict(action='measure',sha=key,expires=time.time()+300,owner_confirmed=True)
        old=os.umask(0o077)
        self.addCleanup(os.umask,old)
        with patch.multiple(plan,WORK=work,APPROVALS=tickets),patch.object(plan,'runtime',return_value='5'*64):
            for bad in (dict(expires=0),dict(expires=float('inf')),dict(owner_confirmed=False),dict(action='base')):
                ticket.write_text(json.dumps(permit|bad))
                with self.assertRaises(ValueError):
                    plan.authorize('fixture','measure')
            ticket.write_text(json.dumps(permit))
            with self.assertRaises(ValueError):
                plan.authorize('fixture','base')
            self.assertEqual(plan.authorize('fixture','measure'),r)
            ticket.write_text(json.dumps(permit))
            with self.assertRaises(ValueError):
                plan.authorize('fixture','measure')

    def test_synthetic_carrier(self):
        root=self.root
        name='02_storage/base/a.parquet'
        path=root/name
        path.parent.mkdir(parents=True)
        (root/'policy_be').mkdir()
        (root/'policy_be/eligible.tsv').write_text('source\tsegments\nwiki\t9\n')
        rows=[]; decisions=[]; payload=[]
        for i,m in enumerate([1,2,3,1,3,2,1,2,3]):
            t='synthetic-'+str(i)
            h=hashlib.sha256(t.encode()).hexdigest()
            rows.append(dict(mask=m,pos=i,sha=h,file=name,upstream='vadim' if m==2 else 'giprosvyaz'))
            payload.append(dict(sha=h,text=t,source='wiki'))
            decisions.append(dict(sha=h,split='validation' if i==4 else 'blocked' if i<2 else 'train',
                                  clear=i>=2,component=contract.digest(i)))
        pq.write_table(pa.Table.from_pylist(payload),path,row_group_size=2)
        pq.write_table(pa.Table.from_pylist(rows),root/'refs')
        pin=plan.sha(root/'refs')
        pq.write_table(pa.Table.from_pylist([d|dict(refs_sha=pin) for d in decisions]),root/'d')
        dsha=plan.sha(root/'d')
        inv={name:(plan.sha(path),9)}
        original=refs.audit
        with (patch.multiple(refs,ROOT=root,ROOTS={path.parent},INDEX='refs',PIN=pin,POLICY={'refs':pin}),
              patch.object(refs,'files',return_value=inv),patch.object(refs.subprocess,'run'),
              patch.object(refs,'audit',side_effect=lambda p,i:original(p,i,{1:3,2:3,3:3}))):
            for recipe,expected in dict(union=[2,3,5,6,7,8],giprosvyaz=[2,3,6,8],
                                        both=[2,8],vadim_only=[5,7],vadim=[2,5,7,8]).items():
                self.assertEqual([x['pos'] for x in refs.train(root/'d',dsha,recipe)],expected)
            self.assertEqual([x['pos'] for x in refs.validation(root/'d',dsha,validation_sha=dsha)],[4])
            with self.assertRaises(ValueError):
                list(refs.train(root/'d','0'*64))
            path.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                list(refs.train(root/'d',dsha))
