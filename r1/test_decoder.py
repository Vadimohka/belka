"""Future CPU only, synthetic tensors. Requires explicit permission."""
import json, unittest, torch
from pathlib import Path
from decoder import Decoder, groups, objective


class DecoderChecks(unittest.TestCase):
    def test_isolation_and_shift(self):
        p=json.loads(Path(__file__).with_name('profile.json').read_text())
        p['model'].update(layers=2,width=64,heads=1,kv_heads=1,ffn=128)
        p['tokenizer']['vocab']=32
        m=Decoder(p)
        x=torch.tensor([1,4,1,7,9])
        z=m(x,[0,2,5])
        z2=m(torch.tensor([2,5,1,7,8]),[0,2,5])
        torch.testing.assert_close(z[2:4],z2[2:4],atol=0,rtol=0)
        torch.testing.assert_close(z[2:],m(x[2:],[0,3]))
        y=torch.tensor([-100,-100,-100,9,3])
        torch.testing.assert_close(objective(z,y),-z.log_softmax(-1)[[3,4],[9,3]].sum())
        params=[v for g in groups(m,.1) for v in g['params']]
        self.assertEqual(len(params),len(set(params)))
        self.assertEqual(sum(v.numel() for v in params),32*64+2*(4*64**2+3*64*128+128)+64)

    def test_exact_cpu_restart(self):
        import copy
        from pack import Packs, Spec, Record
        p=json.loads(Path(__file__).with_name('profile.json').read_text())
        p['model'].update(layers=1,width=64,heads=1,kv_heads=1,ffn=128)
        p['tokenizer']['vocab']=32
        torch.manual_seed(77)
        rows=[Record((0,5,6,7,8,9,10,11,1)),Record((0,9,1))]
        spec=Spec('a'*64,4,4,32,0,1,2,3,'base')
        def new():
            m=Decoder(p)
            return m,torch.optim.AdamW(groups(m,.1),lr=.0004,foreach=False)
        def step(m,o,b):
            o.zero_grad(set_to_none=True)
            z=m(torch.tensor(b['x']),b['cu_seqlens'])
            loss=objective(z,torch.tensor(b['y']))/b['targets']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            o.step()
            return loss.detach()
        m,o=new()
        it=Packs(rows,spec)
        step(m,o,next(it))
        state=copy.deepcopy((m.state_dict(),o.state_dict(),it.state_dict(),torch.get_rng_state()))
        pending=next(it)
        expected=step(m,o,pending)
        draw=torch.rand(4)
        n,q=new()
        n.load_state_dict(state[0])
        q.load_state_dict(state[1])
        replay=Packs(rows,spec,state[2])
        torch.set_rng_state(state[3])
        actual=step(n,q,next(replay))
        self.assertTrue(torch.equal(draw,torch.rand(4)))
        self.assertTrue(torch.equal(actual,expected))
        self.assertEqual(it.state_dict(),replay.state_dict())
        for a,b in zip(m.parameters(),n.parameters(),strict=True):
            self.assertTrue(torch.equal(a,b))
            for k,v in o.state[a].items():
                self.assertTrue(torch.equal(v,q.state[b][k]))
