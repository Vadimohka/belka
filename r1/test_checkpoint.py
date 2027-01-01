"""Future synthetic CPU checks. No external files or corpora."""
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import checkpoint as ck


class Commits(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.lock = Path(tmp.name), 'a'*64
        self.model = torch.nn.Linear(2, 1)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.state = dict(step=1, consumed=17, epoch=0, cursor=dict(index=3,offset=8,carry=12))
        self.args = (self.root,self.lock,self.model,self.opt)

    def test_exact_restore(self):
        weight = self.model.weight
        self.opt.state[weight] = dict(step=torch.tensor(1.0), exp_avg=torch.ones_like(weight),
                                      exp_avg_sq=torch.full_like(weight, 3.0))
        initial = weight.detach().clone()
        ck.save(*self.args, self.state)
        def draws():
            return (random.random(), np.random.random(), torch.rand(3).tolist())
        expected = draws()
        self.opt.state.clear()
        self.opt.param_groups[0]['lr'] = 1.
        with torch.no_grad():
            weight.fill_(11)
        self.assertEqual(ck.restore(*self.args), self.state)
        self.assertEqual(draws(), expected)
        self.assertTrue(torch.equal(initial,weight))
        self.assertTrue(torch.equal(self.opt.state[weight]['exp_avg_sq'],torch.full_like(weight,3.)))
        self.assertEqual(self.opt.param_groups[0]['lr'],1e-4)

    def test_retention_and_parent(self):
        refs = []
        for i in range(1,6):
            with torch.no_grad():
                self.model.weight.fill_(i)
            refs.append(ck.save(*self.args, dict(step=i), best=(i==1)))
        self.assertEqual({p.name for p in self.root.iterdir()}, {'HEAD.json',refs[0],*refs[-2:]})
        self.assertEqual(ck.load_best(self.root,self.lock,self.model),refs[0])
        self.assertEqual(self.model.weight[0,0].item(),1)
        self.assertEqual(ck.restore(*self.args),dict(step=5))
        self.assertEqual(self.model.weight[0,0].item(),5)
        with self.assertRaises(ValueError):
            ck.save(*self.args, dict(step=5))

    def test_lock_and_corruption_before_load(self):
        ref = ck.save(*self.args, self.state)
        with patch.object(ck,'_load',side_effect=AssertionError):
            with self.assertRaises(ValueError):
                ck.restore(self.root,'f'*64,self.model,self.opt)
            with self.assertRaises(ValueError):
                ck.load_best(self.root,self.lock,self.model)
            reverse = torch.optim.AdamW(list(self.model.parameters())[::-1])
            with self.assertRaises(ValueError):
                ck.restore(self.root,self.lock,self.model,reverse)
            (self.root/ref/'training.pt').write_bytes(b'incomplete')
            with self.assertRaises(ValueError):
                ck.restore(*self.args)

    def test_interrupted_head(self):
        ref = ck.save(*self.args, self.state, best=True)
        with patch.object(ck.os,'replace',side_effect=OSError):
            with self.assertRaises(OSError):
                ck.save(*self.args,dict(step=2),best=True)
        self.assertEqual(ck.restore(*self.args),self.state)
        self.assertEqual(json.loads((self.root/'HEAD.json').read_text())['best'],ref)
        with self.assertRaises(ValueError):
            ck.save(*self.args,dict(step=3))

    def test_reserve_and_invalid_state(self):
        with patch.object(ck.shutil,'disk_usage') as usage:
            usage.return_value.free = 0
            with self.assertRaises(OSError):
                ck.save(*self.args, self.state)
        for state in [dict(step=True), dict(step=-1), dict(step=1,metric=float('nan'))]:
            with self.assertRaises(ValueError):
                ck.save(*self.args,state)
        self.assertFalse(list(self.root.iterdir()))
