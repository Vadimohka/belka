import unittest
from sft_gate import select


class Routing(unittest.TestCase):
    def test_isolation(self):
        a = dict(model='belka', split='train', mask=1, group_name='giprosvyaz',
                 source='Q', id='id1', group_id='g1', pos=0)
        v = dict(a, split='validation', id='id2', group_id='g2', pos=1)
        self.assertEqual(select([a],[v],'union'), [a])
        for recipe in ('all_groups','ru_rb','identity','both','vadim'):
            with self.assertRaises(ValueError):
                select([a],[v],recipe)
        for b in (dict(a,mask=4),dict(a,model='gemma'),dict(a,source='identity'),
                  dict(a,group_id='g2'),dict(a,pos=1),dict(a,id='id2')):
            with self.assertRaises(ValueError):
                select([b],[v],'union')
