"""Pure synthetic unit cases. No corpus, training or tokenizer imports."""
from hashlib import sha256
import unittest
import refs

FILE = "02_storage/base/A-x.parquet"
A = dict(file=FILE, pos=0, sha=sha256("ў".encode()).hexdigest(), mask=1, upstream="giprosvyaz")
B = dict(A, pos=1, sha="f"*64)
RU = dict(A, file=refs.ARCHIVE, mask=4, upstream="ru_rb", sha="a"*64)
DA = dict(sha=A["sha"], refs_sha=refs.PIN, split="train", clear=True, component="2"*64)
DB = dict(DA, sha=B["sha"])


def check(index, decisions):
    refs.audit(refs.permitted(index, iter(decisions)), {FILE: ("", 2)}, {1: 2, 4: 1})


class Admission(unittest.TestCase):
    def test_allowed(self):
        check([A, B, RU], [DA, DB])
        self.assertEqual(refs.masks("both"), (3,))
        self.assertEqual(refs.masks("union"), (1, 2, 3))
        self.assertFalse(refs.accepted(RU))
        self.assertEqual(refs.check_text(A, dict(text="ў", sha=A["sha"], source="wiki"),
                                         {"wiki"}), "ў")

    def test_rename_archive(self):
        for recipe in ("all_groups", "ru_rb", "union ", "Union", 4, None):
            with self.assertRaises(ValueError):
                refs.masks(recipe)
        for override in (dict(mask=5), dict(mask=True), dict(mask=4), dict(file=refs.ARCHIVE),
                         dict(upstream="ru_rb"), dict(upstream="vadim"), dict(pos=-1),
                         dict(file="02_storage/base/../../ru21.parquet")):
            with self.assertRaises(ValueError):
                refs.accepted({**A, **override})
        with self.assertRaises(ValueError):
            refs.check_text(A, dict(text="ў", sha=A["sha"], source="ru_rb/x"), {"ru_rb/x"})

    def test_duplicate_address_and_sha(self):
        for bad in (dict(B, sha=A["sha"]), dict(B, pos=0), dict(B, pos=4)):
            with self.assertRaises(ValueError):
                check([A, bad, RU], [DA, dict(DB, sha=bad["sha"])])
        with self.assertRaises(ValueError):
            refs.check_text(A, dict(text="у", sha=A["sha"], source="wiki"), {"wiki"})

    def test_protected_and_changed_snapshot(self):
        for bad in (dict(DB, split="validation"), dict(DB, split="blocked", clear=False),
                    dict(DB, clear=False), dict(DB, refs_sha="0"*64), dict(DB, split="holdout")):
            with self.assertRaises(ValueError):
                check([A, B, RU], [DA, bad])
        for decisions in ([DA], [DB, DA], [DA, DB, DA]):
            with self.assertRaises(ValueError):
                check([A, B, RU], decisions)
