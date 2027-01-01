"""Read-only v21 adapter. No CLI, no default admission, no text export."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

ROOT = Path("/home/ubuntu/BELARUSIAN_CORPUS/releases/v2")
INDEX = "12_releases/v21/refs.parquet"
PIN = "1d5f644d79ac6c5dfa86d351b27b6bf41bbd0311999c6c6a16d946b1b411ceec"
POLICY = {
    INDEX: PIN,
    "corpus_be": "f5a173cef7d764dbd0ea567218a14214059cef3e6aff029b0de201ebeb4fca6f",
    "policy_be/pin": "fcfb91897444dd5c001a3a581584a5863dfe3a80822f9896a695abd2eaffc54c",
    "policy_be/check.py": "10464ebb5e022b31d26a617b07594e09d527099ec3dc384fbfe54f61a7d2f813",
    "policy_be/eligible.tsv": "5c05187ea1b311b2e2371dbcf32e11a690ae3e84248b2e5bc037e788d81a1c69",
    "additions21/reports/control.log": "4953018cda5bf10dc5f08d6e7c7ad6b539b63318d95af00906181a3a75863235",
}
DB = {
    "base": "94e13186590b5609ec590add61df5b0290dd7046afaa84d6708ebcf30b006a91",
    "recovered": "2db39ad83fe1c64c53c93dfaadf238b2f0d85d9f0ada99c330cf310c5b2d2afd",
    "additional21": "f5aec92ae50def01aa15f4577384030391d13ae065c88a97fc7ccf9d157e3d5d",
}
ROOTS = {ROOT.parent / r / "canonical" for r in (
    "r2/ready", "r5/bank", "r6/bank", "r7/release", "r8/inherited", "r8/isolated",
    "r8/release", "r8/rescue", "v1.0/release", "v2/rescue", "v2/additions21")}
GROUPS = {"union": (1, 2, 3), "giprosvyaz": (1, 3), "vadim": (2, 3),
          "vadim_only": (2,), "both": (3,)}
COUNTS = {1: 222202, 2: 2744640, 3: 815, 4: 1435}
ARCHIVE = "additions21/canonical/ru21-clean.parquet"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == expected, "changed asset")


def masks(recipe):
    require(type(recipe) is str and recipe in GROUPS, "unsupported recipe")
    return GROUPS[recipe]


def accepted(row):
    m, g, f = row["mask"], row["upstream"], row["file"]
    require(type(m) is int and m in COUNTS and type(row["pos"]) is int
            and row["pos"] >= 0 and re.fullmatch("[a-f0-9]{64}", row["sha"]), "bad ref")
    if m == 4:
        require(g == "ru_rb" and f == ARCHIVE, "archive metadata mismatch")
        return False  # index metadata only, never resolve this file
    require(g in {1: ("giprosvyaz",), 2: ("vadim", "bnkorpus"),
                  3: ("giprosvyaz", "vadim", "bnkorpus")}[m], "upstream mismatch")
    require(re.fullmatch(r"(02_storage/base|rescue/canonical|additions21/canonical)/[^/]+\.parquet", f)
            and "ru21-" not in f and "ru_rb" not in f, "unexpected carrier")
    return True


def files():
    inventory = {}
    for key, digest in DB.items():
        path = ROOT / "00_registry" / (key + ".db")
        verify(path, digest)
        db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            for name, file_sha, size in db.execute("SELECT file,sha,rows FROM files"):
                require(name not in inventory, "ambiguous carrier")
                inventory[name] = file_sha, size
        finally:
            db.close()
    return inventory


def rows(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, use_threads=False):
        yield from batch.to_pylist()


def permitted(index, decisions):
    """Match one independently certified decision per union item, in index order."""
    for r in index:
        if accepted(r):
            d = next(decisions, None)
            require(d and d["sha"] == r["sha"] and d["refs_sha"] == PIN, "decision mismatch")
            require(d["split"] in ("train", "validation", "blocked")
                    and re.fullmatch("[0-9a-f]{64}", d["component"]), "invalid split")
            require(d["clear"] is True or (d["clear"] is False and d["split"] == "blocked"),
                    "missing provenance or protected family")
            yield r, d
        else:
            yield r, None
    require(next(decisions, None) is None, "extra decisions")


def audit(pairs, inventory, expected=COUNTS):
    seen, component, counts, positions = set(), {}, Counter(), Counter()
    for r, d in pairs:
        key = bytes.fromhex(r["sha"])
        require(key not in seen, "duplicate sha")
        seen.add(key)
        counts[r["mask"]] += 1
        if d is None:
            continue
        group = bytes.fromhex(d["component"])
        require(component.setdefault(group, d["split"]) == d["split"], "cross-split family")
        name = r["file"]
        require(name in inventory and positions[name] == r["pos"], "address discontinuity")
        positions[name] += 1
    require(counts == expected, "wrong snapshot")
    for name, n in positions.items():
        require(n == inventory[name][1], "incomplete carrier")


def check_text(row, segment, sources):
    text = segment["text"]
    require(segment["sha"] == row["sha"] == sha256(text.encode("utf-8")).hexdigest(),
            "text mismatch")
    require(segment["source"] in sources and not segment["source"].startswith("ru_rb"),
            "source mismatch")
    return text


def train(decisions_path, trusted_decisions_sha, recipe="union"):
    return _stream(decisions_path, trusted_decisions_sha, recipe, "train")


def validation(decisions_path, trusted_decisions_sha, recipe="union", *, validation_sha):
    """Only newly admitted internal dev. Caller must obtain separate permission."""
    require(isinstance(validation_sha, str) and re.fullmatch("[a-f0-9]{64}", validation_sha)
            and validation_sha == trusted_decisions_sha, "validation lock mismatch")
    return _stream(decisions_path, trusted_decisions_sha, recipe, "validation")


def _stream(decisions_path, trusted_decisions_sha, recipe, split):
    """Caller must verify owner-approved data lock and freeze inputs before use."""
    require(split in ("train", "validation"), "unknown split")
    allowed = masks(recipe)
    import pyarrow.parquet as pq
    decisions_path = Path(decisions_path)
    for name, digest in POLICY.items():
        verify(ROOT / name, digest)
    # Execute the pinned corpus_be gate only, without invoking the mutable CLI.
    subprocess.run([sys.executable, "-IB", "policy_be/check.py"], cwd=ROOT, check=True)
    verify(decisions_path, trusted_decisions_sha)
    inventory = files()
    with (ROOT / "policy_be/eligible.tsv").open(encoding="utf-8") as f:
        sources = {r["source"] for r in csv.DictReader(f, delimiter="\t")}
    def pairs():
        return permitted(rows(ROOT / INDEX), rows(decisions_path))
    audit(pairs(), inventory)
    verify(decisions_path, trusted_decisions_sha)
    verify(ROOT / INDEX, PIN)
    current = None
    for r, d in pairs():
        if d is None or d["split"] != split or r["mask"] not in allowed:
            continue
        name = r["file"]
        if current != name:
            path = (ROOT / name).resolve(strict=True)
            require(path.parent in ROOTS and "ru21-" not in path.name, "carrier escape")
            verify(path, inventory[name][0])
            carrier = pq.ParquetFile(path)
            require(carrier.metadata.num_rows == inventory[name][1], "carrier length mismatch")
            current, start, end, number = name, 0, 0, 0
        while r["pos"] >= end:
            start = end
            end += carrier.metadata.row_group(number).num_rows
            number += 1
            if end > r["pos"]:
                table = carrier.read_row_group(number - 1, columns=["sha", "source", "text"])
        require(r["pos"] >= start, "unordered address")
        segment = table.slice(r["pos"] - start, 1).to_pylist()[0]
        text = check_text(r, segment, sources)
        yield {**r, "component": d["component"], "source": segment["source"], "text": text}
