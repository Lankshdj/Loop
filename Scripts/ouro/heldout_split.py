"""Deterministic math data split so identical questions never cross splits."""
import re
import unicodedata
from collections import defaultdict
from hashlib import blake2b, sha256

VAL_SIZE = 512
TEST_SIZE = 1000


def normalize_question(question):
    return " ".join(unicodedata.normalize("NFKC", question).split())


def question_key(question):
    return sha256(normalize_question(question).encode()).hexdigest()


def stable_order(kind, key):
    return blake2b(f"{kind}:{key}".encode(), digest_size=16, person=b"gair-sft-42").digest()


def partition(rows, val_size=VAL_SIZE, test_size=TEST_SIZE):
    """Return question-disjoint splits. Keep all training trajectories for a question."""
    by_question = defaultdict(list)
    for row in rows:
        by_question[row[1]].append(row)
    keys = sorted(by_question, key=lambda k: stable_order("question", k))
    if len(keys) <= val_size + test_size:
        raise ValueError("Insufficient distinct eligible questions")
    buckets = (
        ("validation", keys[:val_size]),
        ("test", keys[val_size:val_size + test_size]),
        ("train", keys[val_size + test_size:]),
    )
    seen = set()
    splits = {}
    for split, selected in buckets:
        if seen.intersection(selected):
            raise ValueError("Train/validation/test question overlap")
        seen.update(selected)
        splits[split] = [
            row
            for k in selected
            for row in sorted(by_question[k], key=lambda r: stable_order("trajectory", str(r[0])))
        ]
    return splits
