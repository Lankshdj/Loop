"""Retokenize the frozen Ouro 801 split for both Qwen tokenizer families."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("prompt_tokens", pa.int32()),
                    ("length", pa.int32()), ("source_row", pa.int32())])
EXPECTED = {"train": 13324, "validation": 656, "test": 1304}
SOURCE_SHA = "7444294592b36e3737009d8c020fb6df30630a5c717a761745d37bae83a51f57"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT.parent / "Data/801")
    base_root = Path(os.environ.get("QWEN_BASE_ROOT", str(ROOT / "LoopRes/checkpoints")))
    p.add_argument("--qwen3", type=Path, default=base_root / "Qwen3-4B-Base")
    p.add_argument("--qwen35", type=Path, default=base_root / "Qwen3.5-2B-Base")
    p.add_argument("--output", type=Path, default=ROOT / "data/801")
    a = p.parse_args()
    parquet = a.assets / "source/train.parquet"
    if digest(parquet) != SOURCE_SHA:
        raise ValueError("801 source parquet checksum mismatch")
    prompt_file = a.assets / "ouro/APPLIED_PROMPT.json"
    if digest(prompt_file) != "0f7e68458281175e54b0c674f66808b7fe0d4bb08c4d01d29720fc16510ec27e":
        raise ValueError("Ouro prompt checksum mismatch")
    prompt = json.loads(prompt_file.read_text())
    # Reuse ALL Ouro-selected IDs (including rows Nanbeige's tokenizer did not fit).
    rows = {}
    questions = {}
    frozen = a.assets / "nb/row_manifest.jsonl"
    if digest(frozen) != "45fc25b24aa6dfb5e0acd45d437c6e7cb95afdb9c19a54acf1c0ff6ba2bce128":
        raise ValueError("Original row manifest checksum mismatch")
    for line in frozen.open():
        row = json.loads(line)
        i, split, key = row["source_row"], row["split"], row["question_hash"]
        if i in rows or questions.setdefault(key, split) != split:
            raise ValueError("Duplicate ID or overlapping questions")
        rows[i] = (split, key)
    if Counter(s for s, _ in rows.values()) != EXPECTED:
        raise ValueError("Unexpected split")
    toks = {s: Tokenizer.from_file(str(path / "tokenizer.json"))
            for s, path in [("qwen3", a.qwen3), ("qwen35", a.qwen35)]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise FileExistsError(a.output)
    pf = pq.ParquetFile(parquet)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        dest = Path(tmp) / "ready"
        kept = Counter()
        seen = set()
        over_limit = []
        with ExitStack() as stack:
            writers = {}
            for family in toks:
                (dest / family).mkdir(parents=True)
                for split in EXPECTED:
                    f = stack.enter_context(pa.OSFile(str(dest/family/(split+".arrow")), "wb"))
                    writers[family,split] = stack.enter_context(pa.ipc.new_file(f, SCHEMA))
            offset = 0
            for g in range(pf.num_row_groups):
                size = pf.metadata.row_group(g).num_rows
                ids = [i for i in range(offset, offset+size) if i in rows]
                if ids:
                    col = pf.read_row_group(g, columns=["messages"]).column(0)
                for start in range(0, len(ids), 24):
                    chunk = ids[start:start+24]
                    prefixes, full = [], []
                    for i in chunk:
                        messages = col[i-offset].as_py()
                        question = messages[0]["content"].strip()
                        qhash = hashlib.sha256(" ".join(unicodedata.normalize("NFKC",question).split()).encode()).hexdigest()
                        if qhash != rows[i][1]:
                            raise ValueError(f"Question mismatch at {i}")
                        reason = messages[1]["reasoning_content"].strip()
                        if reason.startswith("<think>") and reason.endswith("</think>"):
                            reason = reason[7:-8].strip()
                        answer = messages[1]["content"].strip().removesuffix("<|im_end|>").rstrip()
                        if not reason or not answer:
                            raise ValueError(f"Empty target at {i}")
                        prefix = prompt["input_prefix"]+question+prompt["input_suffix"]
                        prefixes.append(prefix)
                        full.append(prefix+f"<think>\n{reason}\n</think>\n{answer}<|im_end|>")
                    encoded = {f:(t.encode_batch(prefixes,add_special_tokens=False),t.encode_batch(full,add_special_tokens=False)) for f,t in toks.items()}
                    batches = {}
                    for n,i in enumerate(chunk):
                        seen.add(i)
                        records = {}
                        for f,(pfx,seq) in encoded.items():
                            tokens, prompt_ids = seq[n].ids, pfx[n].ids
                            if tokens[:len(prompt_ids)] != prompt_ids:
                                raise ValueError(f"Prompt boundary mismatch at {i} ({f})")
                            records[f] = dict(input_ids=tokens,prompt_tokens=len(prompt_ids),length=len(tokens),source_row=i)
                        # Keep the original row; training windows bound each forward to 32K.
                        lengths = {f:r["length"] for f,r in records.items()}
                        if max(lengths.values()) > 32768:
                            over_limit.append(dict(source_row=i,split=rows[i][0],lengths=lengths))
                        split = rows[i][0]
                        kept[split] += 1
                        for f,rec in records.items():
                            batches.setdefault((f,split),[]).append(rec)
                    for key,records in batches.items():
                        writers[key].write_batch(pa.RecordBatch.from_pylist(records,schema=SCHEMA))
                offset += size
        if seen != rows.keys():
            raise ValueError("Incomplete input")
        manifest = dict(original=EXPECTED, kept=dict(kept), over_limit=over_limit,
                        parquet_sha256=SOURCE_SHA, tokenizers={f:digest(p/"tokenizer.json") for f,p in [("qwen3",a.qwen3),("qwen35",a.qwen35)]})
        (dest/"manifest.json").write_text(json.dumps(manifest,indent=2))
        dest.rename(a.output)
        print("Rows retained", kept, "over 32K", len(over_limit))


if __name__ == "__main__":
    main()
