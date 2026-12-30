from collections import Counter, defaultdict
from pathlib import Path
from contextlib import ExitStack
import json
import os
import sys

os.environ.setdefault("RAYON_NUM_THREADS", "8")
os.environ["TOKENIZERS_PARALLELISM"] = "true"
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ouro"))
from prepare_data import data801, weights
HERE = data801 / "nb"
ORIG = data801 / "ouro"
from prepare_16to32 import selected_rows
from prepare_data import answer_text, qhash

LENGTH = 32768
SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("prompt_tokens", pa.int32()), ("length", pa.int32())])

def stats(xs):
    if not xs: return {}
    xs = sorted(xs)
    return dict(min=xs[0], mean=sum(xs)/len(xs), p90=xs[int(.9*(len(xs)-1))], max=xs[-1])

def atom(p, x):
    t = p.with_suffix(".tmp"); t.write_text(json.dumps(x, indent=2, ensure_ascii=False)+"\n"); t.replace(p)

def main():
    HERE.mkdir(parents=True, exist_ok=True)
    marker = HERE/"DATA_COMPLETE.json"
    if marker.exists():
        print(marker.read_text()); return
    chosen = selected_rows()
    audit = json.loads((ORIG/"DATA_PLAN.json").read_text())
    source = data801/"source/train.parquet"
    assert audit["file_size_bytes"] == source.stat().st_size
    prompt = json.loads((ORIG/"APPLIED_PROMPT.json").read_text())
    p0 = prompt["input_prefix"].split("<|im_start|>system\n",1)[1]
    system, user = p0.split("<|im_end|>\n<|im_start|>user\n",1)
    mpath = weights/"Nanbeige4.2-3B-Base/base"
    tok = AutoTokenizer.from_pretrained(mpath, use_fast=False, legacy=True, local_files_only=True)
    assert (tok.bos_token_id,tok.eos_token_id)==(1,2)
    special=tok.all_special_tokens
    def encode(texts):
        ids=tok.sp_model.encode(texts,out_type=int,num_threads=min(8,len(texts)))
        for i,t in enumerate(texts):
            if any(a in t for a in special):
                ids[i]=tok.encode(t,add_special_tokens=False)
        return ids
    if all(x in tok.get_vocab() for x in ["<|im_start|>", "<|im_end|>"]):
        pre, post = prompt["input_prefix"], prompt["input_suffix"]
        rendering = "Original system/user/assistant markers preserved"
    else:
        pre, post = system+"\n\nQuestion: "+user, "\n\nAnswer:\n"
        rendering = "Same system text and user instructions, using plain Nanbeige Question/Answer boundaries"
    sample = [pre+"Find all integers "+post, "<think>\n123 and \\boxed{3}\n</think>\n答案"]
    assert encode(sample)==[tok.encode(s,add_special_tokens=False) for s in sample]
    p = pq.ParquetFile(source)
    lengths = defaultdict(list); kept = defaultdict(list)
    ids = defaultdict(set); seen=set()
    data = HERE
    data.mkdir(exist_ok=True)
    with ExitStack() as stack:
        wo={s:stack.enter_context(pa.ipc.new_file(stack.enter_context(pa.OSFile(str(data/f"{s}.partial"),"wb")),SCHEMA))
            for s in ("train","validation")}
        mf=stack.enter_context((data/"row_manifest.partial").open("w"))
        for g in audit["groups"]:
            offset = g["offset"]
            have = [i for i in g["index"] if offset+i in chosen]
            if not have: continue
            msgs = p.read_row_group(g["row_group"],columns=["messages"]).take(pa.array(have,type=pa.int32())).column(0)
            for k in range(0,len(have),32):
                batch=[]
                for i, m in zip(have[k:k+32],msgs.slice(k,32).to_pylist()):
                    j=offset+i
                    assert j not in seen
                    seen.add(j)
                    row=chosen[j]
                    q=m[0]["content"].strip()
                    assert qhash(q)==row["question_hash"]
                    target=answer_text(m[1]["reasoning_content"],m[1]["content"])
                    assert target
                    target=target.removesuffix("<|im_end|>")
                    batch.append((j,row,pre+q+post,target))
                a=encode([x[2] for x in batch])
                b=encode([x[3] for x in batch])
                out=defaultdict(list)
                for (j,row,_,_), ai,bi in zip(batch,a,b):
                    merged=[tok.bos_token_id]+ai+bi+[tok.eos_token_id]; n=len(merged)
                    split=row["split"]
                    lengths[split].append(n)
                    if n<=LENGTH:
                        kept[split].append(n); ids[split].add(row["question_hash"])
                        if split in wo:
                            out[split].append(dict(input_ids=merged,prompt_tokens=1+len(ai),length=n))
                    mf.write(json.dumps(dict(source_row=j,split=split,question_hash=row["question_hash"],length=n,
                                             prompt_tokens=1+len(ai),fits_32k=n<=LENGTH))+"\n")
                for split, rows in out.items(): wo[split].write_table(pa.Table.from_pylist(rows,schema=SCHEMA))
            print("source_row_group",g["row_group"],"count",len(seen),flush=True)
    assert seen==chosen.keys()
    for s in ("train","validation"):
        (data/f"{s}.partial").replace(data/f"{s}.arrow")
    (data/"row_manifest.partial").replace(data/"row_manifest.jsonl")
    atom(HERE/"PROMPT.json",dict(rendering=rendering, prefix=pre,suffix=post,bos_id=1,eos_id=2,
                                 target="GAIR reasoning in think tags followed by final answer and native EOS"))
    n=len(kept["train"])
    out=dict(original=str(ORIG/"DATA_COMPLETE.json"),prompt_rendering=rendering,
             split_seed=42, question_disjoint=True, tokenizer=str(mpath), max_length=LENGTH,
             original_selected_rows=len(seen), max_policy="filter only if Nanbeige tokenization exceeds 32768; no truncation",
             splits={s:dict(original_rows=len(lengths[s]),rows=len(xs),over_cap=len(lengths[s])-len(xs),
                            unique_questions=len(ids[s]), all_lengths=stats(lengths[s]), used_lengths=stats(xs))
                     for s,xs in kept.items()}, optimizer_steps=((n+127)//128)*5)
    atom(marker,out)
    print(marker.read_text(),flush=True)

if __name__=="__main__": main()
