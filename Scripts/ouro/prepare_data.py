"""Legacy 16K pilot helpers. Use prepare_16to32.py for paper training."""
from argparse import ArgumentParser
import os
from collections import Counter
from hashlib import blake2b, sha256
from pathlib import Path
import json
import unicodedata

from huggingface_hub import get_token, hf_hub_download
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

repo = Path(__file__).resolve().parents[2]
assets = Path(os.getenv("LOOP_ROOT", repo)).resolve()
weights = assets / "Checkpoints"
data801 = assets / "Data/801"
root = data801 / "pilot_16k"
prompt_file = repo / "Config/prompts/chatml_prompt.json"
REPO='SII-GAIR-NLP/801-30B-A3B-tiny-sft-dataset'
REVISION='9bd19f1d59ec52ff87b38a4f9ac593adfe4d977e'
PARQUET_SHA256='7444294592b36e3737009d8c020fb6df30630a5c717a761745d37bae83a51f57'
MATH_ROWS=39878
VAL_ROWS=512
MAX_LENGTH=16384

def atom(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n')
    tmp.replace(path)

def priority(key):
    return int.from_bytes(blake2b(key.encode(),digest_size=8,person=b'gair801-sft-42').digest(),'big')

def qhash(question):
    clean=' '.join(unicodedata.normalize('NFKC',question).split())
    return sha256(clean.encode()).hexdigest()

def answer_text(reason, answer):
    reason=reason.strip()
    if reason.startswith('<think>') and reason.endswith('</think>'):
        reason=reason.removeprefix('<think>').removesuffix('</think>').strip()
    answer=answer.strip().removesuffix('<|im_end|>').rstrip()
    if not reason or not answer:
        return None
    return f'<think>\n{reason}\n</think>\n{answer}<|im_end|>'

def verify(path):
    with path.open('rb') as file:
        got=sha256()
        for block in iter(lambda:file.read(8<<20),b''):
            got.update(block)
    if got.hexdigest()!=PARQUET_SHA256:
        raise ValueError(f'Parquet checksum mismatch: {path.name}')

def write_split(directory, split, rows):
    directory.mkdir(exist_ok=True,parents=True)
    final=directory/f'{split}.arrow'
    tmp=final.with_suffix('.partial')
    schema=pa.schema([('input_ids',pa.list_(pa.int32())),('prompt_tokens',pa.int32()),('length',pa.int32())])
    manifest=directory/f'{split}_manifest.jsonl'
    with pa.OSFile(str(tmp),'wb') as f, pa.ipc.new_file(f,schema) as wr, manifest.open('w') as m:
        for i in range(0,len(rows),128):
            shard=rows[i:i+128]
            wr.write_table(pa.Table.from_pylist([dict(input_ids=ids,prompt_tokens=n,length=len(ids)) for _,_,ids,n in shard],schema=schema))
            for idx,question,ids,n in shard:
                m.write(json.dumps(dict(source_row=idx,question_hash=question,length=len(ids),prompt_tokens=n))+'\n')
    tmp.replace(final)

def collect(math_file):
    tok=Tokenizer.from_file(str(weights/'Ouro-1.4B-Base/base/tokenizer.json'))
    other=weights/'Ouro-2.6B-Base/base/tokenizer.json'
    assert other.read_bytes()==(weights/'Ouro-1.4B-Base/base/tokenizer.json').read_bytes()
    prompt=json.loads(prompt_file.read_text())
    assert tok.token_to_id('<|im_end|>')==2
    counts=Counter()
    seen=set()
    picked=[]
    cursor=0
    for batch in pq.ParquetFile(math_file).iter_batches(batch_size=128,columns=['metadata','messages']):
        pending=[]
        for off,row in enumerate(batch.to_pylist(),cursor):
            if (row['metadata'] or {}).get('domain')!='math':
                continue
            counts['math_domain']+=1
            messages=row['messages']
            if not messages or [m['role'] for m in messages]!=['user','assistant']:
                counts['bad_messages']+=1
                continue
            question=messages[0]['content']
            answer=messages[1]['content']
            reason=messages[1].get('reasoning_content')
            if not all(isinstance(t,str) and t.strip() for t in (question,reason,answer)):
                counts['empty_question_or_target']+=1
                continue
            target=answer_text(reason,answer)
            if target is None:
                counts['empty_question_or_target']+=1
                continue
            h=qhash(question)
            identity=(h,sha256(target.encode()).digest())
            if identity in seen:
                counts['duplicate_question_and_answer']+=1
                continue
            counts['rendered_target']+=1
            seen.add(identity)
            prefix=prompt['input_prefix']+question.strip()+prompt['input_suffix']
            pending.append((off,h,prefix,target))
        cursor+=batch.num_rows
        prefixes=tok.encode_batch([r[2] for r in pending],add_special_tokens=False)
        full=tok.encode_batch([r[2]+r[3] for r in pending],add_special_tokens=False)
        for (idx,h,_,_),prefix,encoded in zip(pending,prefixes,full):
            ids=encoded.ids
            cut=len(prefix.ids)
            if len(ids)>MAX_LENGTH:
                counts['over_length']+=1
                continue
            if ids[:cut]!=prefix.ids or ids[-1]!=2 or len(ids)<=cut+1:
                counts['boundary_mismatch']+=1
                continue
            picked.append((idx,h,np.array(ids,dtype=np.int32),cut))
            counts['eligible']+=1
    assert counts['math_domain']==MATH_ROWS,dict(counts)
    return picked,counts

def main():
    parser=ArgumentParser()
    parser.add_argument('--parquet',type=Path,help='Use a local copy of the exact published train.parquet')
    args=parser.parse_args()
    if args.parquet is not None:
        local=args.parquet
    else:
        if not get_token():
            raise SystemExit('BLOCKED: local Hugging Face login with access to the gated repository is required')
        local=Path(hf_hub_download(REPO,'train.parquet',repo_type='dataset',revision=REVISION,
                                  local_dir=root/'source',token=True))
    verify(local)
    rows,counts=collect(local)
    ordered=sorted(rows,key=lambda r:priority(str(r[0])))
    assert len(ordered)>=1024,f'Fewer than 1024 usable records with the approved context limit: {counts}'
    val=ordered[:VAL_ROWS]
    validation_questions={r[1] for r in val}
    train=[r for r in ordered[VAL_ROWS:] if r[1] not in validation_questions]
    counts['same_question_as_validation_excluded']=len(ordered)-len(train)-len(val)
    assert len(train)>=512
    smokes={'validation':val[:48]}
    # Coverage near the cutoff is required. The rest of the pilot follows
    # the deterministic training-row order to reflect ordinary input lengths.
    top=sorted(train,key=lambda r:len(r[2]),reverse=True)[:16]
    covered={r[0] for r in top}
    smokes['train']=top+[r for r in train if r[0] not in covered][:496]
    for split,seq in (('train',train),('validation',val)):
        write_split(root/'data',split,seq)
        write_split(root/'smoke-data',split,smokes[split])
    def stats(seq):
        lengths=np.array([len(r[2]) for r in seq])
        return {'rows':len(seq),'unique_questions':len({r[1] for r in seq}),
                'tokens':int(lengths.sum()),'max_length':int(lengths.max()),
                'mean_length':float(lengths.mean()),'p90_length':int(np.quantile(lengths,.9))}
    atom(root/'DATA_COMPLETE.json',{'revision':REVISION,'counts':dict(counts),'cutoff_len':MAX_LENGTH,
           'splits':{'train':stats(train),'validation':stats(val)}})
    print((root/'DATA_COMPLETE.json').read_text(),flush=True)

if __name__=='__main__':
    main()
