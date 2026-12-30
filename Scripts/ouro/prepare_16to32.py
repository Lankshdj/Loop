"""Materialize exactly the 16K < sequence length <= 32K audited math rows."""
from collections import Counter,defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from heldout_split import stable_order, VAL_SIZE, TEST_SIZE
from prepare_data import data801, prompt_file, weights,answer_text,qhash,REVISION,PARQUET_SHA256

work=data801/'ouro'
audit=work/'length_audit'
source=data801/'source/train.parquet'
minimum=16*1024
maximum=32*1024
schema=pa.schema([('input_ids',pa.list_(pa.int32())),('prompt_tokens',pa.int32()),('length',pa.int32())])


def atom(path,o):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n');t.replace(path)


def selected_rows():
    summary=json.loads((audit/'LENGTH_SUMMARY.json').read_text())
    assert summary['math_rows']==39878 and summary['source_sha256']==PARQUET_SHA256
    rows={}
    files=sorted((audit/'parts').glob('[0-9][0-9].jsonl'))
    assert len(files)==8
    for f in files:
        for line in f.open():
            j=json.loads(line)
            n=j['total_sequence_tokens']
            if j['template_eligible'] and n is not None and minimum<n<=maximum:
                assert j['source_row'] not in rows
                rows[j['source_row']]=j
    assert len(rows)==15284
    groups=defaultdict(list)
    for k,j in rows.items():groups[j['question_hash']].append(k)
    assert len(groups)==11851
    keys=sorted(groups,key=lambda k:stable_order('question',k))
    split={**{k:'validation' for k in keys[:VAL_SIZE]},**{k:'test' for k in keys[VAL_SIZE:VAL_SIZE+TEST_SIZE]},
           **{k:'train' for k in keys[VAL_SIZE+TEST_SIZE:]}}
    for r in rows.values():r['split']=split[r['question_hash']]
    return rows


def stats(data):
    n=np.array([r['total_sequence_tokens'] for r in data],dtype=np.int64)
    return dict(rows=len(n),unique_questions=len({j['question_hash'] for j in data}),
                tokens=int(n.sum()),min_length=int(n.min()),max_length=int(n.max()),
                mean_length=round(float(n.mean()),2),p90_length=round(float(np.percentile(n,90))))


def main():
    prompt_raw=prompt_file.read_bytes()
    approval=json.loads((audit/'LENGTH_SUMMARY.json').read_text())
    digest=sha256(prompt_raw).hexdigest()
    assert digest==approval['prompt_sha256']
    if (work/'DATA_COMPLETE.json').is_file():
        j=json.loads((work/'DATA_COMPLETE.json').read_text())
        assert j['prompt_sha256']==digest and j['selection_rows']==15284
        return
    prompt=json.loads(prompt_raw)
    tok=Tokenizer.from_file(str(weights/'Ouro-1.4B-Base/base/tokenizer.json'))
    lens=json.loads((audit/'LENGTH_SUMMARY.json').read_text())
    for model in ('Ouro-1.4B','Ouro-2.6B'):
        assert sha256((weights/(model+'-Base')/'base/tokenizer.json').read_bytes()).hexdigest()==lens['tokenizer_sha256']
    audited=json.loads((work/'DATA_PLAN.json').read_text())
    assert audited['official_revision']==REVISION and audited['file_size_bytes']==source.stat().st_size
    chosen=selected_rows()
    bysplit={split:[j for j in chosen.values() if j['split']==split] for split in ('train','validation','test')}
    samples=bysplit['train']
    typical=sorted(samples,key=lambda j:stable_order('pilot',str(j['source_row'])))
    longest=sorted(samples,key=lambda j:j['total_sequence_tokens'],reverse=True)[:16]
    ids={r['source_row'] for r in longest}
    pilot_train=longest+[r for r in typical if r['source_row'] not in ids][:496]
    pilot_val=sorted(bysplit['validation'],key=lambda r:stable_order('pilot-val',str(r['source_row'])))[:48]
    pilots={r['source_row'] for r in pilot_train+pilot_val}
    print('Selected by exact audited length', {k:stats(v) for k,v in bysplit.items()},flush=True)
    p=pq.ParquetFile(source)
    test=defaultdict(list)
    wrote=Counter()
    seen=set()
    output_files=[]
    with ExitStack() as stack:
        sinks={}
        for area in ('data','smoke-data'):
            folder=work if area=="data" else work/area
            folder.mkdir(parents=True,exist_ok=True)
            for split in ('train','validation'):
                path=folder/f'{split}.arrow'
                tmp=path.with_suffix('.partial')
                f=stack.enter_context(pa.OSFile(str(tmp),'wb'))
                sinks[(area,split)]=stack.enter_context(pa.ipc.new_file(f,schema))
                output_files.append((tmp,path))
        for group_index,g in enumerate(audited['groups']):
            offset=g['offset']
            have=[i for i in g['index'] if offset+i in chosen]
            if not have:continue
            messages=p.read_row_group(g['row_group'],columns=['messages']).take(pa.array(have,type=pa.int32())).column(0)
            for first in range(0,len(have),12):
                pending=[]
                for idx,vals in zip(have[first:first+12],messages.slice(first,12).to_pylist()):
                    source_id=offset+idx
                    r=chosen[source_id]
                    assert source_id not in seen
                    seen.add(source_id)
                    q=vals[0]['content'].strip()
                    key=qhash(q)
                    assert key==r['question_hash']
                    ans=vals[1]['content'].strip().removesuffix('<|im_end|>').rstrip()
                    text=prompt['input_prefix']+q+prompt['input_suffix']
                    target=answer_text(vals[1]['reasoning_content'],vals[1]['content'])
                    assert target is not None
                    pending.append((source_id,r,q,ans,text,target))
                enc_pref=tok.encode_batch_fast([a[4] for a in pending],add_special_tokens=False)
                enc_ids=tok.encode_batch_fast([a[4]+a[5] for a in pending if a[1]['split']!='test'],add_special_tokens=False)
                payload=defaultdict(list)
                ti=iter(enc_ids)
                for (sid,r,q,ans,_,_),pref in zip(pending,enc_pref):
                    prefix=pref.ids
                    plen=len(prefix)
                    assert plen==r['prompt_tokens']
                    split=r['split']
                    if split=='test':
                        test[r['question_hash']].append(dict(source_row=sid,prompt_token_ids=prefix,question=q,reference=ans))
                        continue
                    ids=next(ti).ids
                    n=len(ids)
                    assert n==r['total_sequence_tokens'] and minimum<n<=maximum and ids[:plen]==prefix and ids[-1]==2
                    one=dict(input_ids=ids,prompt_tokens=plen,length=n)
                    payload[('data',split)].append(one)
                    if sid in pilots: payload[('smoke-data',split)].append(one)
                for key,rows in payload.items():
                    sinks[key].write_table(pa.Table.from_pylist(rows,schema=schema))
                    wrote[key]+=len(rows)
            if group_index%25==0:
                print('materialized',len(seen),'/',len(chosen),flush=True)
    assert seen==set(chosen) and len(test)==TEST_SIZE
    assert wrote[('data','train')]==len(bysplit['train']) and wrote[('data','validation')]==len(bysplit['validation'])
    assert wrote[('smoke-data','train')]==512 and wrote[('smoke-data','validation')]==48
    for tmp,path in output_files:tmp.replace(path)
    cases=[]
    for i,(key,a) in enumerate(sorted(test.items(),key=lambda item:stable_order('test',item[0]))):
        a=sorted(a,key=lambda x:stable_order('trajectory',str(x['source_row'])))
        first=a[0]
        cases.append(dict(index=i,question_hash=key,question=first['question'],prompt_token_ids=first['prompt_token_ids'],
            seed=42+i,source_rows=[r['source_row'] for r in a],reference_answers=list(dict.fromkeys(r['reference'] for r in a))))
    atom(work/'test_cases.json',cases)
    (work/'PROMPT.json').write_bytes(prompt_raw)
    (work/'APPLIED_PROMPT.json').write_bytes(prompt_raw)
    atom(work/'DATA_COMPLETE.json',dict(revision=REVISION,prompt_sha256=digest,cutoff_len=maximum,
          minimum_total_tokens_exclusive=minimum,question_disjoint=True,split_seed=42,
          selection_rows=len(chosen),selection_unique_questions=11851,test_cases=len(cases),
          splits={k:stats(v) for k,v in bysplit.items()},optimizer_steps=((len(bysplit['train'])+127)//128)*5))
    print((work/'DATA_COMPLETE.json').read_text(),flush=True)

if __name__=="__main__":
    main()
