"""Exact Ouro token lengths of the math rows, and aggregate their reproducible coverage."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_data import (answer_text, qhash, REVISION, PARQUET_SHA256, MATH_ROWS,
                          weights, data801, prompt_file, verify)

experiment = data801 / "ouro"
here = experiment / "length_audit"
source = data801 / "source/train.parquet"
fields=('question_tokens','prompt_tokens','reasoning_tokens','final_answer_tokens','target_tokens','total_sequence_tokens')
ceilings=[8192,16384,24576,32768,49152,65536,98304,131072]


def atom(path,obj):
    p=path.with_suffix(f'.{os.getpid()}.tmp')
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    p.replace(path)


def plan():
    here.mkdir(parents=True, exist_ok=True)
    verify(source)
    prepare_groups()
    plan_data = json.loads((experiment / "DATA_PLAN.json").read_text())
    shards = {}
    for i in range(8):
        groups = plan_data["groups"][i::8]
        shards[f"{i:02d}"] = dict(groups=groups, node=None,
                                  expected_rows=sum(len(g["index"]) for g in groups))
    tokenizer = weights / "Ouro-1.4B-Base/base/tokenizer.json"
    spec = dict(shards=shards, node_affinity=False, rows_by_domain=plan_data["rows_by_domain"],
                tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                prompt_sha256=hashlib.sha256(prompt_file.read_bytes()).hexdigest())
    path = here / "SUBMISSION_PLAN.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Existing audit plan differs. Use a new asset root.")
    if not path.exists():
        if (here / "parts").exists():
            raise ValueError("Existing archive has no worker plan. Use prepare_16to32.py directly.")
        atom(path, spec)


def prepare_groups():
    if (experiment/'DATA_PLAN.json').exists():
        return
    p=pq.ParquetFile(source)
    shard=[]
    domains=Counter()
    offset=0
    for i in range(p.num_row_groups):
        group=p.metadata.row_group(i)
        col=p.read_row_group(i,columns=['metadata.domain']).column(0).combine_chunks().field('domain')
        counter=pc.value_counts(col)
        domains.update({x['values']:x['counts'] for x in counter.to_pylist()})
        index=pc.indices_nonzero(pc.equal(col,'math')).to_pylist()
        if index:
            nbytes=sum(group.column(j).total_compressed_size for j in range(group.num_columns-1))
            shard.append(dict(row_group=i,offset=offset,index=index,compressed_message_bytes=nbytes,
                        weight=max(1,len(index))*1_000_000+nbytes))
        offset+=group.num_rows
    assert offset==p.metadata.num_rows and domains['math']==MATH_ROWS and sum(len(s['index']) for s in shard)==MATH_ROWS
    a=dict(official_revision=REVISION,verified_source_sha256=PARQUET_SHA256,
           absolute_source=str(source),file_size_bytes=source.stat().st_size,total_rows=offset,
           rows_by_domain=dict(domains),math_group_count=len(shard),groups=shard)
    atom(experiment/'DATA_PLAN.json',a)
    print('MATH_ROWS',MATH_ROWS,'GROUPS',len(shard), 'ALL_ROWS',offset,flush=True)


def encode_block(rows,tok,template):
    question=[];reason=[];answer=[];prompt=[];combined=[]
    out=[]
    for source_id,m in rows:
        item=dict(source_row=source_id,question_hash=None,template_eligible=False,
                  boundary_matches=None,has_reasoning=False,has_final_answer=False,
                  **dict.fromkeys(fields,None))
        out.append(item)
        idx=len(out)-1
        if not m or [t.get('role') for t in m]!=['user','assistant']:
            item['status']='unsupported_roles'
            continue
        raw_question=m[0].get('content')
        raw_reason=m[1].get('reasoning_content')
        raw_answer=m[1].get('content')
        def clean(v):return v.strip() if isinstance(v,str) and v.strip() else ''
        q=clean(raw_question); r=clean(raw_reason); a=clean(raw_answer)
        item['has_reasoning']=bool(r);item['has_final_answer']=bool(a)
        if q:
            item['question_hash']=qhash(q)
            question.append((idx,q))
            rendered=template['input_prefix']+q+template['input_suffix']
            prompt.append((idx,rendered))
        if r:reason.append((idx,r))
        if a:answer.append((idx,a))
        target=answer_text(r,a) if r and a else None
        if q and target:
            combined.append((idx,rendered+target))
            item['status']='complete_source'
        else:
            item['status']='missing_question_or_reasoning_or_final_answer'
    for k,group in [('question_tokens',question),('reasoning_tokens',reason),('final_answer_tokens',answer)]:
        ids=tok.encode_batch_fast([s for _,s in group],add_special_tokens=False)
        for (i,_),x in zip(group,ids):
            out[i][k]=len(x.ids)
    prefix_enc=tok.encode_batch_fast([s for _,s in prompt],add_special_tokens=False)
    prefixes={i:x.ids for (i,_),x in zip(prompt,prefix_enc)}
    for key,val in prefixes.items():out[key]['prompt_tokens']=len(val)
    enc=tok.encode_batch_fast([s for _,s in combined],add_special_tokens=False)
    eos=tok.token_to_id('<|im_end|>')
    for (i,_),x in zip(combined,enc):
        encoded=x.ids; n=len(prefixes[i])
        out[i]['total_sequence_tokens']=len(encoded)
        out[i]['boundary_matches']=encoded[:n]==prefixes[i] and encoded[-1]==eos and len(encoded)>n+1
        if out[i]['boundary_matches']:
            out[i]['template_eligible']=True
            out[i]['target_tokens']=len(encoded)-n
        else:
            out[i]['status']='prefix_boundary_or_eos_mismatch'
    return out


def work(tag):
    spec=json.loads((here/'SUBMISSION_PLAN.json').read_text())
    groups=spec['shards'][tag]['groups']
    planned=spec['shards'][tag]
    out=here/'parts'
    for attempt in range(20):
        try:
            out.mkdir(exist_ok=True)
            break
        except FileExistsError:
            # Shared storage can report existence before the directory is
            # visible by stat on this worker.
            if attempt==19:raise
            time.sleep(.5)
    done=out/f'{tag}.DONE.json'
    if done.exists():
        combine()
        return
    data=out/f'{tag}.jsonl'
    temporary=data.with_suffix('.partial')
    t0=time.monotonic()
    t=Tokenizer.from_file(str(weights/'Ouro-1.4B-Base/base/tokenizer.json'))
    other=weights/'Ouro-2.6B-Base/base/tokenizer.json'
    assert hashlib.sha256(other.read_bytes()).hexdigest()==spec['tokenizer_sha256']
    assert hashlib.sha256((weights/'Ouro-1.4B-Base/base/tokenizer.json').read_bytes()).hexdigest()==spec['tokenizer_sha256']
    template=json.loads(prompt_file.read_text())
    assert hashlib.sha256(prompt_file.read_bytes()).hexdigest()==spec['prompt_sha256']
    p=pq.ParquetFile(source)
    count=0
    with temporary.open('w') as fp:
        for blockno,g in enumerate(groups):
            group=p.read_row_group(g['row_group'],columns=['messages'])
            messages=group.take(pa.array(g['index'],type=pa.int32())).column(0)
            for j in range(0,len(messages),12):
                batch=[(g['offset']+g['index'][j+i],m) for i,m in enumerate(messages.slice(j,12).to_pylist())]
                for row in encode_block(batch,t,template):
                    fp.write(json.dumps(row,separators=(',',':'))+'\n')
                    count+=1
            if blockno%5==0 or blockno+1==len(groups):
                fp.flush()
                progress=dict(shard=tag,rows=count,expected=planned['expected_rows'],groups_done=blockno+1,
                              groups=len(groups),seconds=time.monotonic()-t0,worker_pid=os.getpid())
                atom(out/f'{tag}.PROGRESS.json',progress)
                print('progress',progress,flush=True)
    assert count==planned['expected_rows']
    temporary.replace(data)
    atom(done,dict(shard=tag,rows=count,seconds=time.monotonic()-t0,worker_pid=os.getpid()))
    combine()


def stats(values,thresholds=ceilings):
    if not values:return {'n':0}
    a=np.array(values,dtype=np.int64)
    p=np.percentile(a,[10,25,50,75,90,95,99])
    return {'n':len(a),'mean':round(float(a.mean()),2),'min':int(a.min()),'max':int(a.max()),
            **{k:round(float(n)) for k,n in zip(('p10','p25','median','p75','p90','p95','p99'),p)},
            'at_or_below':{str(c):{'rows':int((a<=c).sum()),'pct':round(float((a<=c).mean()*100),2)} for c in thresholds}}


def combine():
    with (here/'combine.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        out=here/'parts'
        spec=json.loads((here/'SUBMISSION_PLAN.json').read_text())
        if not all((out/f'{tag}.DONE.json').exists() for tag in spec['shards']):
            return
        rows=[]
        for tag,s in spec['shards'].items():
            batch=[json.loads(line) for line in (out/f'{tag}.jsonl').open()]
            assert len(batch)==s['expected_rows']
            rows.extend(batch)
        planned={g['offset']+i for s in spec['shards'].values() for g in s['groups'] for i in g['index']}
        assert len(rows)==len(planned)==MATH_ROWS and {x['source_row'] for x in rows}==planned
        raw_questions={r['question_hash'] for r in rows if r['question_hash']}
        count_unique={}
        for c in ceilings:
            eligible=[r for r in rows if r['template_eligible'] and r['total_sequence_tokens']<=c]
            unique={r['question_hash'] for r in eligible}
            count_unique[str(c)]={'eligible_trajectories':len(eligible),'eligible_unique_questions':len(unique),
                                   'fraction_of_all_math_rows_pct':round(100*len(eligible)/len(rows),2)}
        summary=dict(official_revision=REVISION,source_sha256=PARQUET_SHA256,rows_by_domain=spec['rows_by_domain'],
            math_rows=len(rows),unique_question_hashes=len(raw_questions),counts_by_status=dict(Counter(r['status'] for r in rows)),
            missing_reasoning=sum(not x['has_reasoning'] for x in rows),
            missing_final_answer=sum(not x['has_final_answer'] for x in rows),
            template='previous DAPO Ouro chat',prompt_sha256=spec['prompt_sha256'],tokenizer_sha256=spec['tokenizer_sha256'],
            fields={k:stats([r[k] for r in rows if r[k] is not None]) for k in fields},
            training_eligible_by_max_total_tokens=count_unique,
            completed_utc=datetime.now(timezone.utc).isoformat(),independent_cpu_tasks=len(spec['shards']),
            node_affinity_enforced=bool(spec.get('node_affinity',True)))
        atom(here/'LENGTH_SUMMARY.json',summary)
        print('LENGTH_SUMMARY_READY',summary['math_rows'],flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('plan','work','combine'))
    p.add_argument('tag',nargs='?')
    args=p.parse_args()
    {'plan':plan,'work':lambda:work(args.tag),'combine':combine}[args.mode]()
