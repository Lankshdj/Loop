from pathlib import Path
import collections, csv, hashlib, json, os, random
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from tokenizers import Tokenizer

D = Path(__file__).resolve().parent
B = Path(os.environ.get('LOOP_ROOT', D.parent))
E = B / 'Checkpoints/runs'
NB = B / 'Checkpoints/runs/Nanbeige4.2-3B-Base'
S = D / 'sources'
base = {'o14':'Ouro-1.4B','o26':'Ouro-2.6B','nb':'Nanbeige4.2-3B-Base'}
contests = {'hmmt_feb_2025':30,'hmmt_nov_2025':30,'hmmt_feb_2026':33}
questions = []
def add(task, ident, qi, problem, gold, repeats):
    assert str(gold).strip() and problem.strip()
    questions.append(dict(task=task, source_id=str(ident), q=qi, question=problem.strip(), gold=str(gold).strip(), repeats=repeats))
for task, n in contests.items():
    rows=pq.read_table(S/(task+'.parquet')).to_pylist()
    assert len(rows)==len(set(r['problem_idx'] for r in rows))==n
    for qi,r in enumerate(sorted(rows,key=lambda x:x['problem_idx'])):
        add(task,r['problem_idx'],qi,r['problem'],r['answer'],32)
with (S/'imo.csv').open() as fh:
    rows=list(csv.DictReader(fh))
assert len(rows)==len(set(r['Problem ID'] for r in rows))==400
for i,r in enumerate(rows):
    add('imo',r['Problem ID'],i,r['Problem'],r['Short Answer'],1)
rows=[json.loads(l) for l in (S/'gpqa_diamond.jsonl').read_text().splitlines()]
assert len(rows)==len(set(r['uid'] for r in rows))==198
for r in rows:
    assert r['gold'] in 'ABCD' and len(r['gold'])==1
    add('diamond',r['uid'],r['index'],r['problem'],r['gold'],1)
def write(name,x):
    (D/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
write('questions.json',questions)
settings={}
maxlens={}
for tag,m in base.items():
    tokenpath=B/'model'/m
    if tag=='nb':
        tok=AutoTokenizer.from_pretrained(tokenpath,use_fast=False,legacy=True,local_files_only=True)
    else:tok=Tokenizer.from_file(str(tokenpath/'tokenizer.json'))
    cases=[]
    for r in questions:
        system='You are a helpful assistant.'
        body=r['question']
        if r['task']!='diamond':
            body='Reason step by step. Put your final answer in \\boxed{}. Stop after your final answer.\n\n'+body
        if tag=='nb':
            prompt=system+'\n\nQuestion: '+body+'\n\nAnswer:\n'
            ids=[tok.bos_token_id]+tok.encode(prompt,add_special_tokens=False)
        else:
            prompt='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n'
            ids=tok.encode(prompt,add_special_tokens=False).ids
        for rep in range(r['repeats']):
            cases.append(dict(task=r['task'],q=r['q'],repeat=rep,seed=42+100*r['q']+rep,
                              index=len(cases),prompt_token_ids=ids))
    random.Random(42).shuffle(cases)
    assert len(cases)==len({(r['task'],r['q'],r['repeat']) for r in cases})==3574
    (D/(tag+'.jsonl')).write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in cases))
    maxlens[tag]=max(len(r['prompt_token_ids']) for r in cases)
    for stage in ('base','shared','expanded'):
        if stage=='base':path=tokenpath
        elif tag=='nb':path=NB/'runs'/stage/'full/checkpoints/checkpoint-525'
        else:path=E/'packed_16to32/runs'/(tag+('_untied' if stage=='expanded' else ''))/'full/checkpoints/checkpoint-525'
        assert (path/'config.json').is_file()
        ix=path/'model.safetensors.index.json'
        shards=sorted(set(json.load(ix.open())['weight_map'].values())) if ix.exists() else ['model.safetensors']
        assert all((path/w).stat().st_size>0 for w in shards),(path,shards)
        settings[tag+'-'+stage]=str(path)
write('models.json',settings)
write('protocol.json',dict(models=settings, counts={**contests,'imo':400,'diamond':198},max_prompt_tokens=maxlens,
          engine='vllm==0.26.0',temperature=1.,top_p=.7,top_k=-1, dtype='bfloat16',max_new_tokens=32768,
          seed='42 + question_index_0based * 100 + repeat_index_0based',num_response_per_model=3574,
          total_responses=32166,source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in S.iterdir()}))
print('Models:',len(settings),'questions:',len(questions),'max prompt:',maxlens)
