from pathlib import Path
import collections,json,os,sys
from transformers import AutoTokenizer

D=Path(__file__).resolve().parent
BASE=Path(os.environ.get("LOOP_ROOT", D.parent))
E=BASE/"Data/eval"
ORIG=E
PAST=E/"aime26"
TOK=BASE/"Checkpoints/Nanbeige4.2-3B-Base/base"

def atom(p,o):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix(".tmp");t.write_text(json.dumps(o,indent=2,ensure_ascii=False)+"\n");t.replace(p)

def main():
    import pyarrow as pa
    settings=json.loads((PAST/"settings.json").read_text())
    references={r["index"]:r for r in json.loads((ORIG/"packed_16to32/base_eval32k/CASES.json").read_text()) if r["task"]=="aime26"}
    t=AutoTokenizer.from_pretrained(TOK,use_fast=False,legacy=True,local_files_only=True)
    assert (t.bos_token_id,t.eos_token_id)==(1,2)
    rows={}
    for f in sorted((PAST/"cases").glob("part??-sample.json")):
        if settings[f.name.removesuffix("-sample.json")].get("source_dataset")!="aime2026":continue
        for r in json.loads(f.read_text()):
            q,rep=r["question_index"],r["repeat"]
            i=q*32+rep; orig=references[i]
            assert (q,rep,r["seed"],str(r["gold"]))==(orig["question_index"],orig["repeat"],orig["seed"],orig["gold"])
            assert r["seed"]==42+q*100+rep
            system,user=r["prompt_text"].removeprefix("<|im_start|>system\n").split("<|im_end|>\n<|im_start|>user\n",1)
            user,suffix=user.split("<|im_end|>\n<|im_start|>assistant\n",1)
            assert not suffix
            prompt=system+"\n\nQuestion: "+user+"\n\nAnswer:\n"
            ids=[t.bos_token_id]+t.encode(prompt,add_special_tokens=False)
            assert i not in rows
            rows[i]={**orig,"prompt_token_ids":ids,"prompt_text":prompt}
    assert set(rows)==set(range(960))
    assert set(collections.Counter(x["question_index"] for x in rows.values()).values())=={32}
    atom(D/"CASES.json",list(dict(sorted(rows.items())).values()))
    atom(D/"SETUP.json",dict(benchmark="AIME26",samples_per_question=32,questions=30,
        prompt_type="0-shot, same AIME26 system/user wording as matched Ouro AIME runs; Question/Answer separators and Nanbeige BOS",
        prompt_example_prefix=rows[0]["prompt_text"].split("\n\n",2)[:2],
        source=str(PAST/"cases"),tokenizer=str(TOK),score="Math-Verify 0.8.0 default parse and verify",
        temperature=1.0,top_p=0.7,top_k=-1,max_new_tokens=32768,stop_token_ids=[2],
        dtype="BF16",vllm="0.26.0",speculative_decoding=False,gpu_bundles=8,gpus_per_bundle=8,
        checkpoint="final 525, both shared and expanded",max_prompt_tokens=max(len(r["prompt_token_ids"]) for r in rows.values())))
    p=D.parent/"data/train.arrow"
    train=pa.ipc.open_file(pa.memory_map(str(p))).read_all()
    cols=train["input_ids"];lens=train["length"].to_numpy()
    eligible=[i for i,n in enumerate(lens) if n>=28200]
    assert len(eligible)>=64
    replay=[]
    for i,length in enumerate([8000,14000,20000,28000]*4):
        j=eligible[(i*41+11)%len(eligible)]
        replay.append(dict(index=i,seed=311+i,prompt_token_ids=cols[j].as_py()[:length]))
    atom(D/"REPLAY.json",replay)
    print(len(rows),"cases; max prompt",max(len(r["prompt_token_ids"]) for r in rows.values()),"tokens; ready",flush=True)
if __name__=="__main__":main()
