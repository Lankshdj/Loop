"""Prepare 801 math SFT dataset tokenized for Inkling-2-Mini-Base (L <= 32,768)."""
from pathlib import Path
import argparse
import os
import fcntl
import json
import math
import sys
from collections import Counter
from contextlib import ExitStack

import pyarrow as pa
import pyarrow.parquet as pq
from jinja2 import Environment
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("LOOP_ROOT", REPO_ROOT)).resolve()
sys.path.insert(0, str(REPO_ROOT / "Scripts/ouro"))
from prepare_16to32 import selected_rows, schema
from prepare_data import qhash


def prepare_inkling(
    *,
    model_dir: Path,
    source_parquet: Path,
    ouro_prompt_json: Path,
    length_audit_json: Path,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir
    prompt_cfg = json.loads(ouro_prompt_json.read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()

    chosen = selected_rows()
    system, user = prompt_cfg["input_prefix"].removeprefix("<|im_start|>system\n").split(
        "<|im_end|>\n<|im_start|>user\n"
    )
    chat_tmpl_path = model_dir / "chat_template.jinja"
    if chat_tmpl_path.is_file():
        env = Environment()
        template = (
            chat_tmpl_path.read_text(encoding="utf-8")
            .replace("{%- generation -%}", "")
            .replace("{%- endgeneration -%}", "")
        )
        rendered = env.from_string(template).render(
            messages=[
                dict(role="system", content=system),
                dict(role="user", content=user + "QQQQUESTION"),
                dict(role="assistant", reasoning_content="RRRREASON", content="AAAAANSWER"),
            ]
        )
        prefix, target = rendered.split("<|message_model|>", 1)
        target = "<|message_model|>" + target
    else:
        canonical = json.loads((REPO_ROOT / "Config/prompts/inkling_prompt.json").read_text(encoding="utf-8"))
        prefix, target = canonical["prefix"], canonical["target"]

    assert prefix.count("QQQQUESTION") == 1 and target.count("RRRREASON") == target.count("AAAAANSWER") == 1
    (dest / "PROMPT.json").write_text(
        json.dumps(dict(prefix=prefix, target=target), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    audit = json.loads(length_audit_json.read_text(encoding="utf-8"))
    pf = pq.ParquetFile(source_parquet)
    counts = Counter()
    over = Counter()
    seen = set()
    with ExitStack() as st:
        writers = {
            s: st.enter_context(pa.ipc.new_file(st.enter_context(pa.OSFile(str(dest / (s + ".partial")), "wb")), schema))
            for s in ("train", "validation", "test")
        }
        manifest = st.enter_context((dest / "rows.tmp").open("w", encoding="utf-8"))
        for group in audit["groups"]:
            off = group["offset"]
            ids = [i for i in group["index"] if i + off in chosen]
            if not ids:
                continue
            messages = (
                pf.read_row_group(group["row_group"], columns=["messages"])
                .take(pa.array(ids, type=pa.int32()))
                .column(0)
            )
            for k in range(0, len(ids), 24):
                part = messages.slice(k, 24).to_pylist()
                qs, answers, keys = [], [], []
                for i, msg in zip(ids[k : k + 24], part):
                    idx = off + i
                    row = chosen[idx]
                    assert idx not in seen
                    seen.add(idx)
                    q = msg[0]["content"].strip()
                    assert qhash(q) == row["question_hash"]
                    reason = msg[1]["reasoning_content"].strip()
                    ans = msg[1]["content"].strip().removesuffix("<|im_end|>").rstrip()
                    if reason.startswith("<think>") and reason.endswith("</think>"):
                        reason = reason[7:-8].strip()
                    assert reason and ans
                    qa = target.split("RRRREASON")
                    aa = qa[1].split("AAAAANSWER")
                    qs.append(prefix.replace("QQQQUESTION", q))
                    answers.append(qa[0] + reason + aa[0] + ans + aa[1])
                    keys.append(idx)
                ps = tok.encode_batch(qs, add_special_tokens=False)
                rs = tok.encode_batch(answers, add_special_tokens=False)
                batches = {s: [] for s in writers}
                for idx, pr, ar in zip(keys, ps, rs):
                    split = chosen[idx]["split"]
                    seq = pr.ids + ar.ids
                    n = len(seq)
                    manifest.write(
                        json.dumps(
                            dict(
                                source_row=idx,
                                question_hash=chosen[idx]["question_hash"],
                                split=split,
                                length=n,
                                fits=n <= 32768,
                            )
                        )
                        + "\n"
                    )
                    if n > 32768:
                        over[split] += 1
                        continue
                    batches[split].append(dict(input_ids=seq, prompt_tokens=len(pr.ids), length=n))
                    counts[split] += 1
                for s, rr in batches.items():
                    if rr:
                        writers[s].write_table(pa.Table.from_pylist(rr, schema=schema))
            print("inkling rows processed", len(seen), flush=True)
    assert len(seen) == 15284
    for s in writers:
        (dest / (s + ".partial")).replace(dest / (s + ".arrow"))
    (dest / "rows.tmp").replace(dest / "row_manifest.jsonl")
    (dest / "DATA_COMPLETE.json").write_text(
        json.dumps(
            dict(
                rows=dict(counts),
                over_cap=dict(over),
                source_rows=len(seen),
                recipe_a_steps_per_epoch=math.ceil(counts["train"] / 32),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=ASSETS / "Checkpoints/Inkling-2-Mini-Base/base")
    ap.add_argument("--source-parquet", type=Path, default=ASSETS / "Data/801/source/train.parquet")
    ap.add_argument("--ouro-prompt", type=Path, default=REPO_ROOT / "Config/prompts/chatml_prompt.json")
    ap.add_argument("--length-audit", type=Path, default=ASSETS / "Data/801/ouro/DATA_PLAN.json")
    ap.add_argument("--out-dir", type=Path, default=ASSETS / "Data/801/ink")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (args.out_dir / "DATA_COMPLETE.json").exists():
            prepare_inkling(
                model_dir=args.model_dir,
                source_parquet=args.source_parquet,
                ouro_prompt_json=args.ouro_prompt,
                length_audit_json=args.length_audit,
                out_dir=args.out_dir,
            )


if __name__ == "__main__":
    main()
