"""Sample or score the six fixed 801 evaluation sets. Run from the repository root."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
# Number of questions and independent samples per question, in reporting order.
SETS = {"aime26": (30, 32), "hmmt_feb_2025": (30, 32), "hmmt_nov_2025": (30, 32),
        "hmmt_feb_2026": (33, 32), "imo": (400, 8), "diamond": (198, 8)}
SYSTEM = "You are a helpful assistant."
MATH = r"Reason step by step. Put your final answer in \boxed{}. Stop after your final answer."
VARIANTS = ("original", "loopres", "loopres_growth", "glm54", "glm54_growth")
PROMPT_TEMPLATE_PATH = ROOT.parent / "Config/prompts/chatml_prompt.json"
_PROMPT_CACHE = None


def _load_train_prompt():
    global _PROMPT_CACHE
    if _PROMPT_CACHE is None:
        p = PROMPT_TEMPLATE_PATH
        if not p.is_file():
            p = ROOT.parent / "Data/801/ouro/PROMPT.json"
        _PROMPT_CACHE = json.loads(p.read_text(encoding="utf-8"))
    return _PROMPT_CACHE


def questions(assets, task):
    if task == "aime26":
        records = json.loads((assets / "aime26/nanbeige.json").read_text())
        prefix = SYSTEM + "\n\nQuestion: " + MATH + "\n\n"
        suffix = "\n\nAnswer:\n"
        rows = {}
        for row in records:
            text = row["prompt_text"]
            if not text.startswith(prefix) or not text.endswith(suffix):
                raise ValueError("Unexpected AIME archive prompt")
            q = row["question_index"]
            value = (text[len(prefix):-len(suffix)], row["gold"])
            if rows.setdefault(q, value) != value:
                raise ValueError(f"Inconsistent AIME question {q}")
    else:
        records = json.loads((assets / "questions.json").read_text())
        rows = {}
        for row in records:
            if row["task"] == task:
                q = row["q"]
                if q in rows:
                    raise ValueError(f"Duplicate question {task}/{q}")
                rows[q] = (row["question"], row["gold"])
    if sorted(rows) != list(range(SETS[task][0])) or any(not t or not g for t, g in rows.values()):
        raise ValueError(f"Incomplete question set for {task}")
    return [rows[q] for q in sorted(rows)]


def prompt(task, question):
    """Render the exact verbatim ChatML training prompt (matches sft801.prepare & eval_qwen_tp)."""
    tpl = _load_train_prompt()
    return tpl["input_prefix"] + question.strip() + tpl["input_suffix"]


def atomic_json(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


@contextmanager
def lock(path):
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        yield


def cases(rows, repeats, smoke):
    for q, (question, gold) in enumerate(rows[:1] if smoke else rows):
        for repeat in range(1 if smoke else repeats):
            yield q, repeat, 42 + 100*q + repeat, question, gold


def signature(task, rows):
    return hashlib.sha256(json.dumps([(prompt(task, q), g) for q, g in rows],
                                     ensure_ascii=False).encode()).hexdigest()


def sample(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sft801.infer import generate, offload_mlps, stop_ids
    torch.manual_seed(42)
    if args.checkpoint:
        path = args.checkpoint.resolve(strict=True)
        if args.final_only:
            state = json.loads((path / "trainer.json").read_text())
            recipe = state["plan"]["recipe"]
            updates = (state["plan"]["rows"] + recipe["global_batch"] - 1) // recipe["global_batch"]
            if state["step"] != updates * recipe["epochs"]:
                raise ValueError(f"{path} is not the final training step")
        model, info = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True,
                         dtype=torch.bfloat16, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"Incomplete checkpoint load: {info}")
        source = {"checkpoint": str(path)}
    else:
        from sft801.train import load_model
        model, path = load_model(SimpleNamespace(model=args.init_model, variant=args.variant,
                                                init=None, source=None))
        source = {"initialization": args.init_model, "variant": args.variant, "source": str(path)}
    tok = AutoTokenizer.from_pretrained(path, config=model.config)
    if not args.smoke and int(model.config.max_position_embeddings) < 36864:
        model.config.max_position_embeddings = 36864
    model.eval()
    if args.cpu_offload:
        offload_mlps(model, args.device)
    else:
        model.to(args.device)
    stops = stop_ids(model, tok, path)
    for task in args.bench:
        rows = questions(args.assets, task)
        dest = args.output / task
        dest.mkdir(parents=True, exist_ok=True)
        manifest = dict(protocol=1, task=task, source=source, dataset_sha256=signature(task, rows),
                        repeats=SETS[task][1], seed="42 + 100*q + repeat", temperature=1., top_p=.7,
                        top_k=None, dtype="bfloat16", max_new_tokens=2 if args.smoke else 32768,
                        context=int(model.config.max_position_embeddings), smoke=args.smoke, shards=args.shards)
        if args.batch_size > 1:
            manifest.update(sample_batch_size=args.batch_size, shard_layout="repeat-block")
        with lock(dest / ".manifest.lock"):
            meta = dest / "manifest.json"
            if meta.exists() and json.loads(meta.read_text()) != manifest:
                raise ValueError(f"Incompatible settings in {dest}; choose a separate output directory")
            atomic_json(meta, manifest)
        with lock(dest / f".shard-{args.shard}.lock"):
            repeats = 1 if args.smoke else SETS[task][1]
            blocks = (repeats + args.batch_size - 1) // args.batch_size
            for q, (question, _) in enumerate(rows[:1] if args.smoke else rows):
                for block, start in enumerate(range(0, repeats, args.batch_size)):
                    if (q * blocks + block) % args.shards != args.shard:
                        continue
                    pending = [r for r in range(start, min(start + args.batch_size, repeats))
                               if not (dest / f"q{q:04}-r{r:02}.json").is_file()]
                    if not pending:
                        continue
                    ids = tok(prompt(task, question), return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
                    budget = manifest["max_new_tokens"]
                    seeds = [42 + 100*q + r for r in pending]
                    if args.batch_size == 1:
                        torch.manual_seed(seeds[0])
                        answers = [generate(model, ids, budget, 1., .7, stops, include_stop=True)]
                    else:
                        from sft801.batch_decode import sample_batch
                        answers = sample_batch(model, ids, seeds, budget, stops)
                    for repeat, seed, tokens in zip(pending, seeds, answers, strict=True):
                        atomic_json(dest / f"q{q:04}-r{repeat:02}.json",
                                    dict(task=task, q=q, repeat=repeat, seed=seed,
                                         text=tok.decode(tokens, skip_special_tokens=True),
                                         response_tokens=len(tokens), prompt_tokens=ids.size(1),
                                         effective_budget=budget,
                                         finish_reason="stop" if tokens and tokens[-1] in stops else "length"))
        print(f"{task} shard {args.shard}/{args.shards} finished", flush=True)


def score(args):
    from sft801.benchmark_score import grade
    for task in args.bench:
        dest = args.output / task
        rows = questions(args.assets, task)
        meta = json.loads((dest / "manifest.json").read_text())
        if meta["dataset_sha256"] != signature(task, rows):
            raise ValueError(f"Gold or prompt mismatch for {task}")
        scores = []
        total_tokens = 0
        expected = 0
        for q, repeat, seed, _, gold in cases(rows, SETS[task][1], meta["smoke"]):
            expected += 1
            item = dest / f"q{q:04}-r{repeat:02}.json"
            if not item.exists():
                continue
            row = json.loads(item.read_text())
            if (row["task"],row["q"],row["repeat"],row["seed"]) != (task,q,repeat,seed):
                raise ValueError(f"Unexpected response identity in {item}")
            correct, review = grade(task, row["text"], gold)
            scores.append(dict(q=q, repeat=repeat, seed=seed, correct=correct, needs_review=review))
            total_tokens += row["response_tokens"]
        n = len(scores)
        num = sum(s["correct"] for s in scores)
        result = dict(task=task, smoke=meta["smoke"], scored=n, expected=expected, correct=num,
                      accuracy=num/n if n else None, mean_response_tokens=total_tokens/n if n else None,
                      needs_review=sum(s["needs_review"] for s in scores))
        atomic_json(dest / "scores.json", dict(summary=result, samples=scores))
        print(json.dumps(result), flush=True)
        if n != expected and not args.allow_partial:
            raise ValueError(f"Incomplete {task}: {n}/{expected}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for action in ("generate", "score"):
        p = sub.add_parser(action)
        p.add_argument("--assets", type=Path, default=ROOT.parent / "Data/eval")
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--bench", nargs="+", choices=SETS, default=list(SETS))
        if action == "score":
            p.add_argument("--allow-partial", action="store_true")
            continue
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--checkpoint", type=Path, help="SFT Hugging Face export including tokenizer")
        source.add_argument("--init-model", choices=json.loads((ROOT/"sft801/recipe.json").read_text())["models"])
        p.add_argument("--variant", choices=VARIANTS, help="Only for initialization, before SFT")
        p.add_argument("--device", default="cuda")
        p.add_argument("--cpu-offload", action="store_true")
        p.add_argument("--batch-size", type=int, default=1, help="Concurrent samples of the same question per shard")
        p.add_argument("--final-only", action="store_true", help="Require the last full 801 training update")
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--shards", type=int, default=1)
        p.add_argument("--smoke", action="store_true", help="First question, one draw, two output tokens per dataset")
    args = ap.parse_args()
    if args.action == "score":
        score(args)
        return
    if bool(args.init_model) != bool(args.variant) or not 0 <= args.shard < args.shards:
        ap.error("Supply --variant with --init-model only, and 0 <= --shard < --shards")
    if args.batch_size < 1 or (args.final_only and not args.checkpoint):
        ap.error("--batch-size must be positive and --final-only requires --checkpoint")
    sample(args)


if __name__ == "__main__":
    main()
