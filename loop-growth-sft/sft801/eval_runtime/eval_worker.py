"""Unified high-throughput 801 benchmark evaluator for Qwen3-4B-Base and Qwen3.5-2B-Base checkpoints.

Supports four parity-verified ultra-fast execution backends under a single 801 output/scoring contract:
  1. vllm_native         : Qwen3-4B-Base/original and Qwen3.5-2B-Base/original (vLLM 0.26.0 V2 + async_sched + mamba_fp32).
  2. vllm_loopres        : Qwen3-4B-Base/{loopres,loopres_growth} (PerfLoopV2Dense FULL CUDA Graph + V2 + FLASHINFER).
  3. vllm_loopres_hybrid : Qwen3.5-2B-Base/{loopres,loopres_growth} (PerfLoopV2Hybrid + mamba_ssm_cache_dtype=float32).
  4. glm54_paged         : Qwen3-4B-Base/{glm54,glm54_growth} (B=24 CUDA Graph CB) and
                           Qwen3.5-2B-Base/{glm54,glm54_growth} (B=80 Triton conv1d + Paged-KV CB).
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # loop-growth-sft
ASSET_ROOT = Path(os.environ.get("LOOP_ROOT", str(REPO.parent)))
ASSETS_DEFAULT = ASSET_ROOT / "Data/eval"
QWEN_BASE_ROOT = Path(os.environ.get("QWEN_BASE_ROOT", str(REPO / "LoopRes/checkpoints")))
BASE_MODELS = {
    "Qwen3-4B-Base": QWEN_BASE_ROOT / "Qwen3-4B-Base",
    "Qwen3.5-2B-Base": QWEN_BASE_ROOT / "Qwen3.5-2B-Base",
}
SIDE_SUBSTRS = (
    "_loop_key",
    "_content_key",
    "_content_norm",
    "prelude_key",
    "block_keys",
    "update_keys",
    "output_loop_key",
    "output_content_key",
    "output_content_norm",
)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from sft801.benchmarks import SETS, atomic_json, lock, prompt, questions, signature


def engine_for(model_name: str, variant: str) -> str:
    if variant == "original":
        return "vllm_native"
    if variant in ("loopres", "loopres_growth"):
        if model_name == "Qwen3-4B-Base":
            return "vllm_loopres"
        if variant == "loopres" or os.environ.get("ALLOW_Q35_LG_VLLM", "1") == "1":
            return "vllm_loopres_hybrid"
        return "hf_cached"
    if variant in ("glm54", "glm54_growth"):
        return "glm54_paged"
    return "hf_cached"


def verify_step_525(ckpt_dir: Path) -> dict:
    real = ckpt_dir.resolve(strict=True)
    meta = json.loads((real / "trainer.json").read_text())
    if meta.get("step") != 525:
        raise ValueError(f"Checkpoint {real} is at step {meta.get('step')}, expected 525")
    idx = real / "model.safetensors.index.json"
    if idx.is_file():
        shards = set(json.loads(idx.read_text())["weight_map"].values())
        if not all((real / s).is_file() and (real / s).stat().st_size > 0 for s in shards):
            raise ValueError(f"Missing or empty safetensors shard in {real}")
    elif not ((real / "model.safetensors").is_file() and (real / "model.safetensors").stat().st_size > 0):
        raise ValueError(f"Missing model.safetensors in {real}")
    return meta


def stop_ids_from_files(ckpt_dir: Path, tok) -> list[int]:
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    eos = cfg.get("eos_token_id")
    if eos is None and "text_config" in cfg:
        eos = cfg["text_config"].get("eos_token_id")
    gcfg_path = ckpt_dir / "generation_config.json"
    if gcfg_path.is_file():
        gcfg = json.loads(gcfg_path.read_text())
        if gcfg.get("eos_token_id") is not None:
            eos = gcfg["eos_token_id"]
    ids = set(eos if isinstance(eos, list) else [eos])
    ids.update([tok.eos_token_id, tok.get_vocab().get("<|im_end|>")])
    return sorted(int(i) for i in ids if i is not None)


def checkpoint_context(ckpt_dir: Path) -> int:
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    if "max_position_embeddings" in cfg:
        return int(cfg["max_position_embeddings"])
    return int(cfg["text_config"]["max_position_embeddings"])


def _link_tokenizer_from_base(base_dir: Path, native_dir: Path):
    for p in sorted(base_dir.iterdir()):
        if p.is_file() and p.name.startswith(
            ("tokenizer", "vocab", "merges", "special_tokens", "added_tokens", "chat_template")
        ):
            dst = native_dir / p.name
            if not dst.exists():
                dst.symlink_to(p.resolve())


def _iter_safetensor_files(folder: Path) -> dict[str, Path]:
    idx = folder / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text())["weight_map"]
        return {k: (folder / v).resolve(strict=True) for k, v in wm.items()}
    single = (folder / "model.safetensors").resolve(strict=True)
    from safetensors import safe_open
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def prepare_vllm_stage(model_name: str, variant: str, ckpt_dir: Path, scratch_root: Path):
    real = ckpt_dir.resolve(strict=True)
    base_dir = BASE_MODELS[model_name].resolve(strict=True)
    native = scratch_root / "native"
    native.mkdir(parents=True, exist_ok=True)
    _link_tokenizer_from_base(base_dir, native)
    orig_ctx = checkpoint_context(real)

    if model_name == "Qwen3-4B-Base" and variant == "original":
        eval_ctx = max(orig_ctx, 36864)
        for p in sorted(real.iterdir()):
            if p.is_file() and (p.suffix == ".safetensors" or p.name in ("generation_config.json", "model.safetensors.index.json")):
                dst = native / p.name
                if not dst.exists():
                    dst.symlink_to(p)
        cfg = json.loads((real / "config.json").read_text())
        cfg["max_position_embeddings"] = eval_ctx
        (native / "config.json").write_text(json.dumps(cfg, indent=2))
        return native, eval_ctx, 36864

    if model_name == "Qwen3.5-2B-Base" and variant == "original":
        base_cfg = json.loads((base_dir / "config.json").read_text())
        (native / "config.json").write_text(json.dumps(base_cfg, indent=2))
        trained_map = _iter_safetensor_files(real)
        base_map = _iter_safetensor_files(base_dir)
        shard_links = {}
        weight_map = {}

        def alias_for(prefix: str, src_file: Path) -> str:
            key = (prefix, str(src_file))
            if key not in shard_links:
                alias = f"{prefix}-{len(shard_links):03d}-{src_file.name}"
                (native / alias).symlink_to(src_file)
                shard_links[key] = alias
            return shard_links[key]

        lm_count = 0
        vis_count = 0
        for k, fpath in trained_map.items():
            if k.startswith("model.language_model."):
                weight_map[k] = alias_for("trained", fpath)
                lm_count += 1
        for k, fpath in base_map.items():
            if k.startswith("model.visual."):
                weight_map[k] = alias_for("basevis", fpath)
                vis_count += 1
        if lm_count == 0 or vis_count == 0:
            raise ValueError(f"Unexpected Qwen3.5 key split: lm={lm_count}, visual={vis_count}")
        (native / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2)
        )
        return native, orig_ctx, 36864

    if variant in ("loopres", "loopres_growth"):
        from safetensors import safe_open
        from safetensors.torch import save_file

        cfg = json.loads((real / "config.json").read_text())
        a, b = cfg["loop_layers"]
        steps = int(cfg["steps"])
        blocks = int(cfg["attn_res_blocks"])
        prev = int(cfg["previous_step"])
        grown = bool(cfg["independent_core"])
        eps = float(cfg["rms_norm_eps"])
        n = int(cfg["num_hidden_layers"])
        layout = list(range(n)) if grown else (list(range(a)) + list(range(a, b)) * steps + list(range(b, n)))

        tmap = _iter_safetensor_files(real)
        by_file = {}
        for k, fp in tmap.items():
            if any(s in k for s in SIDE_SUBSTRS):
                by_file.setdefault(fp, []).append(k)
        side = {}
        for fp, keys in by_file.items():
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in keys:
                    side[k] = f.get_tensor(k).detach().contiguous().cpu()
        if "model.output_loop_key" not in side:
            raise ValueError(f"Missing LoopRes side-read parameters in {real}")

        artifact = scratch_root / "artifact"
        artifact.mkdir(parents=True, exist_ok=True)
        save_file(side, str(artifact / "reads.safetensors"))
        (artifact / "layout.json").write_text(
            json.dumps(dict(a=a, b=b, steps=steps, blocks=blocks, prev=prev, grown=grown, eps=eps, layout=layout), indent=2)
        )
        os.environ["LOOP_EVAL_ARTIFACT"] = str(artifact)

        base_cfg = json.loads((base_dir / "config.json").read_text())
        if model_name == "Qwen3-4B-Base":
            for p in sorted(real.iterdir()):
                if p.is_file() and (p.suffix == ".safetensors" or p.name == "model.safetensors.index.json"):
                    dst = native / p.name
                    if not dst.exists():
                        dst.symlink_to(p)
            base_cfg["num_hidden_layers"] = len(layout)
            if base_cfg.get("layer_types"):
                base_cfg["layer_types"] = [base_cfg["layer_types"][i % len(base_cfg["layer_types"])] for i in layout]
            eval_ctx = max(orig_ctx, 36864)
            base_cfg["max_position_embeddings"] = eval_ctx
            base_cfg["architectures"] = ["PerfLoopV2Dense"]
            (native / "config.json").write_text(json.dumps(base_cfg, indent=2))
            return native, eval_ctx, 36864
        else:  # Qwen3.5-2B-Base Hybrid LoopRes
            text = base_cfg["text_config"]
            orig_types = text["layer_types"]
            text["num_hidden_layers"] = len(layout)
            text["layer_types"] = cfg["layer_types"] if grown else [orig_types[i] for i in layout]
            base_cfg["architectures"] = ["PerfLoopV2Hybrid"]
            (native / "config.json").write_text(json.dumps(base_cfg, indent=2))
            base_map = _iter_safetensor_files(base_dir)
            links, wm = {}, {}

            def alias_for(pref: str, src: Path):
                key = (pref, str(src))
                if key not in links:
                    al = f"{pref}-{len(links):03d}-{src.name}"
                    (native / al).symlink_to(src)
                    links[key] = al
                return links[key]

            for k, fp in tmap.items():
                wm[k] = alias_for("trained", fp)
            for k, fp in base_map.items():
                if k.startswith("model.visual."):
                    wm[k] = alias_for("basevis", fp)
            (native / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}, indent=2))
            return native, orig_ctx, 36864

    raise ValueError(f"Unsupported vLLM staging combination: {model_name}/{variant}")


def ensure_manifest(dest: Path, ckpt_real: Path, task: str, rows: list, orig_ctx: int, shards: int, smoke: bool):
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        protocol=1,
        task=task,
        source={"checkpoint": str(ckpt_real)},
        dataset_sha256=signature(task, rows),
        repeats=SETS[task][1],
        seed="42 + 100*q + repeat",
        temperature=1.0,
        top_p=0.7,
        top_k=None,
        dtype="bfloat16",
        max_new_tokens=2 if smoke else 32768,
        context=orig_ctx,
        smoke=smoke,
        shards=shards,
        sample_batch_size=8,
        shard_layout="repeat-block",
    )
    invariant_keys = (
        "protocol", "task", "dataset_sha256", "repeats", "seed",
        "temperature", "top_p", "top_k", "dtype", "max_new_tokens", "context", "smoke",
    )
    with lock(dest / ".manifest.lock"):
        meta_path = dest / "manifest.json"
        if meta_path.is_file():
            existing = json.loads(meta_path.read_text())
            for k in invariant_keys:
                if existing.get(k) != manifest[k]:
                    raise ValueError(f"Manifest mismatch on {k} in {dest}: {existing.get(k)} != {manifest[k]}")
        else:
            atomic_json(meta_path, manifest)
    return manifest


def collect_shard_items(dest: Path, task: str, rows: list, tok, orig_ctx: int, shard: int, shards: int, smoke: bool, rebalance_pending: bool = False):
    repeats = 1 if smoke else SETS[task][1]
    max_new = 2 if smoke else 32768
    blocks = (repeats + 7) // 8
    block_work = []
    prompt_cache = {}
    if rebalance_pending:
        by_q = {}
        for q, (question, _) in enumerate(rows[:1] if smoke else rows):
            for r in range(repeats):
                if (q * repeats + r) % shards != shard:
                    continue
                if (dest / f"q{q:04}-r{r:02}.json").is_file():
                    continue
                if q not in prompt_cache:
                    pids = tok(prompt(task, question), add_special_tokens=False)["input_ids"]
                    budget = max_new
                    prompt_cache[q] = (pids, budget)
                by_q.setdefault(q, []).append((r, 42 + 100 * q + r))
        for q in sorted(by_q):
            pids, budget = prompt_cache[q]
            block_work.append((q, pids, budget, by_q[q]))
        return block_work
    for q, (question, _) in enumerate(rows[:1] if smoke else rows):
        for block, start in enumerate(range(0, repeats, 8)):
            if (q * blocks + block) % shards != shard:
                continue
            pending = [
                (r, 42 + 100 * q + r)
                for r in range(start, min(start + 8, repeats))
                if not (dest / f"q{q:04}-r{r:02}.json").is_file()
            ]
            if not pending:
                continue
            if q not in prompt_cache:
                pids = tok(prompt(task, question), add_special_tokens=False)["input_ids"]
                budget = max_new
                prompt_cache[q] = (pids, budget)
            pids, budget = prompt_cache[q]
            block_work.append((q, pids, budget, pending))
    return block_work


def run_vllm(args, ckpt_real: Path, eng_name: str):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    scratch = Path(tempfile.mkdtemp(prefix=f"vllm-eval-{args.shard}-", dir="/tmp"))
    try:
        native_path, orig_ctx, vllm_max_len = prepare_vllm_stage(args.model, args.variant, ckpt_real, scratch)
        tok = AutoTokenizer.from_pretrained(str(native_path), trust_remote_code=True)
        stops = stop_ids_from_files(ckpt_real, tok)
        stop_set = set(stops)

        total_pending = 0
        per_task_work = {}
        for task in args.bench:
            rows = questions(args.assets, task)
            dest = args.output / task
            ensure_manifest(dest, ckpt_real, task, rows, orig_ctx, args.shards, args.smoke)
            work = collect_shard_items(dest, task, rows, tok, orig_ctx, args.shard, args.shards, args.smoke)
            per_task_work[task] = (dest, work)
            total_pending += sum(len(p) for _, _, _, p in work)

        if total_pending == 0:
            print(f"[{eng_name} shard {args.shard}/{args.shards}] all tasks already complete", flush=True)
            return

        extra = {}
        if args.model == "Qwen3-4B-Base":
            extra["attention_backend"] = "FLASHINFER"
            extra["async_scheduling"] = True
            bt = 16384 if args.variant == "original" else 8192
        else:  # Qwen3.5-2B-Base
            extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
            extra["mamba_ssm_cache_dtype"] = "float32"
            if args.variant == "original":
                extra["async_scheduling"] = True
                bt = 16384
            else:
                bt = 8192

        if args.capture_logprobs:
            extra["max_logprobs"] = -1

        llm = LLM(
            model=str(native_path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=vllm_max_len,
            max_num_seqs=64,
            max_num_batched_tokens=bt,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.95,
            seed=42,
            trust_remote_code=True,
            generation_config="vllm",
            **extra,
        )

        if args.capture_logprobs:
            import numpy as np
            rows0 = questions(args.assets, args.bench[0])
            p0 = tok(prompt(args.bench[0], rows0[0][0]), add_special_tokens=False)["input_ids"][:256]
            res = llm.generate(
                [{"prompt_token_ids": p0}],
                [SamplingParams(seed=42, temperature=1.0, top_p=0.7, top_k=-1, ignore_eos=True, max_tokens=3, logprobs=-1)],
                use_tqdm=False,
            )[0].outputs[0]
            lps = []
            for lp in res.logprobs:
                vec = np.full(max(lp) + 1, -np.inf, np.float32)
                for k, v in lp.items():
                    vec[k] = v.logprob
                lps.append(vec)
            np.save(args.capture_logprobs, np.stack(lps))
            atomic_json(
                Path(str(args.capture_logprobs) + ".meta.json"),
                {"prompt_ids": p0, "generated_ids": list(res.token_ids), "stops": stops},
            )

        for task in args.bench:
            dest, work = per_task_work[task]
            if not work:
                print(f"[{eng_name} shard {args.shard}/{args.shards}] {task}: 0 pending", flush=True)
                continue
            with lock(dest / f".shard-{args.shard}.lock"):
                rows = questions(args.assets, task)
                work = collect_shard_items(dest, task, rows, tok, orig_ctx, args.shard, args.shards, args.smoke)
                requests = {}
                for q, pids, budget, pending in work:
                    for repeat, seed in pending:
                        req_id = f"{task}-q{q:04}-r{repeat:02}"
                        requests[req_id] = (q, repeat, seed, pids, budget)
                        params = SamplingParams(
                            n=1,
                            temperature=1.0,
                            top_p=0.7,
                            top_k=-1,
                            seed=seed,
                            max_tokens=budget,
                            stop_token_ids=stops,
                            detokenize=False,
                            output_kind=RequestOutputKind.DELTA,
                        )
                        llm.llm_engine.add_request(req_id, {"prompt_token_ids": pids}, params)

                if not requests:
                    continue
                acc_ids = {k: [] for k in requests}
                t_start = t_last = time.monotonic()
                produced = completed = 0
                target_n = len(requests)
                while llm.llm_engine.has_unfinished_requests():
                    for item in llm.llm_engine.step():
                        rk = item.request_id
                        out = item.outputs[0]
                        if out.token_ids:
                            acc_ids[rk].extend(out.token_ids)
                            produced += len(out.token_ids)
                        if not item.finished:
                            continue
                        resp_ids = acc_ids.pop(rk)
                        q, repeat, seed, pids, budget = requests[rk]
                        ended = bool(resp_ids and resp_ids[-1] in stop_set) or out.finish_reason == "stop"
                        atomic_json(
                            dest / f"q{q:04}-r{repeat:02}.json",
                            dict(
                                task=task, q=q, repeat=repeat, seed=seed,
                                text=tok.decode(resp_ids, skip_special_tokens=True),
                                response_tokens=len(resp_ids), prompt_tokens=len(pids),
                                effective_budget=budget, finish_reason="stop" if ended else "length",
                            ),
                        )
                        completed += 1
                    now = time.monotonic()
                    if now - t_last >= 30 or completed == target_n:
                        tps = produced / max(0.001, now - t_start)
                        atomic_json(
                            dest / f"progress-shard-{args.shard:02d}.json",
                            dict(
                                completed=completed, target=target_n,
                                output_tokens=produced, output_tps=round(tps, 2), engine=eng_name,
                            ),
                        )
                        print(
                            f"[{eng_name} {args.model}/{args.variant} shard {args.shard}/{args.shards}] "
                            f"{task}: {completed}/{target_n} done, tokens={produced}, tps={tps:.1f}",
                            flush=True,
                        )
                        t_last = now
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run_glm54_paged(args, ckpt_real: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sft801.infer import stop_ids
    from glm54_paged_runner import generate_continuous_batch, verify_glm54_paged_parity

    torch.manual_seed(42)
    orig_ctx = checkpoint_context(ckpt_real)
    tok = AutoTokenizer.from_pretrained(str(ckpt_real), trust_remote_code=True)

    per_task_work = {}
    total_pending = 0
    needed_max_seq = 33792
    for task in args.bench:
        rows = questions(args.assets, task)
        dest = args.output / task
        ensure_manifest(dest, ckpt_real, task, rows, orig_ctx, args.shards, args.smoke)
        work = collect_shard_items(dest, task, rows, tok, orig_ctx, args.shard, args.shards, args.smoke, rebalance_pending=args.rebalance_pending)
        per_task_work[task] = (dest, rows)
        total_pending += sum(len(p) for _, _, _, p in work)
        for _, pids, budget, _ in work:
            needed_max_seq = max(needed_max_seq, len(pids) + budget + 256)

    if total_pending == 0:
        print(f"[glm54_paged shard {args.shard}/{args.shards}] all tasks already complete", flush=True)
        return

    model, info = AutoModelForCausalLM.from_pretrained(
        str(ckpt_real), trust_remote_code=True, dtype=torch.bfloat16, output_loading_info=True
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise ValueError(f"Incomplete checkpoint load on {ckpt_real}: {info}")
    model = model.eval().cuda()
    stops = sorted(stop_ids(model, tok, ckpt_real))
    stop_set = set(stops)

    is_q35 = (args.model == "Qwen3.5-2B-Base")
    max_batch = 80 if is_q35 else 24
    use_cg = False if is_q35 else True
    max_seq = max(36864, ((needed_max_seq + 255) // 256) * 256)

    first_rows = questions(args.assets, args.bench[0])
    sample_pids = tok(prompt(args.bench[0], first_rows[0][0]), add_special_tokens=False)["input_ids"]
    engine, parity = verify_glm54_paged_parity(model, sample_pids, max_batch=max_batch, use_cudagraph=use_cg, kv_mem_frac=0.82, max_seq=max_seq)
    if args.shard == 0:
        atomic_json(args.output / "parity_glm54_paged.json", parity)
    print(f"[glm54_paged {args.model}/{args.variant} shard {args.shard}] max_seq={max_seq} parity verified: {parity}", flush=True)

    for task in args.bench:
        dest, rows = per_task_work[task]
        lock_name = f".rebal-shard-{args.shard}.lock" if args.rebalance_pending else f".shard-{args.shard}.lock"
        with lock(dest / lock_name):
            work = collect_shard_items(dest, task, rows, tok, orig_ctx, args.shard, args.shards, args.smoke, rebalance_pending=args.rebalance_pending)
            if not work:
                continue
            items = []
            for q, pids, budget, pending in work:
                for repeat, seed in pending:
                    items.append(dict(q=q, repeat=repeat, seed=seed, pids=pids, budget=budget))

            def on_complete(it, tokens, ended):
                atomic_json(
                    dest / f"q{it['q']:04}-r{it['repeat']:02}.json",
                    dict(
                        task=task, q=it["q"], repeat=it["repeat"], seed=it["seed"],
                        text=tok.decode(tokens, skip_special_tokens=True),
                        response_tokens=len(tokens), prompt_tokens=len(it["pids"]),
                        effective_budget=it["budget"], finish_reason="stop" if ended else "length",
                    ),
                )

            def on_progress(**kw):
                prog_name = f"progress-rebal-shard-{args.shard:02d}.json" if args.rebalance_pending else f"progress-shard-{args.shard:02d}.json"
                atomic_json(
                    dest / prog_name,
                    dict(
                        completed=kw["completed"], target=kw["target"],
                        output_tokens=kw["produced"], output_tps=round(kw["tps"], 2),
                        active_slots=kw["active_slots"], kv_used_pct=kw["kv_used_pct"],
                        preemptions=kw["preemptions"], engine="glm54_paged", parity_method=parity["method"],
                    ),
                )
                print(
                    f"[glm54_paged {args.model}/{args.variant} shard {args.shard}/{args.shards}] "
                    f"{task}: {kw['completed']}/{kw['target']} done, active={kw['active_slots']}/{max_batch}, "
                    f"kv={kw['kv_used_pct']}%, tokens={kw['produced']}, tps={kw['tps']:.1f}",
                    flush=True,
                )

            stats = generate_continuous_batch(
                engine, items, stop_set, on_complete=on_complete, on_progress=on_progress,
                admit_reserve_blocks=(32 if not is_q35 else 16),
            )
            print(f"[glm54_paged {args.model}/{args.variant} shard {args.shard}] {task} FINISHED: {stats}", flush=True)


def run_hf_cached(args, ckpt_real: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import loopres  # noqa: F401
    from sft801.infer import stop_ids
    from hf_optim import sample_batch_fast, verify_and_install_hf_optim

    torch.manual_seed(42)
    orig_ctx = checkpoint_context(ckpt_real)
    tok = AutoTokenizer.from_pretrained(str(ckpt_real), trust_remote_code=True)

    per_task_work = {}
    total_pending = 0
    for task in args.bench:
        rows = questions(args.assets, task)
        dest = args.output / task
        ensure_manifest(dest, ckpt_real, task, rows, orig_ctx, args.shards, args.smoke)
        work = collect_shard_items(dest, task, rows, tok, orig_ctx, args.shard, args.shards, args.smoke)
        per_task_work[task] = (dest, rows)
        total_pending += sum(len(p) for _, _, _, p in work)

    if total_pending == 0:
        print(f"[hf_cached shard {args.shard}/{args.shards}] all tasks already complete", flush=True)
        return

    model, info = AutoModelForCausalLM.from_pretrained(
        str(ckpt_real), trust_remote_code=True, dtype=torch.bfloat16, output_loading_info=True
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise ValueError(f"Incomplete checkpoint load on {ckpt_real}: {info}")
    model = model.eval().cuda()
    stops = sorted(stop_ids(model, tok, ckpt_real))
    stop_set = set(stops)
    stop_tensor = torch.tensor(stops, device="cuda", dtype=torch.long)

    first_rows = questions(args.assets, args.bench[0])
    sample_pids = tok(prompt(args.bench[0], first_rows[0][0]), add_special_tokens=False)["input_ids"]
    parity = verify_and_install_hf_optim(model, args.variant, sample_pids)
    if args.shard == 0:
        atomic_json(args.output / "parity_hf_optim.json", parity)
    print(f"[hf_cached {args.model}/{args.variant} shard {args.shard}] parity verified: {parity}", flush=True)

    for task in args.bench:
        dest, rows = per_task_work[task]
        with lock(dest / f".shard-{args.shard}.lock"):
            work = collect_shard_items(dest, task, rows, tok, orig_ctx, args.shard, args.shards, args.smoke)
            if not work:
                continue
            target_n = sum(len(p) for _, _, _, p in work)
            completed = 0
            produced = 0
            t_start = time.monotonic()
            for q, pids, budget, pending in work:
                seeds = [s for _, s in pending]
                seqs = sample_batch_fast(model, pids, seeds, budget, stop_tensor)
                for (repeat, seed), tokens in zip(pending, seqs):
                    ended = bool(tokens and tokens[-1] in stop_set)
                    atomic_json(
                        dest / f"q{q:04}-r{repeat:02}.json",
                        dict(
                            task=task, q=q, repeat=repeat, seed=seed,
                            text=tok.decode(tokens, skip_special_tokens=True),
                            response_tokens=len(tokens), prompt_tokens=len(pids),
                            effective_budget=budget, finish_reason="stop" if ended else "length",
                        ),
                    )
                    completed += 1
                    produced += len(tokens)
                elapsed = max(0.001, time.monotonic() - t_start)
                tps = produced / elapsed
                atomic_json(
                    dest / f"progress-shard-{args.shard:02d}.json",
                    dict(
                        completed=completed, target=target_n,
                        output_tokens=produced, output_tps=round(tps, 2),
                        engine="hf_cached", parity_method=parity["method"],
                    ),
                )
                print(
                    f"[hf_cached {args.model}/{args.variant} shard {args.shard}/{args.shards}] "
                    f"{task}: {completed}/{target_n} done, tokens={produced}, tps={tps:.1f}",
                    flush=True,
                )


def run_dry(args, ckpt_real: Path):
    eng = engine_for(args.model, args.variant)
    orig_ctx = checkpoint_context(ckpt_real)
    summary = {}
    for task in args.bench:
        rows = questions(args.assets, task)
        summary[task] = {"questions": len(rows), "repeats": SETS[task][1], "sha256": signature(task, rows)[:16]}
    report = dict(
        model=args.model, variant=args.variant, checkpoint=str(ckpt_real), step=525,
        engine=eng, context=orig_ctx, shard=args.shard, shards=args.shards, tasks=summary,
    )
    print("DRY_RUN_OK", json.dumps(report), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(BASE_MODELS))
    ap.add_argument("--variant", required=True, choices=("original", "loopres", "loopres_growth", "glm54", "glm54_growth"))
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--assets", type=Path, default=ASSETS_DEFAULT)
    ap.add_argument("--bench", nargs="+", choices=list(SETS), default=list(SETS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebalance-pending", action="store_true")
    ap.add_argument("--capture-logprobs", type=Path, default=None)
    args = ap.parse_args()

    if not 0 <= args.shard < args.shards:
        ap.error("Require 0 <= shard < shards")
    verify_step_525(args.checkpoint)
    ckpt_real = args.checkpoint.resolve(strict=True)
    if args.dry_run:
        run_dry(args, ckpt_real)
        return
    eng = engine_for(args.model, args.variant)
    if eng in ("vllm_native", "vllm_loopres", "vllm_loopres_hybrid"):
        run_vllm(args, ckpt_real, eng)
    elif eng == "glm54_paged":
        run_glm54_paged(args, ckpt_real)
    else:
        run_hf_cached(args, ckpt_real)


if __name__ == "__main__":
    main()
