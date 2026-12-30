#!/usr/bin/env python3
"""Continuous-batching atomic work-stealing train-prompt evaluator for the 8 paper Qwen3-4B & Qwen3.5-2B models."""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
REPO_QWEN = REPO_ROOT / "loop-growth-sft"
EVAL_RUNTIME = REPO_QWEN / "sft801/eval_runtime"
for p in (HERE, EVAL_RUNTIME, REPO_QWEN):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common_tp import (  # noqa: E402
    check_output_identity,
    BENCHES, CAP, LOOP_ROOT, OUT_ROOT, TEMPERATURE, TOP_P, TOTAL_CASES,
    GroupClaimer, atomic_write_json, build_groups, build_prompt_encoder,
    case_path, count_completed_cases, has_available_work,
)

CKPT_ROOT = Path(os.environ.get("QWEN_CKPT_ROOT", str(REPO_QWEN / "outputs/801")))
MODEL_SPECS = {
    "q3_original": ("Qwen3-4B-Base", "original"),
    "q3_loopres": ("Qwen3-4B-Base", "loopres"),
    "q3_loopres_growth": ("Qwen3-4B-Base", "loopres_growth"),
    "q35_original": ("Qwen3.5-2B-Base", "original"),
    "q35_loopres": ("Qwen3.5-2B-Base", "loopres"),
    "q35_loopres_growth": ("Qwen3.5-2B-Base", "loopres_growth"),
    "q35_glm54": ("Qwen3.5-2B-Base", "glm54"),
    "q35_glm54_growth": ("Qwen3.5-2B-Base", "glm54_growth"),
}


def run_vllm_ws(model_key: str, model_name: str, variant: str, ckpt_real: Path, out_dir: Path, worker_id: str, reclaim_stale_sec: float):
    import eval_worker as ew
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    groups, q_text = build_groups(BENCHES)
    claimer = GroupClaimer(out_dir, groups, worker_id, reclaim_stale_sec=reclaim_stale_sec)
    first = claimer.claim_next_group()
    if first is None:
        print(f"[{model_key}] worker={worker_id}: all groups claimed before vLLM init, exiting.", flush=True)
        return

    def _on_term(signum, frame):
        claimer.release_unfinished()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)
    scratch = Path(tempfile.mkdtemp(prefix=f"tp-vllm-{model_key}-", dir="/tmp"))
    try:
        native_path, orig_ctx, vllm_max_len = ew.prepare_vllm_stage(model_name, variant, ckpt_real, scratch)
        tok = AutoTokenizer.from_pretrained(str(native_path), trust_remote_code=True)
        stops = ew.stop_ids_from_files(ckpt_real, tok)
        stop_set = set(stops)

        enc = build_prompt_encoder("chatml", native_path)
        prompt_cache: dict[tuple[str, int], tuple[list[int], int]] = {}
        for k, qstr in q_text.items():
            pids = enc(qstr)
            budget = CAP
            if len(pids) + budget > vllm_max_len:
                raise ValueError(f"Prompt overflow on {model_key} {k}: plen={len(pids)}, budget={budget}, vllm_max={vllm_max_len}")
            prompt_cache[k] = (pids, budget)

        mpath = out_dir / "manifest.json"
        if not mpath.is_file():
            atomic_write_json(mpath, dict(
                model_key=model_key, model_name=model_name, variant=variant,
                checkpoint=str(ckpt_real), engine=ew.engine_for(model_name, variant),
                prompt_family="chatml", prompt_style="train_exact",
                temperature=TEMPERATURE, top_p=TOP_P, top_k=-1, max_new_tokens=CAP,
                context=orig_ctx, vllm_max_len=vllm_max_len, benches=BENCHES, total_cases=TOTAL_CASES,
            ))

        extra = {}
        if model_name == "Qwen3-4B-Base":
            extra["attention_backend"] = "FLASHINFER"
            extra["async_scheduling"] = True
            bt = 16384 if variant == "original" else 8192
        else:
            extra["limit_mm_per_prompt"] = {"image": 0, "video": 0}
            extra["mamba_ssm_cache_dtype"] = "float32"
            if variant == "original":
                extra["async_scheduling"] = True
                bt = 16384
            else:
                bt = 8192

        t0 = time.perf_counter()
        llm = LLM(
            model=str(native_path), dtype="bfloat16", tensor_parallel_size=1,
            max_model_len=vllm_max_len, max_num_seqs=64, max_num_batched_tokens=bt,
            enable_prefix_caching=False, gpu_memory_utilization=0.95, seed=42,
            trust_remote_code=True, generation_config="vllm", **extra,
        )
        print(f"[{model_key}] worker={worker_id} vLLM ready in {time.perf_counter()-t0:.1f}s (max_len={vllm_max_len})", flush=True)

        in_flight: dict[str, tuple[str, dict, list[int], int]] = {}
        acc_ids: dict[str, list[int]] = {}
        target_inflight = 80

        def enqueue_group(gid: str, rows: list[dict]):
            for r in rows:
                pids, budget = prompt_cache[(r["task"], r["q"])]
                req_id = f"{r['task']}_q{r['q']:04d}_r{r['repeat']:02d}"
                params = SamplingParams(
                    n=1, temperature=TEMPERATURE, top_p=TOP_P, top_k=-1, seed=int(r["seed"]),
                    max_tokens=budget, stop_token_ids=stops, detokenize=False, output_kind=RequestOutputKind.DELTA,
                )
                llm.llm_engine.add_request(req_id, {"prompt_token_ids": pids}, params)
                in_flight[req_id] = (gid, r, pids, budget)
                acc_ids[req_id] = []

        enqueue_group(*first)

        def top_up():
            while len(in_flight) < target_inflight and not claimer.exhausted:
                nxt = claimer.claim_next_group()
                if nxt is None:
                    break
                enqueue_group(*nxt)

        top_up()
        t_start = t_last = time.monotonic()
        produced = completed = 0

        while llm.llm_engine.has_unfinished_requests():
            for item in llm.llm_engine.step():
                key = item.request_id
                out = item.outputs[0]
                acc_ids[key].extend(out.token_ids)
                produced += len(out.token_ids)
                if not item.finished:
                    continue
                gid, r, pids, budget = in_flight.pop(key)
                resp_ids = acc_ids.pop(key)
                ended = bool(resp_ids and resp_ids[-1] in stop_set)
                rec = dict(
                    task=r["task"], model=model_key, index=int(r["index"]), q=int(r["q"]),
                    repeat=int(r["repeat"]), seed=int(r["seed"]), gold=r["gold"],
                    text=tok.decode(resp_ids, skip_special_tokens=True),
                    tokens=len(resp_ids), response_tokens=len(resp_ids),
                    prompt_tokens=len(pids), effective_budget=budget,
                    finish_reason="stop" if ended else "length", prompt_style="train_exact",
                )
                atomic_write_json(case_path(out_dir, r["task"], r["q"], r["repeat"]), rec)
                claimer.mark_case_done(gid, r["task"], r["q"], r["repeat"])
                completed += 1

            if len(in_flight) < 64 and not claimer.exhausted:
                top_up()

            now = time.monotonic()
            if now - t_last >= 30.0 or not in_flight:
                claimer.touch_active()
                gdone = count_completed_cases(out_dir, BENCHES)
                tps = produced / max(1e-3, now - t_start)
                print(
                    f"[{model_key}] worker={worker_id} done={completed} inflight={len(in_flight)} "
                    f"global={gdone}/{TOTAL_CASES} tokens={produced} tps={tps:.1f}",
                    flush=True,
                )
                t_last = now

        print(
            f"[{model_key}] worker={worker_id} FINISHED {completed} cases in {time.monotonic()-t_start:.1f}s "
            f"(global={count_completed_cases(out_dir, BENCHES)}/{TOTAL_CASES})",
            flush=True,
        )
    except BaseException:
        claimer.release_unfinished()
        raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run_glm54_paged_ws(model_key: str, model_name: str, variant: str, ckpt_real: Path, out_dir: Path, worker_id: str, reclaim_stale_sec: float):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import eval_worker as ew
    from sft801.infer import stop_ids
    from glm54_paged_runner import BLOCK_SIZE, _sample_top_p, verify_glm54_paged_parity

    groups, q_text = build_groups(BENCHES)
    claimer = GroupClaimer(out_dir, groups, worker_id, reclaim_stale_sec=reclaim_stale_sec)
    first = claimer.claim_next_group()
    if first is None:
        print(f"[{model_key}] worker={worker_id}: all groups claimed before glm54 load, exiting.", flush=True)
        return

    def _on_term(signum, frame):
        claimer.release_unfinished()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)

    try:
        torch.manual_seed(42)
        orig_ctx = ew.checkpoint_context(ckpt_real)
        tok = AutoTokenizer.from_pretrained(str(ckpt_real), trust_remote_code=True)
        enc = build_prompt_encoder("chatml", ckpt_real)

        prompt_cache: dict[tuple[str, int], tuple[list[int], int]] = {}
        needed_max_seq = 33792
        for k, qstr in q_text.items():
            pids = enc(qstr)
            budget = CAP
            prompt_cache[k] = (pids, budget)
            needed_max_seq = max(needed_max_seq, len(pids) + budget + 256)

        is_q35 = (model_name == "Qwen3.5-2B-Base")
        max_batch = 80 if is_q35 else 24
        use_cg = False if is_q35 else True
        max_seq = max(36864, ((needed_max_seq + 255) // 256) * 256)

        mpath = out_dir / "manifest.json"
        if not mpath.is_file():
            atomic_write_json(mpath, dict(
                model_key=model_key, model_name=model_name, variant=variant,
                checkpoint=str(ckpt_real), engine="glm54_paged",
                prompt_family="chatml", prompt_style="train_exact",
                temperature=TEMPERATURE, top_p=TOP_P, top_k=-1, max_new_tokens=CAP,
                context=orig_ctx, max_seq=max_seq, max_batch=max_batch, benches=BENCHES, total_cases=TOTAL_CASES,
            ))

        t0 = time.perf_counter()
        model, info = AutoModelForCausalLM.from_pretrained(
            str(ckpt_real), trust_remote_code=True, dtype=torch.bfloat16, output_loading_info=True
        )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"Incomplete checkpoint load on {ckpt_real}: {info}")
        model = model.eval().cuda()
        stops = sorted(stop_ids(model, tok, ckpt_real))
        stop_set = set(stops)

        sample_pids = prompt_cache[(BENCHES[0], 0)][0]
        engine, parity = verify_glm54_paged_parity(
            model, sample_pids, max_batch=max_batch, use_cudagraph=use_cg, kv_mem_frac=0.82, max_seq=max_seq
        )
        print(
            f"[{model_key}] worker={worker_id} glm54_paged ready in {time.perf_counter()-t0:.1f}s "
            f"(B={max_batch}, max_seq={max_seq}, parity={parity})",
            flush=True,
        )

        B = engine.max_batch
        engine.reset_cache()
        pending: deque[dict] = deque()
        slots: list[dict | None] = [None] * B
        next_tokens = torch.zeros((B, 1), device=engine.device, dtype=torch.long)
        admit_reserve_blocks = 32

        def push_group(gid: str, rows: list[dict]):
            for r in rows:
                pids, budget = prompt_cache[(r["task"], r["q"])]
                pending.append(dict(gid=gid, row=r, q=r["q"], repeat=r["repeat"], seed=r["seed"], pids=pids, budget=budget))

        push_group(*first)

        def refill_pending():
            while len(pending) < B and not claimer.exhausted:
                nxt = claimer.claim_next_group()
                if nxt is None:
                    break
                push_group(*nxt)

        refill_pending()
        completed = produced = preemptions = 0
        t_start = t_last = time.monotonic()

        def on_complete(it: dict, toks: list[int], ended: bool):
            nonlocal completed
            r = it["row"]
            rec = dict(
                task=r["task"], model=model_key, index=int(r["index"]), q=int(r["q"]),
                repeat=int(r["repeat"]), seed=int(r["seed"]), gold=r["gold"],
                text=tok.decode(toks, skip_special_tokens=True),
                tokens=len(toks), response_tokens=len(toks),
                prompt_tokens=len(it["pids"]), effective_budget=int(it["budget"]),
                finish_reason="stop" if ended else "length", prompt_style="train_exact",
            )
            atomic_write_json(case_path(out_dir, r["task"], r["q"], r["repeat"]), rec)
            claimer.mark_case_done(it["gid"], r["task"], r["q"], r["repeat"])
            completed += 1

        def admit_into_free_slots():
            nonlocal produced
            refill_pending()
            free_s = [s for s in range(B) if slots[s] is None]
            if not free_s or not pending:
                return
            while free_s and pending:
                head = pending[0]
                need_blks = engine.blocks_needed(len(head["pids"]) + 1)
                active_cnt = sum(1 for x in slots if x is not None)
                if active_cnt > 0 and len(engine.free_blocks) < need_blks + admit_reserve_blocks:
                    break
                batch_items = [pending.popleft()]
                L0 = len(batch_items[0]["pids"])
                cap_b = min(4, len(free_s))
                while len(batch_items) < cap_b and pending and len(pending[0]["pids"]) == L0:
                    if active_cnt + len(batch_items) > 0 and len(engine.free_blocks) < (len(batch_items) + 1) * need_blks + admit_reserve_blocks:
                        break
                    batch_items.append(pending.popleft())
                chosen_slots = [free_s.pop(0) for _ in range(len(batch_items))]
                inp = torch.tensor([it["pids"] for it in batch_items], device=engine.device, dtype=torch.long)
                logits = engine.prefill_slots(chosen_slots, inp)[:, -1, :]
                gens = [torch.Generator(device=engine.device).manual_seed(int(it["seed"])) for it in batch_items]
                toks0 = _sample_top_p(logits, gens, top_p=TOP_P)
                for s, it, g, t0_id in zip(chosen_slots, batch_items, gens, toks0):
                    produced += 1
                    ended = t0_id in stop_set
                    if ended or it["budget"] <= 1:
                        engine.free_slot(s)
                        on_complete(it, [t0_id], ended)
                        free_s.append(s)
                    else:
                        slots[s] = dict(item=it, gen=g, tokens=[t0_id], seq_len=len(it["pids"]))
                        next_tokens[s, 0] = t0_id
                if len(pending) < 16 and not claimer.exhausted:
                    refill_pending()

        def ensure_blocks_or_preempt():
            nonlocal preemptions
            while True:
                need_total = 0
                for s, st in enumerate(slots):
                    if st is None:
                        continue
                    target_len = st["seq_len"] + 2
                    cur_cap = len(engine.slot_blocks[s]) * BLOCK_SIZE
                    if cur_cap < target_len:
                        need_total += engine.blocks_needed(target_len) - len(engine.slot_blocks[s])
                if need_total <= len(engine.free_blocks):
                    for s, st in enumerate(slots):
                        if st is not None:
                            ok = engine.ensure_blocks_for_slot(s, st["seq_len"] + 2)
                            assert ok
                    return
                victim = min((s for s, st in enumerate(slots) if st is not None), key=lambda s: len(slots[s]["tokens"]))
                v_item = slots[victim]["item"]
                engine.free_slot(victim)
                slots[victim] = None
                pending.appendleft(v_item)
                preemptions += 1

        with torch.inference_mode():
            admit_into_free_slots()
            while any(st is not None for st in slots) or pending or not claimer.exhausted:
                if not any(st is not None for st in slots):
                    admit_into_free_slots()
                    if not any(st is not None for st in slots):
                        break
                ensure_blocks_or_preempt()
                max_active_len = 2
                for s, st in enumerate(slots):
                    if st is None:
                        engine.seqlens[s] = 1
                        next_tokens[s, 0] = 0
                    else:
                        if st["seq_len"] + 1 > max_active_len:
                            max_active_len = st["seq_len"] + 1

                logits_all = engine.decode_step(next_tokens, max_active_len)[:, -1, :]
                active_slots = [s for s, st in enumerate(slots) if st is not None]
                active_idx = torch.tensor(active_slots, device=engine.device, dtype=torch.long)
                active_gens = [slots[s]["gen"] for s in active_slots]
                sampled_toks = _sample_top_p(logits_all.index_select(0, active_idx), active_gens, top_p=TOP_P)

                freed_any = False
                for s, tok_id in zip(active_slots, sampled_toks):
                    st = slots[s]
                    st["tokens"].append(tok_id)
                    st["seq_len"] += 1
                    produced += 1
                    ended = tok_id in stop_set
                    if ended or len(st["tokens"]) >= st["item"]["budget"]:
                        it = st["item"]
                        toks = st["tokens"]
                        engine.free_slot(s)
                        slots[s] = None
                        on_complete(it, toks, ended)
                        freed_any = True
                    else:
                        next_tokens[s, 0] = tok_id

                if freed_any or ((pending or not claimer.exhausted) and any(st is None for st in slots)):
                    admit_into_free_slots()

                now = time.monotonic()
                if now - t_last >= 30.0:
                    claimer.touch_active()
                    act_now = sum(1 for st in slots if st is not None)
                    kv_pct = 100.0 * (1.0 - len(engine.free_blocks) / max(1, engine.num_blocks - 1))
                    gdone = count_completed_cases(out_dir, BENCHES)
                    tps = produced / max(1e-3, now - t_start)
                    print(
                        f"[{model_key}] worker={worker_id} done={completed} active={act_now}/{B} "
                        f"kv={kv_pct:.1f}% pre={preemptions} global={gdone}/{TOTAL_CASES} tps={tps:.1f}",
                        flush=True,
                    )
                    t_last = now

        print(
            f"[{model_key}] worker={worker_id} FINISHED {completed} cases in {time.monotonic()-t_start:.1f}s "
            f"(global={count_completed_cases(out_dir, BENCHES)}/{TOTAL_CASES})",
            flush=True,
        )
    except BaseException:
        claimer.release_unfinished()
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    ap.add_argument("--ckpt", type=Path, help="Explicit checkpoint directory")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--worker-id", type=str, default="")
    ap.add_argument("--reclaim-stale-sec", type=float, default=900.0)
    args = ap.parse_args()

    model_name, variant = MODEL_SPECS[args.model]
    trained = REPO_QWEN / "outputs/801" / model_name / variant / "latest"
    default = CKPT_ROOT / model_name / variant / "latest"
    if "QWEN_CKPT_ROOT" not in os.environ and trained.is_dir():
        default = trained
    ckpt_real = (args.ckpt or default).resolve(strict=True)
    out_dir = Path(args.out_dir) if args.out_dir else (OUT_ROOT / args.model)
    check_output_identity(out_dir, args.model, ckpt_real)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_id = args.worker_id or f"{os.environ.get('WORKER_ID', 'worker')}_p{os.getpid()}"

    if not has_available_work(out_dir, reclaim_stale_sec=args.reclaim_stale_sec):
        print(f"[{args.model}] worker={worker_id}: no unclaimed work remaining, exiting cleanly.", flush=True)
        return

    import eval_worker as ew
    ew.verify_step_525(ckpt_real)
    eng = ew.engine_for(model_name, variant)
    if eng.startswith("vllm_"):
        run_vllm_ws(args.model, model_name, variant, ckpt_real, out_dir, worker_id, args.reclaim_stale_sec)
    elif eng == "glm54_paged":
        run_glm54_paged_ws(args.model, model_name, variant, ckpt_real, out_dir, worker_id, args.reclaim_stale_sec)
    else:
        raise ValueError(f"Unexpected engine {eng} for {args.model}")


if __name__ == "__main__":
    main()
