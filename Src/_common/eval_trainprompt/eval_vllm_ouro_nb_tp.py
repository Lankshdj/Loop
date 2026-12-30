#!/usr/bin/env python3
"""Continuous-batching atomic work-stealing train-prompt evaluator for Nanbeige & Ouro (vLLM 0.26.0)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "Src/_common"))
sys.path.insert(0, str(REPO_ROOT / "Model"))

from common_tp import (  # noqa: E402
    check_output_identity,
    BENCHES,
    CAP,
    LOOP_ROOT,
    OUT_ROOT,
    TEMPERATURE,
    TOP_P,
    TOTAL_CASES,
    GroupClaimer,
    atomic_write_json,
    build_groups,
    build_prompt_encoder,
    case_path,
    count_completed_cases,
    has_available_work,
)

MODEL_SPECS = {
    "nb_base": dict(
        tag="nb",
        stage="base",
        family="nanbeige",
        ckpt=str(LOOP_ROOT / "Checkpoints/Nanbeige4.2-3B-Base/base"),
        tok=str(LOOP_ROOT / "Checkpoints/Nanbeige4.2-3B-Base/base/tokenizer.model"),
        engine_cfg=str(REPO_ROOT / "Config/Nanbeige4.2-3B-Base/inference/engine.json"),
        max_model_len=35328,
        stop_ids=[2],
        target_seqs=64,
    ),
    "o14_base": dict(
        tag="o14",
        stage="base",
        family="chatml",
        ckpt=str(LOOP_ROOT / "Checkpoints/Ouro-1.4B-Base/base"),
        tok=str(LOOP_ROOT / "Checkpoints/Ouro-1.4B-Base/base"),
        engine_cfg=str(REPO_ROOT / "Config/Ouro-1.4B-Base/inference/engine.json"),
        max_model_len=35968,
        stop_ids=[0, 2],
        target_seqs=10,
    ),
    "o26_base": dict(
        tag="o26",
        stage="base",
        family="chatml",
        ckpt=str(LOOP_ROOT / "Checkpoints/Ouro-2.6B-Base/base"),
        tok=str(LOOP_ROOT / "Checkpoints/Ouro-2.6B-Base/base"),
        engine_cfg=str(REPO_ROOT / "Config/Ouro-2.6B-Base/inference/engine.json"),
        max_model_len=35968,
        stop_ids=[0, 2],
        target_seqs=6,
    ),
    "nb_shared": dict(
        tag="nb",
        stage="shared",
        family="nanbeige",
        ckpt=str(LOOP_ROOT / "Checkpoints/Nanbeige4.2-3B-Base/shared"),
        tok=str(LOOP_ROOT / "Checkpoints/Nanbeige4.2-3B-Base/base/tokenizer.model"),
        engine_cfg=str(REPO_ROOT / "Config/Nanbeige4.2-3B-Base/inference/engine.json"),
        max_model_len=35328,  # 32768 + 2461 max prompt + headroom
        stop_ids=[2],
        target_seqs=64,
    ),
    "nb_expanded": dict(
        tag="nb",
        stage="expanded",
        family="nanbeige",
        ckpt=str(LOOP_ROOT / "Checkpoints/Nanbeige4.2-3B-Base/expanded"),
        tok=str(LOOP_ROOT / "Checkpoints/Nanbeige4.2-3B-Base/base/tokenizer.model"),
        engine_cfg=str(REPO_ROOT / "Config/Nanbeige4.2-3B-Base/inference/engine.json"),
        max_model_len=35328,
        stop_ids=[2],
        target_seqs=64,
    ),
    "o14_shared": dict(
        tag="o14",
        stage="shared",
        family="chatml",
        ckpt=str(LOOP_ROOT / "Checkpoints/Ouro-1.4B-Base/shared"),
        tok=str(LOOP_ROOT / "Checkpoints/Ouro-1.4B-Base/shared"),
        engine_cfg=str(REPO_ROOT / "Config/Ouro-1.4B-Base/inference/engine.json"),
        max_model_len=35968,  # 32768 + 3122 max prompt + headroom
        stop_ids=[2],
        target_seqs=10,
    ),
    "o14_expanded_norm": dict(
        tag="o14",
        stage="expanded",
        family="chatml",
        ckpt=str(LOOP_ROOT / "Checkpoints/runs/Ouro-1.4B-Base/expanded-norm/full/checkpoints/checkpoint-525"),
        tok=str(LOOP_ROOT / "Checkpoints/Ouro-1.4B-Base/shared"),
        engine_cfg=str(REPO_ROOT / "Config/Ouro-1.4B-Base/inference/engine.json"),
        max_model_len=35968,
        stop_ids=[2],
        target_seqs=9,
    ),
    "o26_shared": dict(
        tag="o26",
        stage="shared",
        family="chatml",
        ckpt=str(LOOP_ROOT / "Checkpoints/Ouro-2.6B-Base/shared"),
        tok=str(LOOP_ROOT / "Checkpoints/Ouro-2.6B-Base/shared"),
        engine_cfg=str(REPO_ROOT / "Config/Ouro-2.6B-Base/inference/engine.json"),
        max_model_len=35968,
        stop_ids=[2],
        target_seqs=6,
    ),
    "o26_expanded_norm": dict(
        tag="o26",
        stage="expanded",
        family="chatml",
        ckpt=str(LOOP_ROOT / "Checkpoints/runs/Ouro-2.6B-Base/expanded-norm/full/checkpoints/checkpoint-525"),
        tok=str(LOOP_ROOT / "Checkpoints/Ouro-2.6B-Base/shared"),
        engine_cfg=str(REPO_ROOT / "Config/Ouro-2.6B-Base/inference/engine.json"),
        max_model_len=35968,
        stop_ids=[2],
        target_seqs=16,
    ),
}


def start_vllm_engine(spec):
    import engines

    cfg = json.loads(Path(spec["engine_cfg"]).read_text(encoding="utf-8"))[spec["stage"]]
    ctx = int(spec["max_model_len"])
    ckpt = Path(spec["ckpt"])
    tag, stage = spec["tag"], spec["stage"]
    if tag == "nb":
        return engines.nanbeige(stage, ckpt, cfg, ctx)[0]
    if stage == "expanded":
        fn = engines.ouro14_expanded if tag == "o14" else engines.ouro26_expanded
        return fn(ckpt, True, dict(cfg, ctx=ctx))[0]
    fn = engines.ouro14_shared if tag == "o14" else engines.ouro26_shared
    return fn(dict(cfg, weights=str(ckpt), max_model_len=ctx))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    ap.add_argument("--ckpt", type=Path, help="Explicit checkpoint directory")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--worker-id", type=str, default="")
    ap.add_argument("--reclaim-stale-sec", type=float, default=900.0)
    args = ap.parse_args()

    spec = MODEL_SPECS[args.model].copy()
    if args.ckpt:
        spec["ckpt"] = str(args.ckpt.resolve(strict=True))
    if spec["tag"].startswith("o") and spec["stage"] != "base":
        tokenizer = Path(spec["ckpt"])
        if not (tokenizer / "tokenizer.json").exists():
            tokenizer = Path(spec["tok"])
        if not (tokenizer / "tokenizer.json").exists():
            tokenizer = tokenizer.parent / "base"
        spec["tok"] = str(tokenizer)
    if args.model.endswith("_norm"):
        cfg = json.loads((Path(spec["ckpt"]) / "config.json").read_text())
        if not cfg.get("independent_loop_norms"):
            raise ValueError("Ouro Expanded requires independent exit norms")
    out_dir = Path(args.out_dir) if args.out_dir else (OUT_ROOT / args.model)
    check_output_identity(out_dir, args.model, spec["ckpt"])
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_id = args.worker_id or f"{os.environ.get('WORKER_ID', 'worker')}_p{os.getpid()}"

    if not has_available_work(out_dir, reclaim_stale_sec=args.reclaim_stale_sec):
        print(f"[{args.model}] worker={worker_id}: no unclaimed work remaining, exiting cleanly.", flush=True)
        return

    groups, q_text = build_groups(BENCHES)
    claimer = GroupClaimer(out_dir, groups, worker_id, reclaim_stale_sec=args.reclaim_stale_sec)

    # Pre-claim first group BEFORE heavy vLLM load so we never load a model only to find 0 work!
    first = claimer.claim_next_group()
    if first is None:
        print(f"[{args.model}] worker={worker_id}: all groups claimed before engine init, exiting.", flush=True)
        return

    def _on_term(signum, frame):
        claimer.release_unfinished()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)

    try:
        enc = build_prompt_encoder(spec["family"], spec["tok"])
        prompt_cache: dict[tuple[str, int], list[int]] = {}
        for k, qstr in q_text.items():
            pids = enc(qstr)
            if len(pids) + CAP > spec["max_model_len"]:
                raise ValueError(f"Prompt {k} len={len(pids)} + {CAP} > max_model_len={spec['max_model_len']}")
            prompt_cache[k] = pids

        # Save manifest once
        mpath = out_dir / "manifest.json"
        if not mpath.is_file():
            atomic_write_json(
                mpath,
                dict(
                    model_key=args.model,
                    checkpoint=spec["ckpt"],
                    prompt_family=spec["family"],
                    prompt_style="train_exact",
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    top_k=-1,
                    max_new_tokens=CAP,
                    max_model_len=spec["max_model_len"],
                    benches=BENCHES,
                    total_cases=TOTAL_CASES,
                ),
            )

        t0 = time.perf_counter()
        engine = start_vllm_engine(spec)
        print(f"[{args.model}] worker={worker_id} engine ready in {time.perf_counter()-t0:.1f}s (max_model_len={spec['max_model_len']})", flush=True)

        sp_tok = None
        if spec["tag"] == "nb":
            from sentencepiece import SentencePieceProcessor
            sp_tok = SentencePieceProcessor(model_file=spec["tok"])

        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        in_flight: dict[str, tuple[str, dict, list[int]]] = {}
        acc_ids: dict[str, list[int]] = {}
        acc_parts: dict[str, list[str]] = {}
        target_inflight = max(int(spec["target_seqs"]), 16) + 16
        stop_ids = list(spec["stop_ids"])

        def enqueue_group(gid: str, rows: list[dict]):
            for r in rows:
                pids = prompt_cache[(r["task"], r["q"])]
                req_id = f"{r['task']}_q{r['q']:04d}_r{r['repeat']:02d}"
                params = SamplingParams(
                    n=1,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    top_k=-1,
                    seed=int(r["seed"]),
                    max_tokens=CAP,
                    stop_token_ids=stop_ids,
                    skip_special_tokens=True,
                    detokenize=(sp_tok is None),
                    output_kind=RequestOutputKind.DELTA,
                )
                engine.llm_engine.add_request(req_id, {"prompt_token_ids": pids}, params)
                in_flight[req_id] = (gid, r, pids)
                acc_ids[req_id] = []
                acc_parts[req_id] = []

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

        while engine.llm_engine.has_unfinished_requests():
            for item in engine.llm_engine.step():
                key = item.request_id
                out = item.outputs[0]
                acc_ids[key].extend(out.token_ids)
                produced += len(out.token_ids)
                if out.text:
                    acc_parts[key].append(out.text)
                if not item.finished:
                    continue
                gid, r, pids = in_flight.pop(key)
                resp_ids = acc_ids.pop(key)
                parts = acc_parts.pop(key)
                if sp_tok is not None:
                    text = sp_tok.decode([i for i in resp_ids if 3 <= i < sp_tok.vocab_size()])
                else:
                    text = "".join(parts)
                rec = dict(
                    task=r["task"],
                    model=args.model,
                    index=int(r["index"]),
                    q=int(r["q"]),
                    repeat=int(r["repeat"]),
                    seed=int(r["seed"]),
                    gold=r["gold"],
                    text=text,
                    tokens=len(resp_ids),
                    prompt_tokens=len(pids),
                    effective_budget=CAP,
                    finish_reason=out.finish_reason,
                    prompt_style="train_exact",
                )
                atomic_write_json(case_path(out_dir, r["task"], r["q"], r["repeat"]), rec)
                claimer.mark_case_done(gid, r["task"], r["q"], r["repeat"])
                completed += 1

            if len(in_flight) < int(spec["target_seqs"]) and not claimer.exhausted:
                top_up()

            now = time.monotonic()
            if now - t_last >= 30.0 or not in_flight:
                claimer.touch_active()
                gdone = count_completed_cases(out_dir, BENCHES)
                tps = produced / max(1e-3, now - t_start)
                print(
                    f"[{args.model}] worker={worker_id} done={completed} inflight={len(in_flight)} "
                    f"global={gdone}/{TOTAL_CASES} tokens={produced} tps={tps:.1f}",
                    flush=True,
                )
                t_last = now

        print(
            f"[{args.model}] worker={worker_id} FINISHED {completed} cases in {time.monotonic()-t_start:.1f}s "
            f"(global={count_completed_cases(out_dir, BENCHES)}/{TOTAL_CASES})",
            flush=True,
        )
    except BaseException:
        claimer.release_unfinished()
        raise


if __name__ == "__main__":
    main()
