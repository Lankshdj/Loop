#!/usr/bin/env python3
"""Ragged Continuous-Batching Inference Engine for Inkling-2-Mini-Base (Shared and Expanded).

Features:
  - Loads DCP checkpoints directly into independent or shared layers (`w8` INT8 W8A16 or BF16)
  - Scale-Folded Dynamic Per-Head INT8 KV Cache (`int8`) OR BF16 KV (`bf16`), with fixed backward-lag dynamic sconv taps
  - Per-slot ragged `pos_buf[B]` + `static_pos[B, 1]` inside ONE captured CUDA Graph (0% EOS bubble waste, full B=20..24 across ALL 6 benchmarks!)
  - 1-entry GPU Prefix Cache (copies K/V + INT8 scales + conv_states cleanly including SWA ring wrap)
  - Vectorized 2-stage exact Top-P seeded sampler (temp=1.0, top_p=0.7, cap=32768, EOS={200006, 199999})
  - Atomic O_EXCL file-claim work-stealing queue (supports dynamic multi-node elastic scaling, 100% resumable!)
  - Official `check_record` JSON schema (`model="ink-expanded"`, `text`, `tokens`, `output_token_ids`, `finish_reason`, `repeat`, `seed`, `q`, `index`, `task`)
  - Supports `--eight-samples` (AIME26/HMMT avg@32 + IMO/Diamond avg@8 = 8,720 total cases)
"""
import argparse
import errno
import fcntl
import gc
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ink2_paths as _ink2p  # noqa: E402

_ink2p.setup_sys_path()

from evaluate import load_cases  # noqa: E402
from layout import EVALUATION  # noqa: E402
from native_eval import prompt_renderer  # noqa: E402
from dcp_engine_loader import load_expanded_dcp_into_r3_engine, OFFICIAL_801_EOS  # noqa: E402
from bench_infer_exp_a100_compat import UnifiedStaticCache  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

BENCHES = ["aime26", "hmmt_feb_2025", "hmmt_nov_2025", "hmmt_feb_2026", "imo", "diamond"]
CAP = int(EVALUATION["max_new_tokens"])
MAX_GLOBAL_LEN = 35840  # 32768 + 2654 (diamond max prompt) + 418 headroom


class ExactTopPSampler:
    """100% mathematically exact vectorized 2-stage Top-P sampler."""

    def __init__(self, temperature: float = 1.0, top_p: float = 0.7, k_fast: int = 128):
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.k_fast = int(k_fast)
        self.fallback_count = 0

    @torch.no_grad()
    def sample_batch(self, logits: torch.Tensor, rngs: list[random.Random | None], active_mask: list[bool] | None = None) -> torch.Tensor:
        B = logits.shape[0]
        probs = F.softmax(logits.float() / self.temperature, dim=-1) if self.temperature != 1.0 else F.softmax(logits.float(), dim=-1)
        u_list = [
            rngs[b].random() if (rngs[b] is not None and (active_mask is None or active_mask[b])) else 0.5
            for b in range(B)
        ]
        u = torch.tensor(u_list, device=logits.device, dtype=torch.float32).unsqueeze(1)

        top_v, top_i = torch.topk(probs, k=self.k_fast, dim=-1, sorted=True)
        cum = torch.cumsum(top_v, dim=-1)
        need_full = cum[:, -1] < self.top_p

        keep = (cum - top_v) <= self.top_p
        keep[:, 0] = True
        masked = torch.where(keep, top_v, 0.0)
        cdf = torch.cumsum(masked, dim=-1) / masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.searchsorted(cdf, u).clamp_max(self.k_fast - 1)
        out = top_i.gather(1, pick).squeeze(1)

        if bool(need_full.any().item()):
            rows_fb = torch.nonzero(need_full, as_tuple=False).squeeze(1)
            self.fallback_count += int(rows_fb.numel())
            p_fb = probs.index_select(0, rows_fb)
            sp, si = torch.sort(p_fb, dim=-1, descending=True)
            c_fb = torch.cumsum(sp, dim=-1)
            k_fb = (c_fb - sp) <= self.top_p
            k_fb[:, 0] = True
            m_fb = torch.where(k_fb, sp, 0.0)
            cdf_fb = torch.cumsum(m_fb, dim=-1) / m_fb.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            u_fb = u.index_select(0, rows_fb)
            pk_fb = torch.searchsorted(cdf_fb, u_fb).clamp_max(sp.shape[1] - 1)
            out_fb = si.gather(1, pk_fb).squeeze(1)
            out.index_copy_(0, rows_fb, out_fb)
        return out

    @torch.no_grad()
    def sample_one(self, logits_1d: torch.Tensor, rng: random.Random) -> int:
        return int(self.sample_batch(logits_1d.unsqueeze(0), [rng]).item())


class ExpandedR5ContinuousBatchEngine:
    """Per-slot ragged continuous-batching CUDA Graph engine for Expanded 48-layer model (INT8/BF16 KV)."""

    def __init__(self, model, batch_size: int, max_global_len: int = MAX_GLOBAL_LEN, kv_mode: str = "int8", max_prompt_len: int = 4096):
        self.model = model
        self.B = int(batch_size)
        self.max_global_len = int(max_global_len)
        self.kv_mode = kv_mode

        self.cache = UnifiedStaticCache(model.config, self.B, max_global_len=self.max_global_len, device="cuda", kv_mode=kv_mode)
        self.prefix_cache = UnifiedStaticCache(model.config, 1, max_global_len=max_prompt_len, device="cuda", kv_mode=kv_mode)

        self._last_prefix_key = None
        self._last_prefix_len = 0
        self._last_prefix_logits = None
        self.prefix_hits = 0
        self.prefix_misses = 0

        self.static_in = torch.ones((self.B, 1), device="cuda", dtype=torch.long)
        self.static_pos = torch.ones((self.B, 1), device="cuda", dtype=torch.long)
        self.cache.pos_buf.fill_(1)

        with torch.no_grad():
            _ = self.model.fast_forward(self.static_in, self.static_pos, self.cache, last_only=True)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_logits = self.model.fast_forward(self.static_in, self.static_pos, self.cache, last_only=True)
            torch.cuda.synchronize()

        self.cache.clear_all_conv()
        self.cache.pos_buf.zero_()
        self.static_pos.zero_()
        self.static_in.fill_(1)
        self.slot_pos_cpu = [0] * self.B
        self.pos_cpu_i32 = torch.zeros((self.B,), dtype=torch.int32)
        self.pos_cpu_i64 = torch.zeros((self.B, 1), dtype=torch.long)

    @torch.no_grad()
    def prefill_into_slot(self, b: int, prompt_ids: list[int], prompt_key=None) -> torch.Tensor:
        Lp = len(prompt_ids)
        if prompt_key is not None and prompt_key == self._last_prefix_key:
            self.prefix_hits += 1
            self.cache.copy_slot_from_prefix(b, self.prefix_cache, Lp)
            self.slot_pos_cpu[b] = Lp - 1
            return self._last_prefix_logits

        self.prefix_misses += 1
        self.prefix_cache.clear_all_conv()
        inp = torch.tensor(prompt_ids, device="cuda", dtype=torch.long).unsqueeze(0)
        pos = torch.arange(Lp, device="cuda", dtype=torch.long).unsqueeze(0)
        self.prefix_cache.b_slice = None
        lg = self.model.fast_forward(inp, pos, self.prefix_cache, last_only=True)[0, -1, :].clone()
        self._last_prefix_key = prompt_key
        self._last_prefix_len = Lp
        self._last_prefix_logits = lg

        self.cache.copy_slot_from_prefix(b, self.prefix_cache, Lp)
        self.slot_pos_cpu[b] = Lp - 1
        return lg

    @torch.no_grad()
    def set_slot_next_token(self, b: int, tok_id: int, next_pos: int):
        self.slot_pos_cpu[b] = next_pos
        self.static_in[b, 0] = tok_id

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        for b, p in enumerate(self.slot_pos_cpu):
            self.pos_cpu_i32[b] = p
            self.pos_cpu_i64[b, 0] = p
        self.cache.pos_buf.copy_(self.pos_cpu_i32, non_blocking=True)
        self.static_pos.copy_(self.pos_cpu_i64, non_blocking=True)
        self.graph.replay()
        return self.static_logits[:, -1, :]


def atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def build_question_groups(benches: list[str], eight_samples: bool = False):
    tok, render = prompt_renderer(_ink2p.INK_CHAT_BASE)
    groups: list[tuple[str, list[dict]]] = []
    prompt_cache: dict[tuple[str, int], list[int]] = {}
    total_cases = 0

    for b in benches:
        rows = load_cases("ink", b, eight_samples=eight_samples)
        total_cases += len(rows)
        by_q: dict[int, list[dict]] = {}
        for r in rows:
            q = int(r["q"])
            by_q.setdefault(q, []).append(r)
            if (b, q) not in prompt_cache:
                prompt_cache[(b, q)] = render(r["body"])
        q_ids = sorted(by_q.keys())
        rep_cnt = len(by_q[q_ids[0]])
        if rep_cnt >= 16:
            # 32x repeated: split 16 + 16 so multi-GPU tail balances tightly while keeping 16x prefix hit!
            for q in q_ids:
                g_rows = sorted(by_q[q], key=lambda x: int(x["repeat"]))
                groups.append((f"{b}__q{q:04d}_a", g_rows[:16]))
                groups.append((f"{b}__q{q:04d}_b", g_rows[16:]))
        elif rep_cnt >= 4:
            # 8x repeated: 2 questions (16 cases) per group
            for i in range(0, len(q_ids), 2):
                g_rows = []
                for q in q_ids[i : i + 2]:
                    g_rows.extend(sorted(by_q[q], key=lambda x: int(x["repeat"])))
                groups.append((f"{b}__g8_{i:04d}", g_rows))
        else:
            for i in range(0, len(q_ids), 8):
                g_rows = []
                for q in q_ids[i : i + 8]:
                    g_rows.extend(by_q[q])
                groups.append((f"{b}__g{i:04d}", g_rows))
    return tok, groups, prompt_cache, total_cases


def try_claim_group(claim_dir: Path, gid: str, worker_id: str, reclaim_stale_sec: float = 0.0) -> Path | None:
    claim_dir.mkdir(parents=True, exist_ok=True)
    p = claim_dir / f"{gid}.claim"
    try:
        fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({"worker": worker_id, "ts": time.time()}) + "\n")
        return p
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise
        if reclaim_stale_sec > 0.0:
            try:
                if time.time() - p.stat().st_mtime > reclaim_stale_sec:
                    p.unlink(missing_ok=True)
                    return try_claim_group(claim_dir, gid, worker_id, reclaim_stale_sec=0.0)
            except OSError:
                pass
        return None


def count_completed(cases_dir: Path, benches: list[str]) -> int:
    n = 0
    for b in benches:
        d = cases_dir / b
        if d.is_dir():
            n += sum(1 for x in d.iterdir() if x.suffix == ".json" and not x.name.endswith(".tmp"))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Expanded DCP checkpoint dir (e.g. best-400)")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--model-tag", type=str, default="ink-expanded")
    ap.add_argument("--precision", choices=["auto", "w8", "fp8_blk128", "bf16"], default="auto")
    ap.add_argument("--kv-dtype", choices=["auto", "int8", "bf16", "fp8"], default="auto")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--benches", type=str, default=",".join(BENCHES))
    ap.add_argument("--max-new-tokens", type=int, default=CAP)
    ap.add_argument("--eight-samples", action="store_true")
    ap.add_argument("--worker-id", type=str, default="")
    ap.add_argument("--reclaim-stale-sec", type=float, default=0.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cases_dir = out_dir / "cases"
    jsonl_dir = out_dir / "jsonl"
    claim_dir = out_dir / "claims"
    for d in (out_dir, cases_dir, jsonl_dir, claim_dir):
        d.mkdir(parents=True, exist_ok=True)

    benches = [b.strip() for b in args.benches.split(",") if b.strip()]
    worker_id = args.worker_id or f"{os.environ.get('WORKER_ID', 'worker')}_p{os.getpid()}"
    B = int(args.batch_size)
    cap = int(args.max_new_tokens)

    release = json.loads((_ink2p.BASE_RAW / "generation_config.json").read_text())
    eos = release["eos_token_id"]
    eos_ids = set(OFFICIAL_801_EOS) | ({eos} if isinstance(eos, int) else set(eos))

    print(
        f"[init] worker={worker_id} gpu={torch.cuda.get_device_name(0)} B={B} prec={args.precision} "
        f"kv={args.kv_dtype} cap={cap} eight_samples={args.eight_samples} benches={benches} out={out_dir}",
        flush=True,
    )

    tok, groups, prompt_cache, total_cases = build_question_groups(benches, eight_samples=args.eight_samples)
    print(f"[queue] Built {len(groups)} work-stealing groups covering {total_cases} cases ({len(prompt_cache)} unique prompts)", flush=True)

    t_ld = time.perf_counter()
    # Serialize host-RAM-heavy 96G DCP->HF->w8 loading across GPUs on the same node (<280 GiB peak host RAM!)
    _gpu_idx = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or 0)
    lock_path = Path(f"/tmp/exp_dcp_load_slot{_gpu_idx % 2}.lock")
    with lock_path.open("w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            model, eff_arch, eff_prec = load_expanded_dcp_into_r3_engine(Path(args.ckpt).resolve(), precision=args.precision, arch="auto")
            gc.collect()
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    kv_mode = ("int8" if eff_arch == "sm80" else "bf16") if args.kv_dtype == "auto" else args.kv_dtype
    if eff_arch == "sm80" and kv_mode == "fp8":
        kv_mode = "int8"
    print(f"[model] Loaded {Path(args.ckpt).name} ({eff_arch}, {eff_prec}, kv={kv_mode}) in {time.perf_counter()-t_ld:.1f}s, weights={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    t_cg = time.perf_counter()
    eng = ExpandedR5ContinuousBatchEngine(model, batch_size=B, max_global_len=MAX_GLOBAL_LEN, kv_mode=kv_mode, max_prompt_len=4096)
    sampler = ExactTopPSampler(temperature=float(EVALUATION["temperature"]), top_p=float(EVALUATION["top_p"]), k_fast=128)
    print(f"[engine] Captured Expanded R5 CUDA Graph (B={B}, max_len={MAX_GLOBAL_LEN}, kv={kv_mode}) in {time.perf_counter()-t_cg:.1f}s, vram={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)

    # 1-second startup self-check
    first_key = next(iter(prompt_cache.keys()))
    sc_lg = eng.prefill_into_slot(0, prompt_cache[first_key], prompt_key=None)
    assert torch.isfinite(sc_lg).all().item(), "Startup self-check failed: non-finite logits!"
    sc_top = int(sc_lg.argmax().item())
    print(f"[selfcheck] PASS! finite logits on {first_key}, top1_tok={sc_top} ({tok.decode([sc_top], skip_special_tokens=False)!r})", flush=True)
    eng.cache.clear_all_conv()
    eng.prefix_hits = 0
    eng.prefix_misses = 0
    eng._last_prefix_key = None

    group_cursor = 0
    local_pending: list[dict] = []
    claimed_paths: list[Path] = []
    exhausted = False

    def refill_local_pending(min_items: int = 1):
        nonlocal group_cursor, exhausted
        while len(local_pending) < min_items and group_cursor < len(groups):
            gid, g_rows = groups[group_cursor]
            group_cursor += 1
            rem = [r for r in g_rows if not (cases_dir / r["task"] / f"{r['index']}.json").is_file()]
            if not rem:
                continue
            cp = try_claim_group(claim_dir, gid, worker_id, reclaim_stale_sec=args.reclaim_stale_sec)
            if cp is None:
                continue
            claimed_paths.append(cp)
            for r in rem:
                if not (cases_dir / r["task"] / f"{r['index']}.json").is_file():
                    local_pending.append(r)
        if not local_pending and group_cursor >= len(groups):
            exhausted = True

    slots: list[dict | None] = [None] * B
    rngs: list[random.Random | None] = [None] * B
    active: list[bool] = [False] * B

    worker_completed = 0
    worker_tokens = 0
    last_log_t = time.perf_counter()
    last_log_toks = 0
    run_t0 = time.perf_counter()

    def finish_case(st: dict):
        nonlocal worker_completed
        r = st["row"]
        ids = st["toks"]
        n = len(ids)
        finish_reason = "stop" if ids[-1] in eos_ids else "length"
        text = tok.decode(ids, skip_special_tokens=True)
        rec = {
            "task": r["task"],
            "model": args.model_tag,
            "index": int(r["index"]),
            "q": int(r["q"]),
            "seed": int(r["seed"]),
            "repeat": int(r["repeat"]),
            "text": text,
            "tokens": n,
            "finish_reason": finish_reason,
            "output_token_ids": ids,
        }
        atomic_write_json(cases_dir / r["task"] / f"{r['index']}.json", rec)
        append_jsonl(jsonl_dir / f"{r['task']}.jsonl", rec)
        worker_completed += 1

    def fill_slot(b: int):
        nonlocal worker_tokens
        while True:
            if not local_pending and not exhausted:
                refill_local_pending(min_items=1)
            if not local_pending:
                slots[b] = None
                rngs[b] = None
                active[b] = False
                eng.set_slot_next_token(b, 1, 0)
                return
            r = local_pending.pop(0)
            p_key = (r["task"], int(r["q"]))
            p_ids = prompt_cache[p_key]
            rng = random.Random(int(r["seed"]))
            lg0 = eng.prefill_into_slot(b, p_ids, prompt_key=p_key)
            tok0 = sampler.sample_one(lg0, rng)
            worker_tokens += 1
            st = {"row": r, "plen": len(p_ids), "toks": [tok0]}
            if tok0 in eos_ids or cap <= 1:
                finish_case(st)
                continue
            slots[b] = st
            rngs[b] = rng
            active[b] = True
            eng.set_slot_next_token(b, tok0, len(p_ids))
            return

    for b in range(B):
        fill_slot(b)

    while any(active):
        lg = eng.step()
        nxt_t = sampler.sample_batch(lg, rngs, active)
        nxt_cpu = nxt_t.tolist()

        for b in range(B):
            if not active[b]:
                eng.set_slot_next_token(b, 1, 0)
                continue
            tid = int(nxt_cpu[b])
            st = slots[b]
            st["toks"].append(tid)
            worker_tokens += 1
            if tid in eos_ids or len(st["toks"]) >= cap:
                finish_case(st)
                fill_slot(b)
            else:
                eng.set_slot_next_token(b, tid, st["plen"] - 1 + len(st["toks"]))

        now = time.perf_counter()
        if now - last_log_t >= 30.0:
            dt_win = now - last_log_t
            dt_tot = now - run_t0
            inst_tps = (worker_tokens - last_log_toks) / max(1e-6, dt_win)
            cum_tps = worker_tokens / max(1e-6, dt_tot)
            act_n = sum(active)
            avg_pos = sum(eng.slot_pos_cpu[b] for b in range(B) if active[b]) / max(1, act_n)
            global_done = count_completed(cases_dir, benches)
            for cp in claimed_paths[-8:]:
                try:
                    os.utime(cp, None)
                except OSError:
                    pass
            prog = {
                "worker": worker_id,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "global_completed": global_done,
                "total_cases": total_cases,
                "worker_completed": worker_completed,
                "active_slots": act_n,
                "batch_size": B,
                "avg_active_pos": round(avg_pos, 1),
                "worker_tokens": worker_tokens,
                "inst_tok_s": round(inst_tps, 1),
                "cum_tok_s": round(cum_tps, 1),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "prefix_hits": eng.prefix_hits,
                "prefix_misses": eng.prefix_misses,
                "sampler_fallbacks": sampler.fallback_count,
                "elapsed_min": round(dt_tot / 60.0, 2),
            }
            atomic_write_json(out_dir / f"progress_{worker_id}.json", prog)
            print(
                f"[progress] worker={worker_id} global={global_done}/{total_cases} w_done={worker_completed} "
                f"act={act_n}/{B} avg_pos={avg_pos:.0f} inst={inst_tps:.1f} tok/s cum={cum_tps:.1f} tok/s "
                f"vram={prog['peak_vram_gib']}GiB pref_hit={eng.prefix_hits}/{eng.prefix_hits+eng.prefix_misses} elapsed={dt_tot/60:.1f}m",
                flush=True,
            )
            last_log_t = now
            last_log_toks = worker_tokens

    torch.cuda.synchronize()
    tot_dt = time.perf_counter() - run_t0
    global_done = count_completed(cases_dir, benches)
    final_prog = {
        "worker": worker_id,
        "status": "FINISHED",
        "global_completed": global_done,
        "total_cases": total_cases,
        "worker_completed": worker_completed,
        "worker_tokens": worker_tokens,
        "cum_tok_s": round(worker_tokens / max(1e-6, tot_dt), 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "elapsed_min": round(tot_dt / 60.0, 2),
        "prefix_hits": eng.prefix_hits,
        "prefix_misses": eng.prefix_misses,
        "sampler_fallbacks": sampler.fallback_count,
    }
    atomic_write_json(out_dir / f"progress_{worker_id}.json", final_prog)
    print(f"=== WORKER {worker_id} FINISHED: {final_prog} ===", flush=True)


if __name__ == "__main__":
    main()
