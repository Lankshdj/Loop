"""Parity-verified HF cached batched decoding optimizations for LoopRes and GLM5.4 checkpoints."""
import gc
import importlib
import inspect
import textwrap
import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_read(out, sources, bias, key, EPS: tl.constexpr, H: tl.constexpr, B: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    mask = col < H
    offs = row * H + col
    k = tl.load(key + col, mask, 0).to(tl.float32)
    accum = tl.full((B,), 0, tl.float32)
    total = 0.0
    peak = -float("inf")
    for j in tl.static_range(N):
        x = tl.load(sources[j] + offs, mask, 0).to(tl.float32)
        score = tl.sum(x * k, 0) * tl.rsqrt(tl.sum(x * x, 0) / H + EPS) + tl.load(bias + j)
        new = tl.maximum(peak, score)
        p = tl.exp(score - new)
        old = tl.exp(peak - new)
        accum = old * accum + p * x
        total = old * total + p
        peak = new
    tl.store(out + offs, accum / total, mask)


def _mix(inputs, params, eps):
    key, bias = params
    out = torch.empty_like(inputs[0])
    h = out.shape[-1]
    _weighted_read[(out.numel() // h,)](out, tuple(inputs), bias, key, eps, h, triton.next_power_of_2(h), len(inputs))
    return out


def install_loopres_reads():
    import loopres.model as module
    if getattr(module, "_triton_reads_installed", False):
        return
    original = module.loopres_read
    cache = {}

    def cached(sources, loop_key, content_key, norm):
        if torch.is_grad_enabled():
            return original(sources, loop_key, content_key, norm)
        params = (id(loop_key), id(content_key), id(norm), tuple(id(k) for _, k in sources))
        if params not in cache:
            bias = torch.stack([k for _, k in sources]).float() @ loop_key.float()
            cache[params] = (norm.weight.float() * content_key.float(), bias)
        x0 = sources[0][0]
        values = [x.to(x0.dtype).contiguous() for x, _ in sources]
        return _mix(values, cache[params], norm.variance_epsilon)

    module.loopres_read = cached
    module._triton_reads_installed = True


def _install_glm_kv_prealloc():
    mod = importlib.import_module("GLM5-4.modeling_loop")
    if getattr(mod, "_append_full_installed", False):
        return mod
    base = next(
        c
        for c in vars(mod).values()
        if isinstance(c, type) and c.__module__ == mod.__name__ and "def run_layer" in inspect.getsource(c) and "forward" in c.__dict__
    )
    source = textwrap.dedent(inspect.getsource(base.forward))
    assert source.count("valid.all()") == 2
    source = (
        source.replace("valid.all()", "all_tokens_valid")
        .replace("valid = attention_mask.bool()", "valid = attention_mask.bool()\n    all_tokens_valid = supplied_dense or bool(valid.all())")
        .replace("if attention_mask is None:", "supplied_dense = attention_mask is None\n    if attention_mask is None:", 1)
    )
    old = "bank = append_kv(stores.get(i) if stores is not None else None, k, v)"
    assert source.count(old) == 1
    source = source.replace(old, "bank = cache.append_full(i, k, v) if cache is not None and phase != 2 else " + old.removeprefix("bank = "))

    def append_full(cache, index, key, value):
        if not hasattr(cache, "storage"):
            cache.storage = {}
        previous = cache.length
        end = previous + key.shape[2]
        buffers = cache.storage.get(index)
        if buffers is None or buffers[0].shape[2] < end:
            capacity = ((end + 255) // 256) * 256
            grown = tuple(x.new_empty((*x.shape[:2], capacity, x.shape[3])) for x in (key, value))
            if buffers is not None:
                for dest, src in zip(grown, buffers):
                    dest[:, :, :previous].copy_(src[:, :, :previous])
            buffers = cache.storage[index] = grown
        for dest, block in zip(buffers, (key, value)):
            dest[:, :, previous:end].copy_(block)
        return tuple(x[:, :, :end] for x in buffers)

    mod.LoopCache.append_full = append_full
    scope = dict(vars(mod))
    exec(compile(source, mod.__file__, "exec"), scope)
    base.forward = scope["forward"]
    mod._append_full_installed = True
    return mod


def _install_stable_sparse(enabled):
    mod = importlib.import_module("GLM5-4.modeling_loop")
    if not hasattr(mod, "_native_select_keys"):
        mod._native_select_keys = mod.select_keys
    native = mod._native_select_keys

    def stable(q, pooled_keys, visible, count):
        if q.size(2) <= 16:
            return native(q, pooled_keys, visible, count)
        return torch.cat([native(q[:, :, k : k + 16], pooled_keys, visible[:, k : k + 16], count) for k in range(0, q.size(2), 16)], dim=1)

    mod.select_keys = stable if enabled else native


@torch.inference_mode()
def verify_and_install_hf_optim(model, variant, sample_prompt_ids):
    """Verify log-probability parity on prefill + 3 cached decode steps before enabling fast kernels."""
    prefix = sample_prompt_ids[: min(len(sample_prompt_ids), 256)]
    if len(prefix) < 16:
        prefix = (prefix * 16)[:64]
    follow = [prefix[-1], prefix[len(prefix) // 2], prefix[0]]

    def trace():
        x = torch.tensor([prefix], device="cuda", dtype=torch.long)
        cache = None
        out = []
        for tok_id in follow:
            y = model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = y.past_key_values
            out.append(y.logits[0, -1].float().log_softmax(-1).cpu())
            x = torch.tensor([[int(tok_id)]], device="cuda", dtype=torch.long)
        return torch.stack(out)

    ref = trace()
    if variant.startswith("loopres"):
        install_loopres_reads()
        label = "triton_loopres_reads"
    else:
        _install_glm_kv_prealloc()
        model.config.query_chunk = 256
        _install_stable_sparse(True)
        label = "glm_prealloc_kv_sparse256"

    def check(method_name):
        y = trace()
        kl = (ref.exp() * (ref - y)).sum(-1).clamp_min(0.0)
        diffs = (ref.exp() - y.exp()).abs().amax(-1)
        ok = bool(torch.isfinite(y).all() and float(kl.max()) <= 0.003 and float(diffs.max()) <= 0.035)
        return ok, dict(passed=ok, method=method_name, max_kl=float(kl.max()), max_abs_p=float(diffs.max()))

    ok, report = check(label)
    if not ok and variant.startswith("glm"):
        model.config.query_chunk = 16
        _install_stable_sparse(False)
        ok, report = check("glm_prealloc_kv_chunk16")
    if not ok:
        raise ValueError(f"HF optimization failed parity check: {report}")
    return report


@torch.inference_mode()
def _decode_wave(model, prompt_ids, seeds, budget, stop_tensor):
    n = len(seeds)
    ids = torch.tensor([prompt_ids] * n, device="cuda", dtype=torch.long)
    cache = None
    stream = torch.empty((n, budget), device="cuda", dtype=torch.long)
    generators = [torch.Generator(device="cuda").manual_seed(int(s)) for s in seeds]
    lengths = torch.full((n,), budget, device="cuda", dtype=torch.long)
    for pos in range(budget):
        pred = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = pred.past_key_values
        probs, order = pred.logits[:, -1].float().softmax(-1).sort(descending=True)
        probs.masked_fill_(probs.cumsum(-1) - probs >= 0.7, 0.0)
        sampled = torch.cat([torch.multinomial(probs[j], 1, generator=g) for j, g in enumerate(generators)])
        ids = order.gather(-1, sampled[:, None])
        stream[:, pos] = ids[:, 0]
        done = torch.isin(ids[:, 0], stop_tensor) & (lengths == budget)
        lengths = torch.where(done, pos + 1, lengths)
        if bool((lengths <= pos + 1).all()):
            break
    upto = int(lengths.max().item())
    cpu_stream = stream[:, :upto].cpu().tolist()
    return [row[:ln] for row, ln in zip(cpu_stream, lengths.cpu().tolist())]


def sample_batch_fast(model, prompt_ids, seeds, budget, stop_tensor):
    if budget < 1:
        raise ValueError("Prompt fills or exceeds checkpoint context")
    try:
        return _decode_wave(model, prompt_ids, seeds, budget, stop_tensor)
    except torch.OutOfMemoryError:
        if len(seeds) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(seeds) // 2
    return (
        sample_batch_fast(model, prompt_ids, seeds[:mid], budget, stop_tensor)
        + sample_batch_fast(model, prompt_ids, seeds[mid:], budget, stop_tensor)
    )
