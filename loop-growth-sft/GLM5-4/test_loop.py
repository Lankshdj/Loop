"""Small CPU regressions, including actual tied, repeated layers and window rollover."""
import tempfile
import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
from modeling_loop import LoopConfig, LoopForCausalLM



def main():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    for depth, bounds in [(78, (26, 54)), (36, (12, 25))]:
        cfg = LoopConfig(num_hidden_layers=depth)
        assert (cfg.loop_start, cfg.loop_end) == bounds
    settings = dict(vocab_size=97, num_hidden_layers=4, hidden_size=32, intermediate_size=64,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    max_position_embeddings=64, tie_word_embeddings=True)
    cfg = LoopConfig(**settings, loop_start=1, loop_end=3, global_topk=3, local_window=2, query_chunk=2)
    model = LoopForCausalLM(cfg).eval()
    assert model.config.gate_norm_eps == 1e-5
    assert model.config.initial_gate == [0.5, 0.5]
    assert model.gate_norms[0].weight.data_ptr() != model.gate_norms[1].weight.data_ptr()
    probe = torch.linspace(-0.01, 0.01, cfg.hidden_size).expand(3, -1)
    for norm, gate in zip(model.gate_norms, model.gates):
        assert torch.equal(norm.weight, torch.ones_like(norm.weight))
        torch.testing.assert_close(norm(probe), probe * torch.rsqrt(probe.square().mean(-1, keepdim=True) + 1e-5))
        assert torch.equal(gate(norm(probe)).sigmoid(), torch.full((3, 1), 0.5))
    ids = torch.randint(0, 97, (1, 9))
    reference = model(ids).logits
    prefix = model(ids[:, :4], use_cache=True)
    torch.testing.assert_close(prefix.logits, reference[:, :4])
    cache = prefix.past_key_values
    for start, stop in [(4, 5), (5, 8), (8, 9)]:
        result = model(ids[:, start:stop], past_key_values=cache, use_cache=True)
        torch.testing.assert_close(result.logits, reference[:, start:stop], atol=2e-5, rtol=2e-4)
        assert cache.length == stop and len(cache.full) == 4 and len(cache.local) == 2
        assert all(k.shape[2] == 2 for k, v in cache.local.values())
    # Right padding in a batch must leave real tokens unchanged.
    samples = [(ids[0].tolist(), [-100]*3 + ids[0, 3:].tolist()),
               (ids[0, :6].tolist(), [-100]*2 + ids[0, 2:6].tolist())]
    batch = {}
    for j,name,pad in [(0,"input_ids",0),(1,"labels",-100)]:
        batch[name] = torch.nn.utils.rnn.pad_sequence([torch.tensor(pair[j]) for pair in samples],
                                                      batch_first=True,padding_value=pad)
    batch["attention_mask"] = batch["input_ids"].ne(0).long()
    logits = model(batch['input_ids'], attention_mask=batch['attention_mask']).logits
    torch.testing.assert_close(logits[1, :6], reference[0, :6])
    expected = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 97),
                                                 batch['labels'][:, 1:].reshape(-1))
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    loss = model(**batch).loss
    torch.testing.assert_close(loss, expected)
    loss.backward()
    for w in (model.gates[0].weight, model.gates[1].weight, model.model.layers[1].self_attn.k_proj.weight):
        assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
    optimizer.step()
    # A zero-initialized gate projection blocks gradients into its scale on
    # the first backward. After that projection updates, both scales must learn.
    optimizer.zero_grad()
    model(**batch).loss.backward()
    for norm in model.gate_norms:
        assert torch.isfinite(norm.weight.grad).all() and norm.weight.grad.abs().sum() > 0
    optimizer.step()
    for norm in model.gate_norms:
        assert not torch.equal(norm.weight, torch.ones_like(norm.weight))
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        loaded = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True).eval()
        torch.testing.assert_close(model(ids).logits, loaded(ids).logits)
        for original, restored in zip(model.gate_norms, loaded.gate_norms):
            torch.testing.assert_close(original.weight, restored.weight, atol=0, rtol=0)
        prefix = loaded(ids[:, :-1], use_cache=True)
        last = loaded(ids[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
        torch.testing.assert_close(last.logits, model(ids).logits[:, -1:], atol=2e-5, rtol=2e-4)
    # With all causal keys selected, opening gate 1 and closing gate 2 recovers the base.
    base = Qwen3ForCausalLM(Qwen3Config(**settings)).eval()
    missing, extra = model.load_state_dict(base.state_dict(), strict=False)
    assert set(missing) == {f"{part}.{i}.{param}" for i in range(2) for part, param in
                            (("gate_norms", "weight"), ("gates", "weight"), ("gates", "bias"))} and not extra
    model.config.global_topk = 64
    with torch.no_grad():
        for gate, bias in zip(model.gates, (100., -100.)):
            gate.weight.zero_()
            gate.bias.fill_(bias)
        torch.testing.assert_close(model(ids).logits, base(ids).logits, atol=2e-5, rtol=2e-4)
    print("PASS: causality, cached single/chunk decode, sliding window, padding, CE, gradients, update, HF reload, base parity")


if __name__ == "__main__":
    main()
