"""Sample several independent responses to one prompt with a shared batch shape."""
import gc

import torch


@torch.inference_mode()
def _decode(model, prompt, seeds, budget, stop_ids):
    device = prompt.device
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    ids = prompt.expand(len(seeds), -1).contiguous()
    output = ids.new_empty((len(seeds), budget))
    lengths = ids.new_full((len(seeds),), budget)
    stops = ids.new_tensor(sorted(stop_ids))
    cache = None
    for position in range(budget):
        result = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        probs, order = result.logits[:, -1].float().softmax(-1).sort(descending=True)
        probs.masked_fill_(probs.cumsum(-1) - probs >= 0.7, 0)
        sampled = torch.stack([torch.multinomial(row, 1, generator=rng)
                               for row, rng in zip(probs, generators)])
        ids = order.gather(-1, sampled)
        output[:, position] = ids[:, 0]
        finished = torch.isin(ids[:, 0], stops) & (lengths == budget)
        lengths.masked_fill_(finished, position + 1)
        if (lengths <= position + 1).all():
            break
    return [row[:length].tolist() for row, length in zip(output[:, :position + 1].cpu(), lengths.tolist())]


def sample_batch(model, ids, seeds, budget, stops):
    if budget < 1:
        raise ValueError("Prompt already fills the checkpoint context")
    try:
        return _decode(model, ids, seeds, budget, stops)
    except torch.OutOfMemoryError:
        if len(seeds) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    middle = len(seeds) // 2
    return (sample_batch(model, ids, seeds[:middle], budget, stops) +
            sample_batch(model, ids, seeds[middle:], budget, stops))
