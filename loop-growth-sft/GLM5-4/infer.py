import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM



@torch.inference_mode()
def generate(model, ids, limit, temperature, top_p, eos, *, include_stop=False):
    if temperature <= 0 or not 0 < top_p <= 1 or limit < 1:
        raise ValueError("temperature and limit must be positive and top-p in (0,1]")
    if ids.shape[1] + limit > model.config.max_position_embeddings:
        raise ValueError("prompt plus output budget exceeds model context")
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    cache = None
    result = []
    for _ in range(limit):
        out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        probs = (out.logits[:, -1].float() / temperature).softmax(-1)
        if top_p < 1:
            ordered, order = probs.sort(descending=True)
            ordered.masked_fill_(ordered.cumsum(-1) - ordered >= top_p, 0.)
            ids = order.gather(-1, torch.multinomial(ordered, 1))
        else:
            ids = torch.multinomial(probs, 1)
        token = ids.item()
        if token in stop_ids:
            if include_stop:
                result.append(token)
            break
        result.append(token)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/801-affine/Qwen3-4B-Base")
    p.add_argument("--prompt", required=True, help="literal completion prefix")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--top-p", type=float, default=.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(a.model, trust_remote_code=True, dtype="auto").to(a.device).eval()
    tok = AutoTokenizer.from_pretrained(a.model, config=model.config)
    ids = tok(a.prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(a.device)
    tokens = generate(model, ids, a.max_new_tokens, a.temperature, a.top_p, tok.eos_token_id)
    print(tok.decode(tokens, skip_special_tokens=True))
