"""Convert Inkling-2-Mini-Base NVFP4/MXFP8 release checkpoint to BF16 floating text-init safely with file lock."""
import fcntl
import os
import json
import sys
import time
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[3]
ASSETS = Path(os.environ.get("LOOP_ROOT", REPO)).resolve()
sys.path.insert(0, os.environ.get("INK2_DEPS", str(ASSETS / "env/ink-deps")))
OUT_ROOT = ASSETS / "Checkpoints/Inkling-2-Mini-Base"
BASE = (OUT_ROOT / "base").resolve()
OUT = OUT_ROOT / "text-init"
LOCK = OUT_ROOT / "convert.lock"

def main():
    t0 = time.monotonic()
    with LOCK.open("a") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if (OUT / "READY.json").is_file():
            print(f"[convert] Already ready: {OUT / 'READY.json'}", flush=True)
            return
        print(f"[convert] Converting {BASE} -> {OUT} (BF16 text-only)...", flush=True)
        from accelerate import init_empty_weights
        from transformers import (
            Inkling2LoopConfig,
            Inkling2LoopForCausalLM,
            Inkling2LoopForConditionalGeneration,
        )
        cfg = Inkling2LoopConfig.from_pretrained(BASE)
        if hasattr(cfg, "quantization_config"):
            del cfg.quantization_config
        torch.set_num_threads(16)
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            BASE,
            config=cfg,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map={"": "cpu"},
            local_files_only=True,
            output_loading_info=True,
        )
        for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
            assert not info.get(k), (k, str(info[k])[:2000])
        with init_empty_weights():
            text = Inkling2LoopForCausalLM(cfg.text_config)
        text.model = model.model.language_model
        text.lm_head = model.lm_head
        assert all(p.device.type == "cpu" and p.is_floating_point() for p in text.parameters())
        OUT.mkdir(parents=True, exist_ok=True)
        text.save_pretrained(OUT, save_original_format=False, max_shard_size="4GB")
        meta = dict(
            source=str(BASE),
            parameters=sum(p.numel() for p in text.parameters()),
            layers=len(text.model.layers),
            dtype="bfloat16",
            elapsed_sec=round(time.monotonic() - t0, 2),
        )
        (OUT / "READY.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[convert] DONE in {meta['elapsed_sec']}s: {meta}", flush=True)

if __name__ == "__main__":
    main()
