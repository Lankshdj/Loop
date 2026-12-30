"""Unified Method-1 training launcher for Nanbeige4.2-3B-Base, Inkling-2-Mini-Base, and Ouro-1.4B/2.6B-Base."""
import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from runtime_env import COMMON, environment
from layout import RUNS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("phase", choices=["smoke", "pilot", "full"], nargs="?", default="smoke")
    p.add_argument("--node-rank", type=int, default=os.getenv("NODE_RANK"))
    p.add_argument("--master-addr", default=os.getenv("MASTER_ADDR"))
    p.add_argument("--master-port", type=int, default=os.getenv("MASTER_PORT", 29671))
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    cfg = json.loads(a.recipe.read_text())
    tag, mode = cfg["tag"], cfg["mode"]
    if tag not in ("nb", "o14", "o26", "ink"):
        p.error(f"Unsupported Method-1 model tag: {tag}")

    # Route Inkling-2-Mini-Base directly to its Recipe-A production trainer
    if tag == "ink":
        launcher = COMMON.parent / "Inkling-2-Mini-Base" / "launch_recipe_a.sh"
        nnodes = cfg["world_size"] // 8
        job_name = os.getenv("JOB_NAME", f"inkling2-recipe-a-{mode}")
        cmd = ["bash", str(launcher), job_name, mode, str(nnodes), "bench" if a.phase == "pilot" else a.phase, str(a.master_port)]
        if a.show:
            print(shlex.join(cmd))
            return
        env = os.environ.copy()
        for key in ("global_batch", "epochs", "peak_lr", "min_lr", "lr_decay_steps",
                    "warmup_steps", "router_lr_mult", "weight_decay", "grad_clip",
                    "ctrl_token_weight", "ep_size", "reuse_attn", "ce_chunk", "eval_steps", "save_steps"):
            env.setdefault(key.upper(), str(cfg[key]))
        if "LOOP_PYTHON" in env:
            env["PYTHON"] = env["LOOP_PYTHON"]
        if a.node_rank is not None:
            env["NODE_RANK"] = str(a.node_rank)
        if a.master_addr is not None:
            env["MASTER_ADDR"] = str(a.master_addr)
        subprocess.run(cmd, env=env, check=True)
        return

    micro = cfg["micro"]
    local_gpus = 8
    nodes = cfg["world_size"] // local_gpus
    rank = a.node_rank if a.node_rank is not None else 0
    if not 0 <= rank < nodes or (not a.show and (a.master_addr is None or a.node_rank is None)):
        p.error("Supply --master-addr and --node-rank (or MASTER_ADDR and NODE_RANK) on each allocated node.")

    python, env = environment(tag, "train")
    run_mode = "expanded-norm" if tag in ("o14", "o26") and mode == "expanded" else mode
    env["HF_MODULES_CACHE"] = str(RUNS / "hf-cache" / cfg["model"] / run_mode / a.phase / str(rank))
    env.update(OMP_NUM_THREADS="3", TORCH_NCCL_ASYNC_ERROR_HANDLING="1", PYTORCH_ALLOC_CONF="expandable_segments:True")
    phase = "confirm" if tag.startswith("o") and a.phase == "pilot" else a.phase

    if tag == "nb":
        args = [COMMON / "train_nanbeige.py", mode, phase, micro, cfg["backend"], cfg["ffn"]]
    elif mode == "expanded":
        args = [COMMON.parent / cfg["model"] / "expanded_sft/train.py", phase, micro, cfg["group"], cfg["backend"], cfg["variant"], cfg["ffn"]]
    else:
        env.update(
            GAIR_LAYOUT="balanced",
            GAIR_WORKERS="2",
            GAIR_FFN_CHUNK=str(cfg["ffn"]),
            GAIR_RECOMPUTE="group4",
            GAIR_VARIANT=cfg["variant"],
        )
        args = [COMMON / "train_recovery.py", tag, phase, micro, cfg["backend"]]

    cmd = [
        python, "-m", "torch.distributed.run",
        f"--nnodes={nodes}", f"--nproc-per-node={local_gpus}",
        f"--node-rank={rank}", f"--master-addr={a.master_addr or 'MASTER'}",
        f"--master-port={a.master_port}", *map(str, args),
    ]
    if a.show:
        print(shlex.join(cmd))
        return

    logs = RUNS / cfg["model"] / run_mode / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    query = "timestamp,index,name,utilization.gpu,power.draw,power.limit,memory.used,memory.total"
    with (logs / f"{phase}.node{rank}.gpu.csv").open("w") as output:
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=" + query, "--format=csv", "-l", "5"], stdout=output)
        try:
            subprocess.run(cmd, env=env, check=True)
        finally:
            monitor.terminate()
            monitor.wait()


if __name__ == "__main__":
    main()
