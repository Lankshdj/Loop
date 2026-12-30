"""Unified exact-training-prompt inference & scoring dispatcher for all Method-1 models.

Routes Nanbeige4.2-3B-Base, Ouro-1.4B-Base, Ouro-2.6B-Base, and Inkling-2-Mini-Base
directly to Src/_common/eval_trainprompt/ so inference ALWAYS uses the exact verbatim
training prompt (Config/prompts/{nanbeige,chatml,inkling}_prompt.json) and Math-Verify 0.8.0.
"""
import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from runtime_env import COMMON, environment
from layout import CONFIG, MODELS, NAMES, RUNS, checkpoint_run

EVAL_TP_DIR = COMMON / "eval_trainprompt"

MODEL_KEY_MAP = {
    ("nb", "base"): "nb_base",
    ("nb", "shared"): "nb_shared",
    ("nb", "expanded"): "nb_expanded",
    ("o14", "base"): "o14_base",
    ("o14", "shared"): "o14_shared",
    ("o14", "expanded"): "o14_expanded_norm",
    ("o26", "base"): "o26_base",
    ("o26", "shared"): "o26_shared",
    ("o26", "expanded"): "o26_expanded_norm",
    ("ink", "base"): "ink_base",
    ("ink", "shared"): "ink_ra_sh_ep5",
    ("ink", "expanded"): "ink_ra_exp_ep5",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=sorted(NAMES))
    p.add_argument("stage", choices=["base", "shared", "expanded"])
    p.add_argument("--ckpt", type=str, default="", help="Optional checkpoint directory override")
    p.add_argument("--out-dir", type=str, default="", help="Optional output directory override")
    p.add_argument("--worker-id", type=str, default="")
    p.add_argument("--score", action="store_true", help="Score completed outputs with Math-Verify 0.8.0")
    p.add_argument("--dry-run", action="store_true", help="Print the exact command without executing")
    args, extra = p.parse_known_args()

    model_key = MODEL_KEY_MAP[(args.tag, args.stage)]
    if args.score:
        python, env = environment(args.tag, "score")
        cmd = [python, str(EVAL_TP_DIR / "score_all_tp.py"), "--score", "--models", model_key]
        if args.out_dir:
            cmd.extend(["--model-dir", args.out_dir])
        cmd.extend(extra)
    elif args.tag == "ink":
        python, env = environment("ink", "generate")
        eng_cfg = json.loads((CONFIG / "Inkling-2-Mini-Base/inference/engine.json").read_text())
        stage_cfg = eng_cfg[args.stage]
        ckpt = args.ckpt
        if not ckpt:
            if args.stage == "base":
                ckpt = str(MODELS / "Inkling-2-Mini-Base/text-init")
            else:
                rel = Path(stage_cfg["default_ckpt_rel"])
                ckpt = str(Path(os.environ["CKPT_ROOT"]) / Path(*rel.parts[-3:])
                           if "CKPT_ROOT" in os.environ else MODELS.parent / rel)
        cmd = [
            python, str(EVAL_TP_DIR / "eval_ink_tp.py"),
            "--mode", args.stage,
            "--ckpt", ckpt,
            "--model-key", model_key,
            "--precision", stage_cfg.get("precision", "w8"),
            "--kv-dtype", stage_cfg.get("kv_dtype", "int8"),
        ]
        if args.out_dir:
            cmd.extend(["--out-dir", args.out_dir])
        if args.worker_id:
            cmd.extend(["--worker-id", args.worker_id])
        cmd.extend(extra)
    else:
        python, env = environment(args.tag, "generate")
        cmd = [python, str(EVAL_TP_DIR / "eval_vllm_ouro_nb_tp.py"), "--model", model_key]
        if args.ckpt:
            cmd.extend(["--ckpt", args.ckpt])
        elif args.stage != "base":
            stage = "expanded-norm" if args.tag.startswith("o") and args.stage == "expanded" else args.stage
            run = RUNS / NAMES[args.tag] / stage / "full"
            trained = checkpoint_run(run) / "checkpoints/checkpoint-525"
            if trained.is_dir():
                cmd.extend(["--ckpt", str(trained)])
        if args.out_dir:
            cmd.extend(["--out-dir", args.out_dir])
        if args.worker_id:
            cmd.extend(["--worker-id", args.worker_id])
        cmd.extend(extra)

    if args.dry_run:
        print(shlex.join(cmd))
        return
    subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
