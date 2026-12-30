#!/usr/bin/env python3
"""Progress dashboard + Math-Verify 0.8.0 scorer for all 16 fine-tuned + 4 base paper models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "loop-growth-sft"))

from common_tp import BENCHES, BENCH_SPEC, OUT_ROOT, TOTAL_CASES  # noqa: E402

PAPER_MODELS = [
    # Method 1: Pretrained Looped LLMs (4 Base + 8 Fine-tuned)
    "nb_base",
    "nb_shared",
    "nb_expanded",
    "ink_base",
    "ink_ra_sh_ep5",
    "ink_ra_exp_ep5",
    "o14_base",
    "o14_shared",
    "o14_expanded_norm",
    "o26_base",
    "o26_shared",
    "o26_expanded_norm",
    # Method 2: Standard Non-Looped Backbones (8 Fine-tuned)
    "q3_original",
    "q3_loopres",
    "q3_loopres_growth",
    "q35_original",
    "q35_loopres",
    "q35_loopres_growth",
    "q35_glm54",
    "q35_glm54_growth",
]


def expected_keys():
    return {
        f"{b}|{q}|{r}"
        for b, (n, repeats) in BENCH_SPEC.items()
        for q in range(n)
        for r in range(repeats)
    }


def score_case(item):
    from sft801.benchmark_score import grade, last_box

    model, b, fp, golds = item
    rec = json.loads(fp.read_text())
    if rec["model"] != model and not (
        model == "ink_base" and rec["model"] == "ink-base"
    ):
        raise ValueError(f"Unexpected model in {fp}")
    q, r = rec["q"], rec["repeat"]
    n, repeats = BENCH_SPEC[b]
    if rec["task"] != b or not (0 <= q < n and 0 <= r < repeats):
        raise ValueError(f"Invalid question or repeat in {fp}")
    if rec["seed"] != 42 + 100 * q + r:
        raise ValueError(f"Unexpected seed in {fp}")
    gold = golds[q]
    if "gold" in rec and str(rec["gold"]) != gold:
        raise ValueError(f"Gold mismatch in {fp}")
    text = rec["text"]
    ok, _ = grade(b, text, gold)
    tokens = rec["tokens"]
    budget = rec.get("effective_budget", 32768)
    if (
        rec["finish_reason"] not in ("stop", "length")
        or not 0 <= tokens <= budget <= 32768
    ):
        raise ValueError(f"Invalid termination or length in {fp}")
    return f"{b}|{q}|{r}", [
        int(ok),
        tokens,
        rec["finish_reason"] == "length",
        r"\boxed" in text,
        "</think>" in text,
        bool(last_box(text)),
        budget,
    ]


def summarize(rows):
    import statistics

    benches = {}
    for b, (nq, reps) in BENCH_SPEC.items():
        values = [v for k, v in rows.items() if k.startswith(b + "|")]
        n = len(values)
        correct = sum(v[0] for v in values)
        benches[b] = dict(
            completed=n,
            expected=nq * reps,
            correct=correct,
            acc=correct / n if n else None,
            avg_tokens=statistics.mean(v[1] for v in values) if n else None,
            stop_rate=statistics.mean(not v[2] for v in values) if n else None,
        )

    def macro(field):
        if all(b["completed"] for b in benches.values()):
            return statistics.mean(b[field] for b in benches.values())

    return dict(
        benches=benches,
        macro_avg=macro("acc"),
        macro_length=macro("avg_tokens"),
        missing=sorted(expected_keys() - rows.keys()),
    )


def main():
    import gzip
    import multiprocessing
    import os
    from common_tp import load_raw_questions

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", action="store_true")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path)
    source.add_argument("--model-dir", type=Path)
    source.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--models", nargs="+", choices=PAPER_MODELS, default=PAPER_MODELS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "Outputs/paper_scores")
    args = ap.parse_args()
    if args.model_dir and len(args.models) != 1:
        ap.error("--model-dir requires one --models key")
    if args.workers < 1:
        ap.error("--workers must be positive")
    manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
    if args.score:
        gold = {b: [g for _, g in load_raw_questions(b)] for b in BENCHES}
        args.results.mkdir(parents=True, exist_ok=True)
    failures = []
    pool = (
        multiprocessing.Pool(args.workers) if args.score and args.workers > 1 else None
    )
    try:
        for m in args.models:
            d = (
                args.manifest.parent / manifest["cases"][m]
                if args.manifest
                else args.model_dir or args.out_root / m
            )
            files = [
                (b, fp)
                for b in BENCHES
                for fp in sorted((d / "cases" / b).glob("*.json"))
            ]
            print(f"{m:24} {len(files)}/{TOTAL_CASES} {d}", flush=True)
            if not files:
                failures.append(m)
                continue
            if not args.score:
                continue
            jobs = ((m, b, fp, gold[b]) for b, fp in files)
            pairs = (
                pool.imap(score_case, jobs, chunksize=16)
                if pool
                else map(score_case, jobs)
            )
            rows = {}
            for k, v in pairs:
                if k in rows:
                    raise ValueError(f"{m}: duplicate {k}")
                rows[k] = v
            summary = summarize(rows)
            summary.update(model=m, source=str(d.resolve()))
            if summary["missing"] != sorted(
                manifest.get("known_missing", {}).get(m, [])
            ):
                failures.append(m)
            target = args.results / m
            target.mkdir(exist_ok=True)
            temp = target / f"cases-{os.getpid()}.tmp"
            with gzip.open(temp, "wt") as f:
                json.dump(rows, f)
            temp.replace(target / "cases.json.gz")
            temp.write_text(json.dumps(summary, indent=2) + "\n")
            temp.replace(target / "summary.json")
            print(
                m, summary["macro_avg"], "missing", len(summary["missing"]), flush=True
            )
    finally:
        if pool:
            pool.terminate()
            pool.join()
    if failures:
        raise SystemExit("Missing data or unexpected coverage: " + ", ".join(failures))


if __name__ == "__main__":
    main()
