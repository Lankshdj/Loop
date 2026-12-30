"""Recompute the six-benchmark macro statistics and paired tests from scored cases."""

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Src/_common/eval_trainprompt"))
from score_all_tp import BENCHES, PAPER_MODELS, expected_keys

CONFIG = json.loads((ROOT / "Config/comparisons.json").read_text())
ALIASES = CONFIG["aliases"]
BASES = [m for m in PAPER_MODELS if m.endswith("_base")]


def read_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def weights(keys):
    benches = [k.split("|")[0] for k in keys]
    counts = Counter(benches)
    if set(counts) != set(BENCHES):
        raise ValueError("All six benchmarks must be present")
    return np.array([1 / (len(BENCHES) * counts[b]) for b in benches])


def columns(rows, keys):
    return np.array([rows[k][:4] for k in keys], dtype=float).T


def model_stats(rows):
    keys = sorted(rows)
    w = weights(keys)
    correct, length, trunc, boxed = columns(rows, keys)
    c, t = correct.astype(bool), trunc.astype(bool)

    def mean(values, mask):
        return float(np.average(values[mask], weights=w[mask])) if mask.any() else None

    def percent(mask):
        return 100 * mean(t, mask) if mask.any() else None

    per = {}
    for b in BENCHES:
        take = np.array([k.startswith(b + "|") for k in keys])
        per[b] = dict(
            n=int(take.sum()),
            correct=int(c[take].sum()),
            acc=100 * c[take].mean(),
            avg_len=length[take].mean(),
            trunc_rate=100 * t[take].mean(),
        )
    result = dict(
        n_total=len(keys),
        macro_acc=100 * (w @ correct),
        macro_len=w @ length,
        Lc=mean(length, c),
        Lw=mean(length, ~c),
        Lc_eos=mean(length, c & ~t),
        Lw_eos=mean(length, ~c & ~t),
        trunc_all=100 * (w @ trunc),
        trunc_c=percent(c),
        trunc_w=percent(~c),
        per_bench=per,
    )
    math = np.array([not k.startswith("diamond|") for k in keys])
    for label, mask in (("math", math), ("gpqa", ~math)):
        ct = mask & c & t
        result[label] = dict(
            correct=int((mask & c).sum()),
            truncated_correct=int(ct.sum()),
            without_marker=int((ct & (boxed == 0)).sum()),
        )
    if all(len(rows[k]) >= 6 for k in keys):
        n = sum(int(rows[k][5]) for k in keys if k.startswith("diamond|"))
        result["gpqa"].update(
            nonempty=n,
            conditional_acc=100 * result["gpqa"]["correct"] / n if n else None,
        )
    return result


def paired_test(a, b, w, rng, draws):
    """Uniform paired resamples, retaining the macro weight of each sampled unit."""
    if not len(a) or w @ a <= 0:
        raise ValueError("No positive-length common correct sample")
    base, change = w * a, w * (b - a)
    result = dict(
        n=len(a), diff=change.sum() / w.sum(), rel_pct=100 * change.sum() / base.sum()
    )
    if draws:
        samples = np.empty(draws)
        for start in range(0, draws, 128):
            ix = rng.integers(len(a), size=(min(128, draws - start), len(a)))
            samples[start : start + len(ix)] = 100 * change[ix].sum(1) / base[ix].sum(1)
        result.update(
            ci_rel=np.percentile(samples, [2.5, 97.5]).tolist(),
            p_boot=min(1.0, 2 * min(np.mean(samples >= 0), np.mean(samples <= 0))),
        )
    return result


def pair_stats(left, right, rng, draws):
    keys = sorted(left.keys() & right.keys())
    w = weights(keys)
    a, x, tx, bx = columns(left, keys)
    b, y, ty, by = columns(right, keys)
    ac, bc = a.astype(bool), b.astype(bool)
    delta = y - x
    total = w @ delta
    out = dict(n_common=len(keys), dAcc=100 * (w @ (b - a)), dL=total)
    cc = ac & bc
    for name, mask in (
        ("qCC", cc),
        ("qWW", ~ac & ~bc),
        ("qWC", ~ac & bc),
        ("qCW", ac & ~bc),
    ):
        mass = w[mask].sum()
        contribution = w[mask] @ delta[mask]
        out[name] = dict(
            n=int(mask.sum()),
            w_pct=100 * mass,
            contrib=contribution,
            mean_d=contribution / mass if mass else None,
        )

    def share(value):
        return 100 * value / total if total else None

    flip = out["qWC"]["contrib"] + out["qCW"]["contrib"]
    out.update(cFlip=flip, flip_pct=share(flip))

    def test(mask):
        return paired_test(x[mask], y[mask], w[mask], rng, draws)

    out["cc"] = test(cc)
    # Each eligible question receives its benchmark's nominal question weight.
    questions, idx = np.unique([k.rsplit("|", 1)[0] for k in keys], return_inverse=True)
    counts = np.bincount(idx, weights=cc)
    use = counts > 0

    def by_question(values):
        return np.bincount(idx, weights=cc * values)[use] / counts[use]

    out["perq_cc"] = paired_test(
        by_question(x), by_question(y), weights(questions)[use], rng, draws
    )
    out["cc_eos"] = test(cc & (tx == 0) & (ty == 0))
    out["sens"] = {}
    for label, u, v in (
        ("strict_boxed", ac & ((tx == 0) | (bx == 1)), bc & ((ty == 0) | (by == 1))),
        ("strict_eos", ac & (tx == 0), bc & (ty == 0)),
    ):
        f = w[u ^ v] @ delta[u ^ v]
        A, B = 100 * (w @ u), 100 * (w @ v)
        out["sens"][label] = dict(
            accA=A,
            accB=B,
            dAcc=B - A,
            flip=f,
            flip_pct=share(f),
            cc=out["cc_eos"] if label == "strict_eos" else test(u & v),
        )
    return out


def export_tables(out, models, pairs):
    def write(name, rows):
        with (out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    for field, suffix in (("acc", "1_2"), ("avg_len", "5_6")):
        write(
            "tables_" + suffix,
            [
                dict(
                    model=m,
                    n=v["n_total"],
                    **{b: v["per_bench"][b][field] for b in BENCHES},
                    macro_acc=v["macro_acc"],
                    macro_len=v["macro_len"],
                )
                for m, v in models.items()
            ],
        )
    write(
        "table_8",
        [
            dict(
                model=m,
                **{
                    k: v[k]
                    for k in (
                        "trunc_all",
                        "trunc_c",
                        "trunc_w",
                        "Lc",
                        "Lw",
                        "Lc_eos",
                        "Lw_eos",
                    )
                },
            )
            for m, v in models.items()
            if m in ALIASES
        ],
    )

    def flatten(data, prefix=""):
        for k, v in data.items():
            if isinstance(v, dict):
                yield from flatten(v, prefix + k + "_")
            elif isinstance(v, list):
                yield prefix + k + "_low", v[0]
                yield prefix + k + "_high", v[1]
            else:
                yield prefix + k, v

    for table, fields in [
        (7, "n_common dAcc dL qCC qWW qWC qCW cFlip flip_pct"),
        (9, "cc perq_cc cc_eos"),
        (10, "sens"),
    ]:
        write(
            "table_" + str(table),
            [
                dict(pair=k, **dict(flatten({x: v[x] for x in fields.split()})))
                for k, v in pairs.items()
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores", type=Path, required=True, help="Directory produced by score_all_tp.py"
    )
    parser.add_argument(
        "--manifest", type=Path, help="Optional scoring manifest listing known_missing keys"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "Outputs/analysis")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("Use at least one bootstrap draw")
    cache = {}
    for name, model in list(ALIASES.items()) + [(m, m) for m in BASES]:
        path = args.scores / model / "cases.json.gz"
        if not path.is_file():
            parser.error(f"Missing scores for {model}: {path}")
        cache[name] = read_gz(path)
    expected = expected_keys()
    manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
    missing = manifest.get("known_missing", {})
    names = {v: k for k, v in ALIASES.items()}
    models = {}
    for m in PAPER_MODELS:
        name = names.get(m, m)
        rows = cache[name]
        if rows.keys() != expected - set(
            missing.get(m, [])
        ):
            raise ValueError(f"Unexpected coverage for {m}")
        models[name] = model_stats(rows)
    rng = np.random.default_rng(args.seed)
    pairs = {
        label: pair_stats(cache[a], cache[b], rng, args.draws)
        for label, (a, b) in CONFIG["pairs"].items()
    }
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(
        models=models,
        pairs=pairs,
        bootstrap=dict(seed=args.seed, draws=args.draws),
        scores=str(args.scores),
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    export_tables(out, models, pairs)
    coverage = {
        name: dict(n=len(rows), missing=sorted(expected - rows.keys()))
        for name, rows in cache.items()
    }
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(f"{sum(len(d) for d in cache.values())} cases, {len(pairs)} pairs -> {out}")


if __name__ == "__main__":
    main()
