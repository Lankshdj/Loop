"""Shared prompt encoding, question keys and work claiming for paper evaluation."""
from __future__ import annotations

import errno
import json
import os
import time
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_asset_root() -> Path:
    if os.environ.get("LOOP_ROOT"):
        return Path(os.environ["LOOP_ROOT"]).resolve()
    return REPO_ROOT


LOOP_ROOT = _resolve_asset_root()
EVAL_ASSETS = LOOP_ROOT / "Data/eval"
PROMPT_JSONS = {
    "chatml": REPO_ROOT / "Config/prompts/chatml_prompt.json",
    "nanbeige": REPO_ROOT / "Config/prompts/nanbeige_prompt.json",
    "inkling": REPO_ROOT / "Config/prompts/inkling_prompt.json",
}
OUT_ROOT = Path(os.environ.get("LOOP_EVAL_OUT", str(REPO_ROOT / "Outputs/runs/eval_trainprompt")))

BENCHES = ["aime26", "hmmt_feb_2025", "hmmt_nov_2025", "hmmt_feb_2026", "imo", "diamond"]
BENCH_SPEC = {
    "aime26": (30, 32),
    "hmmt_feb_2025": (30, 32),
    "hmmt_nov_2025": (30, 32),
    "hmmt_feb_2026": (33, 32),
    "imo": (400, 8),
    "diamond": (198, 8),
}
TOTAL_CASES = sum(nq * rep for nq, rep in BENCH_SPEC.values())  # 8720
CAP = 32768
TEMPERATURE = 1.0
TOP_P = 0.7

# Old short eval prefix used only for stripping raw AIME26 questions out of aime26/nanbeige.json
_OLD_AIME_PREFIX = (
    "You are a helpful assistant.\n\nQuestion: "
    r"Reason step by step. Put your final answer in \boxed{}. Stop after your final answer."
    "\n\n"
)
_OLD_AIME_SUFFIX = "\n\nAnswer:\n"


def load_raw_questions(task: str) -> list[tuple[str, str]]:
    """Return list of (raw_question, gold) indexed by q=0..N-1 with ZERO prompt wrapper."""
    if task == "aime26":
        records = json.loads((EVAL_ASSETS / "aime26/nanbeige.json").read_text(encoding="utf-8"))
        rows: dict[int, tuple[str, str]] = {}
        for r in records:
            txt = r["prompt_text"]
            if not txt.startswith(_OLD_AIME_PREFIX) or not txt.endswith(_OLD_AIME_SUFFIX):
                raise ValueError(f"Unexpected AIME26 archive prompt on q={r.get('question_index')}")
            q = int(r["question_index"])
            val = (txt[len(_OLD_AIME_PREFIX):-len(_OLD_AIME_SUFFIX)].strip(), str(r["gold"]))
            if rows.setdefault(q, val) != val:
                raise ValueError(f"Inconsistent AIME26 question {q}")
    else:
        records = json.loads((EVAL_ASSETS / "questions.json").read_text(encoding="utf-8"))
        rows = {}
        for r in records:
            if r["task"] == task:
                q = int(r["q"])
                if q in rows:
                    raise ValueError(f"Duplicate question {task}/{q}")
                rows[q] = (str(r["question"]).strip(), str(r["gold"]))
    exp_n = BENCH_SPEC[task][0]
    if sorted(rows) != list(range(exp_n)):
        raise ValueError(f"Incomplete question set for {task}: got {len(rows)}, expected {exp_n}")
    return [rows[q] for q in range(exp_n)]


def render_train_prompt_text(family: str, question: str) -> str:
    """Render the EXACT training prompt string verbatim from Data/801/*/PROMPT.json."""
    q = question.strip()
    if family == "chatml":
        p = json.loads(PROMPT_JSONS["chatml"].read_text(encoding="utf-8"))
        return p["input_prefix"] + q + p["input_suffix"]
    if family == "nanbeige":
        p = json.loads(PROMPT_JSONS["nanbeige"].read_text(encoding="utf-8"))
        return p["prefix"] + q + p["suffix"]
    if family == "inkling":
        p = json.loads(PROMPT_JSONS["inkling"].read_text(encoding="utf-8"))
        if "QQQQUESTION" not in p["prefix"]:
            raise ValueError("Missing QQQQUESTION placeholder in ink PROMPT.json")
        return p["prefix"].replace("QQQQUESTION", q)
    raise ValueError(f"Unknown prompt family: {family}")


def build_prompt_encoder(family: str, tokenizer_path: str | Path) -> Callable[[str], list[int]]:
    """Return exact question -> prompt_token_ids matching Data/801/*/train.arrow token-for-token."""
    if family == "chatml":
        from transformers import AutoTokenizer
        p = json.loads(PROMPT_JSONS["chatml"].read_text(encoding="utf-8"))
        pfx, sfx = p["input_prefix"], p["input_suffix"]
        tok = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)
        def enc(q: str) -> list[int]:
            return tok.encode(pfx + q.strip() + sfx, add_special_tokens=False)
        return enc
    if family == "nanbeige":
        from sentencepiece import SentencePieceProcessor
        p = json.loads(PROMPT_JSONS["nanbeige"].read_text(encoding="utf-8"))
        pfx, sfx, bos_id = p["prefix"], p["suffix"], int(p["bos_id"])
        sp = SentencePieceProcessor(model_file=str(tokenizer_path))
        def enc(q: str) -> list[int]:
            return [bos_id] + list(sp.encode(pfx + q.strip() + sfx))
        return enc
    if family == "inkling":
        from tokenizers import Tokenizer
        p = json.loads(PROMPT_JSONS["inkling"].read_text(encoding="utf-8"))
        tmpl = p["prefix"]
        tk = Tokenizer.from_file(str(tokenizer_path))
        tk.no_padding()
        tk.no_truncation()
        def enc(q: str) -> list[int]:
            return list(tk.encode(tmpl.replace("QQQQUESTION", q.strip()), add_special_tokens=False).ids)
        return enc
    raise ValueError(f"Unknown family: {family}")


def build_groups(benches: list[str] | None = None) -> tuple[list[tuple[str, list[dict]]], dict[tuple[str, int], str]]:
    """Build 545 deterministic 16-case prompt-grouped work-stealing chunks across all 6 benchmarks.

    Each case dict has: task, q, repeat, seed (= 42 + 100*q + repeat), index (= q*repeats + repeat), gold.
    """
    benches = benches or BENCHES
    groups: list[tuple[str, list[dict]]] = []
    q_text: dict[tuple[str, int], str] = {}
    for task in benches:
        nq, repeats = BENCH_SPEC[task]
        rows = load_raw_questions(task)
        assert len(rows) == nq
        for q, (question, _) in enumerate(rows):
            q_text[(task, q)] = question
        if repeats == 32:
            for q, (_, gold) in enumerate(rows):
                g_a = [
                    {"task": task, "q": q, "repeat": r, "seed": 42 + 100 * q + r, "index": q * repeats + r, "gold": gold}
                    for r in range(0, 16)
                ]
                g_b = [
                    {"task": task, "q": q, "repeat": r, "seed": 42 + 100 * q + r, "index": q * repeats + r, "gold": gold}
                    for r in range(16, 32)
                ]
                groups.append((f"{task}__q{q:04d}_a", g_a))
                groups.append((f"{task}__q{q:04d}_b", g_b))
        elif repeats == 8:
            for i in range(0, nq, 2):
                g_rows = []
                for q in range(i, min(i + 2, nq)):
                    _, gold = rows[q]
                    for r in range(repeats):
                        g_rows.append(
                            {"task": task, "q": q, "repeat": r, "seed": 42 + 100 * q + r, "index": q * repeats + r, "gold": gold}
                        )
                groups.append((f"{task}__g8_{i:04d}", g_rows))
        else:
            raise ValueError(f"Unexpected repeat count {repeats} for {task}")
    return groups, q_text


def case_path(out_dir: Path, task: str, q: int, repeat: int) -> Path:
    return out_dir / "cases" / task / f"q{q:04d}-r{repeat:02d}.json"


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def count_completed_cases(out_dir: Path, benches: list[str] | None = None) -> int:
    benches = benches or BENCHES
    n = 0
    for b in benches:
        d = out_dir / "cases" / b
        if d.is_dir():
            n += sum(1 for x in d.iterdir() if x.suffix == ".json" and not x.name.endswith(".tmp"))
    return n


class GroupClaimer:
    """Atomic O_EXCL work-stealing claim manager with 2-pass stale-claim recovery and heartbeat."""

    def __init__(self, out_dir: Path, groups: list[tuple[str, list[dict]]], worker_id: str, reclaim_stale_sec: float = 900.0):
        self.out_dir = Path(out_dir)
        self.claim_dir = self.out_dir / "claims"
        self.claim_dir.mkdir(parents=True, exist_ok=True)
        self.groups = groups
        self.worker_id = worker_id
        self.reclaim_stale_sec = float(reclaim_stale_sec)
        self._pass = 1
        self._cursor = 0
        self.exhausted = False
        # Active claimed groups: gid -> (claim_path, set of pending case keys (task, q, repeat))
        self.active_claims: dict[str, tuple[Path, set[tuple[str, int, int]]]] = {}

    def _try_claim_file(self, gid: str, reclaim_sec: float) -> Path | None:
        p = self.claim_dir / f"{gid}.claim"
        try:
            fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"worker": self.worker_id, "ts": time.time()}) + "\n")
            return p
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise
            if reclaim_sec > 0.0:
                try:
                    age = time.time() - p.stat().st_mtime
                    if age > reclaim_sec:
                        p.unlink(missing_ok=True)
                        return self._try_claim_file(gid, 0.0)
                except OSError:
                    pass
            return None

    def claim_next_group(self) -> tuple[str, list[dict]] | None:
        while not self.exhausted:
            if self._cursor >= len(self.groups):
                if self._pass == 1 and self.reclaim_stale_sec > 0.0:
                    self._pass = 2
                    self._cursor = 0
                else:
                    self.exhausted = True
                    return None
            gid, g_rows = self.groups[self._cursor]
            self._cursor += 1
            if (self.claim_dir / f"{gid}.done").is_file():
                continue
            rem = [r for r in g_rows if not case_path(self.out_dir, r["task"], r["q"], r["repeat"]).is_file()]
            if not rem:
                try:
                    (self.claim_dir / f"{gid}.done").touch()
                except OSError:
                    pass
                continue
            reclaim = self.reclaim_stale_sec if self._pass == 2 else 0.0
            cp = self._try_claim_file(gid, reclaim)
            if cp is None:
                continue
            # Re-check after winning the lock
            rem = [r for r in g_rows if not case_path(self.out_dir, r["task"], r["q"], r["repeat"]).is_file()]
            if not rem:
                try:
                    (self.claim_dir / f"{gid}.done").touch()
                except OSError:
                    pass
                continue
            keys = {(r["task"], r["q"], r["repeat"]) for r in rem}
            self.active_claims[gid] = (cp, keys)
            return gid, rem
        return None

    def mark_case_done(self, gid: str, task: str, q: int, repeat: int) -> None:
        entry = self.active_claims.get(gid)
        if entry is None:
            return
        cp, keys = entry
        keys.discard((task, q, repeat))
        if not keys:
            self.active_claims.pop(gid, None)
            try:
                (self.claim_dir / f"{gid}.done").touch()
            except OSError:
                pass

    def touch_active(self) -> None:
        for cp, _ in list(self.active_claims.values()):
            try:
                os.utime(cp, None)
            except OSError:
                pass

    def release_unfinished(self) -> None:
        for gid, (cp, keys) in list(self.active_claims.items()):
            if keys:
                try:
                    cp.unlink(missing_ok=True)
                except OSError:
                    pass
        self.active_claims.clear()


def has_available_work(out_dir: Path, reclaim_stale_sec: float = 900.0) -> bool:
    """Fast O(545) check before spinning up a heavy GPU engine."""
    claim_dir = Path(out_dir) / "claims"
    if not claim_dir.is_dir():
        return True
    now = time.time()
    groups, _ = build_groups()
    for gid, g_rows in groups:
        if (claim_dir / f"{gid}.done").is_file():
            continue
        cp = claim_dir / f"{gid}.claim"
        if not cp.is_file():
            # Unclaimed; check if actually missing any case
            if any(not case_path(out_dir, r["task"], r["q"], r["repeat"]).is_file() for r in g_rows):
                return True
            try:
                (claim_dir / f"{gid}.done").touch()
            except OSError:
                pass
            continue
        if reclaim_stale_sec > 0.0:
            try:
                if now - cp.stat().st_mtime > reclaim_stale_sec:
                    if any(not case_path(out_dir, r["task"], r["q"], r["repeat"]).is_file() for r in g_rows):
                        return True
            except OSError:
                return True
    return False


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "has_work":
        out_d = Path(sys.argv[2])
        reclaim = float(sys.argv[3]) if len(sys.argv) > 3 else 900.0
        sys.exit(0 if has_available_work(out_d, reclaim) else 1)


def check_output_identity(out_dir, model, checkpoint):
    """Never append generations from another model or checkpoint."""
    path = out_dir / "manifest.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if (saved.get("model_key") != model or
                Path(saved.get("checkpoint", "")).resolve() != Path(checkpoint).resolve()):
            raise ValueError(f"Checkpoint mismatch in {path}. Select a fresh --out-dir.")
