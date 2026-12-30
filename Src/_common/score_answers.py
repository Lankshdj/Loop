import re, unicodedata
from importlib.metadata import version
from math_verify import parse, verify

def last_box(text):
    for m in reversed(list(re.finditer(r'\\boxed\s*\{',text))):
        depth=1
        for i in range(m.end(),len(text)):
            if text[i]=='{':depth+=1
            if text[i]=='}':depth-=1
            if not depth:return text[m.end():i].strip()
    return ''

def norm(x):
    return re.sub(r'\s+', '',unicodedata.normalize('NFC',x).replace('$',''))

def score(task, text, ref, *, tag, stage):
    if version("math-verify") != "0.8.0":
        raise RuntimeError("Use the historical math-verify==0.8.0 environment.")
    ans = last_box(text)
    if task == "diamond":
        return {"correct": ans.upper() == ref, "answer": ans, "needs_review": False}
    if task == "aime26":
        cleaned = text
        if tag in ("o14", "o26") and stage in ("base", "shared"):
            cleaned = re.sub(r"<\|(?:im_start|im_end|endoftext)\|>|</?think>", "", text)
        gold = parse(r"\boxed{" + ref + "}")
        pred = parse(cleaned)
        if not gold:
            raise ValueError("Invalid AIME reference")
        return {"correct": bool(pred and verify(gold, pred)), "answer": ans, "needs_review": False}
    if ans and norm(ans) == norm(ref):
        return {"correct": True, "answer": ans, "needs_review": False}
    verbal = bool(re.search(r"(?<![a-zA-Z\\])[a-zA-Z]{3,}\b", ref.replace(r"\text{", " ")))
    try:
        target = parse(r"\boxed{" + ref.strip().strip("$") + "}")
        pred = parse(r"\boxed{" + ans + "}") if ans else parse(text)
        return {"correct": bool(target and pred and verify(target, pred)),
                "answer": ans, "needs_review": bool((verbal and ans) or not target)}
    except Exception:
        return {"correct": False, "answer": ans, "needs_review": True}
