"""Historical boxed-answer evaluation protocol. Use math-verify==0.8.0."""
from importlib.metadata import version
import re
import unicodedata

from math_verify import parse, verify

if version("math-verify") != "0.8.0":
    raise RuntimeError("This evaluation requires math-verify==0.8.0")


def last_box(text):
    for match in reversed(list(re.finditer(r"\\boxed\s*\{", text))):
        depth = 1
        for i in range(match.end(), len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return text[match.end():i].strip()
    return ""


def normalize(text):
    return "".join(unicodedata.normalize("NFC", text).replace("$", "").split())


def grade(task, text, gold):
    """Return (correct, flag for manual review), following the existing 801 evaluator."""
    answer = last_box(text)
    if task == "diamond":
        return answer.upper() == gold, False
    if task == "aime26":
        target = parse(r"\boxed{" + gold + "}")
        if not target:
            raise ValueError("Unparseable AIME reference")
        prediction = parse(text)
        return bool(prediction and verify(target, prediction)), False
    if answer and normalize(answer) == normalize(gold):
        return True, False
    verbal = bool(re.search(r"(?<![a-zA-Z\\])[a-zA-Z]{3,}\b", gold.replace(r"\text{", " ")))
    try:
        target = parse(r"\boxed{" + gold.strip().strip("$") + "}")
        prediction = parse(r"\boxed{" + answer + "}" if answer else text)
        return bool(target and prediction and verify(target, prediction)), bool((verbal and answer) or not target)
    except Exception:
        return False, True
