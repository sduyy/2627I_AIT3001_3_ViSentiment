import json
import re

_ELONGATED_RE = re.compile(r"([^\W\d_])\1{2,}")
_TOKEN_SPLIT_RE = re.compile(r"([^\W_]+)")
_LAUGH_K_RE = re.compile(r"^k{3,}$")


def load_teencode_dict(path="resources/teencode_dict.json"):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k).strip().lower(): str(v).strip() for k, v in raw.items()}


def reduce_elongated_chars(text):
    if not isinstance(text, str):
        return "" if text is None else str(text)
    return _ELONGATED_RE.sub(r"\1", text)


def normalize_teencode(text, teencode_dict=None, reduce_elongation=True):
    if not isinstance(text, str):
        return "" if text is None else str(text)

    mapping = teencode_dict or {}
    parts = _TOKEN_SPLIT_RE.split(text)

    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0 or not part:
            out.append(part)
            continue

        low = part.lower()
        if low in mapping:
            repl = mapping[low]
            out.append(repl.capitalize() if part.istitle() else repl)
            continue

        cand = part
        if reduce_elongation and not _LAUGH_K_RE.fullmatch(low):
            cand = reduce_elongated_chars(part)

        cand_low = cand.lower()
        if cand_low in mapping:
            repl = mapping[cand_low]
            out.append(repl.capitalize() if cand.istitle() else repl)
        else:
            out.append(cand)

    return " ".join("".join(out).split())
