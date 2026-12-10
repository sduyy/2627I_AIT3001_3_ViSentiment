import math
import re
import unicodedata

_VI_VOWELS = "aăâeêioôơuưyàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"

_TONE_REPLACEMENTS = [
    (
        re.compile(rf"(?i)(?<![{_VI_VOWELS}])o([àáảãạ])(?![^\W\d_])"),
        lambda m: _match_case(
            m.group(0),
            {"à": "òa", "á": "óa", "ả": "ỏa", "ã": "õa", "ạ": "ọa"}[m.group(1).lower()],
        ),
    ),
    (
        re.compile(rf"(?i)(?<![{_VI_VOWELS}])o([èéẻẽẹ])(?![^\W\d_])"),
        lambda m: _match_case(
            m.group(0),
            {"è": "òe", "é": "óe", "ẻ": "ỏe", "ẽ": "õe", "ẹ": "ọe"}[m.group(1).lower()],
        ),
    ),
    (
        re.compile(rf"(?i)(?<![q{_VI_VOWELS}])u([ỳýỷỹỵ])(?![^\W\d_])"),
        lambda m: _match_case(
            m.group(0),
            {"ỳ": "ùy", "ý": "úy", "ỷ": "ủy", "ỹ": "ũy", "ỵ": "ụy"}[m.group(1).lower()],
        ),
    ),
]


def _match_case(orig, target):
    if orig.isupper():
        return target.upper()
    if orig[0].isupper():
        return target[0].upper() + target[1:]
    return target


def normalize_unicode(text):
    return unicodedata.normalize("NFC", text)


def remove_control_chars(text):
    out = []
    for ch in text:
        if ch in ("\r", "\n", "\t"):
            out.append(" ")
        elif unicodedata.category(ch) not in ("Cc", "Cf"):
            out.append(ch)
    return "".join(out)


def normalize_tone_placement(text):
    s = text
    for pat, repl in _TONE_REPLACEMENTS:
        s = pat.sub(repl, s)
    return s


def collapse_whitespace(text):
    return " ".join(text.split())


def clean_text(text, lowercase=True, normalize_tones=True):
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""

    s = remove_control_chars(normalize_unicode(str(text)))
    if normalize_tones:
        s = normalize_tone_placement(s)
    s = collapse_whitespace(s)
    return s.lower() if lowercase else s
