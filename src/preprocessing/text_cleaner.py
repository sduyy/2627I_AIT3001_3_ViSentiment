"""Các hàm làm sạch và chuẩn hóa văn bản tiếng Việt."""

from __future__ import annotations

import math
import re
import unicodedata

_VI_VOWELS = "aăâeêioôơuưyàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"

# Chuẩn hóa quy tắc đặt dấu thanh cho các vần mở (oà -> òa, oè -> òe, uỳ -> ùy...) theo chuẩn phổ biến trong UIT-VSFC.
# Dùng (?![^\W\d_]) để chỉ áp dụng cho âm tiết mở (tránh biến "loát/toàn/hoạt" thành "lóat/tòan/hòat"),
# không đứng sau nguyên âm (tránh lỗi ghép dính chữ như "lưuý" -> "lưúy"),
# và loại trừ nhóm âm đầu "qu-" (như quý, quỳ, quỷ, quỹ, quỵ) vì dấu luôn nằm trên âm "y".
_TONE_REPLACEMENTS = [
    # Nhóm oa -> òa, óa, ...
    (
        re.compile(rf"(?i)(?<![{_VI_VOWELS}])o([àáảãạ])(?![^\W\d_])"),
        lambda m: _match_case(
            m.group(0),
            {"à": "òa", "á": "óa", "ả": "ỏa", "ã": "õa", "ạ": "ọa"}[m.group(1).lower()],
        ),
    ),
    # Nhóm oe -> òe, óe, ...
    (
        re.compile(rf"(?i)(?<![{_VI_VOWELS}])o([èéẻẽẹ])(?![^\W\d_])"),
        lambda m: _match_case(
            m.group(0),
            {"è": "òe", "é": "óe", "ẻ": "ỏe", "ẽ": "õe", "ẹ": "ọe"}[m.group(1).lower()],
        ),
    ),
    # Nhóm uy -> ùy, úy, ... (không áp dụng cho "qu-" và sau nguyên âm)
    (
        re.compile(rf"(?i)(?<![q{_VI_VOWELS}])u([ỳýỷỹỵ])(?![^\W\d_])"),
        lambda m: _match_case(
            m.group(0),
            {"ỳ": "ùy", "ý": "úy", "ỷ": "ủy", "ỹ": "ũy", "ỵ": "ụy"}[m.group(1).lower()],
        ),
    ),
]


def _match_case(original: str, target_lower: str) -> str:
    """Giữ nguyên dạng chữ hoa/thường gần đúng cho cụm 2 ký tự sau khi chuẩn hóa dấu."""
    if original.isupper():
        return target_lower.upper()
    if original[0].isupper():
        return target_lower[0].upper() + target_lower[1:]
    return target_lower


def normalize_unicode(text: str) -> str:
    """Chuẩn hóa văn bản về bảng mã Unicode dựng sẵn (NFC)."""
    return unicodedata.normalize("NFC", text)


def remove_control_chars(text: str) -> str:
    """Thay ký tự xuống dòng/tab bằng khoảng trắng và loại bỏ ký tự điều khiển ẩn."""
    cleaned_chars = []
    for ch in text:
        if ch in ("\r", "\n", "\t"):
            cleaned_chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        # Loại bỏ Control (Cc) và Format/Zero-width (Cf)
        if cat in ("Cc", "Cf"):
            continue
        cleaned_chars.append(ch)
    return "".join(cleaned_chars)


def normalize_tone_placement(text: str) -> str:
    """Chuẩn hóa vị trí đặt dấu thanh cho các vần oa, oe, uy (trừ âm đầu qu-)."""
    result = text
    for pattern, repl in _TONE_REPLACEMENTS:
        result = pattern.sub(repl, result)
    return result


def collapse_whitespace(text: str) -> str:
    """Gom nhiều khoảng trắng liên tiếp thành một dấu cách và cắt khoảng trắng hai đầu."""
    return " ".join(text.split())


def clean_text(
    text: object,
    lowercase: bool = True,
    normalize_tones: bool = True,
) -> str:
    """Pipeline làm sạch cơ bản cho một câu/bình luận tiếng Việt.

    Giữ lại dấu câu mang sắc thái cảm xúc (`!`, `?`, `,`, `.`).
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""

    result = str(text)
    result = normalize_unicode(result)
    result = remove_control_chars(result)
    if normalize_tones:
        result = normalize_tone_placement(result)
    result = collapse_whitespace(result)
    if lowercase:
        result = result.lower()
    return result
