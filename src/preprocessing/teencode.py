"""Chuẩn hóa teencode, từ viết tắt và ký tự lặp kéo dài trong văn bản tiếng Việt."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

# Khớp từ 3 ký tự chữ cái giống nhau liên tiếp trở lên (không ảnh hưởng số và dấu "_")
_ELONGATED_PATTERN = re.compile(r"([^\W\d_])\1{2,}")
# Tách token chữ/số (không gồm "_") để chỉ thay thế đúng ranh giới từ
_TOKEN_SPLIT_PATTERN = re.compile(r"([^\W_]+)")
# Tránh rút gọn chuỗi cười "kkk", "kkkk" thành "k" rồi ánh xạ nhầm thành "không"
_LAUGH_K_PATTERN = re.compile(r"^k{3,}$")


def load_teencode_dict(path: str | Path = "resources/teencode_dict.json") -> Dict[str, str]:
    """Đọc từ điển ánh xạ teencode từ file JSON và chuẩn hóa key về chữ thường."""
    with open(path, "r", encoding="utf-8") as f:
        raw_dict = json.load(f)
    return {str(k).strip().lower(): str(v).strip() for k, v in raw_dict.items()}


def reduce_elongated_chars(text: str) -> str:
    """Rút gọn các ký tự chữ cái lặp liên tiếp từ 3 lần trở lên (vd: đẹpppp -> đẹp)."""
    if not isinstance(text, str):
        return "" if text is None else str(text)
    return _ELONGATED_PATTERN.sub(r"\1", text)


def normalize_teencode(
    text: str,
    teencode_dict: Dict[str, str] | None = None,
    reduce_elongation: bool = True,
) -> str:
    """Chuẩn hóa teencode và ký tự kéo dài theo đúng ranh giới từ."""
    if not isinstance(text, str):
        return "" if text is None else str(text)

    mapping = teencode_dict or {}
    parts = _TOKEN_SPLIT_PATTERN.split(text)

    normalized_parts = []
    for idx, part in enumerate(parts):
        # Các phần tử ở vị trí lẻ là token chữ/số; vị trí chẵn là khoảng trắng/dấu câu
        if idx % 2 == 0 or not part:
            normalized_parts.append(part)
            continue

        token_lower = part.lower()
        if token_lower in mapping:
            replacement = mapping[token_lower]
            normalized_parts.append(
                replacement.capitalize() if part.istitle() else replacement
            )
            continue

        candidate = part
        if reduce_elongation and not _LAUGH_K_PATTERN.fullmatch(token_lower):
            candidate = reduce_elongated_chars(part)

        cand_lower = candidate.lower()
        if cand_lower in mapping:
            replacement = mapping[cand_lower]
            normalized_parts.append(
                replacement.capitalize() if candidate.istitle() else replacement
            )
        else:
            normalized_parts.append(candidate)

    return " ".join("".join(normalized_parts).split())
