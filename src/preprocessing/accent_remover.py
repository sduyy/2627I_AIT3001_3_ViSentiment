"""Tiện ích lược bỏ dấu thanh và dấu mũ tiếng Việt để kiểm tra độ bền vững mô hình."""

import unicodedata


def remove_accents(text: str) -> str:
    """Lược bỏ toàn bộ dấu thanh và dấu mũ tiếng Việt khỏi văn bản.

    Giữ nguyên chữ cái nền (bao gồm ánh xạ đ -> d, Đ -> D), khoảng trắng và dấu câu.
    """
    if not isinstance(text, str):
        return "" if text is None else str(text)

    # Chuẩn hóa về NFC trước, sau đó tách tổ hợp dấu theo NFD để lọc dấu (category Mn)
    normalized = unicodedata.normalize("NFC", text)
    replaced = normalized.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)
