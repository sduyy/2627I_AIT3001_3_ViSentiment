import unicodedata


def remove_accents(text):
    if not isinstance(text, str):
        return "" if text is None else str(text)

    s = unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", s)
