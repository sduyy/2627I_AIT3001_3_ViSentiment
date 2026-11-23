"""Xây dựng từ điển và tải/nạp Pretrained Word Embedding tiếng Việt (PhoW2V / FastText)."""

from __future__ import annotations

import json
import os
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import requests
from tqdm import tqdm

from src.preprocessing.text_cleaner import normalize_tone_placement

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

PHOW2V_SOURCES = {
    "syllables_300d": {
        "gdrive_id": "1EEF2xFmL9FZKY9dIwW3fAaHUwBXSRCdi",
        "url": "https://public.vinai.io/word2vec_vi_syllables_300dims.zip",
    },
    "words_300d": {
        "gdrive_id": "1e_zLgwkt1LmmC2rY7DOaPgjwwC-p3h0F",
        "url": "https://public.vinai.io/word2vec_vi_words_300dims.zip",
    },
}


def download_phow2v(save_dir: str | Path = "data/embeddings", level: str = "both") -> List[Path]:
    """Tải và giải nén PhoW2V 300d từ mirror Google Drive chính thức của VinAI."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = []
    if level in ("both", "syllable", "syllables"):
        targets.append(("syllables_300d", out_dir / "word2vec_vi_syllables_300dims.txt"))
    if level in ("both", "word", "words"):
        targets.append(("words_300d", out_dir / "word2vec_vi_words_300dims.txt"))

    saved_paths: List[Path] = []
    for key, txt_path in targets:
        if txt_path.exists() and txt_path.stat().st_size > 0:
            print(f"[PhoW2V] Đã có sẵn: {txt_path}")
            saved_paths.append(txt_path)
            continue

        src_info = PHOW2V_SOURCES[key]
        zip_path = out_dir / f"{txt_path.stem}.zip"
        tmp_zip = zip_path.with_suffix(".zip.tmp")

        try:
            import gdown

            print(f"[PhoW2V] Đang tải {zip_path.name} từ Google Drive mirror chính thức...")
            gdown.download(id=src_info["gdrive_id"], output=str(tmp_zip), quiet=False)
        except Exception as exc:
            print(f"[PhoW2V] gdown thất bại ({exc}), thử tải từ {src_info['url']}...")
            with requests.get(src_info["url"], stream=True, timeout=180) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with open(tmp_zip, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"Downloading {txt_path.stem}",
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

        if not tmp_zip.exists() or tmp_zip.stat().st_size == 0:
            raise RuntimeError(f"Không tải được file {zip_path.name}")
        os.replace(tmp_zip, zip_path)

        print(f"[PhoW2V] Đang giải nén {zip_path.name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if m.endswith(".txt") and not m.startswith("__MACOSX")]
            if not members:
                raise FileNotFoundError(f"Không tìm thấy file .txt trong {zip_path}")
            member_name = members[0]
            info = zf.getinfo(member_name)
            with zf.open(member_name) as src, open(txt_path, "wb") as dst, tqdm(
                total=info.file_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Extracting {txt_path.name}",
            ) as pbar:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
                    pbar.update(len(chunk))

        zip_path.unlink(missing_ok=True)
        print(f"[PhoW2V] Hoàn tất: {txt_path}")
        saved_paths.append(txt_path)

    return saved_paths


class Vocabulary:
    """Ánh xạ token <-> chỉ số nguyên phục vụ huấn luyện BiLSTM."""

    def __init__(self, token2idx: Dict[str, int] | None = None) -> None:
        if token2idx is None:
            self.token2idx: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
        else:
            self.token2idx = dict(token2idx)
        self.idx2token: Dict[int, str] = {idx: tok for tok, idx in self.token2idx.items()}

    def __len__(self) -> int:
        return len(self.token2idx)

    @classmethod
    def build_from_texts(cls, texts: Iterable[str], min_freq: int = 1) -> "Vocabulary":
        """Xây dựng từ điển từ tập văn bản huấn luyện."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(str(text).split())

        vocab = cls()
        for token, freq in counter.most_common():
            if freq >= min_freq and token not in vocab.token2idx:
                idx = len(vocab.token2idx)
                vocab.token2idx[token] = idx
                vocab.idx2token[idx] = token
        return vocab

    def encode(self, text: str, max_len: int = 64) -> List[int]:
        """Chuyển câu đã tách token theo khoảng trắng thành chuỗi chỉ số."""
        tokens = str(text).split()[:max_len]
        if not tokens:
            return [UNK_IDX]
        return [self.token2idx.get(tok, UNK_IDX) for tok in tokens]

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.token2idx, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))


def _old_to_new_tone_variants(token: str) -> List[str]:
    """Sinh thêm biến thể dấu kiểu mới/cũ (ví dụ: hòa <-> hoà, thủy <-> thuỷ) để tăng độ phủ."""
    variants = [token]
    new_style = (
        token.replace("òa", "oà")
        .replace("óa", "oá")
        .replace("ỏa", "oả")
        .replace("õa", "oã")
        .replace("ọa", "oạ")
        .replace("òe", "oè")
        .replace("óe", "oé")
        .replace("ỏe", "oẻ")
        .replace("õe", "oẽ")
        .replace("ọe", "oẹ")
        .replace("ùy", "uỳ")
        .replace("úy", "uý")
        .replace("ủy", "uỷ")
        .replace("ũy", "uỹ")
        .replace("ụy", "uỵ")
    )
    if new_style != token:
        variants.append(new_style)
    old_style = normalize_tone_placement(token)
    if old_style not in variants:
        variants.append(old_style)
    return variants


def load_pretrained_embeddings(
    vocab: Vocabulary,
    vec_path: str | Path,
    embed_dim: int = 300,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Nạp vector tiền huấn luyện (.txt/.vec) theo tập từ vựng hiện có để tiết kiệm RAM."""
    path = Path(vec_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file embedding: {path}. Hãy tải PhoW2V về {path.parent} trước."
        )

    # Ánh xạ mọi biến thể dấu/từ thành phần cần tìm trong file vector
    needed_words: Dict[str, List[int]] = {}
    compound_parts_needed: set[str] = set()
    for tok, idx in vocab.token2idx.items():
        if idx in (PAD_IDX, UNK_IDX):
            continue
        for var in _old_to_new_tone_variants(tok):
            needed_words.setdefault(var, []).append(idx)
        if "_" in tok:
            for part in tok.split("_"):
                if part:
                    for var in _old_to_new_tone_variants(part):
                        compound_parts_needed.add(var)

    found_vectors: Dict[str, np.ndarray] = {}
    all_targets = set(needed_words.keys()) | compound_parts_needed

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip().split()
        total_lines = None
        if len(first_line) == 2 and first_line[0].isdigit() and first_line[1].isdigit():
            total_lines = int(first_line[0])
            file_dim = int(first_line[1])
            if file_dim != embed_dim:
                raise ValueError(f"Chiều embedding không khớp: {file_dim} != {embed_dim}")
        else:
            f.seek(0)

        pbar = tqdm(
            f,
            total=total_lines,
            desc=f"Loading {path.name}",
            unit="vec",
            mininterval=0.5,
        )
        for line in pbar:
            parts = line.rstrip().split(" ")
            if len(parts) <= embed_dim:
                continue
            word = parts[0]
            if word in all_targets and word not in found_vectors:
                vec = np.asarray(parts[1 : 1 + embed_dim], dtype=np.float32)
                if vec.shape[0] == embed_dim:
                    found_vectors[word] = vec

    # Khởi tạo ma trận embedding (dùng độ lệch chuẩn của vector tìm được cho OOV)
    rng = np.random.default_rng(seed)
    if found_vectors:
        sample_mat = np.stack(list(found_vectors.values()), axis=0)
        std = float(np.std(sample_mat))
    else:
        std = 0.05

    matrix = rng.normal(0.0, std, size=(len(vocab), embed_dim)).astype(np.float32)
    matrix[PAD_IDX] = np.zeros(embed_dim, dtype=np.float32)

    direct_hits = 0
    fallback_hits = 0
    for tok, idx in vocab.token2idx.items():
        if idx in (PAD_IDX, UNK_IDX):
            continue

        matched_vec = None
        for var in _old_to_new_tone_variants(tok):
            if var in found_vectors:
                matched_vec = found_vectors[var]
                direct_hits += 1
                break

        if matched_vec is None and "_" in tok:
            sub_vecs = []
            for part in tok.split("_"):
                for var in _old_to_new_tone_variants(part):
                    if var in found_vectors:
                        sub_vecs.append(found_vectors[var])
                        break
            if sub_vecs:
                matched_vec = np.mean(sub_vecs, axis=0).astype(np.float32)
                fallback_hits += 1

        if matched_vec is not None:
            matrix[idx] = matched_vec

    vocab_non_special = max(1, len(vocab) - 2)
    total_covered = direct_hits + fallback_hits
    stats = {
        "vocab_size": len(vocab),
        "non_special_tokens": vocab_non_special,
        "direct_hits": direct_hits,
        "compound_fallback_hits": fallback_hits,
        "total_covered": total_covered,
        "oov_count": vocab_non_special - total_covered,
        "coverage_pct": round(total_covered / vocab_non_special * 100.0, 2),
    }
    return matrix, stats
