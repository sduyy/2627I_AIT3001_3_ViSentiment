import json
import os
import zipfile
from collections import Counter
from pathlib import Path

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


def download_phow2v(save_dir="data/embeddings", level="both"):
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = []
    if level in ("both", "syllable", "syllables"):
        targets.append(("syllables_300d", out_dir / "word2vec_vi_syllables_300dims.txt"))
    if level in ("both", "word", "words"):
        targets.append(("words_300d", out_dir / "word2vec_vi_words_300dims.txt"))

    saved = []
    for key, txt_path in targets:
        if txt_path.exists() and txt_path.stat().st_size > 0:
            print("found:", txt_path)
            saved.append(txt_path)
            continue

        src = PHOW2V_SOURCES[key]
        zip_path = out_dir / f"{txt_path.stem}.zip"
        tmp_zip = zip_path.with_suffix(".zip.tmp")

        try:
            import gdown

            print("downloading", zip_path.name)
            gdown.download(id=src["gdrive_id"], output=str(tmp_zip), quiet=False)
        except Exception as e:
            print(f"gdown failed ({e}), trying {src['url']}")
            with requests.get(src["url"], stream=True, timeout=180) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with open(tmp_zip, "wb") as f, tqdm(
                    total=total, unit="B", unit_scale=True, unit_divisor=1024, desc=txt_path.stem
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

        if not tmp_zip.exists() or tmp_zip.stat().st_size == 0:
            raise RuntimeError(f"Failed to download {zip_path.name}")
        os.replace(tmp_zip, zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if m.endswith(".txt") and not m.startswith("__MACOSX")]
            if not members:
                raise FileNotFoundError(f"No .txt file inside {zip_path}")
            info = zf.getinfo(members[0])
            with zf.open(members[0]) as src_f, open(txt_path, "wb") as dst_f, tqdm(
                total=info.file_size, unit="B", unit_scale=True, unit_divisor=1024, desc=f"Extracting {txt_path.name}"
            ) as pbar:
                while True:
                    chunk = src_f.read(1024 * 1024)
                    if not chunk:
                        break
                    dst_f.write(chunk)
                    pbar.update(len(chunk))

        zip_path.unlink(missing_ok=True)
        saved.append(txt_path)

    return saved


class Vocabulary:
    def __init__(self, token2idx=None):
        self.token2idx = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX} if token2idx is None else dict(token2idx)
        self.idx2token = {idx: tok for tok, idx in self.token2idx.items()}

    def __len__(self):
        return len(self.token2idx)

    @classmethod
    def build_from_texts(cls, texts, min_freq=1):
        counts = Counter()
        for text in texts:
            counts.update(str(text).split())

        vocab = cls()
        for tok, freq in counts.most_common():
            if freq >= min_freq and tok not in vocab.token2idx:
                idx = len(vocab.token2idx)
                vocab.token2idx[tok] = idx
                vocab.idx2token[idx] = tok
        return vocab

    def encode(self, text, max_len=64):
        toks = str(text).split()[:max_len]
        if not toks:
            return [UNK_IDX]
        return [self.token2idx.get(t, UNK_IDX) for t in toks]

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.token2idx, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))


def _old_to_new_tone_variants(tok):
    variants = [tok]
    new_style = (
        tok.replace("òa", "oà")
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
    if new_style != tok:
        variants.append(new_style)
    old_style = normalize_tone_placement(tok)
    if old_style not in variants:
        variants.append(old_style)
    return variants


def load_pretrained_embeddings(vocab, vec_path, embed_dim=300, seed=42):
    path = Path(vec_path)
    if not path.exists():
        raise FileNotFoundError(f"Embedding file not found: {path}")

    targets = set()
    for tok, idx in vocab.token2idx.items():
        if idx in (PAD_IDX, UNK_IDX):
            continue
        targets.update(_old_to_new_tone_variants(tok))
        if "_" in tok:
            for part in tok.split("_"):
                if part:
                    targets.update(_old_to_new_tone_variants(part))

    found = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split()
        total = None
        if len(header) == 2 and header[0].isdigit() and header[1].isdigit():
            total = int(header[0])
            if int(header[1]) != embed_dim:
                raise ValueError(f"Embedding dim mismatch: {header[1]} != {embed_dim}")
        else:
            f.seek(0)

        for line in tqdm(f, total=total, desc=f"Loading {path.name}", unit="vec", mininterval=0.5):
            parts = line.rstrip().split(" ")
            if len(parts) <= embed_dim:
                continue
            w = parts[0]
            if w in targets and w not in found:
                vec = np.asarray(parts[1 : 1 + embed_dim], dtype=np.float32)
                if vec.shape[0] == embed_dim:
                    found[w] = vec

    rng = np.random.default_rng(seed)
    std = float(np.std(np.stack(list(found.values()), axis=0))) if found else 0.05
    mat = rng.normal(0.0, std, size=(len(vocab), embed_dim)).astype(np.float32)
    mat[PAD_IDX] = 0.0

    direct, fallback = 0, 0
    for tok, idx in vocab.token2idx.items():
        if idx in (PAD_IDX, UNK_IDX):
            continue

        vec = None
        for var in _old_to_new_tone_variants(tok):
            if var in found:
                vec = found[var]
                direct += 1
                break

        if vec is None and "_" in tok:
            sub = []
            for part in tok.split("_"):
                for var in _old_to_new_tone_variants(part):
                    if var in found:
                        sub.append(found[var])
                        break
            if sub:
                vec = np.mean(sub, axis=0).astype(np.float32)
                fallback += 1

        if vec is not None:
            mat[idx] = vec

    n_tok = max(1, len(vocab) - 2)
    covered = direct + fallback
    stats = {
        "vocab_size": len(vocab),
        "non_special_tokens": n_tok,
        "direct_hits": direct,
        "compound_fallback_hits": fallback,
        "total_covered": covered,
        "oov_count": n_tok - covered,
        "coverage_pct": round(covered / n_tok * 100.0, 2),
    }
    return mat, stats
