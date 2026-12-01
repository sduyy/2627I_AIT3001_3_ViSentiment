"""PyTorch Dataset và bộ phân tích nhãn cho PhoBERT trên UIT-VSFC và UIT-ViSFD (ABSA)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# 10 khía cạnh có cực tính cảm xúc trong UIT-ViSFD và nhãn OTHERS (chỉ nhận diện, không có cực tính)
VISFD_SENTIMENT_ASPECTS: List[str] = [
    "SCREEN",
    "CAMERA",
    "FEATURES",
    "BATTERY",
    "PERFORMANCE",
    "STORAGE",
    "DESIGN",
    "PRICE",
    "GENERAL",
    "SER&ACC",
]
VISFD_OTHERS_ASPECT = "OTHERS"
VISFD_ALL_ASPECTS: List[str] = VISFD_SENTIMENT_ASPECTS + [VISFD_OTHERS_ASPECT]

ASPECT2IDX: Dict[str, int] = {name: i for i, name in enumerate(VISFD_ALL_ASPECTS)}
SENTIMENT_STR2ID: Dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
SENTIMENT_ID2STR: Dict[int, str] = {0: "Negative", 1: "Neutral", 2: "Positive"}

_LABEL_TAG_PATTERN = re.compile(r"\{([^}]+)\}")


def parse_visfd_label(label_str: str) -> Tuple[np.ndarray, np.ndarray]:
    """Chuyển chuỗi nhãn dạng '{BATTERY#Positive};{OTHERS}' thành 2 vector mục tiêu.

    Returns:
        aspect_vec: Vector nhị phân kích thước [11] (10 khía cạnh cảm xúc + OTHERS).
        sent_vec: Vector nhãn cảm xúc kích thước [10], giá trị {0, 1, 2} hoặc -1 nếu không xuất hiện.
    """
    aspect_vec = np.zeros(len(VISFD_ALL_ASPECTS), dtype=np.float32)
    sent_vec = np.full(len(VISFD_SENTIMENT_ASPECTS), -1, dtype=np.int64)

    for tag in _LABEL_TAG_PATTERN.findall(str(label_str)):
        item = tag.strip()
        if not item:
            continue
        if "#" not in item:
            if item.upper() == VISFD_OTHERS_ASPECT:
                aspect_vec[ASPECT2IDX[VISFD_OTHERS_ASPECT]] = 1.0
            continue

        aspect_raw, sent_raw = item.split("#", 1)
        aspect_key = aspect_raw.strip().upper()
        sent_key = sent_raw.strip().lower()

        if aspect_key in ASPECT2IDX and sent_key in SENTIMENT_STR2ID:
            idx = ASPECT2IDX[aspect_key]
            aspect_vec[idx] = 1.0
            if idx < len(VISFD_SENTIMENT_ASPECTS):
                sent_vec[idx] = SENTIMENT_STR2ID[sent_key]

    return aspect_vec, sent_vec


def format_visfd_prediction(aspect_bin: np.ndarray, sent_ids: np.ndarray) -> str:
    """Định dạng dự đoán ABSA của một mẫu về chuỗi chuẩn '{ASPECT#Sentiment};{OTHERS}'."""
    tags: List[str] = []
    for idx, aspect in enumerate(VISFD_SENTIMENT_ASPECTS):
        if int(aspect_bin[idx]) == 1:
            sent_name = SENTIMENT_ID2STR[int(sent_ids[idx])]
            tags.append(f"{{{aspect}#{sent_name}}}")
    if int(aspect_bin[-1]) == 1:
        tags.append(f"{{{VISFD_OTHERS_ASPECT}}}")
    return ";".join(tags)


class PhoBERTVSFCDataset(Dataset):
    """Dataset phân loại cảm xúc 3 lớp (UIT-VSFC) dùng tokenizer của PhoBERT."""

    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_len: int = 128) -> None:
        self.ids = df["id"].astype(int).tolist()
        self.sentences = df["sentence"].astype(str).tolist()
        self.raw_sentences = df["raw_sentence"].astype(str).tolist()
        self.labels = df["sentiment"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        encoded = self.tokenizer(
            self.sentences[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "id": self.ids[idx],
            "raw_sentence": self.raw_sentences[idx],
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class PhoBERTABSADataset(Dataset):
    """Dataset Multi-task ABSA cho bộ dữ liệu UIT-ViSFD."""

    def __init__(self, df: pd.DataFrame, tokenizer: Any, max_len: int = 192) -> None:
        self.ids = df["id"].astype(int).tolist()
        self.sentences = df["sentence"].astype(str).tolist()
        self.raw_sentences = df["raw_sentence"].astype(str).tolist()
        self.raw_labels = df["label"].astype(str).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

        parsed = [parse_visfd_label(lbl) for lbl in self.raw_labels]
        self.aspect_targets = np.stack([p[0] for p in parsed], axis=0)
        self.sentiment_targets = np.stack([p[1] for p in parsed], axis=0)

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        encoded = self.tokenizer(
            self.sentences[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "id": self.ids[idx],
            "raw_sentence": self.raw_sentences[idx],
            "raw_label": self.raw_labels[idx],
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "aspect_labels": torch.tensor(self.aspect_targets[idx], dtype=torch.float32),
            "sentiment_labels": torch.tensor(self.sentiment_targets[idx], dtype=torch.long),
        }
