import re

import numpy as np
import torch
from torch.utils.data import Dataset

VISFD_SENTIMENT_ASPECTS = [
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
VISFD_ALL_ASPECTS = VISFD_SENTIMENT_ASPECTS + [VISFD_OTHERS_ASPECT]

ASPECT2IDX = {name: i for i, name in enumerate(VISFD_ALL_ASPECTS)}
SENTIMENT_STR2ID = {"negative": 0, "neutral": 1, "positive": 2}
SENTIMENT_ID2STR = {0: "Negative", 1: "Neutral", 2: "Positive"}

_TAG_RE = re.compile(r"\{([^}]+)\}")


def parse_visfd_label(label_str):
    asp = np.zeros(len(VISFD_ALL_ASPECTS), dtype=np.float32)
    sent = np.full(len(VISFD_SENTIMENT_ASPECTS), -1, dtype=np.int64)

    for tag in _TAG_RE.findall(str(label_str)):
        item = tag.strip()
        if not item:
            continue
        if "#" not in item:
            if item.upper() == VISFD_OTHERS_ASPECT:
                asp[ASPECT2IDX[VISFD_OTHERS_ASPECT]] = 1.0
            continue

        a_raw, s_raw = item.split("#", 1)
        a_key, s_key = a_raw.strip().upper(), s_raw.strip().lower()
        if a_key in ASPECT2IDX and s_key in SENTIMENT_STR2ID:
            idx = ASPECT2IDX[a_key]
            asp[idx] = 1.0
            if idx < len(VISFD_SENTIMENT_ASPECTS):
                sent[idx] = SENTIMENT_STR2ID[s_key]

    return asp, sent


def format_visfd_prediction(aspect_bin, sent_ids):
    tags = []
    for i, name in enumerate(VISFD_SENTIMENT_ASPECTS):
        if int(aspect_bin[i]) == 1:
            tags.append(f"{{{name}#{SENTIMENT_ID2STR[int(sent_ids[i])]}}}")
    if int(aspect_bin[-1]) == 1:
        tags.append(f"{{{VISFD_OTHERS_ASPECT}}}")
    return ";".join(tags)


class PhoBERTVSFCDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.ids = df["id"].astype(int).tolist()
        self.sentences = df["sentence"].astype(str).tolist()
        self.raw_sentences = df["raw_sentence"].astype(str).tolist()
        self.labels = df["sentiment"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.sentences[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "id": self.ids[idx],
            "raw_sentence": self.raw_sentences[idx],
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class PhoBERTABSADataset(Dataset):
    def __init__(self, df, tokenizer, max_len=192):
        self.ids = df["id"].astype(int).tolist()
        self.sentences = df["sentence"].astype(str).tolist()
        self.raw_sentences = df["raw_sentence"].astype(str).tolist()
        self.raw_labels = df["label"].astype(str).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

        parsed = [parse_visfd_label(lbl) for lbl in self.raw_labels]
        self.aspect_targets = np.stack([p[0] for p in parsed], axis=0)
        self.sentiment_targets = np.stack([p[1] for p in parsed], axis=0)

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        enc = self.tokenizer(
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
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "aspect_labels": torch.tensor(self.aspect_targets[idx], dtype=torch.float32),
            "sentiment_labels": torch.tensor(self.sentiment_targets[idx], dtype=torch.long),
        }
