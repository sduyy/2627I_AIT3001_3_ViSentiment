"""PyTorch Dataset và dynamic padding theo batch cho mô hình BiLSTM."""

from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.models.bilstm.vocab import PAD_IDX, Vocabulary


class VSFCDataset(Dataset):
    """Dataset chứa chuỗi chỉ số token đã mã hóa cho UIT-VSFC."""

    def __init__(self, df: pd.DataFrame, vocab: Vocabulary, max_len: int = 64) -> None:
        self.ids: List[int] = df["id"].astype(int).tolist()
        self.raw_sentences: List[str] = df["raw_sentence"].astype(str).tolist()
        self.labels: List[int] = df["sentiment"].astype(int).tolist()
        self.sequences: List[List[int]] = [
            vocab.encode(sent, max_len=max_len) for sent in df["sentence"].astype(str)
        ]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[List[int], int, int, str]:
        return (
            self.sequences[idx],
            self.labels[idx],
            self.ids[idx],
            self.raw_sentences[idx],
        )


def collate_fn(batch: List[Tuple[List[int], int, int, str]]) -> Dict[str, object]:
    """Thực hiện dynamic padding theo độ dài lớn nhất trong batch hiện tại."""
    seqs, labels, ids, raw_sentences = zip(*batch)
    lengths = [max(1, len(seq)) for seq in seqs]
    max_batch_len = max(lengths)

    padded = torch.full((len(seqs), max_batch_len), fill_value=PAD_IDX, dtype=torch.long)
    for row_idx, seq in enumerate(seqs):
        if seq:
            padded[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    return {
        "input_ids": padded,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "ids": list(ids),
        "raw_sentences": list(raw_sentences),
    }
