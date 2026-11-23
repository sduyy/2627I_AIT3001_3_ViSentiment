"""Kiến trúc mạng Bidirectional LSTM phân loại cảm xúc văn bản tiếng Việt."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.bilstm.vocab import PAD_IDX


class BiLSTMClassifier(nn.Module):
    """Mô hình BiLSTM: Embedding -> Dropout -> BiLSTM (packed) -> Pooling -> Dropout -> Linear."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.3,
        pooling: str = "last",
        pretrained_embeddings: Optional[np.ndarray] = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if pooling not in ("last", "mean", "last_mean"):
            raise ValueError(f"Chế độ pooling không hợp lệ: {pooling}")

        self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        if pretrained_embeddings is not None:
            weight_tensor = torch.tensor(pretrained_embeddings, dtype=torch.float32)
            self.embedding.weight.data.copy_(weight_tensor)
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        feat_dim = hidden_dim * 4 if pooling == "last_mean" else hidden_dim * 2
        self.head_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Lan truyền thuận với pack_padded_sequence để bỏ qua vị trí <PAD>."""
        emb = self.embed_dropout(self.embedding(input_ids))

        # Đóng gói chuỗi theo độ dài thực giúp BiLSTM không xử lý các token <PAD>
        packed = pack_padded_sequence(
            emb,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, (h_n, _) = self.lstm(packed)

        # Nối trạng thái ẩn cuối của chiều xuôi (h_n[-2]) và chiều ngược (h_n[-1]) ở tầng trên cùng
        last_hidden = torch.cat([h_n[-2], h_n[-1]], dim=-1)

        if self.pooling == "last":
            features = last_hidden
        else:
            unpacked, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=input_ids.size(1)
            )
            mask = (input_ids != PAD_IDX).unsqueeze(-1).float()
            sum_hidden = (unpacked * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1.0)
            mean_hidden = sum_hidden / denom
            features = (
                mean_hidden
                if self.pooling == "mean"
                else torch.cat([last_hidden, mean_hidden], dim=-1)
            )

        logits = self.fc(self.head_dropout(features))
        return logits
