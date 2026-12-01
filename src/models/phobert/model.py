"""Kiến trúc PhoBERT cho phân loại cảm xúc (UIT-VSFC) và Multi-task ABSA (UIT-ViSFD)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


def get_device() -> torch.device:
    """Tự động chọn thiết bị theo thứ tự ưu tiên: CUDA > Apple MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Đồng bộ GPU trước khi bấm giờ để đo thời gian suy luận chính xác."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def compute_class_weights(
    labels: np.ndarray,
    num_classes: int = 3,
    mode: str = "sqrt",
) -> torch.Tensor:
    """Tính trọng số lớp nhằm cải thiện lớp hiếm Neutral (đồng nhất với BiLSTM)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = float(counts.sum())
    if mode == "inverse":
        weights = total / (num_classes * counts)
    else:
        weights = np.sqrt(total / (num_classes * counts))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss tập trung vào các mẫu khó và lớp thiểu số."""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # Lấy xác suất tương ứng với nhãn đúng của từng mẫu
        target_log_p = log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        target_p = probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)

        loss = -((1.0 - target_p) ** self.gamma) * target_log_p
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[targets]
        return loss.mean()


def _pool_encoder_output(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """Trích xuất vector đại diện câu từ trạng thái ẩn tầng cuối của PhoBERT."""
    if pooling == "cls":
        return last_hidden_state[:, 0]
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


class PhoBERTSentimentClassifier(nn.Module):
    """Mô hình PhoBERT phân loại cảm xúc 3 lớp (hỗ trợ trích xuất attention weights)."""

    def __init__(
        self,
        pretrained_name: str = "vinai/phobert-base-v2",
        num_classes: int = 3,
        dropout: float = 0.2,
        pooling: str = "cls",
        attn_implementation: Optional[str] = None,
    ) -> None:
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError(f"Chế độ pooling không hợp lệ: {pooling}")

        self.pooling = pooling
        load_kwargs = {}
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation
        self.encoder = AutoModel.from_pretrained(pretrained_name, **load_kwargs)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        pooled = _pool_encoder_output(outputs.last_hidden_state, attention_mask, self.pooling)
        logits = self.classifier(self.dropout(pooled))
        if output_attentions:
            return logits, outputs.attentions
        return logits


class PhoBERTMultiTaskABSA(nn.Module):
    """Kiến trúc PhoBERT Multi-task 2 nhánh cho bài toán ABSA trên UIT-ViSFD.

    - Nhánh 1 (Aspect Detection): Dự đoán nhị phân sự xuất hiện của 10 khía cạnh + OTHERS.
    - Nhánh 2 (Sentiment Polarity): Dự đoán 3 mức cảm xúc (Neg/Neu/Pos) cho 10 khía cạnh có cực tính.
    """

    def __init__(
        self,
        pretrained_name: str = "vinai/phobert-base-v2",
        num_all_aspects: int = 11,
        num_sentiment_aspects: int = 10,
        num_sentiments: int = 3,
        dropout: float = 0.2,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError(f"Chế độ pooling không hợp lệ: {pooling}")

        self.pooling = pooling
        self.num_all_aspects = num_all_aspects
        self.num_sentiment_aspects = num_sentiment_aspects
        self.num_sentiments = num_sentiments

        self.encoder = AutoModel.from_pretrained(pretrained_name)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        # Nhánh 1: Multi-label Aspect Detection (10 khía cạnh + OTHERS)
        self.aspect_head = nn.Linear(hidden_size, num_all_aspects)
        # Nhánh 2: Sentiment Polarity cho từng khía cạnh trong 10 khía cạnh có cảm xúc
        self.sentiment_head = nn.Linear(hidden_size, num_sentiment_aspects * num_sentiments)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(
            _pool_encoder_output(outputs.last_hidden_state, attention_mask, self.pooling)
        )
        aspect_logits = self.aspect_head(pooled)
        sentiment_logits = self.sentiment_head(pooled).view(
            -1, self.num_sentiment_aspects, self.num_sentiments
        )
        return aspect_logits, sentiment_logits


def compute_multitask_absa_loss(
    aspect_logits: torch.Tensor,
    sentiment_logits: torch.Tensor,
    aspect_labels: torch.Tensor,
    sentiment_labels: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
    sentiment_loss_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tính tổng hàm mất mát Multi-task: L = L_aspect (BCE) + lambda * L_sentiment (Masked CE)."""
    aspect_loss = F.binary_cross_entropy_with_logits(
        aspect_logits,
        aspect_labels,
        pos_weight=pos_weight,
    )

    # Chỉ tính CrossEntropy cho các khía cạnh thực sự xuất hiện (nhãn != -1)
    flat_logits = sentiment_logits.reshape(-1, sentiment_logits.size(-1))
    flat_targets = sentiment_labels.reshape(-1)
    if (flat_targets != -1).any():
        sentiment_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-1)
    else:
        sentiment_loss = torch.zeros((), device=aspect_logits.device, dtype=aspect_loss.dtype)

    total_loss = aspect_loss + sentiment_loss_weight * sentiment_loss
    return total_loss, aspect_loss, sentiment_loss
