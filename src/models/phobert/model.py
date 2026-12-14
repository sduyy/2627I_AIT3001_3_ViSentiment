import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def compute_class_weights(labels, num_classes=3, mode="sqrt"):
    counts = np.maximum(np.bincount(labels, minlength=num_classes).astype(np.float32), 1.0)
    total = float(counts.sum())
    w = total / (num_classes * counts) if mode == "inverse" else np.sqrt(total / (num_classes * counts))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits, targets):
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        t_log_p = log_p.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        t_p = p.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)

        loss = -((1.0 - t_p) ** self.gamma) * t_log_p
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[targets]
        return loss.mean()


def _pool(hidden, mask, pooling):
    if pooling == "cls":
        return hidden[:, 0]
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)


class PhoBERTSentimentClassifier(nn.Module):
    def __init__(
        self,
        pretrained_name="vinai/phobert-base-v2",
        num_classes=3,
        dropout=0.2,
        pooling="cls",
        attn_implementation=None,
    ):
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError(f"Invalid pooling: {pooling}")

        self.pooling = pooling
        kwargs = {"attn_implementation": attn_implementation} if attn_implementation is not None else {}
        self.encoder = AutoModel.from_pretrained(pretrained_name, **kwargs)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask, output_attentions=False):
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        feat = _pool(out.last_hidden_state, attention_mask, self.pooling)
        logits = self.classifier(self.dropout(feat))
        if output_attentions:
            return logits, out.attentions
        return logits


class PhoBERTMultiTaskABSA(nn.Module):
    def __init__(
        self,
        pretrained_name="vinai/phobert-base-v2",
        num_all_aspects=11,
        num_sentiment_aspects=10,
        num_sentiments=3,
        dropout=0.2,
        pooling="cls",
    ):
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError(f"Invalid pooling: {pooling}")

        self.pooling = pooling
        self.num_all_aspects = num_all_aspects
        self.num_sentiment_aspects = num_sentiment_aspects
        self.num_sentiments = num_sentiments

        self.encoder = AutoModel.from_pretrained(pretrained_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.aspect_head = nn.Linear(hidden, num_all_aspects)
        self.sentiment_head = nn.Linear(hidden, num_sentiment_aspects * num_sentiments)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        feat = self.dropout(_pool(out.last_hidden_state, attention_mask, self.pooling))
        asp_logits = self.aspect_head(feat)
        sent_logits = self.sentiment_head(feat).view(-1, self.num_sentiment_aspects, self.num_sentiments)
        return asp_logits, sent_logits


def compute_multitask_absa_loss(
    aspect_logits,
    sentiment_logits,
    aspect_labels,
    sentiment_labels,
    pos_weight=None,
    sentiment_loss_weight=1.0,
):
    asp_loss = F.binary_cross_entropy_with_logits(aspect_logits, aspect_labels, pos_weight=pos_weight)

    flat_logits = sentiment_logits.reshape(-1, sentiment_logits.size(-1))
    flat_targets = sentiment_labels.reshape(-1)
    if (flat_targets != -1).any():
        sent_loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-1)
    else:
        sent_loss = torch.zeros((), device=aspect_logits.device, dtype=asp_loss.dtype)

    return asp_loss + sentiment_loss_weight * sent_loss, asp_loss, sent_loss
