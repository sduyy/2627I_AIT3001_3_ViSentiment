import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.bilstm.vocab import PAD_IDX


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=300,
        hidden_dim=128,
        num_layers=2,
        num_classes=3,
        dropout=0.3,
        pooling="last",
        pretrained_embeddings=None,
        freeze_embeddings=False,
    ):
        super().__init__()
        if pooling not in ("last", "mean", "last_mean"):
            raise ValueError(f"Invalid pooling: {pooling}")

        self.pooling = pooling
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.tensor(pretrained_embeddings, dtype=torch.float32))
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

    def forward(self, input_ids, lengths):
        emb = self.embed_dropout(self.embedding(input_ids))

        packed = pack_padded_sequence(emb, lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h_n, _) = self.lstm(packed)

        last_h = torch.cat([h_n[-2], h_n[-1]], dim=-1)

        if self.pooling == "last":
            feat = last_h
        else:
            unpacked, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=input_ids.size(1))
            mask = (input_ids != PAD_IDX).unsqueeze(-1).float()
            mean_h = (unpacked * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            feat = mean_h if self.pooling == "mean" else torch.cat([last_h, mean_h], dim=-1)

        return self.fc(self.head_dropout(feat))
