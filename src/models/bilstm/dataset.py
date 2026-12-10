import torch
from torch.utils.data import Dataset

from src.models.bilstm.vocab import PAD_IDX


class VSFCDataset(Dataset):
    def __init__(self, df, vocab, max_len=64):
        self.ids = df["id"].astype(int).tolist()
        self.raw_sentences = df["raw_sentence"].astype(str).tolist()
        self.labels = df["sentiment"].astype(int).tolist()
        self.sequences = [vocab.encode(s, max_len=max_len) for s in df["sentence"].astype(str)]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx], self.ids[idx], self.raw_sentences[idx]


def collate_fn(batch):
    seqs, labels, ids, raw_sents = zip(*batch)
    lengths = [max(1, len(s)) for s in seqs]
    max_len = max(lengths)

    padded = torch.full((len(seqs), max_len), fill_value=PAD_IDX, dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    return {
        "input_ids": padded,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "ids": list(ids),
        "raw_sentences": list(raw_sents),
    }
