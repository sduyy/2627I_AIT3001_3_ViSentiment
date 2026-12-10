import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import (
    compute_classification_metrics,
    format_run_name,
    plot_confusion_matrix,
    save_metrics,
    save_predictions,
)
from src.models.bilstm.dataset import VSFCDataset, collate_fn
from src.models.bilstm.model import BiLSTMClassifier
from src.models.bilstm.vocab import Vocabulary, load_pretrained_embeddings
from src.utils.seed import set_seed
from src.utils.wandb_logger import WandbLogger


def load_split(proc_dir, fname):
    df = pd.read_csv(proc_dir / fname, keep_default_na=False)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["sentiment"] = df["sentiment"].astype(int)
    return df


def compute_class_weights(labels, mode="sqrt"):
    counts = np.maximum(np.bincount(labels, minlength=3).astype(np.float32), 1.0)
    total = float(counts.sum())
    w = total / (3.0 * counts) if mode == "inverse" else np.sqrt(total / (3.0 * counts))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    loss_sum, n = 0.0, 0
    y_true, y_pred, probs_list, ids, raws = [], [], [], [], []

    for batch in loader:
        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)

        logits = model(x, batch["lengths"])
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=-1)

        bs = y.size(0)
        loss_sum += float(loss.item()) * bs
        n += bs

        y_true.extend(y.cpu().tolist())
        y_pred.extend(probs.argmax(dim=-1).cpu().tolist())
        probs_list.append(probs.cpu().numpy())
        ids.extend(batch["ids"])
        raws.extend(batch["raw_sentences"])

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    prob_mat = np.concatenate(probs_list, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    return loss_sum / max(1, n), metrics, y_true, y_pred, prob_mat, ids, raws


def plot_learning_curves(history, out_path, title):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ep = [h["epoch"] for h in history]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].plot(ep, [h["train_loss"] for h in history], marker="o", markersize=4, label="Train Loss")
    axes[0].plot(ep, [h["val_loss"] for h in history], marker="s", markersize=4, label="Val Loss")
    axes[0].set_title("Loss qua các epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, [h["val_macro_f1"] * 100 for h in history], marker="o", markersize=4, color="#1b9e77", label="Val Macro-F1")
    axes[1].set_title("Validation Macro-F1 (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def parse_args():
    p = argparse.ArgumentParser(description="Train & evaluate BiLSTM classifier.")
    p.add_argument("--config", type=Path, default=Path("configs/bilstm.yaml"))
    p.add_argument("--seg", choices=["syllable", "word"], default="word")
    p.add_argument("--embedding", choices=["random", "phow2v", "custom"], default="phow2v")
    p.add_argument("--vec-path", type=Path, default=None)
    p.add_argument("--freeze-emb", action="store_true")
    p.add_argument("--weighted-loss", action="store_true")
    p.add_argument("--weight-mode", choices=["sqrt", "inverse"], default=None)
    p.add_argument("--pooling", choices=["last", "mean", "last_mean"], default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--eval-variants", action="store_true")
    p.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg, emb_cfg, model_cfg, train_cfg, out_cfg = (
        cfg["data"], cfg["embeddings"], cfg["model"], cfg["training"], cfg["outputs"]
    )

    proc_dir = Path(data_cfg["processed_dir"])
    dataset = data_cfg.get("dataset", "uit_vsfc")
    max_len = int(data_cfg.get("max_len", 64))
    min_freq = int(data_cfg.get("min_freq", 1))

    embed_dim = int(emb_cfg.get("embed_dim", 300))
    freeze_emb = bool(args.freeze_emb or emb_cfg.get("freeze", False))
    pooling = args.pooling or model_cfg.get("pooling", "last")
    batch_size = int(args.batch_size or train_cfg.get("batch_size", 64))
    epochs = int(args.epochs or train_cfg.get("epochs", 20))
    lr = float(args.lr or train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("patience", 5))
    weight_mode = args.weight_mode or train_cfg.get("class_weight_mode", "sqrt")

    parts = [args.embedding]
    if freeze_emb and args.embedding != "random":
        parts.append("freeze")
    if args.weighted_loss:
        parts.append("weighted" if weight_mode == "sqrt" else f"weighted_{weight_mode}")
    variant = "_".join(parts)

    run_name = format_run_name("bilstm", dataset, args.seg, variant, seed=seed)
    wandb_mode = args.wandb_mode or cfg.get("wandb", {}).get("mode", "offline")

    print(f"{run_name} | {device}")
    train_df = load_split(proc_dir, f"train_{args.seg}.csv")
    val_df = load_split(proc_dir, f"val_{args.seg}.csv")
    test_df = load_split(proc_dir, f"test_{args.seg}.csv")

    vocab = Vocabulary.build_from_texts(train_df["sentence"], min_freq=min_freq)
    print(f"vocab={len(vocab):,} (min_freq={min_freq})")

    emb_mat = None
    emb_stats = {"vocab_size": len(vocab), "coverage_pct": 0.0}
    if args.embedding != "random":
        vec_path = args.vec_path or Path(emb_cfg["syllable_path" if args.seg == "syllable" else "word_path"])
        emb_mat, emb_stats = load_pretrained_embeddings(vocab, vec_path, embed_dim=embed_dim, seed=seed)
        print(
            f"emb {vec_path.name}: {emb_stats['coverage_pct']:.2f}% "
            f"({emb_stats['total_covered']}/{emb_stats['non_special_tokens']}, "
            f"fallback={emb_stats['compound_fallback_hits']}, oov={emb_stats['oov_count']})"
        )

    train_loader = DataLoader(VSFCDataset(train_df, vocab, max_len), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(VSFCDataset(val_df, vocab, max_len), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(VSFCDataset(test_df, vocab, max_len), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        num_classes=3,
        dropout=float(model_cfg.get("dropout", 0.3)),
        pooling=pooling,
        pretrained_embeddings=emb_mat,
        freeze_embeddings=freeze_emb,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params={n_params:,} (trainable={n_train:,})")

    if args.weighted_loss:
        cw = compute_class_weights(train_df["sentiment"].to_numpy(), mode=weight_mode)
        print(f"class weights ({weight_mode}): {[round(x, 3) for x in cw.tolist()]}")
        criterion = nn.CrossEntropyLoss(weight=cw.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "model": "bilstm",
            "dataset": dataset,
            "segmentation": args.seg,
            "embedding": args.embedding,
            "freeze_emb": freeze_emb,
            "weighted_loss": args.weighted_loss,
            "weight_mode": weight_mode if args.weighted_loss else "none",
            "pooling": pooling,
            "max_len": max_len,
            "embed_dim": embed_dim,
            "hidden_dim": model_cfg.get("hidden_dim", 128),
            "num_layers": model_cfg.get("num_layers", 2),
            "dropout": model_cfg.get("dropout", 0.3),
            "batch_size": batch_size,
            "lr": lr,
            "epochs": epochs,
            "seed": seed,
            "vocab_coverage_pct": emb_stats["coverage_pct"],
        },
        mode=wandb_mode,
        tags=["bilstm", args.seg, variant],
    )

    ckpt_path = Path(out_cfg["checkpoints_dir"]) / f"{run_name}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_f1, best_ep, bad_epochs = -1.0, 0, 0
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {ep:02d}/{epochs:02d}", unit="batch", leave=False)
        for batch in pbar:
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)

            optimizer.zero_grad()
            loss = criterion(model(x, batch["lengths"]), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            bs = y.size(0)
            loss_sum += float(loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=f"{loss_sum / seen:.4f}")

        tr_loss = loss_sum / max(1, seen)
        val_loss, val_m, *_ = evaluate_loader(model, val_loader, criterion, device)
        val_f1, val_acc = val_m["macro_f1"], val_m["accuracy"]
        scheduler.step(val_f1)

        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": val_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1})
        logger.log(
            {
                "epoch": ep,
                "train/loss": tr_loss,
                "val/loss": val_loss,
                "val/accuracy": val_acc,
                "val/macro_f1": val_f1,
                "val/f1_neutral": val_m["f1_per_class"]["neutral"],
                "lr": optimizer.param_groups[0]["lr"],
            },
            step=ep,
        )

        tag = ""
        if val_f1 > best_f1:
            best_f1, best_ep, bad_epochs = val_f1, ep, 0
            torch.save(
                {"model_state_dict": model.state_dict(), "vocab": vocab.token2idx, "epoch": ep, "val_macro_f1": val_f1},
                ckpt_path,
            )
            tag = " *"
        else:
            bad_epochs += 1

        print(
            f"ep {ep:02d}/{epochs:02d} | tr {tr_loss:.4f} | val {val_loss:.4f} | "
            f"acc {val_acc*100:.2f} | f1 {val_f1*100:.2f} | neu {val_m['f1_per_class']['neutral']*100:.2f}{tag}"
        )

        if bad_epochs >= patience:
            print(f"early stop at ep {ep} (best ep {best_ep})")
            break

    train_time = time.perf_counter() - t0
    lc_path = plot_learning_curves(history, Path(out_cfg["figures_dir"]) / f"lc_{run_name}.png", f"Learning Curve – {run_name}")
    print(f"done in {train_time:.1f}s | saved:", lc_path)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    def _eval_and_save(loader, eval_run, split, var_name, plot_cm):
        _, m, y_true, y_pred, probs, ids, raws = evaluate_loader(model, loader, criterion, device)
        pred_path = save_predictions(
            ids, raws, y_true, y_pred, probs, Path(out_cfg["predictions_dir"]) / f"{eval_run}_test.csv"
        )
        cm_path = (
            plot_confusion_matrix(m["confusion_matrix"], Path(out_cfg["figures_dir"]) / f"cm_{eval_run}.png", f"Confusion Matrix – {eval_run}")
            if plot_cm
            else None
        )

        payload = {
            "model": "bilstm",
            "dataset": dataset,
            "segmentation": args.seg,
            "variant": var_name,
            "eval_split": split,
            "seed": seed,
            "best_epoch": best_ep,
            "val_macro_f1": round(best_f1, 6),
            "vocab_size": len(vocab),
            "vocab_coverage_pct": emb_stats["coverage_pct"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "f1_per_class": m["f1_per_class"],
            "train_time_sec": round(train_time, 3),
            "wandb_run_url": logger.run_url,
        }
        metric_path = save_metrics(payload, Path(out_cfg["metrics_dir"]) / f"{eval_run}.json")
        print(f"\n{eval_run} ({split}) | acc {m['accuracy']*100:.2f} | f1 {m['macro_f1']*100:.2f}")
        print(m["classification_report"])
        print("saved:", pred_path, metric_path)
        if cm_path is not None:
            print("saved:", cm_path)
        return payload

    res = _eval_and_save(test_loader, run_name, "test", variant, plot_cm=True)
    summary = {
        "best_epoch": best_ep,
        "val/best_macro_f1": best_f1,
        "test/accuracy": res["accuracy"],
        "test/macro_f1": res["macro_f1"],
        "test/f1_negative": res["f1_per_class"]["negative"],
        "test/f1_neutral": res["f1_per_class"]["neutral"],
        "test/f1_positive": res["f1_per_class"]["positive"],
        "train_time_sec": train_time,
    }

    if args.eval_variants:
        for split, suffix in [("test_teencode", "teencode"), ("test_no_accent", "no_accent")]:
            var_df = load_split(proc_dir, f"{split}_{args.seg}.csv")
            var_loader = DataLoader(VSFCDataset(var_df, vocab, max_len), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
            var_run = format_run_name("bilstm", dataset, args.seg, f"{variant}_{suffix}", seed=seed)
            var_res = _eval_and_save(var_loader, var_run, split, f"{variant}_{suffix}", plot_cm=False)
            summary[f"{split}/accuracy"] = var_res["accuracy"]
            summary[f"{split}/macro_f1"] = var_res["macro_f1"]

    logger.log_summary(summary)
    logger.finish()


if __name__ == "__main__":
    main()
