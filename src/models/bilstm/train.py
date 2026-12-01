"""Huấn luyện và đánh giá mô hình BiLSTM + PhoW2V/Random Embedding bằng PyTorch."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def load_config(path: str | Path) -> Dict[str, Any]:
    """Đọc cấu hình YAML cho mô hình BiLSTM."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(processed_dir: Path, filename: str) -> pd.DataFrame:
    """Đọc file CSV đã tiền xử lý và chuẩn hóa kiểu dữ liệu."""
    df = pd.read_csv(processed_dir / filename, keep_default_na=False)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["sentiment"] = df["sentiment"].astype(int)
    return df


def compute_class_weights(labels: np.ndarray, mode: str = "sqrt") -> torch.Tensor:
    """Tính trọng số lớp cho CrossEntropyLoss nhằm xử lý mất cân bằng lớp Neutral."""
    counts = np.bincount(labels, minlength=3).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = float(counts.sum())
    if mode == "inverse":
        weights = total / (3.0 * counts)
    else:
        # Làm mượt căn bậc hai giúp cải thiện Recall Neutral mà ít làm tụt Precision
        weights = np.sqrt(total / (3.0 * counts))
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, List[int], List[str]]:
    """Đánh giá mô hình trên DataLoader, trả về loss, metrics và xác suất dự đoán."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []
    all_ids: List[int] = []
    all_raw: List[str] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        lengths = batch["lengths"]
        labels = batch["labels"].to(device)

        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.append(probs.cpu().numpy())
        all_ids.extend(batch["ids"])
        all_raw.extend(batch["raw_sentences"])

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    prob_mat = np.concatenate(all_probs, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    return avg_loss, metrics, y_true, y_pred, prob_mat, all_ids, all_raw


def plot_learning_curves(history: List[Dict[str, float]], out_path: Path, title: str) -> Path:
    """Vẽ đường cong Train/Val Loss và Val Macro-F1 qua các epoch."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_macro_f1"] * 100 for h in history]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    axes[0].plot(epochs, train_loss, marker="o", markersize=4, label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", markersize=4, label="Val Loss")
    axes[0].set_title("Loss qua các epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, val_f1, marker="o", markersize=4, color="#1b9e77", label="Val Macro-F1")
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & Evaluate BiLSTM Classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/bilstm.yaml"))
    parser.add_argument("--seg", choices=["syllable", "word"], default="word")
    parser.add_argument("--embedding", choices=["random", "phow2v", "custom"], default="phow2v")
    parser.add_argument("--vec-path", type=Path, default=None)
    parser.add_argument("--freeze-emb", action="store_true")
    parser.add_argument("--weighted-loss", action="store_true")
    parser.add_argument("--weight-mode", choices=["sqrt", "inverse"], default=None)
    parser.add_argument("--pooling", choices=["last", "mean", "last_mean"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eval-variants", action="store_true")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    emb_cfg = cfg["embeddings"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    out_cfg = cfg["outputs"]

    processed_dir = Path(data_cfg["processed_dir"])
    dataset_name = data_cfg.get("dataset", "uit_vsfc")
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

    variant_parts = [args.embedding]
    if freeze_emb and args.embedding != "random":
        variant_parts.append("freeze")
    if args.weighted_loss:
        variant_parts.append("weighted" if weight_mode == "sqrt" else f"weighted_{weight_mode}")
    variant = "_".join(variant_parts)

    run_name = format_run_name("bilstm", dataset_name, args.seg, variant, seed=seed)
    wandb_mode = args.wandb_mode or cfg.get("wandb", {}).get("mode", "offline")

    print(f"=== Khởi tạo run: {run_name} | Device: {device} ===")
    train_df = load_split(processed_dir, f"train_{args.seg}.csv")
    val_df = load_split(processed_dir, f"val_{args.seg}.csv")
    test_df = load_split(processed_dir, f"test_{args.seg}.csv")

    vocab = Vocabulary.build_from_texts(train_df["sentence"], min_freq=min_freq)
    print(f"Vocab size (Train, min_freq={min_freq}): {len(vocab):,}")

    pretrained_matrix = None
    emb_stats: Dict[str, Any] = {"vocab_size": len(vocab), "coverage_pct": 0.0}
    if args.embedding != "random":
        if args.vec_path is not None:
            vec_path = args.vec_path
        elif args.seg == "syllable":
            vec_path = Path(emb_cfg["syllable_path"])
        else:
            vec_path = Path(emb_cfg["word_path"])

        pretrained_matrix, emb_stats = load_pretrained_embeddings(
            vocab, vec_path=vec_path, embed_dim=embed_dim, seed=seed
        )
        print(
            f"Độ phủ embedding [{vec_path.name}]: "
            f"{emb_stats['total_covered']}/{emb_stats['non_special_tokens']} "
            f"({emb_stats['coverage_pct']:.2f}%), "
            f"fallback từ ghép: {emb_stats['compound_fallback_hits']}, "
            f"OOV: {emb_stats['oov_count']}"
        )

    train_ds = VSFCDataset(train_df, vocab=vocab, max_len=max_len)
    val_ds = VSFCDataset(val_df, vocab=vocab, max_len=max_len)
    test_ds = VSFCDataset(test_df, vocab=vocab, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        num_classes=3,
        dropout=float(model_cfg.get("dropout", 0.3)),
        pooling=pooling,
        pretrained_embeddings=pretrained_matrix,
        freeze_embeddings=freeze_emb,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Tham số mô hình: total={total_params:,}, trainable={trainable_params:,}")

    class_weights = None
    if args.weighted_loss:
        class_weights = compute_class_weights(train_df["sentiment"].to_numpy(), mode=weight_mode)
        print(f"Trọng số lớp ({weight_mode}): {[round(x, 3) for x in class_weights.tolist()]}")
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "model": "bilstm",
            "dataset": dataset_name,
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

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        batch_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{epochs:02d}",
            unit="batch",
            leave=False,
        )
        for batch in batch_bar:
            input_ids = batch["input_ids"].to(device)
            lengths = batch["lengths"]
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs
            batch_bar.set_postfix(loss=f"{running_loss / seen:.4f}")

        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics, *_ = evaluate_loader(model, val_loader, criterion, device)
        val_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]
        scheduler.step(val_f1)
        curr_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
            }
        )
        logger.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val_loss,
                "val/accuracy": val_acc,
                "val/macro_f1": val_f1,
                "val/f1_neutral": val_metrics["f1_per_class"]["neutral"],
                "lr": curr_lr,
            },
            step=epoch,
        )

        marker = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab": vocab.token2idx,
                    "epoch": epoch,
                    "val_macro_f1": val_f1,
                },
                ckpt_path,
            )
            marker = " *BEST*"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_acc*100:.2f}% | val_macro_f1={val_f1*100:.2f}% | "
            f"val_neu_f1={val_metrics['f1_per_class']['neutral']*100:.2f}%{marker}"
        )

        if epochs_no_improve >= patience:
            print(f"Dừng sớm (Early Stopping) tại epoch {epoch} (best epoch={best_epoch}).")
            break

    train_time = time.perf_counter() - t0
    lc_path = plot_learning_curves(
        history,
        out_path=Path(out_cfg["figures_dir"]) / f"lc_{run_name}.png",
        title=f"Learning Curve – {run_name}",
    )
    print(f"Hoàn tất huấn luyện trong {train_time:.2f}s | Đã lưu learning curve: {lc_path}")

    # Nạp lại checkpoint tốt nhất theo Val Macro-F1 để đánh giá Test
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    def _eval_and_save(eval_loader: DataLoader, eval_run_name: str, eval_split: str, var_name: str, plot_cm: bool) -> Dict[str, Any]:
        _, ev_metrics, y_true, y_pred, probs, ids, raw_sents = evaluate_loader(
            model, eval_loader, criterion, device
        )
        pred_path = save_predictions(
            ids=ids,
            raw_sentences=raw_sents,
            labels=y_true,
            preds=y_pred,
            probs=probs,
            out_path=Path(out_cfg["predictions_dir"]) / f"{eval_run_name}_test.csv",
        )
        if plot_cm:
            cm_path = plot_confusion_matrix(
                ev_metrics["confusion_matrix"],
                out_path=Path(out_cfg["figures_dir"]) / f"cm_{eval_run_name}.png",
                title=f"Confusion Matrix – {eval_run_name}",
            )
        else:
            cm_path = None

        payload = {
            "model": "bilstm",
            "dataset": dataset_name,
            "segmentation": args.seg,
            "variant": var_name,
            "eval_split": eval_split,
            "seed": seed,
            "best_epoch": best_epoch,
            "val_macro_f1": round(best_val_f1, 6),
            "vocab_size": len(vocab),
            "vocab_coverage_pct": emb_stats["coverage_pct"],
            "accuracy": ev_metrics["accuracy"],
            "macro_f1": ev_metrics["macro_f1"],
            "f1_per_class": ev_metrics["f1_per_class"],
            "train_time_sec": round(train_time, 3),
            "wandb_run_url": logger.run_url,
        }
        metric_path = save_metrics(
            payload, Path(out_cfg["metrics_dir"]) / f"{eval_run_name}.json"
        )
        print(f"\n=== Kết quả [{eval_run_name}] ({eval_split}) ===")
        print(f"Accuracy : {ev_metrics['accuracy']*100:.2f}%")
        print(f"Macro-F1 : {ev_metrics['macro_f1']*100:.2f}%")
        print(ev_metrics["classification_report"])
        print(f"Đã lưu predictions: {pred_path}")
        print(f"Đã lưu metrics    : {metric_path}")
        if cm_path is not None:
            print(f"Đã lưu hình CM    : {cm_path}")
        return payload

    test_payload = _eval_and_save(test_loader, run_name, "test", variant, plot_cm=True)
    summary = {
        "best_epoch": best_epoch,
        "val/best_macro_f1": best_val_f1,
        "test/accuracy": test_payload["accuracy"],
        "test/macro_f1": test_payload["macro_f1"],
        "test/f1_negative": test_payload["f1_per_class"]["negative"],
        "test/f1_neutral": test_payload["f1_per_class"]["neutral"],
        "test/f1_positive": test_payload["f1_per_class"]["positive"],
        "train_time_sec": train_time,
    }

    if args.eval_variants:
        for eval_split, suffix in [("test_teencode", "teencode"), ("test_no_accent", "no_accent")]:
            var_df = load_split(processed_dir, f"{eval_split}_{args.seg}.csv")
            var_ds = VSFCDataset(var_df, vocab=vocab, max_len=max_len)
            var_loader = DataLoader(var_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
            var_run_name = format_run_name(
                "bilstm", dataset_name, args.seg, f"{variant}_{suffix}", seed=seed
            )
            var_payload = _eval_and_save(
                var_loader,
                var_run_name,
                eval_split=eval_split,
                var_name=f"{variant}_{suffix}",
                plot_cm=False,
            )
            summary[f"{eval_split}/accuracy"] = var_payload["accuracy"]
            summary[f"{eval_split}/macro_f1"] = var_payload["macro_f1"]

    logger.log_summary(summary)
    logger.finish()


if __name__ == "__main__":
    main()
