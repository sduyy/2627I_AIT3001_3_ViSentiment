"""Huấn luyện, đánh giá và chạy Ablation Study cho PhoBERT trên UIT-VSFC."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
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
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.evaluation.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    save_metrics,
    save_predictions,
)
from src.models.phobert.dataset import PhoBERTVSFCDataset
from src.models.phobert.model import (
    FocalLoss,
    PhoBERTSentimentClassifier,
    compute_class_weights,
    get_device,
    sync_device,
)
from src.utils.seed import set_seed
from src.utils.wandb_logger import WandbLogger


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(processed_dir: Path, filename: str) -> pd.DataFrame:
    df = pd.read_csv(processed_dir / filename, keep_default_na=False)
    df["id"] = df["id"].astype(int)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["sentiment"] = df["sentiment"].astype(int)
    return df


def build_criterion(
    loss_type: str,
    train_labels: np.ndarray,
    weight_mode: str,
    focal_gamma: float,
    device: torch.device,
) -> nn.Module:
    """Khởi tạo hàm mất mát: CrossEntropy chuẩn, Weighted CE hoặc Focal Loss."""
    if loss_type == "ce":
        return nn.CrossEntropyLoss()

    weights = compute_class_weights(train_labels, num_classes=3, mode=weight_mode).to(device)
    print(f"Trọng số lớp ({loss_type}/{weight_mode}): {[round(x, 3) for x in weights.tolist()]}")
    if loss_type == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weights)
    if loss_type == "focal":
        return FocalLoss(alpha=weights, gamma=focal_gamma)
    raise ValueError(f"Hàm mất mát không hỗ trợ: {loss_type}")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, List[int], List[str], float]:
    """Đánh giá mô hình và đo thời gian suy luận trên DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []
    all_ids: List[int] = []
    all_raw: List[str] = []

    sync_device(device)
    t_start = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
        with amp_ctx:
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=-1)
        preds = probs.argmax(dim=-1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.append(probs.cpu().numpy())
        all_ids.extend(batch["id"].tolist() if torch.is_tensor(batch["id"]) else list(batch["id"]))
        all_raw.extend(batch["raw_sentence"])

    sync_device(device)
    infer_time = time.perf_counter() - t_start

    avg_loss = total_loss / max(1, total_samples)
    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    prob_mat = np.concatenate(all_probs, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    return avg_loss, metrics, y_true, y_pred, prob_mat, all_ids, all_raw, infer_time


def plot_learning_curves_acl(
    history: List[Dict[str, float]],
    out_path: Path,
    title: str,
) -> Path:
    """Vẽ learning curve đồng nhất bảng màu với BiLSTM/EDA (300 DPI, chuẩn bố cục ACL)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_macro_f1"] * 100 for h in history]
    val_neu_f1 = [h["val_f1_neutral"] * 100 for h in history]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))

    axes[0].plot(epochs, train_loss, color="#1f77b4", linestyle="-", marker="o", markersize=4.5, label="Train Loss")
    axes[0].plot(epochs, val_loss, color="#d95f02", linestyle="--", marker="s", markersize=4.5, label="Val Loss")
    axes[0].set_title("Training & Validation Loss", fontsize=10.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend(frameon=True, fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(epochs, val_f1, color="#1b9e77", linestyle="-", marker="o", markersize=4.5, label="Val Macro-F1")
    axes[1].plot(epochs, val_neu_f1, color="#7570b3", linestyle="--", marker="^", markersize=4.5, label="Val Neutral F1")
    axes[1].set_title("Validation F1 (%)", fontsize=10.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1-Score (%)")
    axes[1].set_xticks(epochs)
    axes[1].legend(frameon=True, fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=11.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune PhoBERT trên UIT-VSFC.")
    parser.add_argument("--config", type=Path, default=Path("configs/phobert_vsfc.yaml"))
    parser.add_argument("--seg", choices=["word", "syllable"], default="word")
    parser.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default=None)
    parser.add_argument("--weight-mode", choices=["sqrt", "inverse"], default=None)
    parser.add_argument("--pooling", choices=["cls", "mean"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument(
        "--eval-variants",
        action="store_true",
        help="Đánh giá thêm trên test_teencode và test_no_accent.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["offline", "online", "disabled"],
        default=None,
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    device = get_device()
    # Chỉ bật Mixed Precision (torch.amp) trên CUDA để tránh lỗi trên MPS/CPU
    use_amp = device.type == "cuda"

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    wandb_cfg = cfg.get("wandb", {})
    out_cfg = cfg["outputs"]

    processed_dir = Path(data_cfg["processed_dir"])
    dataset_name = data_cfg.get("dataset", "uit_vsfc")
    max_len = int(args.max_len or data_cfg.get("max_len", 128))
    pretrained_name = model_cfg.get("pretrained_name", "vinai/phobert-base-v2")
    dropout = float(model_cfg.get("dropout", 0.2))
    pooling = args.pooling or model_cfg.get("pooling", "cls")

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 32))
    epochs = int(args.epochs or train_cfg.get("epochs", 5))
    lr = float(args.lr or train_cfg.get("lr", 2e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("patience", 2))
    loss_type = args.loss or train_cfg.get("loss_type", "ce")
    weight_mode = args.weight_mode or train_cfg.get("class_weight_mode", "sqrt")
    focal_gamma = float(train_cfg.get("focal_gamma", 2.0))
    num_workers = int(train_cfg.get("num_workers", 0))

    variant = "ce" if loss_type == "ce" else f"{loss_type}_{weight_mode}"
    run_name = f"phobert_{dataset_name}_{args.seg}_{variant}_s{seed}"
    wandb_mode = args.wandb_mode or wandb_cfg.get("mode", "offline")

    print(f"=== Khởi tạo run: {run_name} | Device: {device} | AMP: {use_amp} ===")
    train_df = load_split(processed_dir, f"train_{args.seg}.csv")
    val_df = load_split(processed_dir, f"val_{args.seg}.csv")
    test_df = load_split(processed_dir, f"test_{args.seg}.csv")

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    train_ds = PhoBERTVSFCDataset(train_df, tokenizer, max_len=max_len)
    val_ds = PhoBERTVSFCDataset(val_df, tokenizer, max_len=max_len)
    test_ds = PhoBERTVSFCDataset(test_df, tokenizer, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = PhoBERTSentimentClassifier(
        pretrained_name=pretrained_name,
        num_classes=3,
        dropout=dropout,
        pooling=pooling,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Mô hình: {pretrained_name} | Tổng tham số: {total_params:,}")

    criterion = build_criterion(
        loss_type=loss_type,
        train_labels=train_df["sentiment"].to_numpy(),
        weight_mode=weight_mode,
        focal_gamma=focal_gamma,
        device=device,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "model": "phobert",
            "pretrained_name": pretrained_name,
            "dataset": dataset_name,
            "segmentation": args.seg,
            "loss_type": loss_type,
            "weight_mode": weight_mode if loss_type != "ce" else "none",
            "focal_gamma": focal_gamma if loss_type == "focal" else None,
            "pooling": pooling,
            "dropout": dropout,
            "max_len": max_len,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "seed": seed,
            "device": str(device),
        },
        mode=wandb_mode,
        tags=["phobert", args.seg, variant],
        group=wandb_cfg.get("group", "phobert_vsfc"),
        job_type="train",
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
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with amp_ctx:
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            scheduler.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs
            batch_bar.set_postfix(loss=f"{running_loss / seen:.4f}")

        train_loss = running_loss / max(1, seen)
        val_loss, val_metrics, *_ = evaluate_loader(model, val_loader, criterion, device, use_amp)
        val_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]
        val_neu_f1 = val_metrics["f1_per_class"]["neutral"]
        curr_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "val_f1_neutral": val_neu_f1,
            }
        )
        logger.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "val/loss": val_loss,
                "val/accuracy": val_acc,
                "val/macro_f1": val_f1,
                "val/f1_neutral": val_neu_f1,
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
                    "pretrained_name": pretrained_name,
                    "pooling": pooling,
                    "dropout": dropout,
                    "max_len": max_len,
                    "segmentation": args.seg,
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
            f"val_neu_f1={val_neu_f1*100:.2f}%{marker}"
        )

        if epochs_no_improve >= patience:
            print(f"Dừng sớm (Early Stopping) tại epoch {epoch} (best epoch={best_epoch}).")
            break

    train_time = time.perf_counter() - t0
    lc_path = plot_learning_curves_acl(
        history,
        out_path=Path(out_cfg["figures_dir"]) / f"lc_{run_name}.png",
        title=f"PhoBERT Learning Curve ({args.seg}, {variant})",
    )
    logger.log_image("figures/learning_curve", lc_path, caption=run_name)
    print(f"Hoàn tất huấn luyện trong {train_time:.2f}s | Learning curve: {lc_path}")

    # Nạp checkpoint tốt nhất theo Validation Macro-F1 để đánh giá tập Test
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    def _eval_and_save(
        eval_loader: DataLoader,
        eval_run_name: str,
        eval_split: str,
        var_name: str,
        plot_cm: bool,
    ) -> Dict[str, Any]:
        _, ev_metrics, y_true, y_pred, probs, ids, raw_sents, infer_time = evaluate_loader(
            model, eval_loader, criterion, device, use_amp
        )
        ms_per_sample = (infer_time / max(1, len(y_true))) * 1000.0

        pred_path = save_predictions(
            ids=ids,
            raw_sentences=raw_sents,
            labels=y_true,
            preds=y_pred,
            probs=probs,
            out_path=Path(out_cfg["predictions_dir"]) / f"{eval_run_name}_test.csv",
        )

        cm_path = None
        if plot_cm:
            cm_path = plot_confusion_matrix(
                ev_metrics["confusion_matrix"],
                out_path=Path(out_cfg["figures_dir"]) / f"cm_{eval_run_name}.png",
                title=f"PhoBERT ({args.seg}, {variant})",
                acl_style=True,
            )
            logger.log_image("figures/confusion_matrix", cm_path, caption=eval_run_name)

        payload = {
            "task": "sentiment",
            "model": "phobert",
            "pretrained_name": pretrained_name,
            "dataset": dataset_name,
            "segmentation": args.seg,
            "variant": var_name,
            "eval_split": eval_split,
            "seed": seed,
            "best_epoch": best_epoch,
            "val_macro_f1": round(best_val_f1, 6),
            "loss_type": loss_type,
            "accuracy": ev_metrics["accuracy"],
            "macro_f1": ev_metrics["macro_f1"],
            "f1_per_class": ev_metrics["f1_per_class"],
            "train_time_sec": round(train_time, 3),
            "inference_time_sec": round(infer_time, 3),
            "ms_per_sample": round(ms_per_sample, 4),
            "device": str(device),
            "wandb_run_url": logger.run_url,
        }
        metric_path = save_metrics(
            payload, Path(out_cfg["metrics_dir"]) / f"{eval_run_name}.json"
        )
        print(f"\n=== Kết quả [{eval_run_name}] ({eval_split}) ===")
        print(f"Accuracy  : {ev_metrics['accuracy']*100:.2f}%")
        print(f"Macro-F1  : {ev_metrics['macro_f1']*100:.2f}%")
        print(f"Inference : {infer_time:.2f}s ({ms_per_sample:.2f} ms/mẫu)")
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
        "inference_time_sec": test_payload["inference_time_sec"],
        "ms_per_sample": test_payload["ms_per_sample"],
    }

    if args.eval_variants:
        for eval_split, suffix in [
            ("test_teencode", "teencode"),
            ("test_no_accent", "no_accent"),
        ]:
            var_df = load_split(processed_dir, f"{eval_split}_{args.seg}.csv")
            var_ds = PhoBERTVSFCDataset(var_df, tokenizer, max_len=max_len)
            var_loader = DataLoader(
                var_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
            )
            var_run_name = f"phobert_{dataset_name}_{args.seg}_{variant}_{suffix}_s{seed}"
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
