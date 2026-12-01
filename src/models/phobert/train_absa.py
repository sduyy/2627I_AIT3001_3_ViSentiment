"""Huấn luyện và đánh giá PhoBERT Multi-task ABSA (2 nhánh) trên bộ dữ liệu UIT-ViSFD."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.evaluation.metrics import compute_absa_metrics, save_metrics
from src.models.phobert.dataset import (
    VISFD_ALL_ASPECTS,
    VISFD_SENTIMENT_ASPECTS,
    PhoBERTABSADataset,
    format_visfd_prediction,
)
from src.models.phobert.model import (
    PhoBERTMultiTaskABSA,
    compute_multitask_absa_loss,
    get_device,
    sync_device,
)
from src.utils.seed import set_seed
from src.utils.wandb_logger import WandbLogger


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_visfd_split(processed_dir: Path, filename: str) -> pd.DataFrame:
    df = pd.read_csv(processed_dir / filename, keep_default_na=False)
    df["id"] = df["id"].astype(int)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["label"] = df["label"].astype(str)
    return df


def compute_aspect_pos_weight(
    aspect_targets: np.ndarray,
    max_weight: float = 5.0,
) -> torch.Tensor:
    """Tính pos_weight cho BCEWithLogitsLoss nhằm cân bằng các khía cạnh hiếm (vd: STORAGE)."""
    pos_counts = aspect_targets.sum(axis=0)
    neg_counts = len(aspect_targets) - pos_counts
    weights = neg_counts / np.maximum(pos_counts, 1.0)
    weights = np.clip(weights, 1.0, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate_absa(
    model: PhoBERTMultiTaskABSA,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    pos_weight: Optional[torch.Tensor],
    sentiment_loss_weight: float,
    threshold: float,
) -> Tuple[Dict[str, float], Dict[str, Any], pd.DataFrame, float]:
    """Đánh giá mô hình ABSA và đo thời gian suy luận trên DataLoader."""
    model.eval()
    total_loss = 0.0
    total_asp_loss = 0.0
    total_sent_loss = 0.0
    total_samples = 0

    asp_trues, asp_preds = [], []
    sent_trues, sent_preds = [], []
    ids_list, raw_sents, raw_labels, pred_labels = [], [], [], []

    sync_device(device)
    t_start = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        aspect_labels = batch["aspect_labels"].to(device)
        sentiment_labels = batch["sentiment_labels"].to(device)

        amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
        with amp_ctx:
            aspect_logits, sentiment_logits = model(input_ids, attention_mask)
            loss, asp_loss, sent_loss = compute_multitask_absa_loss(
                aspect_logits,
                sentiment_logits,
                aspect_labels,
                sentiment_labels,
                pos_weight=pos_weight,
                sentiment_loss_weight=sentiment_loss_weight,
            )

        aspect_probs = torch.sigmoid(aspect_logits.float())
        aspect_bin = (aspect_probs >= threshold).long().cpu().numpy()
        sent_cls = sentiment_logits.float().argmax(dim=-1).cpu().numpy()

        bs = input_ids.size(0)
        total_loss += float(loss.item()) * bs
        total_asp_loss += float(asp_loss.item()) * bs
        total_sent_loss += float(sent_loss.item()) * bs
        total_samples += bs

        asp_trues.append(aspect_labels.long().cpu().numpy())
        asp_preds.append(aspect_bin)
        sent_trues.append(sentiment_labels.cpu().numpy())
        sent_preds.append(sent_cls)

        batch_ids = batch["id"].tolist() if torch.is_tensor(batch["id"]) else list(batch["id"])
        ids_list.extend(batch_ids)
        raw_sents.extend(batch["raw_sentence"])
        raw_labels.extend(batch["raw_label"])
        for i in range(bs):
            pred_labels.append(format_visfd_prediction(aspect_bin[i], sent_cls[i]))

    sync_device(device)
    infer_time = time.perf_counter() - t_start

    losses = {
        "total_loss": total_loss / max(1, total_samples),
        "aspect_loss": total_asp_loss / max(1, total_samples),
        "sentiment_loss": total_sent_loss / max(1, total_samples),
    }
    metrics = compute_absa_metrics(
        aspect_true=np.concatenate(asp_trues, axis=0),
        aspect_pred=np.concatenate(asp_preds, axis=0),
        sent_true=np.concatenate(sent_trues, axis=0),
        sent_pred=np.concatenate(sent_preds, axis=0),
        aspect_names=VISFD_ALL_ASPECTS,
        sentiment_aspect_count=len(VISFD_SENTIMENT_ASPECTS),
    )
    pred_df = pd.DataFrame(
        {
            "id": ids_list,
            "raw_sentence": raw_sents,
            "true_label": raw_labels,
            "pred_label": pred_labels,
        }
    )
    return losses, metrics, pred_df, infer_time


def plot_absa_learning_curves(
    history: List[Dict[str, float]],
    out_path: Path,
    title: str,
) -> Path:
    """Vẽ đường cong huấn luyện ABSA đồng nhất bảng màu với BiLSTM/EDA (300 DPI)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))

    axes[0].plot(epochs, [h["train_loss"] for h in history], color="#1f77b4", linestyle="-", marker="o", markersize=4.5, label="Train Total Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], color="#d95f02", linestyle="--", marker="s", markersize=4.5, label="Val Total Loss")
    axes[0].set_title("Multi-task Loss", fontsize=10.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend(frameon=True, fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(epochs, [h["val_aspect_macro_f1"] * 100 for h in history], color="#386cb0", linestyle="--", marker="s", markersize=4.5, label="Aspect Detection Macro-F1")
    axes[1].plot(epochs, [h["val_joint_macro_f1"] * 100 for h in history], color="#1b9e77", linestyle="-", marker="o", markersize=4.5, label="Joint (Aspect+Sent) Macro-F1")
    axes[1].set_title("Validation ABSA Macro-F1 (%)", fontsize=10.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_xticks(epochs)
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=11.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_aspect_f1_acl(
    per_aspect: Dict[str, Dict[str, float]],
    out_path: Path,
    title: str,
) -> Path:
    """Vẽ biểu đồ cột F1 theo từng khía cạnh (UIT-ViSFD) đồng nhất bảng màu nhóm (300 DPI)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aspects = list(per_aspect.keys())
    ad_scores = [per_aspect[a]["aspect_f1"] * 100 for a in aspects]
    joint_scores = [per_aspect[a]["joint_f1"] * 100 for a in aspects]

    x = np.arange(len(aspects))
    width = 0.38

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10.2, 4.4))

    bars1 = ax.bar(
        x - width / 2,
        ad_scores,
        width,
        label="Aspect Detection F1",
        color="#386cb0",
        edgecolor="white",
        linewidth=0.7,
    )
    bars2 = ax.bar(
        x + width / 2,
        joint_scores,
        width,
        label="Aspect + Sentiment F1",
        color="#1b9e77",
        edgecolor="white",
        linewidth=0.7,
    )

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(aspects, rotation=28, ha="right", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("F1-Score (%)")
    ax.set_title(title, fontsize=11.5)
    ax.legend(frameon=True, fontsize=9, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện PhoBERT Multi-task ABSA trên UIT-ViSFD.")
    parser.add_argument("--config", type=Path, default=Path("configs/phobert_absa.yaml"))
    parser.add_argument(
        "--seg",
        choices=["word", "teencode_word", "syllable"],
        default="word",
        help="Biến thể tiền xử lý UIT-ViSFD (word, teencode_word hoặc syllable).",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--sent-weight", type=float, default=None)
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    device = get_device()
    use_amp = device.type == "cuda"

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    wandb_cfg = cfg.get("wandb", {})
    out_cfg = cfg["outputs"]

    processed_dir = Path(data_cfg["processed_dir"])
    max_len = int(args.max_len or data_cfg.get("max_len", 192))
    pretrained_name = model_cfg.get("pretrained_name", "vinai/phobert-base-v2")
    dropout = float(model_cfg.get("dropout", 0.2))
    pooling = model_cfg.get("pooling", "cls")

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 16))
    epochs = int(args.epochs or train_cfg.get("epochs", 6))
    lr = float(args.lr or train_cfg.get("lr", 2e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("patience", 2))
    sent_loss_weight = float(
        args.sent_weight
        if args.sent_weight is not None
        else train_cfg.get("sentiment_loss_weight", 1.0)
    )
    threshold = float(
        args.threshold if args.threshold is not None else train_cfg.get("aspect_threshold", 0.5)
    )
    use_pos_weight = bool(train_cfg.get("use_pos_weight", True))
    max_pos_weight = float(train_cfg.get("max_pos_weight", 5.0))
    num_workers = int(train_cfg.get("num_workers", 0))

    run_name = f"absa_phobert_uit_visfd_{args.seg}_s{seed}"
    wandb_mode = args.wandb_mode or wandb_cfg.get("mode", "offline")

    print(f"=== Khởi tạo run ABSA: {run_name} | Device: {device} | AMP: {use_amp} ===")
    train_df = load_visfd_split(processed_dir, f"train_{args.seg}.csv")
    val_df = load_visfd_split(processed_dir, f"val_{args.seg}.csv")
    test_df = load_visfd_split(processed_dir, f"test_{args.seg}.csv")

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    train_ds = PhoBERTABSADataset(train_df, tokenizer, max_len=max_len)
    val_ds = PhoBERTABSADataset(val_df, tokenizer, max_len=max_len)
    test_ds = PhoBERTABSADataset(test_df, tokenizer, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    pos_weight = None
    if use_pos_weight:
        pos_weight = compute_aspect_pos_weight(
            train_ds.aspect_targets, max_weight=max_pos_weight
        ).to(device)
        print("Aspect pos_weight:", [round(x, 2) for x in pos_weight.tolist()])

    model = PhoBERTMultiTaskABSA(
        pretrained_name=pretrained_name,
        num_all_aspects=len(VISFD_ALL_ASPECTS),
        num_sentiment_aspects=len(VISFD_SENTIMENT_ASPECTS),
        num_sentiments=3,
        dropout=dropout,
        pooling=pooling,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "task": "absa",
            "model": "phobert_multitask_absa",
            "pretrained_name": pretrained_name,
            "dataset": "uit_visfd",
            "segmentation": args.seg,
            "max_len": max_len,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "sentiment_loss_weight": sent_loss_weight,
            "aspect_threshold": threshold,
            "use_pos_weight": use_pos_weight,
            "seed": seed,
            "device": str(device),
        },
        mode=wandb_mode,
        tags=["phobert", "absa", "uit_visfd", args.seg],
        group=wandb_cfg.get("group", "phobert_absa"),
        job_type="train",
    )

    ckpt_path = Path(out_cfg["checkpoints_dir"]) / f"{run_name}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_joint_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        sum_total, sum_asp, sum_sent, seen = 0.0, 0.0, 0.0, 0

        batch_bar = tqdm(
            train_loader,
            desc=f"ABSA Epoch {epoch:02d}/{epochs:02d}",
            unit="batch",
            leave=False,
        )
        for batch in batch_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            aspect_labels = batch["aspect_labels"].to(device)
            sentiment_labels = batch["sentiment_labels"].to(device)

            optimizer.zero_grad()
            amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with amp_ctx:
                aspect_logits, sentiment_logits = model(input_ids, attention_mask)
                loss, asp_loss, sent_loss = compute_multitask_absa_loss(
                    aspect_logits,
                    sentiment_logits,
                    aspect_labels,
                    sentiment_labels,
                    pos_weight=pos_weight,
                    sentiment_loss_weight=sent_loss_weight,
                )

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

            bs = input_ids.size(0)
            sum_total += float(loss.item()) * bs
            sum_asp += float(asp_loss.item()) * bs
            sum_sent += float(sent_loss.item()) * bs
            seen += bs
            batch_bar.set_postfix(loss=f"{sum_total / seen:.4f}")

        train_loss = sum_total / max(1, seen)
        train_asp_loss = sum_asp / max(1, seen)
        train_sent_loss = sum_sent / max(1, seen)

        val_losses, val_metrics, _, _ = evaluate_absa(
            model, val_loader, device, use_amp, pos_weight, sent_loss_weight, threshold
        )
        val_joint_macro = val_metrics["joint_macro_f1"]
        val_ad_macro = val_metrics["aspect_macro_f1"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_losses["total_loss"],
                "val_aspect_macro_f1": val_ad_macro,
                "val_joint_macro_f1": val_joint_macro,
            }
        )
        logger.log(
            {
                "epoch": epoch,
                "train/total_loss": train_loss,
                "train/aspect_loss": train_asp_loss,
                "train/sentiment_loss": train_sent_loss,
                "val/total_loss": val_losses["total_loss"],
                "val/aspect_micro_f1": val_metrics["aspect_micro_f1"],
                "val/aspect_macro_f1": val_ad_macro,
                "val/joint_micro_f1": val_metrics["joint_micro_f1"],
                "val/joint_macro_f1": val_joint_macro,
                "val/sentiment_oracle_macro_f1": val_metrics["sentiment_oracle_macro_f1"],
                "lr": optimizer.param_groups[0]["lr"],
            },
            step=epoch,
        )

        marker = ""
        if val_joint_macro > best_val_joint_f1:
            best_val_joint_f1 = val_joint_macro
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
                    "threshold": threshold,
                    "epoch": epoch,
                    "val_joint_macro_f1": val_joint_macro,
                },
                ckpt_path,
            )
            marker = " *BEST*"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} (asp={train_asp_loss:.4f}, sent={train_sent_loss:.4f}) | "
            f"val_AD_macro={val_ad_macro*100:.2f}% | "
            f"val_Joint_macro={val_joint_macro*100:.2f}% | "
            f"val_Joint_micro={val_metrics['joint_micro_f1']*100:.2f}%{marker}"
        )

        if epochs_no_improve >= patience:
            print(f"Dừng sớm (Early Stopping) tại epoch {epoch} (best epoch={best_epoch}).")
            break

    train_time = time.perf_counter() - t0
    lc_path = plot_absa_learning_curves(
        history,
        out_path=Path(out_cfg["figures_dir"]) / f"lc_{run_name}.png",
        title=f"PhoBERT Multi-task ABSA – UIT-ViSFD ({args.seg})",
    )
    logger.log_image("figures/learning_curve", lc_path, caption=run_name)

    # Nạp checkpoint tốt nhất để đánh giá trên tập Test UIT-ViSFD
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    _, test_metrics, pred_df, infer_time = evaluate_absa(
        model, test_loader, device, use_amp, pos_weight, sent_loss_weight, threshold
    )
    ms_per_sample = (infer_time / max(1, len(pred_df))) * 1000.0

    pred_path = Path(out_cfg["predictions_dir"]) / f"{run_name}_test.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False, encoding="utf-8")

    bar_path = plot_per_aspect_f1_acl(
        test_metrics["per_aspect"],
        out_path=Path(out_cfg["figures_dir"]) / f"absa_f1_{run_name}.png",
        title=f"UIT-ViSFD Per-Aspect F1 – PhoBERT Multi-task ({args.seg})",
    )
    logger.log_image("figures/per_aspect_f1", bar_path, caption=run_name)

    payload = {
        "task": "absa",
        "model": "phobert_multitask_absa",
        "pretrained_name": pretrained_name,
        "dataset": "uit_visfd",
        "segmentation": args.seg,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_joint_macro_f1": round(best_val_joint_f1, 6),
        "aspect_threshold": threshold,
        **test_metrics,
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_time, 3),
        "ms_per_sample": round(ms_per_sample, 4),
        "device": str(device),
        "wandb_run_url": logger.run_url,
    }
    metric_path = save_metrics(payload, Path(out_cfg["metrics_dir"]) / f"{run_name}.json")

    print(f"\n=== Kết quả Test ABSA [{run_name}] ===")
    print(f"Aspect Detection : Micro-F1={test_metrics['aspect_micro_f1']*100:.2f}% | Macro-F1={test_metrics['aspect_macro_f1']*100:.2f}%")
    print(f"Aspect+Sentiment : Micro-F1={test_metrics['joint_micro_f1']*100:.2f}% | Macro-F1={test_metrics['joint_macro_f1']*100:.2f}%")
    print(f"Sentiment Oracle : Acc={test_metrics['sentiment_oracle_accuracy']*100:.2f}% | Macro-F1={test_metrics['sentiment_oracle_macro_f1']*100:.2f}%")
    print(f"Inference        : {infer_time:.2f}s ({ms_per_sample:.2f} ms/mẫu)")
    print(f"Đã lưu predictions: {pred_path}")
    print(f"Đã lưu metrics    : {metric_path}")
    print(f"Đã lưu biểu đồ F1 : {bar_path}")

    logger.log_summary(
        {
            "best_epoch": best_epoch,
            "test/aspect_micro_f1": test_metrics["aspect_micro_f1"],
            "test/aspect_macro_f1": test_metrics["aspect_macro_f1"],
            "test/joint_micro_f1": test_metrics["joint_micro_f1"],
            "test/joint_macro_f1": test_metrics["joint_macro_f1"],
            "test/sentiment_oracle_macro_f1": test_metrics["sentiment_oracle_macro_f1"],
            "train_time_sec": train_time,
            "inference_time_sec": infer_time,
            "ms_per_sample": ms_per_sample,
        }
    )
    logger.finish()


if __name__ == "__main__":
    main()
