import argparse
from contextlib import nullcontext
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


def load_split(proc_dir, fname):
    df = pd.read_csv(proc_dir / fname, keep_default_na=False)
    df["id"] = df["id"].astype(int)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["sentiment"] = df["sentiment"].astype(int)
    return df


def build_criterion(loss_type, train_labels, weight_mode, focal_gamma, device):
    if loss_type == "ce":
        return nn.CrossEntropyLoss()

    w = compute_class_weights(train_labels, num_classes=3, mode=weight_mode).to(device)
    print(f"class weights ({loss_type}/{weight_mode}): {[round(x, 3) for x in w.tolist()]}")
    if loss_type == "weighted_ce":
        return nn.CrossEntropyLoss(weight=w)
    if loss_type == "focal":
        return FocalLoss(alpha=w, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss: {loss_type}")


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, use_amp):
    model.eval()
    loss_sum, n = 0.0, 0
    y_true, y_pred, probs_list, ids, raws = [], [], [], [], []

    sync_device(device)
    t0 = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        y = batch["label"].to(device)

        ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
        with ctx:
            logits = model(input_ids, mask)
            loss = criterion(logits, y)

        probs = torch.softmax(logits.float(), dim=-1)
        bs = y.size(0)
        loss_sum += float(loss.item()) * bs
        n += bs

        y_true.extend(y.cpu().tolist())
        y_pred.extend(probs.argmax(dim=-1).cpu().tolist())
        probs_list.append(probs.cpu().numpy())
        ids.extend(batch["id"].tolist() if torch.is_tensor(batch["id"]) else list(batch["id"]))
        raws.extend(batch["raw_sentence"])

    sync_device(device)
    infer_time = time.perf_counter() - t0

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    prob_mat = np.concatenate(probs_list, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred)
    return loss_sum / max(1, n), metrics, y_true, y_pred, prob_mat, ids, raws, infer_time


def plot_learning_curves_acl(history, out_path, title):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ep = [h["epoch"] for h in history]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))

    axes[0].plot(ep, [h["train_loss"] for h in history], color="#1f77b4", linestyle="-", marker="o", markersize=4.5, label="Train Loss")
    axes[0].plot(ep, [h["val_loss"] for h in history], color="#d95f02", linestyle="--", marker="s", markersize=4.5, label="Val Loss")
    axes[0].set_title("Training & Validation Loss", fontsize=10.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(ep)
    axes[0].legend(frameon=True, fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(ep, [h["val_macro_f1"] * 100 for h in history], color="#1b9e77", linestyle="-", marker="o", markersize=4.5, label="Val Macro-F1")
    axes[1].plot(ep, [h["val_f1_neutral"] * 100 for h in history], color="#7570b3", linestyle="--", marker="^", markersize=4.5, label="Val Neutral F1")
    axes[1].set_title("Validation F1 (%)", fontsize=10.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1-Score (%)")
    axes[1].set_xticks(ep)
    axes[1].legend(frameon=True, fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=11.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune PhoBERT on UIT-VSFC.")
    p.add_argument("--config", type=Path, default=Path("configs/phobert_vsfc.yaml"))
    p.add_argument("--seg", choices=["word", "syllable"], default="word")
    p.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default=None)
    p.add_argument("--weight-mode", choices=["sqrt", "inverse"], default=None)
    p.add_argument("--pooling", choices=["cls", "mean"], default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-len", type=int, default=None)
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

    device = get_device()
    use_amp = device.type == "cuda"

    data_cfg, model_cfg, train_cfg, out_cfg = cfg["data"], cfg["model"], cfg["training"], cfg["outputs"]
    wandb_cfg = cfg.get("wandb", {})

    proc_dir = Path(data_cfg["processed_dir"])
    dataset = data_cfg.get("dataset", "uit_vsfc")
    max_len = int(args.max_len or data_cfg.get("max_len", 128))
    pretrained = model_cfg.get("pretrained_name", "vinai/phobert-base-v2")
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
    run_name = f"phobert_{dataset}_{args.seg}_{variant}_s{seed}"
    wandb_mode = args.wandb_mode or wandb_cfg.get("mode", "offline")

    print(f"{run_name} | {device} | amp={use_amp}")
    train_df = load_split(proc_dir, f"train_{args.seg}.csv")
    val_df = load_split(proc_dir, f"val_{args.seg}.csv")
    test_df = load_split(proc_dir, f"test_{args.seg}.csv")

    tok = AutoTokenizer.from_pretrained(pretrained)
    train_loader = DataLoader(PhoBERTVSFCDataset(train_df, tok, max_len), batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(PhoBERTVSFCDataset(val_df, tok, max_len), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(PhoBERTVSFCDataset(test_df, tok, max_len), batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = PhoBERTSentimentClassifier(pretrained, num_classes=3, dropout=dropout, pooling=pooling).to(device)
    print(f"model={pretrained} | params={sum(p.numel() for p in model.parameters()):,}")

    criterion = build_criterion(loss_type, train_df["sentiment"].to_numpy(), weight_mode, focal_gamma, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "model": "phobert",
            "pretrained_name": pretrained,
            "dataset": dataset,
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

    best_f1, best_ep, bad_epochs = -1.0, 0, 0
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, seen = 0.0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {ep:02d}/{epochs:02d}", unit="batch", leave=False)
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["label"].to(device)

            optimizer.zero_grad()
            ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with ctx:
                loss = criterion(model(input_ids, mask), y)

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

            bs = y.size(0)
            loss_sum += float(loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=f"{loss_sum / seen:.4f}")

        tr_loss = loss_sum / max(1, seen)
        val_loss, val_m, *_ = evaluate_loader(model, val_loader, criterion, device, use_amp)
        val_f1, val_acc = val_m["macro_f1"], val_m["accuracy"]
        neu_f1 = val_m["f1_per_class"]["neutral"]

        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "val_f1_neutral": neu_f1,
            }
        )
        logger.log(
            {
                "epoch": ep,
                "train/loss": tr_loss,
                "val/loss": val_loss,
                "val/accuracy": val_acc,
                "val/macro_f1": val_f1,
                "val/f1_neutral": neu_f1,
                "lr": optimizer.param_groups[0]["lr"],
            },
            step=ep,
        )

        tag = ""
        if val_f1 > best_f1:
            best_f1, best_ep, bad_epochs = val_f1, ep, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "pretrained_name": pretrained,
                    "pooling": pooling,
                    "dropout": dropout,
                    "max_len": max_len,
                    "segmentation": args.seg,
                    "epoch": ep,
                    "val_macro_f1": val_f1,
                },
                ckpt_path,
            )
            tag = " *"
        else:
            bad_epochs += 1

        print(
            f"ep {ep:02d}/{epochs:02d} | tr {tr_loss:.4f} | val {val_loss:.4f} | "
            f"acc {val_acc*100:.2f} | f1 {val_f1*100:.2f} | neu {neu_f1*100:.2f}{tag}"
        )

        if bad_epochs >= patience:
            print(f"early stop at ep {ep} (best ep {best_ep})")
            break

    train_time = time.perf_counter() - t0
    lc_path = plot_learning_curves_acl(
        history, Path(out_cfg["figures_dir"]) / f"lc_{run_name}.png", f"PhoBERT Learning Curve ({args.seg}, {variant})"
    )
    logger.log_image("figures/learning_curve", lc_path, caption=run_name)
    print(f"done in {train_time:.1f}s | saved:", lc_path)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    def _eval_and_save(loader, eval_run, split, var_name, plot_cm):
        _, m, y_true, y_pred, probs, ids, raws, infer_time = evaluate_loader(model, loader, criterion, device, use_amp)
        ms_per = (infer_time / max(1, len(y_true))) * 1000.0

        pred_path = save_predictions(
            ids, raws, y_true, y_pred, probs, Path(out_cfg["predictions_dir"]) / f"{eval_run}_test.csv"
        )

        cm_path = None
        if plot_cm:
            cm_path = plot_confusion_matrix(
                m["confusion_matrix"],
                Path(out_cfg["figures_dir"]) / f"cm_{eval_run}.png",
                title=f"PhoBERT ({args.seg}, {variant})",
                acl_style=True,
            )
            logger.log_image("figures/confusion_matrix", cm_path, caption=eval_run)

        payload = {
            "task": "sentiment",
            "model": "phobert",
            "pretrained_name": pretrained,
            "dataset": dataset,
            "segmentation": args.seg,
            "variant": var_name,
            "eval_split": split,
            "seed": seed,
            "best_epoch": best_ep,
            "val_macro_f1": round(best_f1, 6),
            "loss_type": loss_type,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "f1_per_class": m["f1_per_class"],
            "train_time_sec": round(train_time, 3),
            "inference_time_sec": round(infer_time, 3),
            "ms_per_sample": round(ms_per, 4),
            "device": str(device),
            "wandb_run_url": logger.run_url,
        }
        metric_path = save_metrics(payload, Path(out_cfg["metrics_dir"]) / f"{eval_run}.json")
        print(f"\n{eval_run} ({split}) | acc {m['accuracy']*100:.2f} | f1 {m['macro_f1']*100:.2f} | {infer_time:.2f}s ({ms_per:.2f}ms)")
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
        "inference_time_sec": res["inference_time_sec"],
        "ms_per_sample": res["ms_per_sample"],
    }

    if args.eval_variants:
        for split, suffix in [("test_teencode", "teencode"), ("test_no_accent", "no_accent")]:
            var_df = load_split(proc_dir, f"{split}_{args.seg}.csv")
            var_loader = DataLoader(PhoBERTVSFCDataset(var_df, tok, max_len), batch_size=batch_size, shuffle=False, num_workers=num_workers)
            var_run = f"phobert_{dataset}_{args.seg}_{variant}_{suffix}_s{seed}"
            var_res = _eval_and_save(var_loader, var_run, split, f"{variant}_{suffix}", plot_cm=False)
            summary[f"{split}/accuracy"] = var_res["accuracy"]
            summary[f"{split}/macro_f1"] = var_res["macro_f1"]

    logger.log_summary(summary)
    logger.finish()


if __name__ == "__main__":
    main()
