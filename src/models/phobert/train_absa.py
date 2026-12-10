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


def load_visfd_split(proc_dir, fname):
    df = pd.read_csv(proc_dir / fname, keep_default_na=False)
    df["id"] = df["id"].astype(int)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["label"] = df["label"].astype(str)
    return df


def compute_aspect_pos_weight(targets, max_weight=5.0):
    pos = targets.sum(axis=0)
    neg = len(targets) - pos
    w = np.clip(neg / np.maximum(pos, 1.0), 1.0, max_weight)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate_absa(model, loader, device, use_amp, pos_weight, sent_weight, threshold):
    model.eval()
    tot_loss = asp_loss_sum = sent_loss_sum = 0.0
    n = 0

    asp_trues, asp_preds, sent_trues, sent_preds = [], [], [], []
    ids, raws, true_lbls, pred_lbls = [], [], [], []

    sync_device(device)
    t0 = time.perf_counter()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        asp_y = batch["aspect_labels"].to(device)
        sent_y = batch["sentiment_labels"].to(device)

        ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
        with ctx:
            asp_logits, sent_logits = model(input_ids, mask)
            loss, a_loss, s_loss = compute_multitask_absa_loss(
                asp_logits, sent_logits, asp_y, sent_y, pos_weight=pos_weight, sentiment_loss_weight=sent_weight
            )

        asp_bin = (torch.sigmoid(asp_logits.float()) >= threshold).long().cpu().numpy()
        sent_cls = sent_logits.float().argmax(dim=-1).cpu().numpy()

        bs = input_ids.size(0)
        tot_loss += float(loss.item()) * bs
        asp_loss_sum += float(a_loss.item()) * bs
        sent_loss_sum += float(s_loss.item()) * bs
        n += bs

        asp_trues.append(asp_y.long().cpu().numpy())
        asp_preds.append(asp_bin)
        sent_trues.append(sent_y.cpu().numpy())
        sent_preds.append(sent_cls)

        ids.extend(batch["id"].tolist() if torch.is_tensor(batch["id"]) else list(batch["id"]))
        raws.extend(batch["raw_sentence"])
        true_lbls.extend(batch["raw_label"])
        for i in range(bs):
            pred_lbls.append(format_visfd_prediction(asp_bin[i], sent_cls[i]))

    sync_device(device)
    infer_time = time.perf_counter() - t0

    losses = {
        "total_loss": tot_loss / max(1, n),
        "aspect_loss": asp_loss_sum / max(1, n),
        "sentiment_loss": sent_loss_sum / max(1, n),
    }
    metrics = compute_absa_metrics(
        np.concatenate(asp_trues, axis=0),
        np.concatenate(asp_preds, axis=0),
        np.concatenate(sent_trues, axis=0),
        np.concatenate(sent_preds, axis=0),
        aspect_names=VISFD_ALL_ASPECTS,
        sentiment_aspect_count=len(VISFD_SENTIMENT_ASPECTS),
    )
    pred_df = pd.DataFrame({"id": ids, "raw_sentence": raws, "true_label": true_lbls, "pred_label": pred_lbls})
    return losses, metrics, pred_df, infer_time


def plot_absa_learning_curves(history, out_path, title):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ep = [h["epoch"] for h in history]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))

    axes[0].plot(ep, [h["train_loss"] for h in history], color="#1f77b4", linestyle="-", marker="o", markersize=4.5, label="Train Total Loss")
    axes[0].plot(ep, [h["val_loss"] for h in history], color="#d95f02", linestyle="--", marker="s", markersize=4.5, label="Val Total Loss")
    axes[0].set_title("Multi-task Loss", fontsize=10.5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(ep)
    axes[0].legend(frameon=True, fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].plot(ep, [h["val_aspect_macro_f1"] * 100 for h in history], color="#386cb0", linestyle="--", marker="s", markersize=4.5, label="Aspect Detection Macro-F1")
    axes[1].plot(ep, [h["val_joint_macro_f1"] * 100 for h in history], color="#1b9e77", linestyle="-", marker="o", markersize=4.5, label="Joint (Aspect+Sent) Macro-F1")
    axes[1].set_title("Validation ABSA Macro-F1 (%)", fontsize=10.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_xticks(ep)
    axes[1].legend(frameon=True, fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=11.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_aspect_f1_acl(per_aspect, out_path, title):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aspects = list(per_aspect.keys())
    ad = [per_aspect[a]["aspect_f1"] * 100 for a in aspects]
    joint = [per_aspect[a]["joint_f1"] * 100 for a in aspects]

    x = np.arange(len(aspects))
    w = 0.38

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10.2, 4.4))

    b1 = ax.bar(x - w / 2, ad, w, label="Aspect Detection F1", color="#386cb0", edgecolor="white", linewidth=0.7)
    b2 = ax.bar(x + w / 2, joint, w, label="Aspect + Sentiment F1", color="#1b9e77", edgecolor="white", linewidth=0.7)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)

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


def parse_args():
    p = argparse.ArgumentParser(description="Train PhoBERT Multi-task ABSA on UIT-ViSFD.")
    p.add_argument("--config", type=Path, default=Path("configs/phobert_absa.yaml"))
    p.add_argument("--seg", choices=["word", "teencode_word", "syllable"], default="word")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--sent-weight", type=float, default=None)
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
    max_len = int(args.max_len or data_cfg.get("max_len", 192))
    pretrained = model_cfg.get("pretrained_name", "vinai/phobert-base-v2")
    dropout = float(model_cfg.get("dropout", 0.2))
    pooling = model_cfg.get("pooling", "cls")

    batch_size = int(args.batch_size or train_cfg.get("batch_size", 16))
    epochs = int(args.epochs or train_cfg.get("epochs", 6))
    lr = float(args.lr or train_cfg.get("lr", 2e-5))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("patience", 2))
    sent_w = float(args.sent_weight if args.sent_weight is not None else train_cfg.get("sentiment_loss_weight", 1.0))
    threshold = float(args.threshold if args.threshold is not None else train_cfg.get("aspect_threshold", 0.5))
    use_pos_w = bool(train_cfg.get("use_pos_weight", True))
    max_pos_w = float(train_cfg.get("max_pos_weight", 5.0))
    num_workers = int(train_cfg.get("num_workers", 0))

    run_name = f"absa_phobert_uit_visfd_{args.seg}_s{seed}"
    wandb_mode = args.wandb_mode or wandb_cfg.get("mode", "offline")

    print(f"{run_name} | {device} | amp={use_amp}")
    train_df = load_visfd_split(proc_dir, f"train_{args.seg}.csv")
    val_df = load_visfd_split(proc_dir, f"val_{args.seg}.csv")
    test_df = load_visfd_split(proc_dir, f"test_{args.seg}.csv")

    tok = AutoTokenizer.from_pretrained(pretrained)
    train_ds = PhoBERTABSADataset(train_df, tok, max_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(PhoBERTABSADataset(val_df, tok, max_len), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(PhoBERTABSADataset(test_df, tok, max_len), batch_size=batch_size, shuffle=False, num_workers=num_workers)

    pos_weight = None
    if use_pos_w:
        pos_weight = compute_aspect_pos_weight(train_ds.aspect_targets, max_weight=max_pos_w).to(device)
        print("pos_weight:", [round(x, 2) for x in pos_weight.tolist()])

    model = PhoBERTMultiTaskABSA(
        pretrained_name=pretrained,
        num_all_aspects=len(VISFD_ALL_ASPECTS),
        num_sentiment_aspects=len(VISFD_SENTIMENT_ASPECTS),
        num_sentiments=3,
        dropout=dropout,
        pooling=pooling,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "task": "absa",
            "model": "phobert_multitask_absa",
            "pretrained_name": pretrained,
            "dataset": "uit_visfd",
            "segmentation": args.seg,
            "max_len": max_len,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "sentiment_loss_weight": sent_w,
            "aspect_threshold": threshold,
            "use_pos_weight": use_pos_w,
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

    best_f1, best_ep, bad_epochs = -1.0, 0, 0
    history = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot_sum = asp_sum = sent_sum = 0.0
        seen = 0

        pbar = tqdm(train_loader, desc=f"ABSA {ep:02d}/{epochs:02d}", unit="batch", leave=False)
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            asp_y = batch["aspect_labels"].to(device)
            sent_y = batch["sentiment_labels"].to(device)

            optimizer.zero_grad()
            ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with ctx:
                asp_logits, sent_logits = model(input_ids, mask)
                loss, a_loss, s_loss = compute_multitask_absa_loss(
                    asp_logits, sent_logits, asp_y, sent_y, pos_weight=pos_weight, sentiment_loss_weight=sent_w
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
            tot_sum += float(loss.item()) * bs
            asp_sum += float(a_loss.item()) * bs
            sent_sum += float(s_loss.item()) * bs
            seen += bs
            pbar.set_postfix(loss=f"{tot_sum / seen:.4f}")

        tr_loss = tot_sum / max(1, seen)
        tr_asp = asp_sum / max(1, seen)
        tr_sent = sent_sum / max(1, seen)

        val_losses, val_m, _, _ = evaluate_absa(model, val_loader, device, use_amp, pos_weight, sent_w, threshold)
        val_joint = val_m["joint_macro_f1"]
        val_ad = val_m["aspect_macro_f1"]

        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss,
                "val_loss": val_losses["total_loss"],
                "val_aspect_macro_f1": val_ad,
                "val_joint_macro_f1": val_joint,
            }
        )
        logger.log(
            {
                "epoch": ep,
                "train/total_loss": tr_loss,
                "train/aspect_loss": tr_asp,
                "train/sentiment_loss": tr_sent,
                "val/total_loss": val_losses["total_loss"],
                "val/aspect_micro_f1": val_m["aspect_micro_f1"],
                "val/aspect_macro_f1": val_ad,
                "val/joint_micro_f1": val_m["joint_micro_f1"],
                "val/joint_macro_f1": val_joint,
                "val/sentiment_oracle_macro_f1": val_m["sentiment_oracle_macro_f1"],
                "lr": optimizer.param_groups[0]["lr"],
            },
            step=ep,
        )

        tag = ""
        if val_joint > best_f1:
            best_f1, best_ep, bad_epochs = val_joint, ep, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "pretrained_name": pretrained,
                    "pooling": pooling,
                    "dropout": dropout,
                    "max_len": max_len,
                    "segmentation": args.seg,
                    "threshold": threshold,
                    "epoch": ep,
                    "val_joint_macro_f1": val_joint,
                },
                ckpt_path,
            )
            tag = " *"
        else:
            bad_epochs += 1

        print(
            f"ep {ep:02d}/{epochs:02d} | tr {tr_loss:.4f} ({tr_asp:.4f}+{tr_sent:.4f}) | "
            f"ad {val_ad*100:.2f} | joint {val_joint*100:.2f} (micro {val_m['joint_micro_f1']*100:.2f}){tag}"
        )

        if bad_epochs >= patience:
            print(f"early stop at ep {ep} (best ep {best_ep})")
            break

    train_time = time.perf_counter() - t0
    lc_path = plot_absa_learning_curves(
        history, Path(out_cfg["figures_dir"]) / f"lc_{run_name}.png", f"PhoBERT Multi-task ABSA – UIT-ViSFD ({args.seg})"
    )
    logger.log_image("figures/learning_curve", lc_path, caption=run_name)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    _, test_m, pred_df, infer_time = evaluate_absa(model, test_loader, device, use_amp, pos_weight, sent_w, threshold)
    ms_per = (infer_time / max(1, len(pred_df))) * 1000.0

    pred_path = Path(out_cfg["predictions_dir"]) / f"{run_name}_test.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False, encoding="utf-8")

    bar_path = plot_per_aspect_f1_acl(
        test_m["per_aspect"],
        Path(out_cfg["figures_dir"]) / f"absa_f1_{run_name}.png",
        f"UIT-ViSFD Per-Aspect F1 – PhoBERT Multi-task ({args.seg})",
    )
    logger.log_image("figures/per_aspect_f1", bar_path, caption=run_name)

    payload = {
        "task": "absa",
        "model": "phobert_multitask_absa",
        "pretrained_name": pretrained,
        "dataset": "uit_visfd",
        "segmentation": args.seg,
        "seed": seed,
        "best_epoch": best_ep,
        "val_joint_macro_f1": round(best_f1, 6),
        "aspect_threshold": threshold,
        **test_m,
        "train_time_sec": round(train_time, 3),
        "inference_time_sec": round(infer_time, 3),
        "ms_per_sample": round(ms_per, 4),
        "device": str(device),
        "wandb_run_url": logger.run_url,
    }
    metric_path = save_metrics(payload, Path(out_cfg["metrics_dir"]) / f"{run_name}.json")

    print(
        f"\n{run_name} | ad {test_m['aspect_micro_f1']*100:.2f}/{test_m['aspect_macro_f1']*100:.2f} "
        f"| joint {test_m['joint_micro_f1']*100:.2f}/{test_m['joint_macro_f1']*100:.2f} "
        f"| oracle {test_m['sentiment_oracle_macro_f1']*100:.2f} | {infer_time:.2f}s ({ms_per:.2f}ms)"
    )
    print("saved:", pred_path, metric_path, bar_path)

    logger.log_summary(
        {
            "best_epoch": best_ep,
            "test/aspect_micro_f1": test_m["aspect_micro_f1"],
            "test/aspect_macro_f1": test_m["aspect_macro_f1"],
            "test/joint_micro_f1": test_m["joint_micro_f1"],
            "test/joint_macro_f1": test_m["joint_macro_f1"],
            "test/sentiment_oracle_macro_f1": test_m["sentiment_oracle_macro_f1"],
            "train_time_sec": train_time,
            "inference_time_sec": infer_time,
            "ms_per_sample": ms_per,
        }
    )
    logger.finish()


if __name__ == "__main__":
    main()
