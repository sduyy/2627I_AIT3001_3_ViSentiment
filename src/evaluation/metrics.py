import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABEL_IDS = [0, 1, 2]
LABEL_NAMES = ["Negative", "Neutral", "Positive"]


def format_run_name(model_tag, dataset, seg, variant, seed=42, default_dataset="uit_vsfc", default_seed=42):
    parts = [model_tag]
    if dataset and dataset != default_dataset:
        parts.append(dataset)
    parts.extend([seg, variant])
    if seed != default_seed:
        parts.append(f"s{seed}")
    return "_".join(parts)


def compute_classification_metrics(y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_cls = f1_score(y_true, y_pred, labels=LABEL_IDS, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    report = classification_report(
        y_true, y_pred, labels=LABEL_IDS, target_names=LABEL_NAMES, digits=4, zero_division=0
    )

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "f1_per_class": {
            "negative": round(float(per_cls[0]), 6),
            "neutral": round(float(per_cls[1]), 6),
            "positive": round(float(per_cls[2]), 6),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def save_predictions(ids, raw_sentences, labels, preds, probs, out_path):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probs = np.asarray(probs, dtype=float)

    df = pd.DataFrame(
        {
            "id": list(ids),
            "raw_sentence": list(raw_sentences),
            "label": [int(x) for x in labels],
            "pred": [int(x) for x in preds],
            "prob_0": np.round(probs[:, 0], 6),
            "prob_1": np.round(probs[:, 1], 6),
            "prob_2": np.round(probs[:, 2], 6),
        }
    )
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def save_metrics(payload, out_path):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def plot_confusion_matrix(cm, out_path, title="Confusion Matrix", acl_style=False):
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cm = np.asarray(cm, dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, np.where(row_sums == 0, 1, row_sums)) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(5.4, 4.6) if acl_style else (6.2, 5.2))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        vmin=0,
        vmax=100,
        linewidths=0.6 if acl_style else 0.0,
        linecolor="white",
        cbar_kws={"label": "Recall (%)" if acl_style else "Tỉ lệ theo lớp thật (%)"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label" if acl_style else "Nhãn dự đoán")
    ax.set_ylabel("True Label" if acl_style else "Nhãn thật")
    ax.set_title(title, fontsize=11, pad=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300 if acl_style else 200, bbox_inches="tight")
    plt.close(fig)
    return path


def compute_absa_metrics(aspect_true, aspect_pred, sent_true, sent_pred, aspect_names, sentiment_aspect_count):
    ad_micro = float(f1_score(aspect_true, aspect_pred, average="micro", zero_division=0))
    ad_macro = float(f1_score(aspect_true, aspect_pred, average="macro", zero_division=0))
    ad_per = f1_score(aspect_true, aspect_pred, average=None, zero_division=0)

    n, n_asp = aspect_true.shape
    n_sent = sentiment_aspect_count
    has_others = n_asp > n_sent
    n_joint = n_sent * 3 + (1 if has_others else 0)

    joint_true = np.zeros((n, n_joint), dtype=int)
    joint_pred = np.zeros((n, n_joint), dtype=int)
    for k in range(n_sent):
        for s in range(3):
            col = k * 3 + s
            joint_true[:, col] = ((aspect_true[:, k] == 1) & (sent_true[:, k] == s)).astype(int)
            joint_pred[:, col] = ((aspect_pred[:, k] == 1) & (sent_pred[:, k] == s)).astype(int)
    if has_others:
        joint_true[:, -1] = aspect_true[:, -1].astype(int)
        joint_pred[:, -1] = aspect_pred[:, -1].astype(int)

    joint_micro = float(f1_score(joint_true, joint_pred, average="micro", zero_division=0))
    joint_macro = float(f1_score(joint_true, joint_pred, average="macro", zero_division=0))

    active = aspect_true[:, :n_sent] == 1
    if active.any():
        sent_acc = float(accuracy_score(sent_true[active], sent_pred[active]))
        sent_macro = float(f1_score(sent_true[active], sent_pred[active], average="macro", zero_division=0))
    else:
        sent_acc = sent_macro = 0.0

    per_aspect = {}
    for k, name in enumerate(aspect_names):
        if k < n_sent:
            cols = [k * 3, k * 3 + 1, k * 3 + 2]
            asp_joint = float(f1_score(joint_true[:, cols], joint_pred[:, cols], average="micro", zero_division=0))
        else:
            asp_joint = float(ad_per[k])
        per_aspect[name] = {
            "aspect_f1": round(float(ad_per[k]), 6),
            "joint_f1": round(asp_joint, 6),
            "support": int(aspect_true[:, k].sum()),
        }

    return {
        "aspect_micro_f1": round(ad_micro, 6),
        "aspect_macro_f1": round(ad_macro, 6),
        "joint_micro_f1": round(joint_micro, 6),
        "joint_macro_f1": round(joint_macro, 6),
        "sentiment_oracle_accuracy": round(sent_acc, 6),
        "sentiment_oracle_macro_f1": round(sent_macro, 6),
        "per_aspect": per_aspect,
    }


def build_comparison_table(metrics_dir="outputs/metrics"):
    rows = []
    for p in sorted(Path(metrics_dir).glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("task") == "absa":
            continue
        f1_cls = data.get("f1_per_class", {})
        infer_sec = data.get("inference_time_sec")
        rows.append(
            {
                "run_name": p.stem,
                "model": data.get("model", ""),
                "seg": data.get("segmentation", ""),
                "variant": data.get("variant", ""),
                "eval_split": data.get("eval_split", "test"),
                "acc": round(float(data.get("accuracy", 0.0)) * 100, 2),
                "macro_f1": round(float(data.get("macro_f1", 0.0)) * 100, 2),
                "f1_neg": round(float(f1_cls.get("negative", 0.0)) * 100, 2),
                "f1_neu": round(float(f1_cls.get("neutral", 0.0)) * 100, 2),
                "f1_pos": round(float(f1_cls.get("positive", 0.0)) * 100, 2),
                "time_s": round(float(data.get("train_time_sec", 0.0)), 2),
                "infer_s": round(float(infer_sec), 3) if infer_sec is not None else None,
            }
        )
    return pd.DataFrame(rows)
