"""Tính toán chỉ số đánh giá và lưu kết quả chuẩn hóa cho các mô hình."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

LABEL_IDS = [0, 1, 2]
LABEL_NAMES = ["Negative", "Neutral", "Positive"]


def format_run_name(
    model_tag: str,
    dataset: str,
    seg: str,
    variant: str,
    seed: int = 42,
    default_dataset: str = "uit_vsfc",
    default_seed: int = 42,
) -> str:
    """Tạo tên run ngắn gọn, nhất quán (ẩn dataset mặc định và seed=42)."""
    parts = [model_tag]
    if dataset and dataset != default_dataset:
        parts.append(dataset)
    parts.extend([seg, variant])
    if seed != default_seed:
        parts.append(f"s{seed}")
    return "_".join(parts)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, Any]:
    """Tính Accuracy, Macro-F1, F1 từng lớp và ma trận nhầm lẫn."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_class = f1_score(y_true, y_pred, labels=LABEL_IDS, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_IDS)
    report = classification_report(
        y_true,
        y_pred,
        labels=LABEL_IDS,
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "f1_per_class": {
            "negative": round(float(per_class[0]), 6),
            "neutral": round(float(per_class[1]), 6),
            "positive": round(float(per_class[2]), 6),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def save_predictions(
    ids: Iterable[int],
    raw_sentences: Iterable[str],
    labels: Iterable[int],
    preds: Iterable[int],
    probs: np.ndarray,
    out_path: str | Path,
) -> Path:
    """Lưu dự đoán trên tập Test theo schema chuẩn: id, raw_sentence, label, pred, prob_0..2."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    probs_arr = np.asarray(probs, dtype=float)

    df = pd.DataFrame(
        {
            "id": list(ids),
            "raw_sentence": list(raw_sentences),
            "label": [int(x) for x in labels],
            "pred": [int(x) for x in preds],
            "prob_0": np.round(probs_arr[:, 0], 6),
            "prob_1": np.round(probs_arr[:, 1], 6),
            "prob_2": np.round(probs_arr[:, 2], 6),
        }
    )
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def save_metrics(payload: Dict[str, Any], out_path: str | Path) -> Path:
    """Lưu file JSON tổng hợp kết quả đánh giá mô hình."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    out_path: str | Path,
    title: str = "Confusion Matrix",
    acl_style: bool = False,
) -> Path:
    """Vẽ và lưu ma trận nhầm lẫn kèm số lượng và tỉ lệ phần trăm theo hàng.

    Sử dụng bảng màu Blues đồng nhất với toàn bộ báo cáo; khi acl_style=True xuất 300 DPI bố cục gọn chuẩn ACL.
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm_arr, np.where(row_sums == 0, 1, row_sums)) * 100.0

    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({cm_pct[i, j]:.1f}%)"

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    dpi = 300 if acl_style else 200
    figsize = (5.4, 4.6) if acl_style else (6.2, 5.2)

    fig, ax = plt.subplots(figsize=figsize)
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
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def compute_absa_metrics(
    aspect_true: np.ndarray,
    aspect_pred: np.ndarray,
    sent_true: np.ndarray,
    sent_pred: np.ndarray,
    aspect_names: Sequence[str],
    sentiment_aspect_count: int,
) -> Dict[str, Any]:
    """Tính chỉ số đánh giá cho bài toán Multi-task ABSA (UIT-ViSFD).

    Args:
        aspect_true: Ma trận nhị phân nhãn thật [N, num_aspects] (gồm cả OTHERS ở cuối nếu có).
        aspect_pred: Ma trận nhị phân dự đoán [N, num_aspects].
        sent_true: Ma trận nhãn cảm xúc thật [N, sentiment_aspect_count], giá trị {0, 1, 2} hoặc -1 nếu khía cạnh không xuất hiện.
        sent_pred: Ma trận nhãn cảm xúc dự đoán [N, sentiment_aspect_count], giá trị {0, 1, 2}.
        aspect_names: Danh sách tên các khía cạnh (sentiment aspects trước, OTHERS ở cuối).
        sentiment_aspect_count: Số khía cạnh có cực tính cảm xúc (10 với UIT-ViSFD).
    """
    ad_micro = float(f1_score(aspect_true, aspect_pred, average="micro", zero_division=0))
    ad_macro = float(f1_score(aspect_true, aspect_pred, average="macro", zero_division=0))
    ad_per_aspect = f1_score(aspect_true, aspect_pred, average=None, zero_division=0)

    # Xây dựng ma trận nhị phân cho từng cặp (Aspect#Sentiment) và OTHERS để tính Joint F1 chuẩn UIT-ViSFD
    num_samples = aspect_true.shape[0]
    num_aspects = aspect_true.shape[1]
    has_others = num_aspects > sentiment_aspect_count
    num_joint_labels = sentiment_aspect_count * 3 + (1 if has_others else 0)

    joint_true = np.zeros((num_samples, num_joint_labels), dtype=int)
    joint_pred = np.zeros((num_samples, num_joint_labels), dtype=int)

    for k in range(sentiment_aspect_count):
        for s in range(3):
            col = k * 3 + s
            joint_true[:, col] = ((aspect_true[:, k] == 1) & (sent_true[:, k] == s)).astype(int)
            joint_pred[:, col] = ((aspect_pred[:, k] == 1) & (sent_pred[:, k] == s)).astype(int)

    if has_others:
        joint_true[:, -1] = aspect_true[:, -1].astype(int)
        joint_pred[:, -1] = aspect_pred[:, -1].astype(int)

    joint_micro = float(f1_score(joint_true, joint_pred, average="micro", zero_division=0))
    joint_macro = float(f1_score(joint_true, joint_pred, average="macro", zero_division=0))

    # Tính riêng Macro-F1 của nhánh Sentiment trên các khía cạnh thực sự xuất hiện (oracle aspect)
    active_mask = aspect_true[:, :sentiment_aspect_count] == 1
    if active_mask.any():
        sent_only_acc = float(accuracy_score(sent_true[active_mask], sent_pred[active_mask]))
        sent_only_macro = float(
            f1_score(sent_true[active_mask], sent_pred[active_mask], average="macro", zero_division=0)
        )
    else:
        sent_only_acc = 0.0
        sent_only_macro = 0.0

    # F1 joint riêng theo từng khía cạnh (dễ vẽ biểu đồ và phân tích lỗi)
    per_aspect_metrics: Dict[str, Dict[str, float]] = {}
    for k, name in enumerate(aspect_names):
        if k < sentiment_aspect_count:
            cols = [k * 3, k * 3 + 1, k * 3 + 2]
            asp_joint_f1 = float(
                f1_score(joint_true[:, cols], joint_pred[:, cols], average="micro", zero_division=0)
            )
        else:
            asp_joint_f1 = float(ad_per_aspect[k])
        per_aspect_metrics[name] = {
            "aspect_f1": round(float(ad_per_aspect[k]), 6),
            "joint_f1": round(asp_joint_f1, 6),
            "support": int(aspect_true[:, k].sum()),
        }

    return {
        "aspect_micro_f1": round(ad_micro, 6),
        "aspect_macro_f1": round(ad_macro, 6),
        "joint_micro_f1": round(joint_micro, 6),
        "joint_macro_f1": round(joint_macro, 6),
        "sentiment_oracle_accuracy": round(sent_only_acc, 6),
        "sentiment_oracle_macro_f1": round(sent_only_macro, 6),
        "per_aspect": per_aspect_metrics,
    }


def build_comparison_table(metrics_dir: str | Path = "outputs/metrics") -> pd.DataFrame:
    """Đọc toàn bộ file JSON bài toán phân loại trong outputs/metrics/ và trả về bảng đối sánh."""
    rows: List[Dict[str, Any]] = []
    for json_path in sorted(Path(metrics_dir).glob("*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("task") == "absa":
            continue
        f1_cls = data.get("f1_per_class", {})
        infer_sec = data.get("inference_time_sec")
        rows.append(
            {
                "run_name": json_path.stem,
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
