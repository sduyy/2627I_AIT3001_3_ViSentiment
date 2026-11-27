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
) -> Path:
    """Vẽ và lưu ma trận nhầm lẫn kèm số lượng và tỉ lệ phần trăm theo hàng."""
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
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Tỉ lệ theo lớp thật (%)"},
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path


def build_comparison_table(metrics_dir: str | Path = "outputs/metrics") -> pd.DataFrame:
    """Đọc toàn bộ file JSON trong outputs/metrics/ và trả về bảng đối sánh."""
    rows: List[Dict[str, Any]] = []
    for json_path in sorted(Path(metrics_dir).glob("*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        f1_cls = data.get("f1_per_class", {})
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
            }
        )
    return pd.DataFrame(rows)
