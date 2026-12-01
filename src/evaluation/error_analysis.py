"""Phân tích lỗi định tính (sarcasm, teencode, không dấu, Neutral), vẽ CM 1x3 và Attention Map PhoBERT."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.evaluation.metrics import LABEL_IDS, LABEL_NAMES
from src.preprocessing.teencode import load_teencode_dict

_ELONGATED_RE = re.compile(r"([^\W\d_])\1{2,}", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[^\W_]+")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)

# Các tín hiệu khen ngợi bề mặt thường xuất hiện trong câu mỉa mai khi nhãn thật là Negative
_POSITIVE_SURFACE_CUES = [
    "hay",
    "tốt",
    "giỏi",
    "tuyệt",
    "nhiệt tình",
    "thú vị",
    "dễ hiểu",
    "cảm ơn",
    "xuất sắc",
    "hài lòng",
    "rất thích",
    "ok",
]


_MODEL_PREFIX_ALIASES: Dict[str, Tuple[str, ...]] = {
    "tfidf_lr": ("tfidf_lr", "tfidf"),
    "tfidf": ("tfidf", "tfidf_lr"),
    "bilstm": ("bilstm",),
    "phobert": ("phobert",),
}


def _resolve_prediction_path(predictions_dir: Path, stem: str) -> Optional[Path]:
    """Tìm file prediction CSV tương ứng với tên run (hỗ trợ cả tiền tố tfidf_ và tfidf_lr_)."""
    candidates = [predictions_dir / f"{stem}_test.csv"]
    if stem.startswith("tfidf_lr_"):
        candidates.append(predictions_dir / f"tfidf_{stem[len('tfidf_lr_'):]}_test.csv")
    elif stem.startswith("tfidf_"):
        candidates.append(predictions_dir / f"tfidf_lr_{stem[len('tfidf_'):]}_test.csv")

    for path in candidates:
        if path.exists():
            return path
    return None


def find_best_prediction_file(
    metrics_dir: Path,
    predictions_dir: Path,
    model_prefix: str,
    eval_split: str = "test",
) -> Optional[Path]:
    """Tự động tìm file prediction CSV của run có Macro-F1 cao nhất theo họ mô hình."""
    aliases = _MODEL_PREFIX_ALIASES.get(model_prefix, (model_prefix,))
    prefix_tuple = tuple(f"{p}_" for p in aliases)

    best_f1 = -1.0
    best_pred: Optional[Path] = None

    for json_path in sorted(metrics_dir.glob("*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("task") == "absa" or data.get("eval_split", "test") != eval_split:
            continue

        model_field = str(data.get("model", ""))
        if model_field not in aliases and not json_path.stem.startswith(prefix_tuple):
            continue

        candidate = _resolve_prediction_path(predictions_dir, json_path.stem)
        if candidate is None:
            continue
        f1_val = float(data.get("macro_f1", 0.0))
        if f1_val > best_f1:
            best_f1 = f1_val
            best_pred = candidate
    return best_pred


def plot_multi_cm_acl(
    model_preds: List[Tuple[str, pd.DataFrame]],
    out_path: Path,
) -> Optional[Path]:
    """Vẽ Confusion Matrix đối sánh cạnh nhau (1xN) dùng bảng màu Blues đồng nhất (300 DPI)."""
    if not model_preds:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(model_preds)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 3.9), squeeze=False)

    for idx, (title, df) in enumerate(model_preds):
        ax = axes[0, idx]
        cm = confusion_matrix(df["label"], df["pred"], labels=LABEL_IDS)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, np.where(row_sums == 0, 1, row_sums)) * 100.0

        annot = np.empty_like(cm, dtype=object)
        for i in range(3):
            for j in range(3):
                annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES if idx == 0 else False,
            vmin=0,
            vmax=100,
            cbar=(idx == n - 1),
            cbar_kws={"label": "Recall (%)"} if idx == n - 1 else None,
            linewidths=0.6,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.set_xlabel("Predicted")
        if idx == 0:
            ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _has_teencode(text: str, teencode_dict: Dict[str, str]) -> bool:
    low = text.lower()
    if _ELONGATED_RE.search(low):
        return True
    tokens = _TOKEN_RE.findall(low)
    return any(tok in teencode_dict for tok in tokens)


def _is_sarcasm_candidate(raw_text: str, true_label: int, pred_label: int, conf: float) -> bool:
    """Lọc ứng viên câu mỉa mai: đảo ngược cực tính Neg<->Pos hoặc lời khen bề mặt nhưng nhãn Negative."""
    low = raw_text.lower()
    opposite_flip = (true_label == 0 and pred_label == 2) or (true_label == 2 and pred_label == 0)
    if true_label == 0 and pred_label == 2 and any(cue in low for cue in _POSITIVE_SURFACE_CUES):
        return True
    return opposite_flip and conf >= 0.80


def analyze_errors(
    primary_name: str,
    primary_df: pd.DataFrame,
    other_dfs: Dict[str, pd.DataFrame],
    no_accent_df: Optional[pd.DataFrame],
    teencode_dict: Dict[str, str],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Phân loại lỗi định tính trên tập Test và đối chiếu chéo giữa các mô hình."""
    df = primary_df.copy()
    prob_cols = ["prob_0", "prob_1", "prob_2"]
    df["pred_conf"] = df[prob_cols].max(axis=1)
    df["is_error"] = df["label"] != df["pred"]

    for name, odf in other_dfs.items():
        merged = odf[["id", "pred"]].rename(columns={"pred": f"pred_{name}"})
        df = df.merge(merged, on="id", how="left")

    if no_accent_df is not None:
        na_sub = no_accent_df[["id", "pred"]].rename(columns={"pred": "pred_no_accent"})
        df = df.merge(na_sub, on="id", how="left")
        df["no_accent_flip"] = (~df["is_error"]) & (df["pred_no_accent"] != df["label"])
    else:
        df["no_accent_flip"] = False

    categories: List[str] = []
    for _, row in df.iterrows():
        tags = []
        raw = str(row["raw_sentence"])
        y_true, y_pred, conf = int(row["label"]), int(row["pred"]), float(row["pred_conf"])

        if row["is_error"]:
            if _is_sarcasm_candidate(raw, y_true, y_pred, conf):
                tags.append("sarcasm_candidate")
            if _has_teencode(raw, teencode_dict):
                tags.append("teencode")
            if y_true == 1 or y_pred == 1:
                tags.append("neutral_confusion")
            if not tags:
                tags.append("other_error")
        if bool(row["no_accent_flip"]):
            tags.append("no_accent_flip")
        categories.append(";".join(tags))

    df["error_category"] = categories
    df["true_name"] = df["label"].map(lambda x: LABEL_NAMES[int(x)])
    df["pred_name"] = df["pred"].map(lambda x: LABEL_NAMES[int(x)])

    err_df = df[df["is_error"] | df["no_accent_flip"]].copy()
    err_df = err_df.sort_values("pred_conf", ascending=False)

    stats = {
        "primary_model": primary_name,
        "total_samples": len(df),
        "total_errors": int(df["is_error"].sum()),
        "sarcasm_candidates": int(df["error_category"].str.contains("sarcasm_candidate").sum()),
        "teencode_errors": int(df["error_category"].str.contains("teencode").sum()),
        "neutral_confusions": int(df["error_category"].str.contains("neutral_confusion").sum()),
        "no_accent_flips": int(df["no_accent_flip"].sum()),
    }
    return err_df, stats


def find_best_phobert_checkpoint(
    metrics_dir: Path,
    checkpoints_dir: Path,
) -> Optional[Path]:
    """Tự động chọn checkpoint PhoBERT (.pt) có Test Macro-F1 cao nhất trên tập test chuẩn."""
    best_f1 = -1.0
    best_ckpt: Optional[Path] = None

    for json_path in sorted(metrics_dir.glob("phobert_*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("task") == "absa" or data.get("eval_split", "test") != "test":
            continue
        candidate = checkpoints_dir / f"{json_path.stem}.pt"
        if not candidate.exists():
            continue
        f1_val = float(data.get("macro_f1", 0.0))
        if f1_val > best_f1:
            best_f1 = f1_val
            best_ckpt = candidate

    if best_ckpt is not None:
        return best_ckpt

    # Fallback: nếu chưa có JSON khớp tên, chọn theo val_macro_f1 lưu trong chính file checkpoint
    if checkpoints_dir.exists():
        import torch

        best_val = -1.0
        for ckpt_file in sorted(checkpoints_dir.glob("phobert_*.pt")):
            if ckpt_file.name.startswith("absa_"):
                continue
            meta = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            val_f1 = float(meta.get("val_macro_f1", 0.0))
            if val_f1 > best_val:
                best_val = val_f1
                best_ckpt = ckpt_file
    return best_ckpt


def _merge_bpe_attention(
    tokens: Sequence[str],
    weights: Sequence[float],
    drop_punctuation: bool = True,
) -> Tuple[List[str], List[float]]:
    """Gộp subword BPE ('@@') về từ hoàn chỉnh, lọc dấu câu thuần túy (attention sink) và chuẩn hóa lại."""
    merged_words: List[str] = []
    merged_scores: List[float] = []

    buf_word = ""
    buf_score = 0.0
    for tok, w in zip(tokens, weights):
        if tok in ("<s>", "</s>", "<pad>"):
            continue
        if tok.endswith("@@"):
            buf_word += tok[:-2]
            buf_score += float(w)
        else:
            buf_word += tok
            buf_score += float(w)
            merged_words.append(buf_word.replace("_", " ").strip())
            merged_scores.append(buf_score)
            buf_word = ""
            buf_score = 0.0

    if buf_word:
        merged_words.append(buf_word.replace("_", " ").strip())
        merged_scores.append(buf_score)

    # Loại bỏ các token chỉ gồm dấu câu (., , ; ! ? ...) để tránh hiệu ứng attention sink làm loãng biểu đồ
    if drop_punctuation:
        filtered = [
            (w, s)
            for w, s in zip(merged_words, merged_scores)
            if w and not _PUNCT_ONLY_RE.fullmatch(w)
        ]
        if filtered:
            merged_words = [w for w, _ in filtered]
            merged_scores = [s for _, s in filtered]

    total = sum(merged_scores)
    if total > 0:
        merged_scores = [s / total for s in merged_scores]
    return merged_words, merged_scores


def extract_phobert_attention(
    ckpt_path: Path,
    sentences: Sequence[str],
    true_labels: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """Trích xuất trọng số Attention tầng cuối (trung bình đa đầu từ <s>) của PhoBERT."""
    import torch
    from transformers import AutoTokenizer
    from src.models.phobert.model import PhoBERTSentimentClassifier, get_device

    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    pretrained_name = ckpt.get("pretrained_name", "vinai/phobert-base-v2")
    pooling = ckpt.get("pooling", "cls")
    dropout = float(ckpt.get("dropout", 0.2))
    max_len = int(ckpt.get("max_len", 128))

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    # Dùng attn_implementation="eager" để luôn trả về ma trận attention đầy đủ trên PyTorch mới
    model = PhoBERTSentimentClassifier(
        pretrained_name=pretrained_name,
        num_classes=3,
        dropout=dropout,
        pooling=pooling,
        attn_implementation="eager",
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    print(
        f"Đã nạp checkpoint PhoBERT cho Attention Map: {ckpt_path.name} "
        f"(epoch={ckpt.get('epoch', '?')}, val_macro_f1={ckpt.get('val_macro_f1', 0.0)*100:.2f}%)"
    )

    results: List[Dict[str, Any]] = []
    with torch.no_grad():
        for idx, sent in enumerate(sentences):
            encoded = tokenizer(
                sent,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            logits, attentions = model(input_ids, attention_mask, output_attentions=True)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            pred_id = int(probs.argmax())

            # Tầng cuối: [1, num_heads, seq_len, seq_len] -> trung bình các head từ token <s> (vị trí 0)
            last_layer_attn = attentions[-1].squeeze(0).mean(dim=0)
            cls_to_tokens = last_layer_attn[0].cpu().numpy()

            tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())
            words, scores = _merge_bpe_attention(tokens, cls_to_tokens)

            results.append(
                {
                    "sentence": sent,
                    "words": words,
                    "scores": scores,
                    "pred_label": LABEL_NAMES[pred_id],
                    "pred_conf": float(probs[pred_id]),
                    "true_label": LABEL_NAMES[int(true_labels[idx])]
                    if true_labels is not None
                    else None,
                }
            )
    return results


def plot_attention_maps_acl(
    records: List[Dict[str, Any]],
    out_path: Path,
) -> Optional[Path]:
    """Vẽ Attention Map dạng cột theo cường độ màu Blues nổi bật (300 DPI) cho các câu tiêu biểu."""
    if not records:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(records)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(n, 1, figsize=(9.5, 2.6 * n), squeeze=False)

    for idx, rec in enumerate(records):
        ax = axes[idx, 0]
        words = rec["words"]
        scores = np.asarray(rec["scores"], dtype=float)

        # Tô màu theo cường độ attention (Blues đồng nhất với Confusion Matrix, dễ nhìn từ nổi bật)
        norm = scores / max(float(scores.max()), 1e-6)
        colors = [plt.cm.Blues(0.30 + 0.65 * v) for v in norm]

        x = np.arange(len(words))
        ax.bar(x, scores, color=colors, edgecolor="#1f4e79", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(words, rotation=30, ha="right", fontsize=8.8)
        ax.set_ylabel("Attn Weight", fontsize=8.5)
        ax.set_ylim(0, max(float(scores.max()) * 1.28, 0.15))

        true_str = f"True: {rec['true_label']} | " if rec["true_label"] else ""
        ax.set_title(
            f"Sample {idx + 1} ({true_str}Pred: {rec['pred_label']}, conf={rec['pred_conf']:.2f})",
            fontsize=10,
            loc="left",
        )
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_error_report_markdown(
    err_df: pd.DataFrame,
    stats: Dict[str, Any],
    out_path: Path,
    top_k: int = 8,
) -> Path:
    """Xuất báo cáo tóm tắt phân tích lỗi kèm các ví dụ tiêu biểu sẵn sàng đưa vào báo cáo ACL."""
    lines = [
        f"# Phân tích lỗi định tính (Primary model: {stats['primary_model']})\n",
        f"- Tổng số mẫu Test: **{stats['total_samples']}**",
        f"- Tổng số mẫu dự đoán sai: **{stats['total_errors']}** ({stats['total_errors']/max(1, stats['total_samples'])*100:.2f}%)",
        f"- Ứng viên câu mỉa mai (sarcasm): **{stats['sarcasm_candidates']}**",
        f"- Lỗi có chứa teencode / kéo dài ký tự: **{stats['teencode_errors']}**",
        f"- Lỗi nhầm lẫn lớp Neutral: **{stats['neutral_confusions']}**",
        f"- Lỗi phát sinh khi bỏ dấu (`no_accent_flip`): **{stats['no_accent_flips']}**\n",
    ]

    sections = [
        ("sarcasm_candidate", "1. Ứng viên câu mỉa mai (Sarcasm / Đảo cực tính tự tin cao)"),
        ("teencode", "2. Mẫu lỗi chứa Teencode / Ký tự kéo dài"),
        ("neutral_confusion", "3. Mẫu nhầm lẫn liên quan lớp Neutral"),
        ("no_accent_flip", "4. Mẫu đúng khi có dấu nhưng sai khi bỏ dấu (No-Accent)"),
    ]
    for cat_key, title in sections:
        sub = err_df[err_df["error_category"].str.contains(cat_key, na=False)].head(top_k)
        lines.append(f"## {title}\n")
        if sub.empty:
            lines.append("_Không có mẫu thuộc nhóm này._\n")
            continue
        cols = ["id", "raw_sentence", "true_name", "pred_name", "pred_conf"]
        if cat_key == "no_accent_flip" and "pred_no_accent" in sub.columns:
            sub = sub.copy()
            sub["no_accent_pred"] = sub["pred_no_accent"].map(
                lambda x: LABEL_NAMES[int(x)] if pd.notna(x) else "N/A"
            )
            cols.append("no_accent_pred")
        view = sub[cols].copy()
        view["pred_conf"] = view["pred_conf"].map(lambda v: f"{v:.3f}")
        lines.append(view.to_markdown(index=False) + "\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phân tích lỗi, vẽ CM 1x3 và Attention Map PhoBERT.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("outputs/checkpoints"))
    parser.add_argument("--teencode-dict", type=Path, default=Path("resources/teencode_dict.json"))
    parser.add_argument("--tfidf-pred", type=Path, default=None)
    parser.add_argument("--bilstm-pred", type=Path, default=None)
    parser.add_argument("--phobert-pred", type=Path, default=None)
    parser.add_argument("--phobert-no-accent-pred", type=Path, default=None)
    parser.add_argument(
        "--phobert-ckpt",
        type=Path,
        default=None,
        help="Đường dẫn checkpoint PhoBERT (.pt) để trích xuất và vẽ Attention Map.",
    )
    parser.add_argument(
        "--attention-samples",
        type=int,
        default=4,
        help="Số câu tiêu biểu cần vẽ Attention Map.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    teencode_dict = load_teencode_dict(args.teencode_dict)

    tfidf_path = args.tfidf_pred or find_best_prediction_file(args.metrics_dir, args.predictions_dir, "tfidf_lr")
    bilstm_path = args.bilstm_pred or find_best_prediction_file(args.metrics_dir, args.predictions_dir, "bilstm")
    phobert_path = args.phobert_pred or find_best_prediction_file(args.metrics_dir, args.predictions_dir, "phobert")

    loaded: Dict[str, pd.DataFrame] = {}
    cm_inputs: List[Tuple[str, pd.DataFrame]] = []
    for key, label, path in [
        ("tfidf_lr", "TF-IDF + LR", tfidf_path),
        ("bilstm", "BiLSTM", bilstm_path),
        ("phobert", "PhoBERT-v2", phobert_path),
    ]:
        if path is not None and path.exists():
            df = pd.read_csv(path, keep_default_na=False)
            loaded[key] = df
            cm_inputs.append((label, df))
            print(f"Đã nạp predictions [{label}]: {path.name}")

    if not loaded:
        print("Không tìm thấy file predictions nào trong outputs/predictions/.")
        return

    cm_fig = plot_multi_cm_acl(cm_inputs, args.figures_dir / "acl_cm_comparison.png")
    if cm_fig:
        print(f"Đã xuất Confusion Matrix đối sánh ACL: {cm_fig}")

    # Ưu tiên phân tích lỗi trên PhoBERT nếu đã có; nếu chưa có thì phân tích trên BiLSTM
    primary_key = "phobert" if "phobert" in loaded else ("bilstm" if "bilstm" in loaded else "tfidf_lr")
    primary_df = loaded[primary_key]
    other_dfs = {k: v for k, v in loaded.items() if k != primary_key}

    na_path = args.phobert_no_accent_pred or find_best_prediction_file(
        args.metrics_dir, args.predictions_dir, primary_key, eval_split="test_no_accent"
    )
    na_df = pd.read_csv(na_path, keep_default_na=False) if (na_path and na_path.exists()) else None

    err_df, stats = analyze_errors(
        primary_name=primary_key,
        primary_df=primary_df,
        other_dfs=other_dfs,
        no_accent_df=na_df,
        teencode_dict=teencode_dict,
    )

    csv_out = args.metrics_dir / "error_analysis_cases.csv"
    md_out = args.metrics_dir / "error_analysis_report.md"
    err_df.to_csv(csv_out, index=False, encoding="utf-8")
    write_error_report_markdown(err_df, stats, md_out)

    print(f"Đã lưu danh sách mẫu lỗi : {csv_out} ({len(err_df)} mẫu)")
    print(f"Đã lưu báo cáo lỗi MD   : {md_out}")

    # Trích xuất Attention Map từ checkpoint được truyền vào hoặc tự động chọn checkpoint PhoBERT tốt nhất
    ckpt_path = args.phobert_ckpt or find_best_phobert_checkpoint(
        args.metrics_dir, args.checkpoints_dir
    )
    if ckpt_path is not None and ckpt_path.exists():
        import torch

        sarc = err_df[err_df["error_category"].str.contains("sarcasm_candidate", na=False)]
        chosen = pd.concat([sarc.head(2), err_df[err_df["is_error"]].head(args.attention_samples)]).drop_duplicates("id")
        chosen = chosen.head(args.attention_samples)

        # Ưu tiên lấy đúng văn bản đã tách từ (nếu có data/processed) khớp với checkpoint PhoBERT
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        seg_mode = ckpt_meta.get("segmentation", "word")
        proc_test = Path("data/processed/uit_vsfc") / f"test_{seg_mode}.csv"
        if proc_test.exists():
            proc_df = pd.read_csv(proc_test, keep_default_na=False).set_index("id")
            texts_for_attn = [str(proc_df.loc[int(i), "sentence"]) for i in chosen["id"]]
        else:
            texts_for_attn = chosen["raw_sentence"].tolist()

        attn_records = extract_phobert_attention(
            ckpt_path=ckpt_path,
            sentences=texts_for_attn,
            true_labels=chosen["label"].tolist(),
        )
        attn_fig = plot_attention_maps_acl(
            attn_records, args.figures_dir / "acl_phobert_attention.png"
        )
        print(f"Đã xuất biểu đồ Attention Map PhoBERT: {attn_fig}")
    else:
        print("[Bỏ qua Attention Map] Chưa tìm thấy checkpoint PhoBERT trong outputs/checkpoints/.")


if __name__ == "__main__":
    main()
