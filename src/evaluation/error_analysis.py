import argparse
import json
import re
from pathlib import Path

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

_POSITIVE_CUES = [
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

_MODEL_ALIASES = {
    "tfidf_lr": ("tfidf_lr", "tfidf"),
    "tfidf": ("tfidf", "tfidf_lr"),
    "bilstm": ("bilstm",),
    "phobert": ("phobert",),
}


def _resolve_pred_path(pred_dir, stem):
    cands = [pred_dir / f"{stem}_test.csv"]
    if stem.startswith("tfidf_lr_"):
        cands.append(pred_dir / f"tfidf_{stem[len('tfidf_lr_'):]}_test.csv")
    elif stem.startswith("tfidf_"):
        cands.append(pred_dir / f"tfidf_lr_{stem[len('tfidf_'):]}_test.csv")
    return next((p for p in cands if p.exists()), None)


def find_best_prediction_file(metrics_dir, predictions_dir, model_prefix, eval_split="test"):
    aliases = _MODEL_ALIASES.get(model_prefix, (model_prefix,))
    prefixes = tuple(f"{a}_" for a in aliases)
    best_f1, best_path = -1.0, None

    for p in sorted(Path(metrics_dir).glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("task") == "absa" or data.get("eval_split", "test") != eval_split:
            continue
        if str(data.get("model", "")) not in aliases and not p.stem.startswith(prefixes):
            continue

        cand = _resolve_pred_path(Path(predictions_dir), p.stem)
        if cand is None:
            continue
        f1 = float(data.get("macro_f1", 0.0))
        if f1 > best_f1:
            best_f1, best_path = f1, cand
    return best_path


def find_best_phobert_checkpoint(metrics_dir, checkpoints_dir):
    metrics_dir, ckpt_dir = Path(metrics_dir), Path(checkpoints_dir)
    best_f1, best_ckpt = -1.0, None

    for p in sorted(metrics_dir.glob("phobert_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("task") == "absa" or data.get("eval_split", "test") != "test":
            continue
        cand = ckpt_dir / f"{p.stem}.pt"
        if not cand.exists():
            continue
        f1 = float(data.get("macro_f1", 0.0))
        if f1 > best_f1:
            best_f1, best_ckpt = f1, cand

    if best_ckpt is not None:
        return best_ckpt

    if ckpt_dir.exists():
        import torch

        best_val = -1.0
        for p in sorted(ckpt_dir.glob("phobert_*.pt")):
            if p.name.startswith("absa_"):
                continue
            meta = torch.load(p, map_location="cpu", weights_only=True)
            vf1 = float(meta.get("val_macro_f1", 0.0))
            if vf1 > best_val:
                best_val, best_ckpt = vf1, p
    return best_ckpt


def plot_multi_cm_acl(model_preds, out_path):
    if not model_preds:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(model_preds)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 3.9), squeeze=False)

    for i, (title, df) in enumerate(model_preds):
        ax = axes[0, i]
        cm = confusion_matrix(df["label"], df["pred"], labels=LABEL_IDS)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, np.where(row_sums == 0, 1, row_sums)) * 100.0

        annot = np.empty_like(cm, dtype=object)
        for r in range(3):
            for c in range(3):
                annot[r, c] = f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)"

        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES if i == 0 else False,
            vmin=0,
            vmax=100,
            cbar=(i == n - 1),
            cbar_kws={"label": "Recall (%)"} if i == n - 1 else None,
            linewidths=0.6,
            linecolor="white",
            ax=ax,
        )
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.set_xlabel("Predicted")
        if i == 0:
            ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _has_teencode(text, tc_dict):
    low = text.lower()
    if _ELONGATED_RE.search(low):
        return True
    return any(tok in tc_dict for tok in _TOKEN_RE.findall(low))


def _is_sarcasm_candidate(raw, y_true, y_pred, conf):
    low = raw.lower()
    if y_true == 0 and y_pred == 2 and any(cue in low for cue in _POSITIVE_CUES):
        return True
    return ((y_true == 0 and y_pred == 2) or (y_true == 2 and y_pred == 0)) and conf >= 0.80


def analyze_errors(primary_name, primary_df, other_dfs, no_accent_df, teencode_dict):
    df = primary_df.copy()
    df["pred_conf"] = df[["prob_0", "prob_1", "prob_2"]].max(axis=1)
    df["is_error"] = df["label"] != df["pred"]

    for name, odf in other_dfs.items():
        df = df.merge(odf[["id", "pred"]].rename(columns={"pred": f"pred_{name}"}), on="id", how="left")

    if no_accent_df is not None:
        df = df.merge(no_accent_df[["id", "pred"]].rename(columns={"pred": "pred_no_accent"}), on="id", how="left")
        df["no_accent_flip"] = (~df["is_error"]) & (df["pred_no_accent"] != df["label"])
    else:
        df["no_accent_flip"] = False

    cats = []
    for _, row in df.iterrows():
        tags = []
        raw = str(row["raw_sentence"])
        y_t, y_p, conf = int(row["label"]), int(row["pred"]), float(row["pred_conf"])

        if row["is_error"]:
            if _is_sarcasm_candidate(raw, y_t, y_p, conf):
                tags.append("sarcasm_candidate")
            if _has_teencode(raw, teencode_dict):
                tags.append("teencode")
            if y_t == 1 or y_p == 1:
                tags.append("neutral_confusion")
            if not tags:
                tags.append("other_error")
        if bool(row["no_accent_flip"]):
            tags.append("no_accent_flip")
        cats.append(";".join(tags))

    df["error_category"] = cats
    df["true_name"] = df["label"].map(lambda x: LABEL_NAMES[int(x)])
    df["pred_name"] = df["pred"].map(lambda x: LABEL_NAMES[int(x)])

    err_df = df[df["is_error"] | df["no_accent_flip"]].sort_values("pred_conf", ascending=False).copy()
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


def _merge_bpe_attention(tokens, weights, drop_punctuation=True):
    words, scores = [], []
    buf_w, buf_s = "", 0.0

    for tok, w in zip(tokens, weights):
        if tok in ("<s>", "</s>", "<pad>"):
            continue
        if tok.endswith("@@"):
            buf_w += tok[:-2]
            buf_s += float(w)
        else:
            words.append((buf_w + tok).replace("_", " ").strip())
            scores.append(buf_s + float(w))
            buf_w, buf_s = "", 0.0

    if buf_w:
        words.append(buf_w.replace("_", " ").strip())
        scores.append(buf_s)

    if drop_punctuation:
        kept = [(w, s) for w, s in zip(words, scores) if w and not _PUNCT_ONLY_RE.fullmatch(w)]
        if kept:
            words, scores = [x[0] for x in kept], [x[1] for x in kept]

    total = sum(scores)
    if total > 0:
        scores = [s / total for s in scores]
    return words, scores


def extract_phobert_attention(ckpt_path, sentences, true_labels=None):
    import torch
    from transformers import AutoTokenizer
    from src.models.phobert.model import PhoBERTSentimentClassifier, get_device

    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    pretrained = ckpt.get("pretrained_name", "vinai/phobert-base-v2")
    max_len = int(ckpt.get("max_len", 128))

    tok = AutoTokenizer.from_pretrained(pretrained)
    model = PhoBERTSentimentClassifier(
        pretrained_name=pretrained,
        num_classes=3,
        dropout=float(ckpt.get("dropout", 0.2)),
        pooling=ckpt.get("pooling", "cls"),
        attn_implementation="eager",
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    print(f"ckpt: {Path(ckpt_path).name} (ep={ckpt.get('epoch', '?')}, val_f1={ckpt.get('val_macro_f1', 0.0)*100:.2f})")

    records = []
    with torch.no_grad():
        for i, sent in enumerate(sentences):
            enc = tok(sent, truncation=True, max_length=max_len, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)

            logits, attns = model(input_ids, mask, output_attentions=True)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            pred_id = int(probs.argmax())

            cls_attn = attns[-1].squeeze(0).mean(dim=0)[0].cpu().numpy()
            toks = tok.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())
            words, scores = _merge_bpe_attention(toks, cls_attn)

            records.append(
                {
                    "sentence": sent,
                    "words": words,
                    "scores": scores,
                    "pred_label": LABEL_NAMES[pred_id],
                    "pred_conf": float(probs[pred_id]),
                    "true_label": LABEL_NAMES[int(true_labels[i])] if true_labels is not None else None,
                }
            )
    return records


def plot_attention_maps_acl(records, out_path):
    if not records:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(records)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(n, 1, figsize=(9.5, 2.6 * n), squeeze=False)

    for i, rec in enumerate(records):
        ax = axes[i, 0]
        scores = np.asarray(rec["scores"], dtype=float)
        norm = scores / max(float(scores.max()), 1e-6)
        colors = [plt.cm.Blues(0.30 + 0.65 * v) for v in norm]

        x = np.arange(len(rec["words"]))
        ax.bar(x, scores, color=colors, edgecolor="#1f4e79", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(rec["words"], rotation=30, ha="right", fontsize=8.8)
        ax.set_ylabel("Attn Weight", fontsize=8.5)
        ax.set_ylim(0, max(float(scores.max()) * 1.28, 0.15))

        true_str = f"True: {rec['true_label']} | " if rec["true_label"] else ""
        ax.set_title(f"Sample {i + 1} ({true_str}Pred: {rec['pred_label']}, conf={rec['pred_conf']:.2f})", fontsize=10, loc="left")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_error_report_markdown(err_df, stats, out_path, top_k=8):
    lines = [
        f"# Error Analysis ({stats['primary_model']})\n",
        f"- Test samples: **{stats['total_samples']}**",
        f"- Errors: **{stats['total_errors']}** ({stats['total_errors']/max(1, stats['total_samples'])*100:.2f}%)",
        f"- Sarcasm / high-conf polarity flips: **{stats['sarcasm_candidates']}**",
        f"- Teencode / elongated errors: **{stats['teencode_errors']}**",
        f"- Neutral confusions: **{stats['neutral_confusions']}**",
        f"- No-accent flips: **{stats['no_accent_flips']}**\n",
    ]

    sections = [
        ("sarcasm_candidate", "1. Sarcasm / High-Confidence Polarity Flips"),
        ("teencode", "2. Teencode / Elongated Text Errors"),
        ("neutral_confusion", "3. Neutral Class Confusions"),
        ("no_accent_flip", "4. Accented Correct -> No-Accent Wrong"),
    ]
    for cat, title in sections:
        sub = err_df[err_df["error_category"].str.contains(cat, na=False)].head(top_k)
        lines.append(f"## {title}\n")
        if sub.empty:
            lines.append("_None._\n")
            continue
        cols = ["id", "raw_sentence", "true_name", "pred_name", "pred_conf"]
        view = sub.copy()
        if cat == "no_accent_flip" and "pred_no_accent" in view.columns:
            view["no_accent_pred"] = view["pred_no_accent"].map(lambda x: LABEL_NAMES[int(x)] if pd.notna(x) else "N/A")
            cols.append("no_accent_pred")
        view = view[cols].copy()
        view["pred_conf"] = view["pred_conf"].map(lambda v: f"{v:.3f}")
        lines.append(view.to_markdown(index=False) + "\n")

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return Path(out_path)


def parse_args():
    p = argparse.ArgumentParser(description="Error analysis, multi-model CM and PhoBERT attention maps.")
    p.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    p.add_argument("--predictions-dir", type=Path, default=Path("outputs/predictions"))
    p.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    p.add_argument("--checkpoints-dir", type=Path, default=Path("outputs/checkpoints"))
    p.add_argument("--teencode-dict", type=Path, default=Path("resources/teencode_dict.json"))
    p.add_argument("--tfidf-pred", type=Path, default=None)
    p.add_argument("--bilstm-pred", type=Path, default=None)
    p.add_argument("--phobert-pred", type=Path, default=None)
    p.add_argument("--phobert-no-accent-pred", type=Path, default=None)
    p.add_argument("--phobert-ckpt", type=Path, default=None)
    p.add_argument("--attention-samples", type=int, default=4)
    return p.parse_args()


def main():
    args = parse_args()
    tc_dict = load_teencode_dict(args.teencode_dict)

    paths = [
        ("tfidf_lr", "TF-IDF + LR", args.tfidf_pred or find_best_prediction_file(args.metrics_dir, args.predictions_dir, "tfidf_lr")),
        ("bilstm", "BiLSTM", args.bilstm_pred or find_best_prediction_file(args.metrics_dir, args.predictions_dir, "bilstm")),
        ("phobert", "PhoBERT-v2", args.phobert_pred or find_best_prediction_file(args.metrics_dir, args.predictions_dir, "phobert")),
    ]

    loaded, cm_inputs = {}, []
    for key, label, path in paths:
        if path is not None and path.exists():
            df = pd.read_csv(path, keep_default_na=False)
            loaded[key] = df
            cm_inputs.append((label, df))
            print(f"loaded {label}: {path.name}")

    if not loaded:
        print("no prediction files found")
        return

    cm_fig = plot_multi_cm_acl(cm_inputs, args.figures_dir / "acl_cm_comparison.png")
    if cm_fig:
        print("saved:", cm_fig)

    primary_key = "phobert" if "phobert" in loaded else ("bilstm" if "bilstm" in loaded else "tfidf_lr")
    na_path = args.phobert_no_accent_pred or find_best_prediction_file(
        args.metrics_dir, args.predictions_dir, primary_key, eval_split="test_no_accent"
    )
    na_df = pd.read_csv(na_path, keep_default_na=False) if (na_path and na_path.exists()) else None

    err_df, stats = analyze_errors(
        primary_key,
        loaded[primary_key],
        {k: v for k, v in loaded.items() if k != primary_key},
        na_df,
        tc_dict,
    )

    csv_out = args.metrics_dir / "error_analysis_cases.csv"
    md_out = args.metrics_dir / "error_analysis_report.md"
    err_df.to_csv(csv_out, index=False, encoding="utf-8")
    write_error_report_markdown(err_df, stats, md_out)
    print("saved:", csv_out, f"({len(err_df)} rows)", md_out)

    ckpt_path = args.phobert_ckpt or find_best_phobert_checkpoint(args.metrics_dir, args.checkpoints_dir)
    if ckpt_path is not None and ckpt_path.exists():
        import torch

        sarc = err_df[err_df["error_category"].str.contains("sarcasm_candidate", na=False)]
        chosen = pd.concat([sarc.head(2), err_df[err_df["is_error"]].head(args.attention_samples)]).drop_duplicates("id")
        chosen = chosen.head(args.attention_samples)

        meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        seg = meta.get("segmentation", "word")
        proc_test = Path("data/processed/uit_vsfc") / f"test_{seg}.csv"
        if proc_test.exists():
            proc_df = pd.read_csv(proc_test, keep_default_na=False).set_index("id")
            texts = [str(proc_df.loc[int(i), "sentence"]) for i in chosen["id"]]
        else:
            texts = chosen["raw_sentence"].tolist()

        records = extract_phobert_attention(ckpt_path, texts, true_labels=chosen["label"].tolist())
        attn_fig = plot_attention_maps_acl(records, args.figures_dir / "acl_phobert_attention.png")
        print("saved:", attn_fig)
    else:
        print("no PhoBERT checkpoint, skipping attention map")


if __name__ == "__main__":
    main()
