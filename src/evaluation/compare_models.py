"""Tổng hợp bảng đối sánh (Markdown/LaTeX) và biểu đồ ACL từ outputs/metrics/*.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_DISPLAY = {
    "tfidf_lr": "TF-IDF + LR",
    "tfidf": "TF-IDF + LR",
    "bilstm": "BiLSTM",
    "phobert": "PhoBERT-v2",
}


def _normalize_model_key(raw_model: str, stem: str) -> str:
    """Chuẩn hóa định danh họ mô hình (nhận cả tfidf và tfidf_lr)."""
    key = (raw_model or "").strip().lower()
    if key in ("tfidf", "tfidf_lr") or stem.startswith(("tfidf_", "tfidf_lr_")):
        return "tfidf_lr"
    if key == "bilstm" or stem.startswith("bilstm_"):
        return "bilstm"
    if key == "phobert" or stem.startswith("phobert_"):
        return "phobert"
    return key


def load_all_metrics(metrics_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc toàn bộ file JSON kết quả, tách riêng bài toán UIT-VSFC và UIT-ViSFD (ABSA)."""
    cls_rows: List[Dict[str, Any]] = []
    absa_rows: List[Dict[str, Any]] = []

    for json_path in sorted(metrics_dir.glob("*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data.get("task") == "absa":
            infer_sec = data.get("inference_time_sec")
            ms_sample = data.get("ms_per_sample")
            absa_rows.append(
                {
                    "Run": json_path.stem,
                    "Seg": data.get("segmentation", ""),
                    "AD Micro-F1 (%)": round(float(data.get("aspect_micro_f1", 0.0)) * 100, 2),
                    "AD Macro-F1 (%)": round(float(data.get("aspect_macro_f1", 0.0)) * 100, 2),
                    "Joint Micro-F1 (%)": round(float(data.get("joint_micro_f1", 0.0)) * 100, 2),
                    "Joint Macro-F1 (%)": round(float(data.get("joint_macro_f1", 0.0)) * 100, 2),
                    "Sent Oracle F1 (%)": round(float(data.get("sentiment_oracle_macro_f1", 0.0)) * 100, 2),
                    "Train (s)": round(float(data.get("train_time_sec", 0.0)), 1),
                    "Infer (s)": f"{infer_sec:.2f} ({ms_sample:.2f}ms)" if infer_sec is not None else "N/A",
                }
            )
            continue

        f1_cls = data.get("f1_per_class", {})
        infer_sec = data.get("inference_time_sec")
        ms_sample = data.get("ms_per_sample")
        if infer_sec is not None and ms_sample is not None:
            infer_str = f"{float(infer_sec):.2f}s ({float(ms_sample):.2f}ms)"
        elif infer_sec is not None:
            infer_str = f"{float(infer_sec):.2f}s"
        else:
            infer_str = "N/A"

        model_key = _normalize_model_key(str(data.get("model", "")), json_path.stem)
        cls_rows.append(
            {
                "run_name": json_path.stem,
                "model": model_key,
                "model_label": MODEL_DISPLAY.get(model_key, model_key),
                "seg": data.get("segmentation", ""),
                "variant": data.get("variant", ""),
                "eval_split": data.get("eval_split", "test"),
                "acc": round(float(data.get("accuracy", 0.0)) * 100, 2),
                "macro_f1": round(float(data.get("macro_f1", 0.0)) * 100, 2),
                "f1_neg": round(float(f1_cls.get("negative", 0.0)) * 100, 2),
                "f1_neu": round(float(f1_cls.get("neutral", 0.0)) * 100, 2),
                "f1_pos": round(float(f1_cls.get("positive", 0.0)) * 100, 2),
                "train_s": round(float(data.get("train_time_sec", 0.0)), 2),
                "infer_time": infer_str,
            }
        )

    return pd.DataFrame(cls_rows), pd.DataFrame(absa_rows)


def select_best_per_model(cls_df: pd.DataFrame) -> pd.DataFrame:
    """Chọn cấu hình tốt nhất theo Macro-F1 trên tập Test chuẩn cho mỗi họ mô hình."""
    if cls_df.empty:
        return pd.DataFrame()
    std_df = cls_df[cls_df["eval_split"] == "test"].copy()
    if std_df.empty:
        return pd.DataFrame()

    order = ["tfidf_lr", "bilstm", "phobert"]
    best_rows = []
    for model_key in order:
        sub = std_df[std_df["model"] == model_key]
        if not sub.empty:
            best_rows.append(sub.sort_values("macro_f1", ascending=False).iloc[0])
    return pd.DataFrame(best_rows)


def build_robustness_table(cls_df: pd.DataFrame) -> pd.DataFrame:
    """Tổng hợp độ bền vững (Test chuẩn vs Teencode vs Không dấu) cho các cấu hình có eval_variants."""
    if cls_df.empty:
        return pd.DataFrame()

    # Tách tiền tố biến thể gốc (bỏ hậu tố _teencode / _no_accent)
    def _base_variant(row: pd.Series) -> str:
        var = str(row["variant"])
        for suffix in ("_teencode", "_no_accent"):
            if var.endswith(suffix):
                return var[: -len(suffix)]
        return var

    df = cls_df.copy()
    df["base_variant"] = df.apply(_base_variant, axis=1)

    rows = []
    for (model_key, seg, base_var), group in df.groupby(["model", "seg", "base_variant"], sort=False):
        splits = set(group["eval_split"])
        if "test" not in splits or len(splits) < 2:
            continue
        std_row = group[group["eval_split"] == "test"].iloc[0]
        tc_rows = group[group["eval_split"] == "test_teencode"]
        na_rows = group[group["eval_split"] == "test_no_accent"]

        std_f1 = std_row["macro_f1"]
        tc_f1 = tc_rows.iloc[0]["macro_f1"] if not tc_rows.empty else None
        na_f1 = na_rows.iloc[0]["macro_f1"] if not na_rows.empty else None

        rows.append(
            {
                "Model": MODEL_DISPLAY.get(model_key, model_key),
                "Seg": seg,
                "Variant": base_var,
                "Test F1 (%)": std_f1,
                "Teencode F1 (%)": tc_f1 if tc_f1 is not None else "N/A",
                "No-Accent F1 (%)": na_f1 if na_f1 is not None else "N/A",
                "Drop No-Accent": round(na_f1 - std_f1, 2) if na_f1 is not None else "N/A",
            }
        )
    return pd.DataFrame(rows)


def plot_model_comparison_acl(best_df: pd.DataFrame, out_path: Path) -> Path | None:
    """Vẽ biểu đồ cột đối sánh Accuracy, Macro-F1 và Neutral F1 giữa 3 họ mô hình (300 DPI)."""
    if best_df.empty:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [f"{r['model_label']}\n({r['seg']})" for _, r in best_df.iterrows()]
    acc = best_df["acc"].tolist()
    macro_f1 = best_df["macro_f1"].tolist()
    neu_f1 = best_df["f1_neu"].tolist()

    x = np.arange(len(labels))
    width = 0.25

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    # Bảng màu đồng nhất với EDA & BiLSTM: Blue (#386cb0), Teal (#1b9e77), Neutral Purple (#7570b3)
    b1 = ax.bar(x - width, acc, width, label="Accuracy", color="#386cb0", edgecolor="white", linewidth=0.7)
    b2 = ax.bar(x, macro_f1, width, label="Macro-F1 (Primary)", color="#1b9e77", edgecolor="white", linewidth=0.7)
    b3 = ax.bar(x + width, neu_f1, width, label="Neutral F1", color="#7570b3", edgecolor="white", linewidth=0.7)

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Comparison on UIT-VSFC Test Set", fontsize=11.5, pad=10)
    ax.legend(frameon=True, fontsize=8.8, loc="upper center", ncol=3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_robustness_acl(rob_df: pd.DataFrame, out_path: Path) -> Path | None:
    """Vẽ biểu đồ cột so sánh độ bền vững (Test chuẩn vs Teencode vs Không dấu) (300 DPI)."""
    if rob_df.empty:
        return None

    # Chọn 1 cấu hình tốt nhất (Test F1 cao nhất) cho mỗi họ mô hình để biểu đồ gọn gàng
    valid = rob_df[rob_df["No-Accent F1 (%)"] != "N/A"].copy()
    if valid.empty:
        return None
    best_rob = (
        valid.sort_values("Test F1 (%)", ascending=False)
        .groupby("Model", sort=False)
        .first()
        .reset_index()
    )
    order = ["TF-IDF + LR", "BiLSTM", "PhoBERT-v2"]
    best_rob["order"] = best_rob["Model"].apply(lambda m: order.index(m) if m in order else 99)
    best_rob = best_rob.sort_values("order")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['Model']}\n({r['Seg']})" for _, r in best_rob.iterrows()]
    std_f1 = best_rob["Test F1 (%)"].astype(float).tolist()
    tc_f1 = best_rob["Teencode F1 (%)"].astype(float).tolist()
    na_f1 = best_rob["No-Accent F1 (%)"].astype(float).tolist()

    x = np.arange(len(labels))
    width = 0.25

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    # Bảng màu đồng nhất với EDA: Teal (#1b9e77), Blue (#386cb0), Orange (#d95f02)
    b1 = ax.bar(x - width, std_f1, width, label="Standard Test", color="#1b9e77", edgecolor="white", linewidth=0.7)
    b2 = ax.bar(x, tc_f1, width, label="Teencode Norm.", color="#386cb0", edgecolor="white", linewidth=0.7)
    b3 = ax.bar(x + width, na_f1, width, label="No-Accent Test", color="#d95f02", edgecolor="white", linewidth=0.7)

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("Robustness Ablation on UIT-VSFC (Standard vs. Teencode vs. No-Accent)", fontsize=11, pad=10)
    ax.legend(frameon=True, fontsize=8.8, loc="upper center", ncol=3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def dataframe_to_latex_booktabs(df: pd.DataFrame, caption: str, label: str) -> str:
    """Chuyển DataFrame thành bảng LaTeX theo chuẩn booktabs của template ACL."""
    cols = list(df.columns)
    col_fmt = "l" + "c" * (len(cols) - 1)
    header = " & ".join(str(c).replace("%", r"\%").replace("_", r"\_") for c in cols) + r" \\"
    body_lines = []
    for _, row in df.iterrows():
        cells = [str(row[c]).replace("%", r"\%").replace("_", r"\_") for c in cols]
        body_lines.append(" & ".join(cells) + r" \\")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\begin{{tabular}}{{{col_fmt}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body_lines,
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tổng hợp bảng đối sánh và biểu đồ ACL.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cls_df, absa_df = load_all_metrics(args.metrics_dir)

    md_sections: List[str] = ["# Tổng hợp đối sánh mô hình – ViSentiment\n"]
    tex_sections: List[str] = []

    if not cls_df.empty:
        best_df = select_best_per_model(cls_df)
        best_view = best_df[
            ["model_label", "seg", "variant", "acc", "macro_f1", "f1_neg", "f1_neu", "f1_pos", "train_s", "infer_time"]
        ].rename(
            columns={
                "model_label": "Model",
                "seg": "Seg",
                "variant": "Variant",
                "acc": "Acc (%)",
                "macro_f1": "Macro-F1 (%)",
                "f1_neg": "F1-Neg",
                "f1_neu": "F1-Neu",
                "f1_pos": "F1-Pos",
                "train_s": "Train (s)",
                "infer_time": "Inference",
            }
        )

        print("\n=== 1. BẢNG ĐỐI SÁNH CHÍNH (UIT-VSFC TEST) ===")
        print(best_view.to_markdown(index=False))
        md_sections.append("## 1. Đối sánh chính trên UIT-VSFC Test\n")
        md_sections.append(best_view.to_markdown(index=False) + "\n")
        tex_sections.append(
            dataframe_to_latex_booktabs(
                best_view.drop(columns=["Variant"]),
                caption="Comparison of TF-IDF+LR, BiLSTM, and PhoBERT on UIT-VSFC test set.",
                label="tab:main_comparison",
            )
        )

        # Toàn bộ bảng chi tiết trên tập Test chuẩn (gồm word vs syllable và class weighting)
        std_all = cls_df[cls_df["eval_split"] == "test"][
            ["model_label", "seg", "variant", "acc", "macro_f1", "f1_neg", "f1_neu", "f1_pos", "train_s", "infer_time"]
        ].sort_values(["model_label", "macro_f1"], ascending=[True, False])
        md_sections.append("## 2. Chi tiết tất cả thí nghiệm UIT-VSFC (Word vs. Syllable & Loss)\n")
        md_sections.append(std_all.to_markdown(index=False) + "\n")

        # Bảng Ablation độ bền vững
        rob_df = build_robustness_table(cls_df)
        if not rob_df.empty:
            print("\n=== 2. ABLATION ĐỘ BỀN VỮNG (TEST vs TEENCODE vs KHÔNG DẤU) ===")
            print(rob_df.to_markdown(index=False))
            md_sections.append("## 3. Ablation độ bền vững (Standard vs. Teencode vs. No-Accent)\n")
            md_sections.append(rob_df.to_markdown(index=False) + "\n")
            tex_sections.append(
                dataframe_to_latex_booktabs(
                    rob_df,
                    caption="Robustness ablation under teencode normalization and accent removal on UIT-VSFC.",
                    label="tab:robustness_ablation",
                )
            )

        fig1 = plot_model_comparison_acl(best_df, args.figures_dir / "acl_model_comparison.png")
        fig2 = plot_robustness_acl(rob_df, args.figures_dir / "acl_ablation_robustness.png")
        if fig1:
            print(f"\nĐã xuất biểu đồ đối sánh ACL: {fig1}")
        if fig2:
            print(f"Đã xuất biểu đồ ablation ACL: {fig2}")

    if not absa_df.empty:
        print("\n=== 3. KẾT QUẢ MỞ RỘNG ABSA (UIT-ViSFD) ===")
        print(absa_df.to_markdown(index=False))
        md_sections.append("## 4. Kết quả Multi-task ABSA trên UIT-ViSFD\n")
        md_sections.append(absa_df.to_markdown(index=False) + "\n")
        tex_sections.append(
            dataframe_to_latex_booktabs(
                absa_df.drop(columns=["Run"]),
                caption="PhoBERT Multi-task ABSA performance on UIT-ViSFD.",
                label="tab:absa_visfd",
            )
        )

    md_path = args.metrics_dir / "comparison_summary.md"
    tex_path = args.metrics_dir / "comparison_summary.tex"
    md_path.write_text("\n".join(md_sections), encoding="utf-8")
    tex_path.write_text("\n\n".join(tex_sections), encoding="utf-8")
    print(f"Đã lưu báo cáo Markdown: {md_path}")
    print(f"Đã lưu bảng LaTeX ACL  : {tex_path}")


if __name__ == "__main__":
    main()
