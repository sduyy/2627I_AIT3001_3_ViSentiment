import argparse
import json
from pathlib import Path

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


def _normalize_model_key(raw_model, stem):
    key = (raw_model or "").strip().lower()
    if key in ("tfidf", "tfidf_lr") or stem.startswith(("tfidf_", "tfidf_lr_")):
        return "tfidf_lr"
    if key == "bilstm" or stem.startswith("bilstm_"):
        return "bilstm"
    if key == "phobert" or stem.startswith("phobert_"):
        return "phobert"
    return key


def load_all_metrics(metrics_dir):
    cls_rows, absa_rows = [], []

    for p in sorted(Path(metrics_dir).glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        infer_sec = data.get("inference_time_sec")
        ms = data.get("ms_per_sample")

        if data.get("task") == "absa":
            absa_rows.append(
                {
                    "Run": p.stem,
                    "Seg": data.get("segmentation", ""),
                    "AD Micro-F1 (%)": round(float(data.get("aspect_micro_f1", 0.0)) * 100, 2),
                    "AD Macro-F1 (%)": round(float(data.get("aspect_macro_f1", 0.0)) * 100, 2),
                    "Joint Micro-F1 (%)": round(float(data.get("joint_micro_f1", 0.0)) * 100, 2),
                    "Joint Macro-F1 (%)": round(float(data.get("joint_macro_f1", 0.0)) * 100, 2),
                    "Sent Oracle F1 (%)": round(float(data.get("sentiment_oracle_macro_f1", 0.0)) * 100, 2),
                    "Train (s)": round(float(data.get("train_time_sec", 0.0)), 1),
                    "Infer (s)": f"{infer_sec:.2f} ({ms:.2f}ms)" if infer_sec is not None else "N/A",
                }
            )
            continue

        f1_cls = data.get("f1_per_class", {})
        if infer_sec is not None and ms is not None:
            infer_str = f"{float(infer_sec):.2f}s ({float(ms):.2f}ms)"
        elif infer_sec is not None:
            infer_str = f"{float(infer_sec):.2f}s"
        else:
            infer_str = "N/A"

        mkey = _normalize_model_key(str(data.get("model", "")), p.stem)
        cls_rows.append(
            {
                "run_name": p.stem,
                "model": mkey,
                "model_label": MODEL_DISPLAY.get(mkey, mkey),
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


def select_best_per_model(cls_df):
    if cls_df.empty:
        return pd.DataFrame()
    std = cls_df[cls_df["eval_split"] == "test"]
    if std.empty:
        return pd.DataFrame()

    rows = []
    for key in ("tfidf_lr", "bilstm", "phobert"):
        sub = std[std["model"] == key]
        if not sub.empty:
            rows.append(sub.sort_values("macro_f1", ascending=False).iloc[0])
    return pd.DataFrame(rows)


def build_robustness_table(cls_df):
    if cls_df.empty:
        return pd.DataFrame()

    def _strip_suffix(var):
        var = str(var)
        for suf in ("_teencode", "_no_accent"):
            if var.endswith(suf):
                return var[: -len(suf)]
        return var

    df = cls_df.copy()
    df["base_variant"] = df["variant"].map(_strip_suffix)

    rows = []
    for (mkey, seg, base_var), g in df.groupby(["model", "seg", "base_variant"], sort=False):
        splits = set(g["eval_split"])
        if "test" not in splits or len(splits) < 2:
            continue
        std_f1 = g[g["eval_split"] == "test"].iloc[0]["macro_f1"]
        tc = g[g["eval_split"] == "test_teencode"]
        na = g[g["eval_split"] == "test_no_accent"]
        tc_f1 = tc.iloc[0]["macro_f1"] if not tc.empty else None
        na_f1 = na.iloc[0]["macro_f1"] if not na.empty else None

        rows.append(
            {
                "Model": MODEL_DISPLAY.get(mkey, mkey),
                "Seg": seg,
                "Variant": base_var,
                "Test F1 (%)": std_f1,
                "Teencode F1 (%)": tc_f1 if tc_f1 is not None else "N/A",
                "No-Accent F1 (%)": na_f1 if na_f1 is not None else "N/A",
                "Drop No-Accent": round(na_f1 - std_f1, 2) if na_f1 is not None else "N/A",
            }
        )
    return pd.DataFrame(rows)


def plot_model_comparison_acl(best_df, out_path):
    if best_df.empty:
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [f"{r['model_label']}\n({r['seg']})" for _, r in best_df.iterrows()]
    x = np.arange(len(labels))
    w = 0.25

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    b1 = ax.bar(x - w, best_df["acc"].tolist(), w, label="Accuracy", color="#386cb0", edgecolor="white", linewidth=0.7)
    b2 = ax.bar(x, best_df["macro_f1"].tolist(), w, label="Macro-F1 (Primary)", color="#1b9e77", edgecolor="white", linewidth=0.7)
    b3 = ax.bar(x + w, best_df["f1_neu"].tolist(), w, label="Neutral F1", color="#7570b3", edgecolor="white", linewidth=0.7)

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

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


def plot_robustness_acl(rob_df, out_path):
    if rob_df.empty:
        return None
    valid = rob_df[rob_df["No-Accent F1 (%)"] != "N/A"].copy()
    if valid.empty:
        return None

    best = valid.sort_values("Test F1 (%)", ascending=False).groupby("Model", sort=False).first().reset_index()
    order = ["TF-IDF + LR", "BiLSTM", "PhoBERT-v2"]
    best["ord"] = best["Model"].apply(lambda m: order.index(m) if m in order else 99)
    best = best.sort_values("ord")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [f"{r['Model']}\n({r['Seg']})" for _, r in best.iterrows()]
    x = np.arange(len(labels))
    w = 0.25

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.6, 4.3))

    b1 = ax.bar(x - w, best["Test F1 (%)"].astype(float).tolist(), w, label="Standard Test", color="#1b9e77", edgecolor="white", linewidth=0.7)
    b2 = ax.bar(x, best["Teencode F1 (%)"].astype(float).tolist(), w, label="Teencode Norm.", color="#386cb0", edgecolor="white", linewidth=0.7)
    b3 = ax.bar(x + w, best["No-Accent F1 (%)"].astype(float).tolist(), w, label="No-Accent Test", color="#d95f02", edgecolor="white", linewidth=0.7)

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8)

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


def dataframe_to_latex_booktabs(df, caption, label):
    cols = list(df.columns)
    col_fmt = "l" + "c" * (len(cols) - 1)
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_")
    header = " & ".join(esc(c) for c in cols) + r" \\"
    body = [" & ".join(esc(row[c]) for c in cols) + r" \\" for _, row in df.iterrows()]

    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            rf"\begin{{tabular}}{{{col_fmt}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\end{table}",
        ]
    )


def parse_args():
    p = argparse.ArgumentParser(description="Build model comparison tables and plots.")
    p.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    p.add_argument("--figures-dir", type=Path, default=Path("outputs/figures"))
    return p.parse_args()


def main():
    args = parse_args()
    cls_df, absa_df = load_all_metrics(args.metrics_dir)

    md_parts = ["# ViSentiment Model Comparison\n"]
    tex_parts = []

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

        print("\nUIT-VSFC test:")
        print(best_view.to_markdown(index=False))
        md_parts.extend(["## UIT-VSFC Test (Best per Model)\n", best_view.to_markdown(index=False) + "\n"])
        tex_parts.append(
            dataframe_to_latex_booktabs(
                best_view.drop(columns=["Variant"]),
                caption="Comparison of TF-IDF+LR, BiLSTM, and PhoBERT on UIT-VSFC test set.",
                label="tab:main_comparison",
            )
        )

        std_all = cls_df[cls_df["eval_split"] == "test"][
            ["model_label", "seg", "variant", "acc", "macro_f1", "f1_neg", "f1_neu", "f1_pos", "train_s", "infer_time"]
        ].sort_values(["model_label", "macro_f1"], ascending=[True, False])
        md_parts.extend(["## UIT-VSFC All Runs (Test Split)\n", std_all.to_markdown(index=False) + "\n"])

        rob_df = build_robustness_table(cls_df)
        if not rob_df.empty:
            print("\nRobustness (test vs teencode vs no-accent):")
            print(rob_df.to_markdown(index=False))
            md_parts.extend(["## UIT-VSFC Robustness (Standard vs. Teencode vs. No-Accent)\n", rob_df.to_markdown(index=False) + "\n"])
            tex_parts.append(
                dataframe_to_latex_booktabs(
                    rob_df,
                    caption="Robustness ablation under teencode normalization and accent removal on UIT-VSFC.",
                    label="tab:robustness_ablation",
                )
            )

        fig1 = plot_model_comparison_acl(best_df, args.figures_dir / "acl_model_comparison.png")
        fig2 = plot_robustness_acl(rob_df, args.figures_dir / "acl_ablation_robustness.png")
        if fig1:
            print("saved:", fig1)
        if fig2:
            print("saved:", fig2)

    if not absa_df.empty:
        print("\nUIT-ViSFD ABSA:")
        print(absa_df.to_markdown(index=False))
        md_parts.extend(["## UIT-ViSFD Multi-task ABSA\n", absa_df.to_markdown(index=False) + "\n"])
        tex_parts.append(
            dataframe_to_latex_booktabs(
                absa_df.drop(columns=["Run"]),
                caption="PhoBERT Multi-task ABSA performance on UIT-ViSFD.",
                label="tab:absa_visfd",
            )
        )

    md_path = args.metrics_dir / "comparison_summary.md"
    tex_path = args.metrics_dir / "comparison_summary.tex"
    md_path.write_text("\n".join(md_parts), encoding="utf-8")
    tex_path.write_text("\n\n".join(tex_parts), encoding="utf-8")
    print("saved:", md_path, tex_path)


if __name__ == "__main__":
    main()
