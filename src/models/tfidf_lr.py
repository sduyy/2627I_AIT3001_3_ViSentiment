"""Baseline cổ điển: TF-IDF (1,2-gram) kết hợp Logistic Regression (điều chuẩn L2)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from src.evaluation.metrics import (
    compute_classification_metrics,
    format_run_name,
    plot_confusion_matrix,
    save_metrics,
    save_predictions,
)
from src.utils.seed import set_seed
from src.utils.wandb_logger import WandbLogger


def load_config(path: str | Path) -> Dict[str, Any]:
    """Đọc cấu hình YAML cho TF-IDF + Logistic Regression."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(processed_dir: Path, split_file: str) -> pd.DataFrame:
    """Đọc file CSV đã tiền xử lý và đảm bảo không có giá trị NaN ở cột sentence."""
    df = pd.read_csv(processed_dir / split_file, keep_default_na=False)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["sentiment"] = df["sentiment"].astype(int)
    return df


def build_vectorizer(tfidf_cfg: Dict[str, Any]) -> TfidfVectorizer:
    """Khởi tạo TfidfVectorizer giữ nguyên từ ghép '_' và dấu cảm xúc '!', '?'."""
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b|[!?]+",
        ngram_range=tuple(tfidf_cfg.get("ngram_range", [1, 2])),
        min_df=int(tfidf_cfg.get("min_df", 2)),
        max_df=float(tfidf_cfg.get("max_df", 0.95)),
        max_features=tfidf_cfg.get("max_features", 30000),
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
    )


def tune_and_train(
    X_train,
    y_train,
    X_val,
    y_val,
    logreg_cfg: Dict[str, Any],
    class_weight: str | None,
    seed: int,
) -> Tuple[LogisticRegression, float, Dict[str, Any]]:
    """Duyệt lưới hệ số C và chọn mô hình tốt nhất theo Validation Macro-F1."""
    c_grid = logreg_cfg.get("C_grid", [0.5, 1.0, 2.0, 5.0])
    solver = logreg_cfg.get("solver", "lbfgs")
    max_iter = int(logreg_cfg.get("max_iter", 1000))

    best_model: LogisticRegression | None = None
    best_c = float(c_grid[0])
    best_val_metrics: Dict[str, Any] = {}
    best_macro_f1 = -1.0

    pbar = tqdm(c_grid, desc="Tuning C (TF-IDF + LR)", unit="cfg")
    for c_val in pbar:
        clf = LogisticRegression(
            C=float(c_val),
            solver=solver,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        val_pred = clf.predict(X_val)
        val_metrics = compute_classification_metrics(y_val, val_pred)

        pbar.set_postfix(C=c_val, val_macro_f1=f"{val_metrics['macro_f1']:.4f}")
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_model = clf
            best_c = float(c_val)
            best_val_metrics = val_metrics

    assert best_model is not None
    return best_model, best_c, best_val_metrics


def evaluate_and_export(
    model: LogisticRegression,
    vectorizer: TfidfVectorizer,
    df: pd.DataFrame,
    run_name: str,
    meta: Dict[str, Any],
    out_cfg: Dict[str, Any],
    logger: WandbLogger,
    plot_cm: bool = True,
) -> Dict[str, Any]:
    """Đánh giá mô hình trên một tập dữ liệu và lưu predictions/metrics/CM."""
    X_eval = vectorizer.transform(df["sentence"])
    y_true = df["sentiment"].to_numpy()
    y_pred = model.predict(X_eval)
    y_probs = model.predict_proba(X_eval)

    eval_metrics = compute_classification_metrics(y_true, y_pred)

    pred_path = save_predictions(
        ids=df["id"],
        raw_sentences=df["raw_sentence"],
        labels=y_true,
        preds=y_pred,
        probs=y_probs,
        out_path=Path(out_cfg["predictions_dir"]) / f"{run_name}_test.csv",
    )

    cm_path = None
    if plot_cm:
        cm_path = plot_confusion_matrix(
            eval_metrics["confusion_matrix"],
            out_path=Path(out_cfg["figures_dir"]) / f"cm_{run_name}.png",
            title=f"Confusion Matrix – {run_name}",
        )

    payload = {
        "model": "tfidf_lr",
        "dataset": meta["dataset"],
        "segmentation": meta["segmentation"],
        "variant": meta["variant"],
        "eval_split": meta["eval_split"],
        "seed": meta["seed"],
        "best_C": meta["best_C"],
        "class_weight": meta["class_weight"] or "none",
        "vocab_size": meta["vocab_size"],
        "accuracy": eval_metrics["accuracy"],
        "macro_f1": eval_metrics["macro_f1"],
        "f1_per_class": eval_metrics["f1_per_class"],
        "train_time_sec": round(meta["train_time_sec"], 3),
        "wandb_run_url": logger.run_url,
    }
    metric_path = save_metrics(
        payload, Path(out_cfg["metrics_dir"]) / f"{run_name}.json"
    )

    print(f"\n=== Kết quả [{run_name}] ({meta['eval_split']}) ===")
    print(f"Accuracy : {eval_metrics['accuracy']*100:.2f}%")
    print(f"Macro-F1 : {eval_metrics['macro_f1']*100:.2f}%")
    print(eval_metrics["classification_report"])
    print(f"Đã lưu predictions: {pred_path}")
    print(f"Đã lưu metrics    : {metric_path}")
    if cm_path is not None:
        print(f"Đã lưu hình CM    : {cm_path}")

    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & Evaluate TF-IDF + Logistic Regression.")
    parser.add_argument("--config", type=Path, default=Path("configs/tfidf_lr.yaml"))
    parser.add_argument("--seg", choices=["syllable", "word"], default="word")
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument(
        "--eval-variants",
        action="store_true",
        help="Đánh giá thêm trên test_teencode và test_no_accent.",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["offline", "online", "disabled"],
        default=None,
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    set_seed(seed)

    processed_dir = Path(cfg["data"]["processed_dir"])
    dataset_name = cfg["data"].get("dataset", "uit_vsfc")
    class_weight = None if args.class_weight == "none" else "balanced"
    variant = "balanced" if class_weight == "balanced" else "baseline"
    wandb_mode = args.wandb_mode or cfg.get("wandb", {}).get("mode", "offline")

    run_name = format_run_name("tfidf", dataset_name, args.seg, variant, seed=seed)
    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "model": "tfidf_lr",
            "dataset": dataset_name,
            "segmentation": args.seg,
            "class_weight": args.class_weight,
            "seed": seed,
            **cfg.get("tfidf", {}),
            **cfg.get("logreg", {}),
        },
        mode=wandb_mode,
        tags=["tfidf_lr", args.seg, variant],
    )

    print(f"Đang đọc dữ liệu {dataset_name} ({args.seg})...")
    train_df = load_split(processed_dir, f"train_{args.seg}.csv")
    val_df = load_split(processed_dir, f"val_{args.seg}.csv")
    test_df = load_split(processed_dir, f"test_{args.seg}.csv")

    t0 = time.perf_counter()
    vectorizer = build_vectorizer(cfg.get("tfidf", {}))
    X_train = vectorizer.fit_transform(train_df["sentence"])
    X_val = vectorizer.transform(val_df["sentence"])
    y_train = train_df["sentiment"].to_numpy()
    y_val = val_df["sentiment"].to_numpy()

    best_model, best_c, val_metrics = tune_and_train(
        X_train,
        y_train,
        X_val,
        y_val,
        logreg_cfg=cfg.get("logreg", {}),
        class_weight=class_weight,
        seed=seed,
    )
    train_time = time.perf_counter() - t0
    vocab_size = len(vectorizer.vocabulary_)
    print(
        f"Hoàn tất tuning trong {train_time:.2f}s | Best C={best_c} | "
        f"TF-IDF features={vocab_size:,} | Val Macro-F1={val_metrics['macro_f1']*100:.2f}%"
    )

    meta = {
        "dataset": dataset_name,
        "segmentation": args.seg,
        "variant": variant,
        "eval_split": "test",
        "seed": seed,
        "best_C": best_c,
        "class_weight": class_weight,
        "vocab_size": vocab_size,
        "train_time_sec": train_time,
    }

    test_payload = evaluate_and_export(
        best_model,
        vectorizer,
        test_df,
        run_name=run_name,
        meta=meta,
        out_cfg=cfg["outputs"],
        logger=logger,
        plot_cm=True,
    )

    wandb_summary = {
        "best_C": best_c,
        "vocab_size": vocab_size,
        "val/accuracy": val_metrics["accuracy"],
        "val/macro_f1": val_metrics["macro_f1"],
        "test/accuracy": test_payload["accuracy"],
        "test/macro_f1": test_payload["macro_f1"],
        "test/f1_negative": test_payload["f1_per_class"]["negative"],
        "test/f1_neutral": test_payload["f1_per_class"]["neutral"],
        "test/f1_positive": test_payload["f1_per_class"]["positive"],
        "train_time_sec": train_time,
    }

    if args.eval_variants:
        for eval_split, var_suffix in [
            ("test_teencode", "teencode"),
            ("test_no_accent", "no_accent"),
        ]:
            var_df = load_split(processed_dir, f"{eval_split}_{args.seg}.csv")
            var_run_name = format_run_name(
                "tfidf", dataset_name, args.seg, f"{variant}_{var_suffix}", seed=seed
            )
            var_meta = {**meta, "variant": f"{variant}_{var_suffix}", "eval_split": eval_split}
            var_payload = evaluate_and_export(
                best_model,
                vectorizer,
                var_df,
                run_name=var_run_name,
                meta=var_meta,
                out_cfg=cfg["outputs"],
                logger=logger,
                plot_cm=False,
            )
            wandb_summary[f"{eval_split}/accuracy"] = var_payload["accuracy"]
            wandb_summary[f"{eval_split}/macro_f1"] = var_payload["macro_f1"]

    logger.log(wandb_summary)
    logger.log_summary(wandb_summary)
    logger.finish()


if __name__ == "__main__":
    main()
