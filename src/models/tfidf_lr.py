import argparse
import time
from pathlib import Path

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


def load_split(proc_dir, fname):
    df = pd.read_csv(proc_dir / fname, keep_default_na=False)
    df["sentence"] = df["sentence"].astype(str)
    df["raw_sentence"] = df["raw_sentence"].astype(str)
    df["sentiment"] = df["sentiment"].astype(int)
    return df


def build_vectorizer(cfg):
    return TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b|[!?]+",
        ngram_range=tuple(cfg.get("ngram_range", [1, 2])),
        min_df=int(cfg.get("min_df", 2)),
        max_df=float(cfg.get("max_df", 0.95)),
        max_features=cfg.get("max_features", 30000),
        sublinear_tf=bool(cfg.get("sublinear_tf", True)),
    )


def tune_and_train(X_train, y_train, X_val, y_val, cfg, class_weight, seed):
    c_grid = cfg.get("C_grid", [0.5, 1.0, 2.0, 5.0])
    solver = cfg.get("solver", "lbfgs")
    max_iter = int(cfg.get("max_iter", 1000))

    best_clf, best_c, best_metrics = None, float(c_grid[0]), {}
    best_f1 = -1.0

    pbar = tqdm(c_grid, desc="Tuning C", unit="cfg")
    for c in pbar:
        clf = LogisticRegression(
            C=float(c),
            solver=solver,
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        m = compute_classification_metrics(y_val, clf.predict(X_val))
        pbar.set_postfix(C=c, val_f1=f"{m['macro_f1']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_clf, best_c, best_metrics = clf, float(c), m

    assert best_clf is not None
    return best_clf, best_c, best_metrics


def evaluate_and_export(model, vec, df, run_name, meta, out_cfg, logger, plot_cm=True):
    X = vec.transform(df["sentence"])
    y_true = df["sentiment"].to_numpy()
    y_pred = model.predict(X)
    probs = model.predict_proba(X)

    m = compute_classification_metrics(y_true, y_pred)

    pred_path = save_predictions(
        ids=df["id"],
        raw_sentences=df["raw_sentence"],
        labels=y_true,
        preds=y_pred,
        probs=probs,
        out_path=Path(out_cfg["predictions_dir"]) / f"{run_name}_test.csv",
    )

    cm_path = None
    if plot_cm:
        cm_path = plot_confusion_matrix(
            m["confusion_matrix"],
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
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "f1_per_class": m["f1_per_class"],
        "train_time_sec": round(meta["train_time_sec"], 3),
        "wandb_run_url": logger.run_url,
    }
    metric_path = save_metrics(payload, Path(out_cfg["metrics_dir"]) / f"{run_name}.json")

    print(f"\n{run_name} ({meta['eval_split']}) | acc {m['accuracy']*100:.2f} | f1 {m['macro_f1']*100:.2f}")
    print(m["classification_report"])
    print("saved:", pred_path, metric_path)
    if cm_path is not None:
        print("saved:", cm_path)
    return payload


def parse_args():
    p = argparse.ArgumentParser(description="Train & evaluate TF-IDF + Logistic Regression.")
    p.add_argument("--config", type=Path, default=Path("configs/tfidf_lr.yaml"))
    p.add_argument("--seg", choices=["syllable", "word"], default="word")
    p.add_argument("--class-weight", choices=["none", "balanced"], default="none")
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

    proc_dir = Path(cfg["data"]["processed_dir"])
    dataset = cfg["data"].get("dataset", "uit_vsfc")
    class_weight = None if args.class_weight == "none" else "balanced"
    variant = "balanced" if class_weight == "balanced" else "baseline"
    wandb_mode = args.wandb_mode or cfg.get("wandb", {}).get("mode", "offline")

    run_name = format_run_name("tfidf", dataset, args.seg, variant, seed=seed)
    logger = WandbLogger(
        project=cfg.get("project", "visentiment"),
        run_name=run_name,
        config={
            "model": "tfidf_lr",
            "dataset": dataset,
            "segmentation": args.seg,
            "class_weight": args.class_weight,
            "seed": seed,
            **cfg.get("tfidf", {}),
            **cfg.get("logreg", {}),
        },
        mode=wandb_mode,
        tags=["tfidf_lr", args.seg, variant],
    )

    train_df = load_split(proc_dir, f"train_{args.seg}.csv")
    val_df = load_split(proc_dir, f"val_{args.seg}.csv")
    test_df = load_split(proc_dir, f"test_{args.seg}.csv")

    t0 = time.perf_counter()
    vec = build_vectorizer(cfg.get("tfidf", {}))
    X_train = vec.fit_transform(train_df["sentence"])
    X_val = vec.transform(val_df["sentence"])
    y_train = train_df["sentiment"].to_numpy()
    y_val = val_df["sentiment"].to_numpy()

    model, best_c, val_m = tune_and_train(
        X_train, y_train, X_val, y_val, cfg.get("logreg", {}), class_weight, seed
    )
    train_time = time.perf_counter() - t0
    vocab_size = len(vec.vocabulary_)
    print(f"best C={best_c} | vocab={vocab_size:,} | val_f1={val_m['macro_f1']*100:.2f} ({train_time:.1f}s)")

    meta = {
        "dataset": dataset,
        "segmentation": args.seg,
        "variant": variant,
        "eval_split": "test",
        "seed": seed,
        "best_C": best_c,
        "class_weight": class_weight,
        "vocab_size": vocab_size,
        "train_time_sec": train_time,
    }

    res = evaluate_and_export(model, vec, test_df, run_name, meta, cfg["outputs"], logger, plot_cm=True)
    summary = {
        "best_C": best_c,
        "vocab_size": vocab_size,
        "val/accuracy": val_m["accuracy"],
        "val/macro_f1": val_m["macro_f1"],
        "test/accuracy": res["accuracy"],
        "test/macro_f1": res["macro_f1"],
        "test/f1_negative": res["f1_per_class"]["negative"],
        "test/f1_neutral": res["f1_per_class"]["neutral"],
        "test/f1_positive": res["f1_per_class"]["positive"],
        "train_time_sec": train_time,
    }

    if args.eval_variants:
        for split, suffix in [("test_teencode", "teencode"), ("test_no_accent", "no_accent")]:
            var_df = load_split(proc_dir, f"{split}_{args.seg}.csv")
            var_run = format_run_name("tfidf", dataset, args.seg, f"{variant}_{suffix}", seed=seed)
            var_meta = {**meta, "variant": f"{variant}_{suffix}", "eval_split": split}
            var_res = evaluate_and_export(model, vec, var_df, var_run, var_meta, cfg["outputs"], logger, plot_cm=False)
            summary[f"{split}/accuracy"] = var_res["accuracy"]
            summary[f"{split}/macro_f1"] = var_res["macro_f1"]

    logger.log(summary)
    logger.log_summary(summary)
    logger.finish()


if __name__ == "__main__":
    main()
