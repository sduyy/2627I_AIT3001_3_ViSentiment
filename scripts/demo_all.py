"""Demo tương tác cho toàn bộ mô hình ViSentiment (TF-IDF + LR, BiLSTM, PhoBERT-v2, Multi-task ABSA).

Cách dùng:
    # Chạy chế độ nhập từng câu trực tiếp (nạp đủ tất cả 17 cấu hình của nhóm):
    .\\.venv\\Scripts\\python.exe scripts/demo_all.py

    # Hoặc chỉ nạp 4 mô hình đại diện tốt nhất để khởi động cực nhanh:
    .\\.venv\\Scripts\\python.exe scripts/demo_all.py --fast

    # Hoặc chạy thử 1 câu trực tiếp từ dòng lệnh:
    .\\.venv\\Scripts\\python.exe scripts/demo_all.py --sentence "thầy giảng hay nhưng bài hơi khó hiểu"
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Tắt log thừa của transformers/HF và ưu tiên cache cục bộ tránh nghẽn 429 khi demo
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, logging as hf_logging

from src.models.bilstm.model import BiLSTMClassifier
from src.models.bilstm.vocab import Vocabulary
from src.models.phobert.dataset import format_visfd_prediction
from src.models.phobert.model import (
    PhoBERTMultiTaskABSA,
    PhoBERTSentimentClassifier,
    get_device,
)
from src.models.tfidf_lr import build_vectorizer, load_config as load_yaml
from src.preprocessing.teencode import load_teencode_dict, normalize_teencode
from src.preprocessing.text_cleaner import clean_text, collapse_whitespace
from src.preprocessing.word_segmenter import VnCoreNLPSegmenter

hf_logging.set_verbosity_error()

LABEL_NAMES = ["Negative", "Neutral", "Positive"]


def _fit_tfidf_models(fast: bool) -> List[Dict[str, Any]]:
    """Huấn luyện nhanh các mô hình TF-IDF + LR với best_C đã kiểm chứng trên Val."""
    cfg = load_yaml(ROOT / "configs" / "tfidf_lr.yaml")
    proc_dir = ROOT / cfg["data"]["processed_dir"]
    tfidf_cfg = cfg["tfidf"]
    seed = int(cfg.get("seed", 42))

    # C tối ưu thu được từ tune_and_train theo Val Macro-F1
    specs = [
        ("TF-IDF (syl, balanced)", "syllable", "balanced", 2.0),
    ]
    if not fast:
        specs = [
            ("TF-IDF (syl, baseline)", "syllable", None, 10.0),
            ("TF-IDF (word, baseline)", "word", None, 10.0),
            ("TF-IDF (syl, balanced)", "syllable", "balanced", 2.0),
            ("TF-IDF (word, balanced)", "word", "balanced", 10.0),
        ]

    train_cache: Dict[str, pd.DataFrame] = {}
    models: List[Dict[str, Any]] = []
    for display_name, seg, cw, c_val in specs:
        if seg not in train_cache:
            df = pd.read_csv(proc_dir / f"train_{seg}.csv", keep_default_na=False)
            df["sentence"] = df["sentence"].astype(str)
            df["sentiment"] = df["sentiment"].astype(int)
            train_cache[seg] = df

        df = train_cache[seg]
        vec = build_vectorizer(tfidf_cfg)
        X_tr = vec.fit_transform(df["sentence"])
        y_tr = df["sentiment"].to_numpy()
        clf = LogisticRegression(
            C=c_val, solver="lbfgs", max_iter=1000, class_weight=cw, random_state=seed
        )
        clf.fit(X_tr, y_tr)
        models.append({"name": display_name, "seg": seg, "vec": vec, "clf": clf})
    return models


def _load_bilstm_models(device: torch.device, fast: bool) -> List[Dict[str, Any]]:
    """Nạp các checkpoint BiLSTM đã huấn luyện từ outputs/checkpoints/."""
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    bilstm_cfg = load_yaml(ROOT / "configs" / "bilstm.yaml")
    max_len = int(bilstm_cfg["data"].get("max_len", 64))

    specs = [
        ("BiLSTM (syl, phow2v) *", "syllable", "bilstm_syllable_phow2v.pt"),
    ]
    if not fast:
        specs = [
            ("BiLSTM (syl, random)", "syllable", "bilstm_syllable_random.pt"),
            ("BiLSTM (word, random)", "word", "bilstm_word_random.pt"),
            ("BiLSTM (syl, phow2v) *", "syllable", "bilstm_syllable_phow2v.pt"),
            ("BiLSTM (word, phow2v)", "word", "bilstm_word_phow2v.pt"),
            ("BiLSTM (word, freeze)", "word", "bilstm_word_phow2v_freeze.pt"),
            ("BiLSTM (syl, weighted)", "syllable", "bilstm_syllable_phow2v_weighted.pt"),
            ("BiLSTM (word, weighted)", "word", "bilstm_word_phow2v_weighted.pt"),
        ]

    loaded: List[Dict[str, Any]] = []
    for display_name, seg, fname in specs:
        path = ckpt_dir / fname
        if not path.exists():
            print(f"[Cảnh báo] Không tìm thấy checkpoint BiLSTM: {path.name}")
            continue
        ckpt = torch.load(path, map_location=device, weights_only=True)
        vocab = Vocabulary(ckpt["vocab"])
        model = BiLSTMClassifier(
            vocab_size=len(vocab),
            embed_dim=int(bilstm_cfg["embeddings"].get("embed_dim", 300)),
            hidden_dim=int(bilstm_cfg["model"].get("hidden_dim", 128)),
            num_layers=int(bilstm_cfg["model"].get("num_layers", 2)),
            num_classes=3,
            dropout=float(bilstm_cfg["model"].get("dropout", 0.3)),
            pooling=str(bilstm_cfg["model"].get("pooling", "last")),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        loaded.append(
            {
                "name": display_name,
                "seg": seg,
                "vocab": vocab,
                "max_len": max_len,
                "model": model,
            }
        )
    return loaded


def _load_phobert_vsfc_models(device: torch.device, fast: bool) -> List[Dict[str, Any]]:
    """Nạp các checkpoint PhoBERT-v2 phân loại cảm xúc UIT-VSFC."""
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    specs = [
        ("PhoBERT (word, focal) *", "phobert_uit_vsfc_word_focal_sqrt_s42.pt"),
    ]
    if not fast:
        specs = [
            ("PhoBERT (syl, ce)", "phobert_uit_vsfc_syllable_ce_s42.pt"),
            ("PhoBERT (word, ce)", "phobert_uit_vsfc_word_ce_s42.pt"),
            ("PhoBERT (word, weighted)", "phobert_uit_vsfc_word_weighted_ce_sqrt_s42.pt"),
            ("PhoBERT (word, focal) *", "phobert_uit_vsfc_word_focal_sqrt_s42.pt"),
        ]

    loaded: List[Dict[str, Any]] = []
    for display_name, fname in specs:
        path = ckpt_dir / fname
        if not path.exists():
            print(f"[Cảnh báo] Không tìm thấy checkpoint PhoBERT: {path.name}")
            continue
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = PhoBERTSentimentClassifier(
            pretrained_name=ckpt.get("pretrained_name", "vinai/phobert-base-v2"),
            num_classes=3,
            dropout=float(ckpt.get("dropout", 0.2)),
            pooling=str(ckpt.get("pooling", "cls")),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        loaded.append(
            {
                "name": display_name,
                "seg": str(ckpt.get("segmentation", "word")),
                "max_len": int(ckpt.get("max_len", 128)),
                "model": model,
            }
        )
    return loaded


def _load_absa_models(device: torch.device, fast: bool) -> List[Dict[str, Any]]:
    """Nạp các checkpoint PhoBERT Multi-task ABSA trên UIT-ViSFD."""
    ckpt_dir = ROOT / "outputs" / "checkpoints"
    specs = [
        ("ABSA (word) *", "absa_phobert_uit_visfd_word_s42.pt"),
    ]
    if not fast:
        specs = [
            ("ABSA (word) *", "absa_phobert_uit_visfd_word_s42.pt"),
            ("ABSA (teencode_word)", "absa_phobert_uit_visfd_teencode_word_s42.pt"),
        ]

    loaded: List[Dict[str, Any]] = []
    for display_name, fname in specs:
        path = ckpt_dir / fname
        if not path.exists():
            print(f"[Cảnh báo] Không tìm thấy checkpoint ABSA: {path.name}")
            continue
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = PhoBERTMultiTaskABSA(
            pretrained_name=ckpt.get("pretrained_name", "vinai/phobert-base-v2"),
            dropout=float(ckpt.get("dropout", 0.2)),
            pooling=str(ckpt.get("pooling", "cls")),
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        loaded.append(
            {
                "name": display_name,
                "seg": str(ckpt.get("segmentation", "word")),
                "max_len": int(ckpt.get("max_len", 192)),
                "threshold": float(ckpt.get("threshold", 0.5)),
                "model": model,
            }
        )
    return loaded


def preprocess_sentence(
    raw_text: str,
    segmenter: VnCoreNLPSegmenter,
    teencode_dict: Dict[str, str],
) -> Dict[str, str]:
    """Chuẩn hóa câu nhập vào thành đủ 3 dạng: syllable, word, teencode_word."""
    syllable = collapse_whitespace(clean_text(raw_text, lowercase=True, normalize_tones=True))
    prep_word = clean_text(raw_text, lowercase=False, normalize_tones=True)
    prep_tc = normalize_teencode(prep_word, teencode_dict=teencode_dict)

    seg_word, seg_tc = segmenter.segment_texts([prep_word, prep_tc])
    return {
        "syllable": syllable,
        "word": collapse_whitespace(seg_word.lower()),
        "teencode_word": collapse_whitespace(seg_tc.lower()),
    }


@torch.no_grad()
def predict_all(
    raw_text: str,
    variants: Dict[str, str],
    tfidf_models: List[Dict[str, Any]],
    bilstm_models: List[Dict[str, Any]],
    phobert_models: List[Dict[str, Any]],
    absa_models: List[Dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
) -> None:
    """Chạy suy luận trên toàn bộ mô hình và in kết quả dễ đọc."""
    print("\n" + "=" * 78)
    print(f"Câu gốc         : {raw_text}")
    print(f"Syllable        : {variants['syllable']}")
    print(f"Word (VnCoreNLP): {variants['word']}")
    if variants["teencode_word"] != variants["word"]:
        print(f"Teencode + Word : {variants['teencode_word']}")
    print("-" * 78)

    # 1. TF-IDF + Logistic Regression
    for m in tfidf_models:
        text_in = variants[m["seg"]]
        X = m["vec"].transform([text_in])
        probs = m["clf"].predict_proba(X)[0]
        pred = int(probs.argmax())
        print(
            f"  {m['name']:26s} -> {LABEL_NAMES[pred]:8s} | "
            f"Neg={probs[0]*100:5.1f}%  Neu={probs[1]*100:5.1f}%  Pos={probs[2]*100:5.1f}%"
        )

    # 2. BiLSTM
    for m in bilstm_models:
        text_in = variants[m["seg"]]
        ids = m["vocab"].encode(text_in, max_len=m["max_len"])
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        lengths = torch.tensor([max(1, len(ids))], dtype=torch.long)
        logits = m["model"](input_ids, lengths)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        pred = int(probs.argmax())
        print(
            f"  {m['name']:26s} -> {LABEL_NAMES[pred]:8s} | "
            f"Neg={probs[0]*100:5.1f}%  Neu={probs[1]*100:5.1f}%  Pos={probs[2]*100:5.1f}%"
        )

    # 3. PhoBERT-v2 (UIT-VSFC)
    for m in phobert_models:
        text_in = variants[m["seg"]]
        enc = tokenizer(
            text_in,
            truncation=True,
            max_length=m["max_len"],
            padding="max_length",
            return_tensors="pt",
        )
        logits = m["model"](
            enc["input_ids"].to(device), enc["attention_mask"].to(device)
        )
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        pred = int(probs.argmax())
        print(
            f"  {m['name']:26s} -> {LABEL_NAMES[pred]:8s} | "
            f"Neg={probs[0]*100:5.1f}%  Neu={probs[1]*100:5.1f}%  Pos={probs[2]*100:5.1f}%"
        )

    # 4. Multi-task ABSA (UIT-ViSFD)
    if absa_models:
        print("-" * 78)
    for m in absa_models:
        text_in = variants[m["seg"]]
        enc = tokenizer(
            text_in,
            truncation=True,
            max_length=m["max_len"],
            padding="max_length",
            return_tensors="pt",
        )
        asp_logits, sent_logits = m["model"](
            enc["input_ids"].to(device), enc["attention_mask"].to(device)
        )
        asp_probs = torch.sigmoid(asp_logits[0]).cpu().numpy()
        asp_bin = (asp_probs >= m["threshold"]).astype(int)
        sent_ids = sent_logits[0].argmax(dim=-1).cpu().numpy()
        tag_str = format_visfd_prediction(asp_bin, sent_ids) or "(Không phát hiện khía cạnh)"
        print(f"  {m['name']:26s} -> {tag_str}")
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo tương tác toàn bộ mô hình ViSentiment.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Chỉ nạp 4 mô hình tốt nhất đại diện cho từng thế hệ.",
    )
    parser.add_argument(
        "--sentence",
        type=str,
        default=None,
        help="Chạy thử 1 câu trực tiếp rồi thoát (không vào vòng lặp nhập).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Đang khởi tạo toàn bộ hệ thống demo trên thiết bị: {device}")

    teencode_dict = load_teencode_dict(ROOT / "resources" / "teencode_dict.json")
    segmenter = VnCoreNLPSegmenter(save_dir=ROOT / "data" / "vncorenlp", auto_download=False)

    print("1/4 Đang huấn luyện nhanh TF-IDF + Logistic Regression...")
    tfidf_models = _fit_tfidf_models(fast=args.fast)

    print("2/4 Đang nạp các checkpoint BiLSTM...")
    bilstm_models = _load_bilstm_models(device=device, fast=args.fast)

    print("3/4 Đang nạp tokenizer & các checkpoint PhoBERT-v2 (UIT-VSFC)...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2", local_files_only=True)
    except Exception:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        tokenizer = AutoTokenizer.from_pretrained("vinai/phobert-base-v2")
    phobert_models = _load_phobert_vsfc_models(device=device, fast=args.fast)

    print("4/4 Đang nạp các checkpoint Multi-task ABSA (UIT-ViSFD)...")
    absa_models = _load_absa_models(device=device, fast=args.fast)

    total = len(tfidf_models) + len(bilstm_models) + len(phobert_models) + len(absa_models)
    print(f"\nSẵn sàng! Đã nạp {total} mô hình (* là cấu hình tốt nhất của mỗi thế hệ).")

    if args.sentence:
        variants = preprocess_sentence(args.sentence, segmenter, teencode_dict)
        predict_all(
            args.sentence,
            variants,
            tfidf_models,
            bilstm_models,
            phobert_models,
            absa_models,
            tokenizer,
            device,
        )
        return

    print("\n=== DEMO PHÂN TÍCH CẢM XÚC TIẾNG VIỆT ===")
    print("Gõ 1 câu bất kỳ rồi nhấn Enter (gõ 'q' hoặc 'exit' để thoát):")
    while True:
        try:
            raw = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nĐã thoát demo.")
            break
        if not raw:
            continue
        if raw.lower() in ("q", "quit", "exit"):
            print("Đã thoát demo.")
            break
        variants = preprocess_sentence(raw, segmenter, teencode_dict)
        predict_all(
            raw,
            variants,
            tfidf_models,
            bilstm_models,
            phobert_models,
            absa_models,
            tokenizer,
            device,
        )


if __name__ == "__main__":
    main()
