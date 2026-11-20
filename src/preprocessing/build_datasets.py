"""Sinh toàn bộ bộ dữ liệu sạch (syllable, word, teencode, no_accent) vào data/processed/."""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.preprocessing.accent_remover import remove_accents
from src.preprocessing.teencode import load_teencode_dict, normalize_teencode
from src.preprocessing.text_cleaner import clean_text, collapse_whitespace
from src.preprocessing.word_segmenter import VnCoreNLPSegmenter

_SPLIT_NAME_MAP = {
    "train": "train",
    "validation": "val",
    "dev": "val",
    "test": "test",
}


def _preprocess_syllable(
    texts: List[str],
    teencode_dict: Dict[str, str] | None = None,
    apply_teencode: bool = False,
    strip_accents: bool = False,
) -> List[str]:
    """Tiền xử lý văn bản ở mức âm tiết (giữ nguyên các tiếng cách bởi khoảng trắng)."""
    results = []
    for raw in texts:
        cleaned = clean_text(raw, lowercase=True, normalize_tones=True)
        if apply_teencode and teencode_dict is not None:
            cleaned = normalize_teencode(cleaned, teencode_dict=teencode_dict)
        if strip_accents:
            cleaned = remove_accents(cleaned)
        results.append(collapse_whitespace(cleaned))
    return results


def _preprocess_word(
    texts: List[str],
    segmenter: VnCoreNLPSegmenter,
    teencode_dict: Dict[str, str] | None = None,
    apply_teencode: bool = False,
    strip_accents: bool = False,
) -> List[str]:
    """Tiền xử lý ở mức từ: làm sạch -> (teencode/bỏ dấu) -> VnCoreNLP -> lowercase."""
    prepared = []
    for raw in texts:
        # Giữ chữ hoa/thường trước khi đưa vào VnCoreNLP để giữ ngữ cảnh tách từ
        cleaned = clean_text(raw, lowercase=False, normalize_tones=True)
        if apply_teencode and teencode_dict is not None:
            cleaned = normalize_teencode(cleaned, teencode_dict=teencode_dict)
        if strip_accents:
            cleaned = remove_accents(cleaned)
        prepared.append(cleaned)

    segmented = segmenter.segment_texts(prepared)
    return [collapse_whitespace(s.lower()) for s in segmented]


def _save_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")


def _build_vsfc_df(
    raw_df: pd.DataFrame,
    sentences: List[str],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": range(len(raw_df)),
            "sentence": sentences,
            "raw_sentence": raw_df["sentence"].fillna("").astype(str).tolist(),
            "sentiment": raw_df["sentiment"].astype(int).tolist(),
        }
    )


def _has_vietnamese_accent(text: str) -> bool:
    if "đ" in text or "Đ" in text:
        return True
    decomposed = unicodedata.normalize("NFD", text)
    return any(unicodedata.category(ch) == "Mn" for ch in decomposed)


def process_uit_vsfc(
    raw_dir: Path,
    out_dir: Path,
    segmenter: VnCoreNLPSegmenter,
    teencode_dict: Dict[str, str],
) -> None:
    """Xử lý bộ dữ liệu chính UIT-VSFC (cơ bản + biến thể teencode và không dấu)."""
    vsfc_raw = raw_dir / "uit_vsfc"
    vsfc_out = out_dir / "uit_vsfc"
    print("\n[1/3] Đang tiền xử lý UIT-VSFC...")

    raw_splits: Dict[str, pd.DataFrame] = {}
    for src_name, dst_name in [("train", "train"), ("validation", "val"), ("test", "test")]:
        df = pd.read_csv(vsfc_raw / f"{src_name}.csv")
        raw_splits[dst_name] = df
        raw_texts = df["sentence"].fillna("").astype(str).tolist()

        syl_texts = _preprocess_syllable(raw_texts)
        word_texts = _preprocess_word(raw_texts, segmenter=segmenter)

        _save_csv(_build_vsfc_df(df, syl_texts), vsfc_out / f"{dst_name}_syllable.csv")
        _save_csv(_build_vsfc_df(df, word_texts), vsfc_out / f"{dst_name}_word.csv")

        if dst_name == "test":
            tc_syl = _preprocess_syllable(
                raw_texts, teencode_dict=teencode_dict, apply_teencode=True
            )
            tc_word = _preprocess_word(
                raw_texts,
                segmenter=segmenter,
                teencode_dict=teencode_dict,
                apply_teencode=True,
            )
            na_syl = _preprocess_syllable(raw_texts, strip_accents=True)
            na_word = _preprocess_word(
                raw_texts, segmenter=segmenter, strip_accents=True
            )

            _save_csv(_build_vsfc_df(df, tc_syl), vsfc_out / "test_teencode_syllable.csv")
            _save_csv(_build_vsfc_df(df, tc_word), vsfc_out / "test_teencode_word.csv")
            _save_csv(_build_vsfc_df(df, na_syl), vsfc_out / "test_no_accent_syllable.csv")
            _save_csv(_build_vsfc_df(df, na_word), vsfc_out / "test_no_accent_word.csv")

    _verify_uit_vsfc(raw_splits, vsfc_out)


def _verify_uit_vsfc(raw_splits: Dict[str, pd.DataFrame], vsfc_out: Path) -> None:
    """Kiểm chứng toàn vẹn dữ liệu đầu ra cho UIT-VSFC."""
    required_cols = ["id", "sentence", "raw_sentence", "sentiment"]
    files_to_check = [
        ("train", "train_syllable.csv"),
        ("train", "train_word.csv"),
        ("val", "val_syllable.csv"),
        ("val", "val_word.csv"),
        ("test", "test_syllable.csv"),
        ("test", "test_word.csv"),
        ("test", "test_teencode_syllable.csv"),
        ("test", "test_teencode_word.csv"),
        ("test", "test_no_accent_syllable.csv"),
        ("test", "test_no_accent_word.csv"),
    ]

    summary_rows = []
    for split_key, fname in files_to_check:
        df = pd.read_csv(vsfc_out / fname, keep_default_na=False)
        raw_len = len(raw_splits[split_key])

        assert list(df.columns) == required_cols, f"Sai cột ở {fname}: {df.columns}"
        assert len(df) == raw_len, f"Lệch số dòng ở {fname}: {len(df)} != {raw_len}"
        assert df["id"].tolist() == list(range(raw_len)), f"Sai thứ tự id ở {fname}"
        assert set(df["sentiment"].unique()).issubset({0, 1, 2}), f"Nhãn lỗi ở {fname}"

        empty_cnt = int((df["sentence"].astype(str).str.strip() == "").sum())
        assert empty_cnt == 0, f"Có {empty_cnt} câu rỗng ở {fname}"

        tokens = [tok for s in df["sentence"] for tok in str(s).split()]
        compound_ratio = (
            sum(1 for tok in tokens if "_" in tok) / max(1, len(tokens)) * 100
        )
        if "_word.csv" in fname:
            assert compound_ratio > 0, f"File word-level {fname} không có từ ghép '_'"
        if "no_accent" in fname:
            accented_cnt = sum(1 for s in df["sentence"] if _has_vietnamese_accent(s))
            assert accented_cnt == 0, f"Còn {accented_cnt} câu có dấu trong {fname}"

        summary_rows.append(
            {
                "File": fname,
                "Rows": len(df),
                "Vocab": len(set(tokens)),
                "Compound_%": f"{compound_ratio:.1f}%",
            }
        )

    print(pd.DataFrame(summary_rows).to_markdown(index=False))

    # In vài mẫu đối chiếu giữa các biến thể test
    df_syl = pd.read_csv(vsfc_out / "test_syllable.csv", keep_default_na=False)
    df_word = pd.read_csv(vsfc_out / "test_word.csv", keep_default_na=False)
    df_tc_w = pd.read_csv(vsfc_out / "test_teencode_word.csv", keep_default_na=False)
    df_na_s = pd.read_csv(vsfc_out / "test_no_accent_syllable.csv", keep_default_na=False)
    df_na_w = pd.read_csv(vsfc_out / "test_no_accent_word.csv", keep_default_na=False)

    print("\n--- Mẫu đối chiếu UIT-VSFC (test) ---")
    for idx in [0, 1, 10, 25]:
        print(f"[id={idx}] raw       : {df_word.loc[idx, 'raw_sentence']}")
        print(f"[id={idx}] syllable  : {df_syl.loc[idx, 'sentence']}")
        print(f"[id={idx}] word      : {df_word.loc[idx, 'sentence']}")
        print(f"[id={idx}] teencode_w: {df_tc_w.loc[idx, 'sentence']}")
        print(f"[id={idx}] no_acc_syl: {df_na_s.loc[idx, 'sentence']}")
        print(f"[id={idx}] no_acc_w  : {df_na_w.loc[idx, 'sentence']}\n")


def _build_absa_df(
    split_df: pd.DataFrame,
    sentences: List[str],
    text_col: str,
) -> pd.DataFrame:
    base = pd.DataFrame(
        {
            "id": range(len(split_df)),
            "sentence": sentences,
            "raw_sentence": split_df[text_col].fillna("").astype(str).tolist(),
        }
    )
    extra = split_df.reset_index(drop=True)
    return pd.concat([base, extra], axis=1)


def _process_split_column_dataset(
    csv_path: Path,
    out_dir: Path,
    text_col: str,
    segmenter: VnCoreNLPSegmenter,
    teencode_dict: Dict[str, str],
    include_teencode_word: bool,
) -> None:
    df = pd.read_csv(csv_path)
    if "type" in df.columns:
        grouped = [(str(k), g.copy()) for k, g in df.groupby("type", sort=False)]
    else:
        grouped = [("train", df)]

    summary_rows = []
    for raw_split_name, split_df in grouped:
        split_name = _SPLIT_NAME_MAP.get(raw_split_name.lower(), raw_split_name.lower())
        raw_texts = split_df[text_col].fillna("").astype(str).tolist()

        syl_texts = _preprocess_syllable(raw_texts)
        word_texts = _preprocess_word(raw_texts, segmenter=segmenter)

        outputs = [
            (f"{split_name}_syllable.csv", syl_texts),
            (f"{split_name}_word.csv", word_texts),
        ]
        if include_teencode_word:
            tc_word_texts = _preprocess_word(
                raw_texts,
                segmenter=segmenter,
                teencode_dict=teencode_dict,
                apply_teencode=True,
            )
            outputs.append((f"{split_name}_teencode_word.csv", tc_word_texts))

        for fname, processed_texts in outputs:
            out_df = _build_absa_df(split_df, processed_texts, text_col=text_col)
            out_path = out_dir / fname
            _save_csv(out_df, out_path)

            loaded = pd.read_csv(out_path, keep_default_na=False)
            assert len(loaded) == len(split_df)
            empty_cnt = int((loaded["sentence"].astype(str).str.strip() == "").sum())
            assert empty_cnt == 0, f"Có {empty_cnt} dòng rỗng ở {out_path}"

            tokens = [tok for s in loaded["sentence"] for tok in str(s).split()]
            compound_ratio = (
                sum(1 for tok in tokens if "_" in tok) / max(1, len(tokens)) * 100
            )
            summary_rows.append(
                {
                    "File": fname,
                    "Rows": len(loaded),
                    "Vocab": len(set(tokens)),
                    "Compound_%": f"{compound_ratio:.1f}%",
                }
            )

    print(pd.DataFrame(summary_rows).to_markdown(index=False))


def process_uit_visfd(
    raw_dir: Path,
    out_dir: Path,
    segmenter: VnCoreNLPSegmenter,
    teencode_dict: Dict[str, str],
) -> None:
    """Tiền xử lý và tách theo split (train/val/test) cho bộ UIT-ViSFD."""
    print("\n[2/3] Đang tiền xử lý UIT-ViSFD...")
    _process_split_column_dataset(
        csv_path=raw_dir / "uit_visfd" / "train.csv",
        out_dir=out_dir / "uit_visfd",
        text_col="comment",
        segmenter=segmenter,
        teencode_dict=teencode_dict,
        include_teencode_word=True,
    )


def process_vlsp2018_absa(
    raw_dir: Path,
    out_dir: Path,
    segmenter: VnCoreNLPSegmenter,
    teencode_dict: Dict[str, str],
) -> None:
    """Tiền xử lý và tách theo split (train/val/test) cho bộ VLSP 2018 ABSA."""
    print("\n[3/3] Đang tiền xử lý VLSP 2018 ABSA...")
    _process_split_column_dataset(
        csv_path=raw_dir / "vlsp2018_absa" / "train.csv",
        out_dir=out_dir / "vlsp2018_absa",
        text_col="Review",
        segmenter=segmenter,
        teencode_dict=teencode_dict,
        include_teencode_word=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build processed datasets (syllable, word, teencode, no_accent)."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--vncorenlp-dir", type=Path, default=Path("data/vncorenlp"))
    parser.add_argument(
        "--teencode-dict", type=Path, default=Path("resources/teencode_dict.json")
    )
    parser.add_argument(
        "--datasets",
        choices=["all", "uit_vsfc", "uit_visfd", "vlsp2018_absa"],
        default="all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    teencode_dict = load_teencode_dict(args.teencode_dict)
    segmenter = VnCoreNLPSegmenter(save_dir=args.vncorenlp_dir)

    if args.datasets in ("all", "uit_vsfc"):
        process_uit_vsfc(args.raw_dir, args.out_dir, segmenter, teencode_dict)
    if args.datasets in ("all", "uit_visfd"):
        process_uit_visfd(args.raw_dir, args.out_dir, segmenter, teencode_dict)
    if args.datasets in ("all", "vlsp2018_absa"):
        process_vlsp2018_absa(args.raw_dir, args.out_dir, segmenter, teencode_dict)

    print(f"\nHoàn tất xuất dữ liệu sạch tại: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
