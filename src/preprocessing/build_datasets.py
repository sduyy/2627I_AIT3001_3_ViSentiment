import argparse
import unicodedata
from pathlib import Path

import pandas as pd

from src.preprocessing.accent_remover import remove_accents
from src.preprocessing.teencode import load_teencode_dict, normalize_teencode
from src.preprocessing.text_cleaner import clean_text, collapse_whitespace
from src.preprocessing.word_segmenter import VnCoreNLPSegmenter

_SPLIT_MAP = {
    "train": "train",
    "validation": "val",
    "dev": "val",
    "test": "test",
}


def _preprocess_syllable(texts, tc_dict=None, apply_teencode=False, strip_accents=False):
    out = []
    for raw in texts:
        s = clean_text(raw, lowercase=True, normalize_tones=True)
        if apply_teencode and tc_dict is not None:
            s = normalize_teencode(s, teencode_dict=tc_dict)
        if strip_accents:
            s = remove_accents(s)
        out.append(collapse_whitespace(s))
    return out


def _preprocess_word(texts, segmenter, tc_dict=None, apply_teencode=False, strip_accents=False):
    prepared = []
    for raw in texts:
        s = clean_text(raw, lowercase=False, normalize_tones=True)
        if apply_teencode and tc_dict is not None:
            s = normalize_teencode(s, teencode_dict=tc_dict)
        if strip_accents:
            s = remove_accents(s)
        prepared.append(s)

    segmented = segmenter.segment_texts(prepared)
    return [collapse_whitespace(s.lower()) for s in segmented]


def _save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def _build_vsfc_df(raw_df, sents):
    return pd.DataFrame(
        {
            "id": range(len(raw_df)),
            "sentence": sents,
            "raw_sentence": raw_df["sentence"].fillna("").astype(str).tolist(),
            "sentiment": raw_df["sentiment"].astype(int).tolist(),
        }
    )


def _has_accent(text):
    if "đ" in text or "Đ" in text:
        return True
    return any(unicodedata.category(ch) == "Mn" for ch in unicodedata.normalize("NFD", text))


def process_uit_vsfc(raw_dir, out_dir, segmenter, tc_dict):
    vsfc_raw = raw_dir / "uit_vsfc"
    vsfc_out = out_dir / "uit_vsfc"
    print("\nUIT-VSFC:")

    raw_splits = {}
    for src_name, dst_name in [("train", "train"), ("validation", "val"), ("test", "test")]:
        df = pd.read_csv(vsfc_raw / f"{src_name}.csv")
        raw_splits[dst_name] = df
        raw_texts = df["sentence"].fillna("").astype(str).tolist()

        _save_csv(_build_vsfc_df(df, _preprocess_syllable(raw_texts)), vsfc_out / f"{dst_name}_syllable.csv")
        _save_csv(_build_vsfc_df(df, _preprocess_word(raw_texts, segmenter)), vsfc_out / f"{dst_name}_word.csv")

        if dst_name == "test":
            tc_syl = _preprocess_syllable(raw_texts, tc_dict, apply_teencode=True)
            tc_word = _preprocess_word(raw_texts, segmenter, tc_dict, apply_teencode=True)
            na_syl = _preprocess_syllable(raw_texts, strip_accents=True)
            na_word = _preprocess_word(raw_texts, segmenter, strip_accents=True)

            _save_csv(_build_vsfc_df(df, tc_syl), vsfc_out / "test_teencode_syllable.csv")
            _save_csv(_build_vsfc_df(df, tc_word), vsfc_out / "test_teencode_word.csv")
            _save_csv(_build_vsfc_df(df, na_syl), vsfc_out / "test_no_accent_syllable.csv")
            _save_csv(_build_vsfc_df(df, na_word), vsfc_out / "test_no_accent_word.csv")

    _verify_uit_vsfc(raw_splits, vsfc_out)


def _verify_uit_vsfc(raw_splits, vsfc_out):
    req_cols = ["id", "sentence", "raw_sentence", "sentiment"]
    checks = [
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

    rows = []
    for split, fname in checks:
        df = pd.read_csv(vsfc_out / fname, keep_default_na=False)
        n = len(raw_splits[split])

        assert list(df.columns) == req_cols, f"Bad columns in {fname}: {df.columns}"
        assert len(df) == n, f"Row mismatch in {fname}: {len(df)} != {n}"
        assert df["id"].tolist() == list(range(n)), f"Bad id order in {fname}"
        assert set(df["sentiment"].unique()).issubset({0, 1, 2}), f"Bad labels in {fname}"
        assert (df["sentence"].astype(str).str.strip() == "").sum() == 0, f"Empty rows in {fname}"

        toks = [t for s in df["sentence"] for t in str(s).split()]
        comp_pct = sum("_" in t for t in toks) / max(1, len(toks)) * 100
        if "_word.csv" in fname:
            assert comp_pct > 0, f"No compound tokens in {fname}"
        if "no_accent" in fname:
            assert sum(_has_accent(s) for s in df["sentence"]) == 0, f"Accents remain in {fname}"

        rows.append({"File": fname, "Rows": len(df), "Vocab": len(set(toks)), "Compound_%": f"{comp_pct:.1f}%"})

    print(pd.DataFrame(rows).to_markdown(index=False))


def _build_absa_df(split_df, sents, text_col):
    base = pd.DataFrame(
        {
            "id": range(len(split_df)),
            "sentence": sents,
            "raw_sentence": split_df[text_col].fillna("").astype(str).tolist(),
        }
    )
    return pd.concat([base, split_df.reset_index(drop=True)], axis=1)


def _process_split_dataset(csv_path, out_dir, text_col, segmenter, tc_dict, include_teencode_word):
    df = pd.read_csv(csv_path)
    groups = [(str(k), g.copy()) for k, g in df.groupby("type", sort=False)] if "type" in df.columns else [("train", df)]

    rows = []
    for raw_split, split_df in groups:
        split = _SPLIT_MAP.get(raw_split.lower(), raw_split.lower())
        raw_texts = split_df[text_col].fillna("").astype(str).tolist()

        outputs = [
            (f"{split}_syllable.csv", _preprocess_syllable(raw_texts)),
            (f"{split}_word.csv", _preprocess_word(raw_texts, segmenter)),
        ]
        if include_teencode_word:
            outputs.append(
                (f"{split}_teencode_word.csv", _preprocess_word(raw_texts, segmenter, tc_dict, apply_teencode=True))
            )

        for fname, proc_texts in outputs:
            out_path = out_dir / fname
            _save_csv(_build_absa_df(split_df, proc_texts, text_col), out_path)

            loaded = pd.read_csv(out_path, keep_default_na=False)
            assert len(loaded) == len(split_df)
            assert (loaded["sentence"].astype(str).str.strip() == "").sum() == 0, f"Empty rows in {out_path}"

            toks = [t for s in loaded["sentence"] for t in str(s).split()]
            comp_pct = sum("_" in t for t in toks) / max(1, len(toks)) * 100
            rows.append({"File": fname, "Rows": len(loaded), "Vocab": len(set(toks)), "Compound_%": f"{comp_pct:.1f}%"})

    print(pd.DataFrame(rows).to_markdown(index=False))


def process_uit_visfd(raw_dir, out_dir, segmenter, tc_dict):
    print("\nUIT-ViSFD:")
    _process_split_dataset(
        raw_dir / "uit_visfd" / "train.csv",
        out_dir / "uit_visfd",
        "comment",
        segmenter,
        tc_dict,
        include_teencode_word=True,
    )


def process_vlsp2018_absa(raw_dir, out_dir, segmenter, tc_dict):
    print("\nVLSP 2018 ABSA:")
    _process_split_dataset(
        raw_dir / "vlsp2018_absa" / "train.csv",
        out_dir / "vlsp2018_absa",
        "Review",
        segmenter,
        tc_dict,
        include_teencode_word=False,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Build processed datasets.")
    p.add_argument("--raw-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--vncorenlp-dir", type=Path, default=Path("data/vncorenlp"))
    p.add_argument("--teencode-dict", type=Path, default=Path("resources/teencode_dict.json"))
    p.add_argument("--datasets", choices=["all", "uit_vsfc", "uit_visfd", "vlsp2018_absa"], default="all")
    return p.parse_args()


def main():
    args = parse_args()
    tc_dict = load_teencode_dict(args.teencode_dict)
    segmenter = VnCoreNLPSegmenter(save_dir=args.vncorenlp_dir)

    if args.datasets in ("all", "uit_vsfc"):
        process_uit_vsfc(args.raw_dir, args.out_dir, segmenter, tc_dict)
    if args.datasets in ("all", "uit_visfd"):
        process_uit_visfd(args.raw_dir, args.out_dir, segmenter, tc_dict)
    if args.datasets in ("all", "vlsp2018_absa"):
        process_vlsp2018_absa(args.raw_dir, args.out_dir, segmenter, tc_dict)

    print("\nsaved:", args.out_dir.resolve())


if __name__ == "__main__":
    main()
