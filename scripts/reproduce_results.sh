#!/usr/bin/env bash
set -euo pipefail

# 1. Tổng hợp bảng đối sánh (Markdown + LaTeX ACL) và biểu đồ cột 300 DPI
python -m src.evaluation.compare_models

# 2. Phân tích lỗi định tính, vẽ Confusion Matrix 1x3 và Attention Map (nếu có checkpoint PhoBERT)
PHOBERT_CKPT="outputs/checkpoints/phobert_uit_vsfc_word_weighted_ce_sqrt_s42.pt"
if [ ! -f "${PHOBERT_CKPT}" ]; then
  PHOBERT_CKPT="outputs/checkpoints/phobert_uit_vsfc_word_ce_s42.pt"
fi

if [ -f "${PHOBERT_CKPT}" ]; then
  python -m src.evaluation.error_analysis --phobert-ckpt "${PHOBERT_CKPT}"
else
  python -m src.evaluation.error_analysis
fi
