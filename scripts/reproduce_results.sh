#!/usr/bin/env bash
set -euo pipefail

# 1. Tổng hợp bảng đối sánh (Markdown + LaTeX ACL) và biểu đồ cột 300 DPI
python -m src.evaluation.compare_models

# 2. Phân tích lỗi định tính, vẽ Confusion Matrix 1x3 và Attention Map
# (tự động chọn checkpoint PhoBERT có Test Macro-F1 cao nhất trong outputs/checkpoints/)
python -m src.evaluation.error_analysis
