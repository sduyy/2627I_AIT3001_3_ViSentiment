#!/usr/bin/env bash
set -euo pipefail

# Tổng hợp bảng, biểu đồ cột
python -m src.evaluation.compare_models

# Phân tích lỗi, Confusion Matrix, Attention Map
python -m src.evaluation.error_analysis
