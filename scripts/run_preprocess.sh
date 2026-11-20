#!/usr/bin/env bash
set -euo pipefail

# Tải dữ liệu thô (nếu chưa có) và chạy toàn bộ pipeline tiền xử lý
export HF_DATASETS_TRUST_REMOTE_CODE=1

python src/data.py
python -m src.preprocessing.build_datasets
