#!/usr/bin/env bash
set -euo pipefail

export HF_DATASETS_TRUST_REMOTE_CODE=1

python src/data.py
python -m src.preprocessing.build_datasets
