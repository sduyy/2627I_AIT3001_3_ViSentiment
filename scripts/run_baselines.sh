#!/usr/bin/env bash
set -euo pipefail

# 1. Baseline cổ điển: TF-IDF + Logistic Regression
python -m src.models.tfidf_lr --seg syllable --class-weight none
python -m src.models.tfidf_lr --seg word --class-weight none --eval-variants
python -m src.models.tfidf_lr --seg syllable --class-weight balanced
python -m src.models.tfidf_lr --seg word --class-weight balanced --eval-variants

# 2. Mạng học sâu tự cài đặt: BiLSTM (Random vs PhoW2V, syllable vs word)
python -m src.models.bilstm.train --seg syllable --embedding random
python -m src.models.bilstm.train --seg word --embedding random
python -m src.models.bilstm.train --seg syllable --embedding phow2v
python -m src.models.bilstm.train --seg word --embedding phow2v --eval-variants
python -m src.models.bilstm.train --seg word --embedding phow2v --weighted-loss --eval-variants
