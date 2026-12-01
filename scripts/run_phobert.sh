#!/usr/bin/env bash
set -euo pipefail

# Mặc định chạy W&B ở chế độ offline; khi train chính thức chạy:
#   WANDB_MODE=online bash scripts/run_phobert.sh
WANDB_MODE="${WANDB_MODE:-offline}"

# 1. PhoBERT-v2 trên UIT-VSFC: Ablation tách từ (word vs syllable) + teencode + không dấu
python -m src.models.phobert.train_vsfc --seg word --loss ce --eval-variants --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_vsfc --seg syllable --loss ce --eval-variants --wandb-mode "${WANDB_MODE}"

# 2. PhoBERT-v2 trên UIT-VSFC: Xử lý mất cân bằng lớp Neutral (Weighted CE & Focal Loss)
python -m src.models.phobert.train_vsfc --seg word --loss weighted_ce --weight-mode sqrt --eval-variants --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_vsfc --seg word --loss focal --weight-mode sqrt --eval-variants --wandb-mode "${WANDB_MODE}"

# 3. Phần mở rộng – PhoBERT Multi-task ABSA trên UIT-ViSFD (word vs teencode_word)
python -m src.models.phobert.train_absa --seg word --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_absa --seg teencode_word --wandb-mode "${WANDB_MODE}"
