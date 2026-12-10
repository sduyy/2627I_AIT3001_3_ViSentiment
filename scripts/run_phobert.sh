#!/usr/bin/env bash
set -euo pipefail

WANDB_MODE="${WANDB_MODE:-online}"

# 1. PhoBERT với UIT-VSFC: Ablation word vs syllable + teencode + no-accent
python -m src.models.phobert.train_vsfc --seg word --loss ce --eval-variants --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_vsfc --seg syllable --loss ce --eval-variants --wandb-mode "${WANDB_MODE}"

# 2. PhoBERT với UIT-VSFC: Xử lý mất cân bằng neutral (weighted CE & focal loss)
python -m src.models.phobert.train_vsfc --seg word --loss weighted_ce --weight-mode sqrt --eval-variants --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_vsfc --seg word --loss focal --weight-mode sqrt --eval-variants --wandb-mode "${WANDB_MODE}"

# 3. PhoBERT Multi-task ABSA với UIT-ViSFD (word vs teencode_word)
python -m src.models.phobert.train_absa --seg word --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_absa --seg teencode_word --wandb-mode "${WANDB_MODE}"
