#!/usr/bin/env bash
set -euo pipefail

# Mặc định bật W&B online khi chạy script huấn luyện chính thức (ghi đè mode: "offline" trong YAML).
# Nếu muốn chạy offline để debug: WANDB_MODE=offline bash scripts/run_phobert.sh
WANDB_MODE="${WANDB_MODE:-online}"

# 1. PhoBERT-v2 trên UIT-VSFC: Ablation tách từ (word vs syllable) + teencode + không dấu
python -m src.models.phobert.train_vsfc --seg word --loss ce --eval-variants --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_vsfc --seg syllable --loss ce --eval-variants --wandb-mode "${WANDB_MODE}"

# 2. PhoBERT-v2 trên UIT-VSFC: Xử lý mất cân bằng lớp Neutral (Weighted CE & Focal Loss)
python -m src.models.phobert.train_vsfc --seg word --loss weighted_ce --weight-mode sqrt --eval-variants --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_vsfc --seg word --loss focal --weight-mode sqrt --eval-variants --wandb-mode "${WANDB_MODE}"

# 3. Phần mở rộng – PhoBERT Multi-task ABSA trên UIT-ViSFD (word vs teencode_word)
python -m src.models.phobert.train_absa --seg word --wandb-mode "${WANDB_MODE}"
python -m src.models.phobert.train_absa --seg teencode_word --wandb-mode "${WANDB_MODE}"
