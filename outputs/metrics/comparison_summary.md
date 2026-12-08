# Tổng hợp đối sánh mô hình – ViSentiment

## 1. Đối sánh chính trên UIT-VSFC Test

| Model       | Seg      | Variant    |   Acc (%) |   Macro-F1 (%) |   F1-Neg |   F1-Neu |   F1-Pos |   Train (s) | Inference      |
|:------------|:---------|:-----------|----------:|---------------:|---------:|---------:|---------:|------------:|:---------------|
| TF-IDF + LR | syllable | balanced   |     87.68 |          72.84 |    89.91 |    36.96 |    91.66 |        2.1  | N/A            |
| BiLSTM      | syllable | phow2v     |     90.27 |          77.03 |    92.07 |    46.67 |    92.35 |       53.06 | N/A            |
| PhoBERT-v2  | word     | focal_sqrt |     94.35 |          83.85 |    96.03 |    59.52 |    95.99 |      256.64 | 2.97s (0.94ms) |

## 2. Chi tiết tất cả thí nghiệm UIT-VSFC (Word vs. Syllable & Loss)

| model_label   | seg      | variant          |   acc |   macro_f1 |   f1_neg |   f1_neu |   f1_pos |   train_s | infer_time     |
|:--------------|:---------|:-----------------|------:|-----------:|---------:|---------:|---------:|----------:|:---------------|
| BiLSTM        | syllable | phow2v           | 90.27 |      77.03 |    92.07 |    46.67 |    92.35 |     53.06 | N/A            |
| BiLSTM        | word     | phow2v_weighted  | 89.83 |      77.01 |    92.01 |    46.47 |    92.55 |     48.77 | N/A            |
| BiLSTM        | word     | phow2v_freeze    | 90.56 |      76.9  |    92.34 |    45.49 |    92.87 |     77.78 | N/A            |
| BiLSTM        | syllable | phow2v_weighted  | 89.73 |      76.67 |    91.56 |    46.1  |    92.34 |     76.98 | N/A            |
| BiLSTM        | word     | phow2v           | 90.46 |      76.2  |    92.13 |    43.61 |    92.86 |     73.39 | N/A            |
| BiLSTM        | word     | random           | 90.46 |      76.14 |    92.33 |    43.11 |    92.99 |    343.51 | N/A            |
| BiLSTM        | syllable | random           | 90.59 |      75.93 |    92.34 |    42.74 |    92.72 |    273.75 | N/A            |
| PhoBERT-v2    | word     | focal_sqrt       | 94.35 |      83.85 |    96.03 |    59.52 |    95.99 |    256.64 | 2.97s (0.94ms) |
| PhoBERT-v2    | word     | weighted_ce_sqrt | 94.13 |      83.71 |    95.68 |    59.71 |    95.73 |    255.43 | 2.96s (0.94ms) |
| PhoBERT-v2    | word     | ce               | 94.09 |      82.89 |    95.92 |    57.14 |    95.62 |    255.84 | 2.99s (0.94ms) |
| PhoBERT-v2    | syllable | ce               | 93.49 |      82.51 |    95.1  |    57.04 |    95.38 |    256.97 | 3.01s (0.95ms) |
| TF-IDF + LR   | syllable | balanced         | 87.68 |      72.84 |    89.91 |    36.96 |    91.66 |      2.1  | N/A            |
| TF-IDF + LR   | word     | balanced         | 88.5  |      72.71 |    90.96 |    35.37 |    91.82 |      2.01 | N/A            |
| TF-IDF + LR   | syllable | baseline         | 89.7  |      71.71 |    91.43 |    31.53 |    92.18 |      2.08 | N/A            |
| TF-IDF + LR   | word     | baseline         | 89.8  |      70.98 |    91.78 |    28.96 |    92.2  |      1.82 | N/A            |

## 3. Ablation độ bền vững (Standard vs. Teencode vs. No-Accent)

| Model       | Seg      | Variant          |   Test F1 (%) |   Teencode F1 (%) |   No-Accent F1 (%) |   Drop No-Accent |
|:------------|:---------|:-----------------|--------------:|------------------:|-------------------:|-----------------:|
| BiLSTM      | syllable | phow2v           |         77.03 |             77.03 |              42.27 |           -34.76 |
| BiLSTM      | syllable | phow2v_weighted  |         76.67 |             76.67 |              36.93 |           -39.74 |
| BiLSTM      | word     | phow2v           |         76.2  |             76.2  |              36.23 |           -39.97 |
| BiLSTM      | word     | phow2v_weighted  |         77.01 |             77.01 |              43.74 |           -33.27 |
| PhoBERT-v2  | syllable | ce               |         82.51 |             82.51 |              68.66 |           -13.85 |
| PhoBERT-v2  | word     | ce               |         82.89 |             82.89 |              64.98 |           -17.91 |
| PhoBERT-v2  | word     | focal_sqrt       |         83.85 |             83.85 |              66.41 |           -17.44 |
| PhoBERT-v2  | word     | weighted_ce_sqrt |         83.71 |             83.71 |              65.2  |           -18.51 |
| TF-IDF + LR | word     | balanced         |         72.71 |             72.74 |              37.94 |           -34.77 |
| TF-IDF + LR | word     | baseline         |         70.98 |             71    |              46.82 |           -24.16 |

## 4. Kết quả Multi-task ABSA trên UIT-ViSFD

| Run                                      | Seg           |   AD Micro-F1 (%) |   AD Macro-F1 (%) |   Joint Micro-F1 (%) |   Joint Macro-F1 (%) |   Sent Oracle F1 (%) |   Train (s) | Infer (s)     |
|:-----------------------------------------|:--------------|------------------:|------------------:|---------------------:|---------------------:|---------------------:|------------:|:--------------|
| absa_phobert_uit_visfd_teencode_word_s42 | teencode_word |             85.67 |             83.14 |                77.98 |                56.32 |                81    |       375   | 3.47 (1.56ms) |
| absa_phobert_uit_visfd_word_s42          | word          |             85.94 |             83.49 |                78.33 |                56.63 |                81.24 |       374.6 | 3.46 (1.56ms) |
