# Tổng hợp đối sánh mô hình – ViSentiment

## 1. Đối sánh chính trên UIT-VSFC Test

| Model       | Seg      | Variant    |   Acc (%) |   Macro-F1 (%) |   F1-Neg |   F1-Neu |   F1-Pos |   Train (s) | Inference      |
|:------------|:---------|:-----------|----------:|---------------:|---------:|---------:|---------:|------------:|:---------------|
| TF-IDF + LR | syllable | balanced   |     87.68 |          72.84 |    89.91 |    36.96 |    91.66 |        2.1  | N/A            |
| BiLSTM      | syllable | phow2v     |     90.27 |          77.03 |    92.07 |    46.67 |    92.35 |       53.06 | N/A            |
| PhoBERT-v2  | word     | focal_sqrt |     94.19 |          83.98 |    95.89 |    60.2  |    95.86 |      411.16 | 5.39s (1.70ms) |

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
| PhoBERT-v2    | word     | focal_sqrt       | 94.19 |      83.98 |    95.89 |    60.2  |    95.86 |    411.16 | 5.39s (1.70ms) |
| PhoBERT-v2    | word     | weighted_ce_sqrt | 93.84 |      83.3  |    95.62 |    58.63 |    95.64 |    401.36 | 5.51s (1.74ms) |
| PhoBERT-v2    | word     | ce               | 94.13 |      83    |    95.83 |    57.35 |    95.82 |    406.17 | 5.25s (1.66ms) |
| PhoBERT-v2    | syllable | ce               | 92.99 |      81.64 |    94.72 |    55.29 |    94.9  |    322.95 | 5.40s (1.70ms) |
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
| PhoBERT-v2  | syllable | ce               |         81.64 |             81.64 |              66.78 |           -14.86 |
| PhoBERT-v2  | word     | ce               |         83    |             83    |              64.24 |           -18.76 |
| PhoBERT-v2  | word     | focal_sqrt       |         83.98 |             83.98 |              65.05 |           -18.93 |
| PhoBERT-v2  | word     | weighted_ce_sqrt |         83.3  |             83.3  |              64.29 |           -19.01 |
| TF-IDF + LR | word     | balanced         |         72.71 |             72.74 |              37.94 |           -34.77 |
| TF-IDF + LR | word     | baseline         |         70.98 |             71    |              46.82 |           -24.16 |

## 4. Kết quả Multi-task ABSA trên UIT-ViSFD

| Run                                      | Seg           |   AD Micro-F1 (%) |   AD Macro-F1 (%) |   Joint Micro-F1 (%) |   Joint Macro-F1 (%) |   Sent Oracle F1 (%) |   Train (s) | Infer (s)     |
|:-----------------------------------------|:--------------|------------------:|------------------:|---------------------:|---------------------:|---------------------:|------------:|:--------------|
| absa_phobert_uit_visfd_teencode_word_s42 | teencode_word |             85.95 |             82.45 |                78.25 |                56.21 |                81.11 |       591.2 | 6.41 (2.88ms) |
| absa_phobert_uit_visfd_word_s42          | word          |             85.81 |             81.55 |                78.11 |                55.75 |                81.04 |       587.1 | 6.16 (2.77ms) |
