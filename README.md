# 2627I_AIT3001_3_ViSentiment

Bài tập lớn môn Học sâu (**AIT3001**) – Đề tài 6: Phân tích cảm xúc văn bản tiếng Việt.

## Thành viên & Phân công công việc

| Thành viên | Phụ trách chính |
| :--- | :--- |
| **Nguyễn Cảnh Hào** | EDA, tiền xử lý văn bản tiếng Việt (`VnCoreNLP`, teencode, bỏ dấu), Baseline `TF-IDF + Logistic Regression`, `BiLSTM + PhoW2V` và ablation tách từ trên các baseline. |
| **Nguyễn Sơn Duy** | Tích hợp `Weights & Biases`, fine-tuning `PhoBERT-base-v2` & ablation (tách từ, loss, teencode, không dấu) trên UIT-VSFC, mở rộng `Multi-task ABSA` trên UIT-ViSFD, tổng hợp đối sánh, trực quan hóa Attention Map & phân tích lỗi. |

## Cấu trúc thư mục

```text
2627I_AIT3001_3_ViSentiment/
├── configs/                          # Cấu hình siêu tham số (.yaml)
│   ├── tfidf_lr.yaml                 # Cấu hình TF-IDF + Logistic Regression
│   ├── bilstm.yaml                   # Cấu hình BiLSTM + PhoW2V
│   ├── phobert_vsfc.yaml             # Cấu hình PhoBERT (UIT-VSFC)
│   └── phobert_absa.yaml             # Cấu hình PhoBERT Multi-task ABSA (UIT-ViSFD)
│
├── data/                             # Dữ liệu thô, đã xử lý & tài nguyên nặng (không commit)
│   ├── uit_vsfc/                     # Dữ liệu thô UIT-VSFC
│   ├── uit_visfd/                    # Dữ liệu thô UIT-ViSFD
│   ├── vlsp2018_absa/                # Dữ liệu thô VLSP 2018 ABSA
│   ├── processed/                    # Dữ liệu sạch đã chuẩn hóa & tách từ
│   ├── embeddings/                   # Vector Word2Vec / PhoW2V tiếng Việt
│   └── vncorenlp/                    # Model VnCoreNLP
│
├── resources/                        # Tài nguyên nhẹ dùng chung
│   └── teencode_dict.json            # Từ điển ánh xạ teencode về từ chuẩn
│
├── notebooks/                        # Notebook khám phá và phân tích
│   ├── 01_eda.ipynb                  # Khảo sát dữ liệu (EDA)
│   └── 02_error_analysis.ipynb       # Phân tích lỗi và trực quan hóa
│
├── src/                              # Mã nguồn chính
│   ├── data.py                       # Tải và thống kê các bộ dữ liệu
│   ├── preprocessing/                # Tiền xử lý văn bản
│   │   ├── text_cleaner.py           # Chuẩn hóa Unicode, chữ thường, lọc ký tự
│   │   ├── word_segmenter.py         # Tách từ tiếng Việt bằng VnCoreNLP
│   │   ├── teencode.py               # Chuẩn hóa teencode
│   │   ├── accent_remover.py         # Tạo biến thể dữ liệu không dấu
│   │   └── build_datasets.py         # Tạo các tập dữ liệu sạch vào data/processed/
│   ├── models/
│   │   ├── tfidf_lr.py               # Baseline TF-IDF + Logistic Regression
│   │   ├── bilstm/                   # Mô hình BiLSTM bằng PyTorch
│   │   │   ├── vocab.py              # Xây dựng từ điển & nạp PhoW2V
│   │   │   ├── dataset.py            # PyTorch Dataset và padding theo batch
│   │   │   ├── model.py              # Kiến trúc BiLSTM
│   │   │   └── train.py              # Huấn luyện và đánh giá BiLSTM
│   │   └── phobert/                  # Fine-tuning PhoBERT và Multi-task ABSA
│   │       ├── dataset.py            # Tokenize và Dataset cho VSFC / ViSFD
│   │       ├── model.py              # PhoBERT phân loại & Multi-task ABSA
│   │       ├── train_vsfc.py         # Huấn luyện PhoBERT trên UIT-VSFC
│   │       └── train_absa.py         # Huấn luyện PhoBERT ABSA trên UIT-ViSFD
│   ├── evaluation/                   # Đánh giá và phân tích kết quả
│   │   ├── metrics.py                # Accuracy, Macro-F1, F1 từng lớp & ABSA metrics
│   │   ├── compare_models.py         # Tổng hợp bảng đối sánh (Markdown/LaTeX) & biểu đồ
│   │   └── error_analysis.py         # Phân tích mẫu sai, CM 1x3 & Attention Map
│   └── utils/                        # Tiện ích dùng chung
│       ├── seed.py                   # Cố định random seed
│       └── wandb_logger.py           # Ghi log thực nghiệm lên Weights & Biases
│
├── scripts/                          # Script chạy pipeline và tái tạo kết quả
│   ├── run_preprocess.sh             # Chạy tiền xử lý dữ liệu
│   ├── run_baselines.sh              # Chạy TF-IDF + LR và BiLSTM
│   ├── run_phobert.sh                # Chạy PhoBERT (VSFC & ABSA)
│   └── reproduce_results.sh          # Tái tạo bảng kết quả chính & phân tích lỗi
│
├── outputs/                          # Kết quả thực nghiệm
│   ├── checkpoints/                  # Trọng số mô hình (không commit)
│   ├── predictions/                  # Kết quả dự đoán trên tập Test
│   ├── metrics/                      # Kết quả đánh giá JSON & bảng tổng hợp
│   └── figures/                      # Biểu đồ 300 DPI và hình minh họa
│
└── report/                           # Báo cáo theo template ACL & slide thuyết trình
```

## Hướng dẫn cài đặt & Tái lập kết quả

### 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```
> Lưu ý: Pipeline tách từ (`VnCoreNLP-1.2.jar`) yêu cầu máy đã cài **Java (JRE/JDK)** và đường dẫn thư mục dự án không chứa dấu cách.

### 2. Tải dữ liệu & tiền xử lý
```bash
bash scripts/run_preprocess.sh
```
Dữ liệu sạch (`syllable`, `word`, `teencode`, `no_accent`) sẽ được xuất tại `data/processed/`.

### 3. Huấn luyện các mô hình
- **Baselines (`TF-IDF + LR` & `BiLSTM`):**
```bash
bash scripts/run_baselines.sh
```
- **Fine-tune `PhoBERT-base-v2` (UIT-VSFC) & `Multi-task ABSA` (UIT-ViSFD):**
```bash
# Chạy huấn luyện chính thức trên GPU (mặc định bật W&B online; cần chạy `wandb login` trước):
bash scripts/run_phobert.sh

# Chạy thử / debug cục bộ (W&B offline):
WANDB_MODE=offline bash scripts/run_phobert.sh
```
Hoặc chạy từng thí nghiệm riêng lẻ (tự nhận thiết bị `cuda > mps > cpu`, chỉ bật AMP trên CUDA):
```bash
# PhoBERT UIT-VSFC
python -m src.models.phobert.train_vsfc --seg word --loss ce --eval-variants --wandb-mode online
python -m src.models.phobert.train_vsfc --seg word --loss weighted_ce --weight-mode sqrt --eval-variants --wandb-mode online
python -m src.models.phobert.train_vsfc --seg word --loss focal --weight-mode sqrt --eval-variants --wandb-mode online
python -m src.models.phobert.train_vsfc --seg syllable --loss ce --eval-variants --wandb-mode online

# PhoBERT Multi-task ABSA (UIT-ViSFD)
python -m src.models.phobert.train_absa --seg word --wandb-mode online
python -m src.models.phobert.train_absa --seg teencode_word --wandb-mode online
```

### 4. Tái tạo bảng đối sánh, biểu đồ & phân tích lỗi
```bash
bash scripts/reproduce_results.sh
```
Đầu ra chính:
- Bảng đối sánh Markdown & LaTeX: `outputs/metrics/comparison_summary.md`, `outputs/metrics/comparison_summary.tex`
- Báo cáo lỗi định tính & mẫu lỗi: `outputs/metrics/error_analysis_report.md`, `outputs/metrics/error_analysis_cases.csv`
- Biểu đồ 300 DPI: `outputs/figures/acl_*.png`
- Notebook trực quan hóa: `notebooks/02_error_analysis.ipynb`
