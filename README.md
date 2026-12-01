# 2627I_AIT3001_3_ViSentiment

Bài tập lớn môn Học sâu (AIT3001) – Đề tài 6: Phân tích cảm xúc văn bản tiếng Việt.

## Cấu trúc thư mục

```text
2627I_AIT3001_3_ViSentiment/
├── configs/                          # Cấu hình siêu tham số (.yaml)
│   ├── tfidf_lr.yaml                 # Cấu hình TF-IDF + Logistic Regression
│   ├── bilstm.yaml                   # Cấu hình BiLSTM + Word2Vec/FastText
│   ├── phobert_vsfc.yaml             # Cấu hình PhoBERT (UIT-VSFC)
│   └── phobert_absa.yaml             # Cấu hình PhoBERT ABSA (UIT-ViSFD)
│
├── data/                             # Dữ liệu thô, đã xử lý & tài nguyên nặng (không commit)
│   ├── uit_vsfc/                     # Dữ liệu thô UIT-VSFC
│   ├── uit_visfd/                    # Dữ liệu thô UIT-ViSFD
│   ├── vlsp2018_absa/                # Dữ liệu thô VLSP 2018 ABSA
│   ├── processed/                    # Dữ liệu sạch đã chuẩn hóa & tách từ
│   ├── embeddings/                   # Vector Word2Vec / FastText tiếng Việt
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
│   │   │   ├── vocab.py              # Xây dựng từ điển & nạp Word2Vec/FastText
│   │   │   ├── dataset.py            # PyTorch Dataset và padding theo batch
│   │   │   ├── model.py              # Kiến trúc BiLSTM
│   │   │   └── train.py              # Huấn luyện và đánh giá BiLSTM
│   │   └── phobert/                  # Fine-tuning PhoBERT và ABSA
│   │       ├── dataset.py            # Tokenize và Dataset cho VSFC / ViSFD
│   │       ├── model.py              # Mô hình PhoBERT phân loại & ABSA
│   │       ├── train_vsfc.py         # Huấn luyện PhoBERT trên UIT-VSFC
│   │       └── train_absa.py         # Huấn luyện PhoBERT ABSA trên UIT-ViSFD
│   ├── evaluation/                   # Đánh giá và phân tích kết quả
│   │   ├── metrics.py                # Tính Accuracy, Macro-F1, F1 từng lớp
│   │   ├── compare_models.py         # Tổng hợp bảng đối sánh các mô hình
│   │   └── error_analysis.py         # Phân tích mẫu sai, câu mỉa mai và attention
│   └── utils/                        # Tiện ích dùng chung
│       ├── seed.py                   # Cố định random seed
│       └── wandb_logger.py           # Ghi log thực nghiệm lên Weights & Biases
│
├── scripts/                          # Script chạy pipeline và tái tạo kết quả
│   ├── run_preprocess.sh             # Chạy tiền xử lý dữ liệu
│   ├── run_baselines.sh              # Chạy TF-IDF + LR và BiLSTM
│   ├── run_phobert.sh                # Chạy PhoBERT (VSFC & ABSA)
│   └── reproduce_results.sh          # Tái tạo bảng kết quả chính
│
├── outputs/                          # Kết quả thực nghiệm
│   ├── checkpoints/                  # Trọng số mô hình (không commit)
│   ├── predictions/                  # Kết quả dự đoán trên tập Test
│   ├── metrics/                      # Kết quả đánh giá dạng JSON
│   └── figures/                      # Biểu đồ và hình minh họa
│
└── report/                           # Báo cáo theo template ACL (proposal, milestone, final)
```

## Hướng dẫn cài đặt & tái tạo kết quả

### 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```
> Lưu ý: Pipeline tách từ (`VnCoreNLP-1.2.jar`) yêu cầu máy đã cài đặt **Java (JRE/JDK)**.

### 2. Tải dữ liệu & tiền xử lý
```bash
bash scripts/run_preprocess.sh
```
Dữ liệu sạch (`syllable`, `word`, `teencode`, `no_accent`) sẽ được sinh tại `data/processed/`.

### 3. Huấn luyện các mô hình
- **Baselines (TF-IDF + LR & BiLSTM):**
```bash
bash scripts/run_baselines.sh
```
- **Fine-tune PhoBERT (`vinai/phobert-base-v2`) trên UIT-VSFC & Multi-task ABSA trên UIT-ViSFD:**
```bash
# Chạy huấn luyện chính thức trên GPU (mặc định bật W&B online; cần chạy `wandb login` trước):
bash scripts/run_phobert.sh

# Chạy thử / debug cục bộ không đẩy log lên W&B:
WANDB_MODE=offline bash scripts/run_phobert.sh
```
Hoặc chạy từng thí nghiệm riêng lẻ:
```bash
# PhoBERT UIT-VSFC (tự nhận thiết bị cuda > mps > cpu; chỉ bật AMP trên CUDA)
python -m src.models.phobert.train_vsfc --seg word --loss ce --eval-variants --wandb-mode online
python -m src.models.phobert.train_vsfc --seg word --loss weighted_ce --weight-mode sqrt --eval-variants --wandb-mode online
python -m src.models.phobert.train_vsfc --seg word --loss focal --weight-mode sqrt --eval-variants --wandb-mode online
python -m src.models.phobert.train_vsfc --seg syllable --loss ce --eval-variants --wandb-mode online

# PhoBERT Multi-task ABSA trên UIT-ViSFD (Aspect Detection BCE + Masked Sentiment CE)
python -m src.models.phobert.train_absa --seg word --wandb-mode online
python -m src.models.phobert.train_absa --seg teencode_word --wandb-mode online
```

### 4. Tổng hợp bảng đối sánh, biểu đồ ACL & Phân tích lỗi
```bash
bash scripts/reproduce_results.sh
```
Kết quả đầu ra:
- Bảng đối sánh Markdown & LaTeX (`booktabs`): `outputs/metrics/comparison_summary.md`, `outputs/metrics/comparison_summary.tex`
- Danh sách mẫu lỗi & báo cáo lỗi định tính (sarcasm, teencode, không dấu, Neutral): `outputs/metrics/error_analysis_cases.csv`, `outputs/metrics/error_analysis_report.md`
- Biểu đồ độ phân giải cao 300 DPI (bảng màu đồng nhất toàn báo cáo): `outputs/figures/acl_*.png`
- Notebook trực quan hóa chi tiết: `notebooks/02_error_analysis.ipynb`
