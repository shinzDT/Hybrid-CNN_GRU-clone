# 🛡️ Hybrid CNN-GRU Android Malware Detection

> Deep Learning-based Android Malware Detection with CNN-GRU Model
> Dựa trên bài báo của Harisankar Kalathil Salim — National College of Ireland (2024)

## 📋 Tổng Quan

Dự án triển khai mô hình **Hybrid CNN-GRU** để phân loại ứng dụng Android thành **Benign** (lành tính) hoặc **Malware** (mã độc) dựa trên chuỗi **API call sequences** trích xuất tĩnh từ file APK.

### Kiến trúc Model

```
Input (500 API call indices)
  → Embedding(vocab_size, 64)
  → Conv1D(256, k=3) → BatchNorm → Dropout(0.3)
  → Conv1D(128, k=3) → BatchNorm → Dropout(0.3) → MaxPool(2)
  → Conv1D(64,  k=3) → BatchNorm → Dropout(0.3) → MaxPool(2)
  → Conv1D(32,  k=3) → BatchNorm → Dropout(0.3) → MaxPool(2)
  → GRU(128, return_sequences=True, dropout=0.3)
  → GRU(64, dropout=0.3)
  → Dense(128, relu) → Dropout(0.3)
  → Dense(1, sigmoid)

Total params: ~1.57M
```

### Dataset

| Loại | Nguồn | Số lượng |
|------|--------|----------|
| Benign | AndroZoo | 2,436 APKs |
| Malware | Drebin | 2,405 APKs |
| **Tổng** | | **4,841 APKs** |

### Validation

- **5-Fold Stratified Cross Validation**
- Metrics: Accuracy, Precision, Recall, F1-Score
- Confusion Matrix per fold + Overall

---

## 📁 Cấu Trúc Thư Mục

```
Hybrid CNN_GRU/
├── Dataset/
│   ├── Benign/               ← 2,436 APKs (AndroZoo)
│   └── Malware/              ← 2,405 APKs (Drebin)
├── output/                   ← Features đã trích xuất (push lên GitHub)
│   ├── X.npy                 ← Ma trận features (n_samples × 500)
│   ├── Y.npy                 ← Labels (0=benign, 1=malware)
│   ├── vocabulary.pkl        ← Từ điển API calls
│   └── metadata.pkl          ← Thông tin dataset
├── cache/                    ← Cache per-APK (chỉ dùng local, không push)
├── models/                   ← Saved models sau khi train
├── logs/                     ← Training logs & results
├── plots/                    ← Biểu đồ evaluation
├── extract_features.py       ← Trích xuất API calls từ APK
├── model.py                  ← Kiến trúc CNN-GRU
├── train.py                  ← Training 5-Fold CV
├── evaluate.py               ← Vẽ biểu đồ & metrics
├── requirements.txt          ← Dependencies
└── .gitignore
```

---

## 🚀 Hướng Dẫn Sử Dụng

### Yêu cầu

- **Python 3.10** (bắt buộc cho TensorFlow)
- Windows / Linux / macOS

### Cài đặt dependencies

```bash
pip install -r requirements.txt
```

---

## Bước 1: Tiền Xử Lý (Feature Extraction)

> ⚠️ **Chỉ cần chạy trên máy có Dataset APK.** Nếu bạn đã có folder `output/` (X.npy, Y.npy, vocabulary.pkl) thì **bỏ qua bước này**, nhảy thẳng sang Bước 2.

### 1.1 Chuẩn bị Dataset

Đặt file APK vào đúng thư mục:
```
Dataset/
├── Benign/    ← Chứa các file .apk benign
└── Malware/   ← Chứa các file .apk malware
```

> Nếu file malware chưa có đuôi `.apk`, đổi tên bằng PowerShell:
> ```powershell
> Get-ChildItem "Dataset\Malware" -File | Where-Object { $_.Extension -eq "" } | ForEach-Object { Rename-Item $_.FullName "$($_.Name).apk" }
> ```

### 1.2 Chạy extraction

```bash
# Chạy extraction (mất ~1-3 giờ tùy CPU)
cmd /c "py -3.10 -u extract_features.py 2>nul"
```

**Tùy chọn:**
```bash
# Chỉ định số workers
py -3.10 extract_features.py --workers 12

# Chỉ build X/Y từ cache (nếu đã extract xong)
py -3.10 extract_features.py --build
```

**Theo dõi tiến độ** (mở terminal thứ 2):
```powershell
while($true) {
    $done = (Get-Content 'cache\processed.txt' -EA 0 | Measure-Object -Line).Lines
    $err = (Get-Content 'cache\errors.txt' -EA 0 | Measure-Object -Line).Lines
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Done: $done / 4841 | Errors: $err"
    Start-Sleep 10
}
```

**Tính năng Resume:** Nếu script bị dừng giữa chừng, chạy lại lệnh trên — nó sẽ tự bỏ qua các APK đã xử lý.

### 1.3 Kết quả

Sau khi chạy xong, folder `output/` sẽ chứa:
- `X.npy` (~10 MB) — ma trận features
- `Y.npy` (~19 KB) — labels
- `vocabulary.pkl` — từ điển API calls
- `metadata.pkl` — metadata

---

## Bước 2: Training

> ✅ **Chạy được trên bất kỳ máy nào** — chỉ cần có folder `output/` (không cần APK files).

```bash
py -3.10 train.py
```

### Cấu hình training (sửa trong `train.py`):

| Tham số | Giá trị mặc định |
|---------|-------------------|
| Epochs | 50 (EarlyStopping sẽ dừng sớm) |
| Batch size | 32 |
| Learning rate | 0.001 |
| Folds | 5 |
| Optimizer | Adam |
| Loss | Binary Cross-Entropy |

### Output:
- `models/cnn_gru_fold_1.keras` ... `fold_5.keras` — Saved models
- `logs/results.txt` — Kết quả tổng hợp

---

## Bước 3: Evaluation (Optional)

```bash
py -3.10 evaluate.py
```

Tạo biểu đồ trong folder `plots/`:
- `fold_metrics.png` — Accuracy/Loss per fold

---

## 📊 Kết Quả Kỳ Vọng

Theo paper gốc (trên Drebin CSV):

| Experiment | Accuracy |
|------------|----------|
| Basic preprocessing | 98.48% |
| Feature selection (Chi²) | 96.82% |
| Chi² + SMOTE | 97.53% |
| **SMOTE only (best)** | **98.83%** |

> Kết quả thực tế với API call sequences từ raw APK có thể khác do representation khác.

---

## 📚 Tham Khảo

- **Paper**: *Deep Learning-Based Android Malware Detection with CNN-GRU Model* — Harisankar Kalathil Salim, NCI (2024)
- **Dataset**: Drebin (malware) + AndroZoo (benign)
- **Framework**: TensorFlow / Keras
