# 📋 BÁO CÁO DỰ ÁN: ZabbixOpsML — Phát hiện bất thường hệ thống bằng AI/ML

> **Ngày tạo:** 28/04/2026  
> **Repository:** `dinhphattoan/ZabbixOpsML`  
> **Nhánh chính:** `main`

---

## 📌 1. Tổng quan dự án

**ZabbixOpsML** là hệ thống **phát hiện bất thường (anomaly detection) và phân loại tấn công mạng** dựa trên dữ liệu giám sát hệ thống từ **Zabbix** — một nền tảng monitoring phổ biến trong quản trị hệ thống.

### Mục tiêu chính
| Mục tiêu | Mô tả |
|---|---|
| **Phát hiện bất thường** | Xác định khi nào hệ thống hoạt động "không bình thường" so với baseline |
| **Phân loại tấn công** | Xác định *loại* tấn công cụ thể (DDoS, Brute Force, SQL Injection,...) |
| **Hoạt động real-time** | Middleware liên tục lấy dữ liệu từ Zabbix API, phân tích và cảnh báo |
| **Cảnh báo tự động** | Gửi kết quả về Zabbix dashboard + email khi phát hiện mối đe dọa |

### Kiến trúc tổng thể

```
Zabbix Agent (trên server)  →  Zabbix Server (thu thập metrics)
        ↓
   ZabbixOpsML Middleware (lấy data qua Zabbix API mỗi 60s)
        ↓
   Preprocessing Pipeline (chuẩn hóa, tạo sliding window)
        ↓
   ┌─── LSTM Autoencoder ──→ Reconstruction Error ──→ Bất thường? (Có/Không)
   │         ↓ (nếu bất thường)
   └─── XGBoost Classifier ──→ Loại tấn công + Confidence Score
   │         ↓ (bổ trợ)
   └─── Isolation Forest ──→ Anomaly Score phụ trợ
        ↓
   Zabbix Trapper (gửi kết quả) + Email Alert + Dashboard
```

---

## 📌 2. Giải thích chi tiết từng thành phần

### 2.1. Các mô hình ML (`src/models/`)

#### 🧠 2.1.1. LSTM Autoencoder (`lstm_autoencoder.py`) — Mô hình chính

**Vai trò:** Phát hiện bất thường dựa trên **reconstruction error** (lỗi tái tạo).

**Nguyên lý hoạt động:**
- Mô hình được huấn luyện để **tái tạo (reconstruct)** dữ liệu đầu vào "bình thường"
- Khi gặp dữ liệu bất thường → mô hình **không thể tái tạo tốt** → reconstruction error **cao**
- Nếu error > ngưỡng (threshold) → **đánh dấu là bất thường**

**Kiến trúc:**
```
Input (10 timesteps × 21 features)
  ↓
Encoder LSTM Layer 1: input_size=21 → hidden=64
  ↓
Encoder LSTM Layer 2: hidden=64 → hidden=32
  ↓ (lấy hidden state cuối)
Dropout (0.2) → Bottleneck Linear(32 → 32) + ReLU
  ↓
Repeat latent vector × 10 timesteps
  ↓
Decoder LSTM Layer 1: input=32 → hidden=32
  ↓
Decoder LSTM Layer 2: hidden=32 → hidden=64
  ↓
Dropout (0.2) → Output Linear(64 → 21)
  ↓
Output (10 timesteps × 21 features) — reconstructed input
```

**Tại sao dùng LSTM Autoencoder?**
- **LSTM** giỏi nắm bắt phụ thuộc thời gian (temporal dependencies) trong dữ liệu time-series
- **Autoencoder** học nén thông tin → chỉ giữ lại "pattern bình thường" → dữ liệu lạ sẽ bị tái tạo kém
- Kết hợp cả hai = phù hợp nhất cho anomaly detection trên time-series monitoring

#### 🌲 2.1.2. XGBoost Classifier (`xgboost_classifier.py`) — Phân loại tấn công

**Vai trò:** Khi LSTM phát hiện bất thường, XGBoost xác định **loại tấn công cụ thể**.

**12 lớp phân loại:**

| # | Loại | Mô tả |
|---|---|---|
| 0 | `normal` | Hoạt động bình thường |
| 1 | `cryptominer` | Đào tiền ảo trái phép (CPU cao bất thường) |
| 2 | `ddos_flood` | Tấn công DDoS (SYN flood, network flood) |
| 3 | `data_exfiltration` | Rò rỉ dữ liệu (net_out cao, disk_read cao) |
| 4 | `ransomware` | Mã hóa tống tiền (disk I/O cao, CPU cao) |
| 5 | `memory_leak` | Rò rỉ bộ nhớ (mem_used tăng dần liên tục) |
| 6 | `fork_bomb` | Fork bomb (proc_num tăng vọt) |
| 7 | `brute_force` | Dò mật khẩu (auth_fail_count cao) |
| 8 | `disk_failure` | Lỗi ổ đĩa (disk I/O bất thường) |
| 9 | `heavy_transfer` | Truyền dữ liệu lớn (network I/O cao) |
| 10 | `sql_injection` | SQL Injection (http_sqli_pattern_count cao) |
| 11 | `slow_http` | Slow HTTP attack (request rate bất thường) |

**Cơ chế Baseline-aware Gating:**  
XGBoost không chỉ dựa vào confidence score mà còn kiểm tra **signature features** của từng loại tấn công. Ví dụ:
- `ddos_flood`: yêu cầu `tcp_syn_recv` phải cao (>1.5σ) **VÀ** (`net_in` hoặc `net_out` hoặc `tcp_established` cao)
- `brute_force`: yêu cầu `auth_fail_count` > 2.0σ
- Nếu signature không khớp → hạ cấp prediction (tránh false positive)

#### 🌳 2.1.3. Isolation Forest (`isolation_forest.py`) — Phát hiện bổ trợ

**Vai trò:** Phương pháp anomaly detection thống kê bổ trợ, không phụ thuộc LSTM.

**Cách hoạt động:**
- Trích xuất 4 đặc trưng thống kê cho mỗi window: **mean, std, max, min** × 21 features = 84 features
- Isolation Forest tìm các điểm dữ liệu "cô lập" (dễ bị tách ra) = bất thường

---

### 2.2. Pipeline tiền xử lý (`src/pipeline/preprocessing.py`)

**Lớp chính:** `ZabbixPreprocessingPipeline`

**Các bước xử lý:**

| Bước | Chức năng | Chi tiết |
|---|---|---|
| 1. **Column Mapping** | Đổi tên cột Zabbix raw → tên thân thiện | `system.cpu.util[,user]` → `cpu_user_pct` |
| 2. **Feature Derivation** | Tính các feature dẫn xuất | `mem_used_pct = (total - available) / total × 100` |
| 3. **Missing Values** | Xử lý giá trị thiếu | Forward-fill → Back-fill (ffill/bfill) |
| 4. **Scaling** | Chuẩn hóa StandardScaler | Fit trên train, transform trên val/test |
| 5. **Sliding Window** | Tạo chuỗi time-series | 10 timesteps × 21 features cho mỗi sample |
| 6. **Temporal Split** | Chia dữ liệu theo thời gian | 70% train / 15% val / 15% test (KHÔNG shuffle) |

**21 Feature columns:**

```
Base system (11):     cpu_user, cpu_system, cpu_iowait, cpu_idle,
                      mem_used, swap_used, disk_used,
                      disk_read_rate, disk_write_rate, net_in, net_out

Network/Process (6):  tcp_established, tcp_syn_recv, tcp_time_wait,
                      proc_num, ctx_switches, auth_fail_count

Apache HTTP (4):      http_sqli_pattern_count, http_5xx_count,
                      http_4xx_count, http_req_rate
```

---

### 2.3. Middleware — Hệ thống real-time (`src/middleware/`)

| File | Chức năng |
|---|---|
| `runner.py` | Vòng lặp chính: lấy dữ liệu → predict → cảnh báo. Hỗ trợ multi-host song song |
| `predictor.py` | Load model, chạy inference, phân loại mức độ nghiêm trọng (Normal/Warning/High/Disaster) |
| `config.py` | Cấu hình: URL Zabbix, credentials, đường dẫn model, ngưỡng |
| `sender.py` | Gửi kết quả về Zabbix qua Zabbix Sender (trapper items) |
| `email_notifier.py` | Gửi email cảnh báo khi phát hiện bất thường |
| `simulator.py` | Mô phỏng dữ liệu cho demo/testing (không cần Zabbix thật) |
| `baseline.py` | Quản lý baseline hành vi bình thường |
| `report_logger.py` | Ghi log báo cáo theo ngày |

**Luồng hoạt động Middleware:**
```
Mỗi 60 giây:
  1. Lấy metrics từ Zabbix API (hoặc simulate nếu không có kết nối)
  2. Preprocessing: chuẩn hóa → tạo window 10 timesteps
  3. LSTM predict → tính reconstruction error
  4. So sánh error với thresholds:
     - error < warning_threshold   → "Normal" (mức 0)
     - error < high_threshold      → "Warning" (mức 1)
     - error < disaster_threshold  → "High" (mức 2)
     - error ≥ disaster_threshold  → "Disaster" (mức 3)
  5. Nếu bất thường → XGBoost classify loại tấn công
  6. SeveritySmoother: làm mượt kết quả (tránh flicker)
  7. Gửi kết quả → Zabbix Trapper + Email
```

---

### 2.4. Utilities — Công cụ hỗ trợ (`Users/tonydinh/src/utils/`)

| File | Chức năng |
|---|---|
| `synthetic_dataset_seed.py` | Tạo dữ liệu tổng hợp (synthetic) mô phỏng hành vi bình thường. Hỗ trợ nhiều profile: developer, idle, server,... Sử dụng AR(1) process cho temporal correlation |
| `attack_dataset_seed.py` | Tạo dữ liệu tấn công có nhãn (labeled). 12 lớp, calibrated theo baseline thực tế, Cholesky decomposition cho cross-feature correlation, 3 mức intensity (mild/moderate/severe) |
| `visualization_utils.py` | Các hàm vẽ biểu đồ: phân phối feature, correlation heatmap |
| `zabbix_api.py` | Client gọi Zabbix API: lấy metrics, host info |
| `system_specs.json` | Thông số phần cứng máy target (RAM, CPU, disk, NIC capacity) |

---

## 📌 3. Quy trình huấn luyện mô hình

### 3.1. Phase 1: Huấn luyện trên dữ liệu tổng hợp (Synthetic)

**Notebook:** `Users/tonydinh/src/train_lstm_model.ipynb`

```
Bước 1: Tạo dữ liệu synthetic (139 ngày × 1440 mẫu/ngày ≈ 200,160 rows)
Bước 2: Validate chất lượng dữ liệu (phân phối, correlation)
Bước 3: Preprocessing (sliding window, split 70/15/15)
Bước 4: Train LSTM Autoencoder (minimize reconstruction error trên normal data)
Bước 5: Tính anomaly threshold (P95 của validation reconstruction errors)
Bước 6: Lưu model + artifacts
```

**Tại sao dùng synthetic data trước?**
- Dữ liệu Zabbix thật thường ~95% "stale" (lặp lại do caching)
- Synthetic data đa dạng hơn, có nhãn rõ ràng
- Xây dựng baseline mạnh → fine-tune sau với real data

### 3.2. Phase 2: Fine-tuning với dữ liệu thực

- Load model Phase 1 đã train
- Dùng dữ liệu thực từ Zabbix (CSV export hoặc API)
- Learning rate thấp hơn (1e-4 thay vì 1e-3)
- Train ngắn (10-20 epochs) để adapt mà không quên kiến thức cũ

### 3.3. Phase 3: Huấn luyện XGBoost

- Dùng `attack_dataset_seed.py` tạo labeled attack data
- Extract features từ LSTM (latent vector + reconstruction error + window stats)
- Train XGBoost multi-class classifier

---

## 📌 4. Tham số huấn luyện — Giải thích chi tiết

### 4.1. Tham số dữ liệu

| Tham số | Giá trị | Lý do |
|---|---|---|
| `NUM_DAYS` | 139 | ~4.5 tháng dữ liệu, đủ đa dạng mùa/tuần/ngày |
| `FREQ_SECONDS` | 60 | Mặc định Zabbix = 1 phút/lần thu thập |
| `WINDOW_SIZE` | 10 | 10 × 60s = **10 phút** context. Đủ dài để nắm trend ngắn hạn, đủ ngắn để phát hiện nhanh |
| `TRAIN/VAL/TEST` | 70/15/15 | Chuẩn ML. Temporal split (không shuffle) vì time-series |

### 4.2. Tham số kiến trúc model

| Tham số | Giá trị | Lý do |
|---|---|---|
| `ENCODER_UNITS` | [64, 32] | Nén dần: 21 features → 64 → 32 hidden units. Pyramid structure giúp extract hierarchical patterns |
| `DECODER_UNITS` | [32, 64] | Mirror encoder. Giải nén dần từ bottleneck |
| `LATENT_DIM` | 32 | Bottleneck 32-dim: nén 210 giá trị (10×21) thành 32 → buộc model học **chỉ pattern quan trọng** |
| `DROPOUT_RATE` | 0.2 | Regularization 20%: ngăn overfitting nhưng không quá mạnh |
| `N_FEATURES` | 21 | 11 base + 6 network/process + 4 HTTP = 21 metrics |

### 4.3. Tham số training

| Tham số | Giá trị | Lý do |
|---|---|---|
| `LEARNING_RATE` | 1e-3 | LR khởi điểm chuẩn cho Adam optimizer |
| `BATCH_SIZE` | 64 | Cân bằng giữa tốc độ (batch lớn) và gradient chính xác (batch nhỏ) |
| `EPOCHS` | 100 | Giới hạn trên; early stopping sẽ dừng sớm hơn |
| `PATIENCE` | 10 | Dừng nếu val_loss không cải thiện sau 10 epochs liên tiếp |
| `SCHEDULER_FACTOR` | 0.5 | Giảm LR còn 50% khi plateau |
| `SCHEDULER_PATIENCE` | 5 | Đợi 5 epochs trước khi giảm LR |
| `MIN_LR` | 1e-6 | Không giảm LR xuống dưới 1e-6 |
| `GRAD_CLIP_NORM` | 1.0 | Clip gradient max_norm=1.0: chống exploding gradient trong LSTM |

### 4.4. Tham số anomaly detection

| Tham số | Giá trị | Lý do |
|---|---|---|
| `THRESHOLD_PERCENTILE` | 95 (P95) | Top 5% reconstruction error trên validation = bất thường. Cân bằng sensitivity vs false positive |
| P99 | (backup) | Conservative hơn: chỉ 1% bị flag |
| Mean+3σ | (backup) | Dựa trên phân phối Gaussian |

---

## 📌 5. Cấu trúc thư mục dự án

```
ZabbixOpsML/
├── src/                          # Core library (dùng chung)
│   ├── models/                   # Các model ML
│   │   ├── lstm_autoencoder.py   # LSTM Autoencoder (anomaly detection)
│   │   ├── xgboost_classifier.py # XGBoost (attack classification + gating)
│   │   └── isolation_forest.py   # Isolation Forest (anomaly bổ trợ)
│   ├── pipeline/
│   │   └── preprocessing.py      # Pipeline tiền xử lý Zabbix data
│   └── middleware/               # Real-time inference system
│       ├── runner.py             # Main loop (multi-host)
│       ├── predictor.py          # Model loading + inference
│       ├── config.py             # Cấu hình môi trường
│       ├── sender.py             # Gửi kết quả → Zabbix
│       ├── email_notifier.py     # Email cảnh báo
│       ├── simulator.py          # Mô phỏng dữ liệu
│       └── report_logger.py      # Logging báo cáo
│
├── Users/tonydinh/src/           # User workspace
│   ├── train_lstm_model.ipynb    # 📓 Notebook huấn luyện LSTM
│   └── utils/
│       ├── synthetic_dataset_seed.py  # Tạo data bình thường
│       ├── attack_dataset_seed.py     # Tạo data tấn công
│       ├── visualization_utils.py     # Biểu đồ
│       └── zabbix_api.py             # Zabbix API client
│
├── data/captured/                # Dữ liệu thực đã thu thập
├── models/                       # Model artifacts đã train
├── deploy/                       # Cấu hình deploy
├── tests/                        # Unit tests
├── tools/                        # Scripts phân tích & fine-tune
├── reports/                      # Báo cáo tự động
└── docs/                         # Tài liệu
```

---

## 📌 6. Các file script chính (root level)

| File | Mục đích |
|---|---|
| `run_middleware.py` | Khởi chạy middleware real-time |
| `train_xgboost_v2.py` | Huấn luyện XGBoost classifier |
| `train_lstm_v2.py` | Huấn luyện LSTM (script version) |
| `calibrate_thresholds.py` | Tính ngưỡng anomaly từ real data |
| `simulate_ddos.py` | Mô phỏng tấn công DDoS |
| `simulate_brute_force.py` | Mô phỏng tấn công brute force |
| `simulate_sqli.py` | Mô phỏng SQL injection |
| `setup_zabbix_trappers.py` | Cấu hình Zabbix trapper items |
| `setup_zabbix_dashboard.py` | Tạo dashboard Zabbix |
| `evaluate_performance.py` | Đánh giá hiệu năng model |
| `demo_pipeline_inspection.py` | Demo kiểm tra pipeline |
| `generate_report.py` | Tạo báo cáo hiệu năng |
| `capture_attack_data.py` | Thu thập data tấn công thực |
| `collect_normal_data.py` | Thu thập data bình thường thực |

---

## 📌 7. Dependencies

```
torch==2.11.0+cpu      # PyTorch (LSTM Autoencoder)
numpy==2.4.3           # Tính toán số
pandas==3.0.1          # Xử lý DataFrame
scikit-learn==1.8.0    # StandardScaler, Isolation Forest
python-dotenv==1.2.2   # Biến môi trường (.env)
requests==2.32.5       # HTTP requests (Zabbix API)
xgboost                # XGBoost classifier (implied)
matplotlib             # Visualization (implied)
```

---

## 📌 8. Tóm tắt luồng hoạt động End-to-End

```
┌──────────────────────────────────────────────────────────┐
│                    GIAI ĐOẠN HUẤN LUYỆN                   │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  1. Tạo synthetic normal data (139 ngày)                 │
│  2. Preprocessing → sliding windows (10×21)              │
│  3. Train LSTM Autoencoder (minimize MSE trên normal)    │
│  4. Tính threshold P95 từ validation errors              │
│  5. Tạo labeled attack data (12 classes × 3 intensity)   │
│  6. Train XGBoost trên LSTM features + labels            │
│  7. Fine-tune LSTM với real Zabbix data (optional)       │
│  8. Calibrate thresholds với real data                   │
│                                                          │
├──────────────────────────────────────────────────────────┤
│                   GIAI ĐOẠN PRODUCTION                    │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  Mỗi 60 giây, cho MỖI host:                             │
│  1. Fetch metrics từ Zabbix API                          │
│  2. Preprocessing + sliding window                       │
│  3. LSTM → reconstruction error                          │
│  4. error > threshold? → XGBoost classify attack type    │
│  5. Severity smoothing (chống flicker)                   │
│  6. Gửi kết quả: Zabbix Trapper + Email + Report log    │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

---

## 📌 9. Điểm nổi bật của dự án

1. **Multi-model ensemble:** LSTM (anomaly) + XGBoost (classification) + Isolation Forest (bổ trợ)
2. **Baseline-aware gating:** Kiểm tra signature features trước khi tin prediction → giảm false positive
3. **Severity smoothing:** Làm mượt cảnh báo qua sliding window → tránh alarm fatigue
4. **2-phase training:** Synthetic → Fine-tune real data → model robust
5. **Production-ready:** Middleware hoạt động real-time, multi-host, có email alert + Zabbix dashboard
6. **Reproducible:** Seed cố định, artifacts đầy đủ, pipeline save/load

---

*Báo cáo được tạo tự động bởi GitHub Copilot — 28/04/2026*
