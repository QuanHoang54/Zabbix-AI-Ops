# Giải Thích Chi Tiết: Fine-Tune LSTM Autoencoder trên Dữ Liệu Zabbix Thực

> **Ngày tạo:** 31/03/2026  
> **Notebook gốc:** `finetune_lstm_model.ipynb`  
> **Mục đích:** Tinh chỉnh (fine-tune) model LSTM Autoencoder đã huấn luyện trên dữ liệu giả lập (synthetic) để hoạt động tốt trên dữ liệu Zabbix thực tế.

---

## Mục Lục

1. [Tổng Quan Chiến Lược](#1-tổng-quan-chiến-lược)
2. [Giải Thích Tham Số Phase A — Khởi Động (Encoder Đóng Băng)](#2-phase-a--khởi-động-encoder-đóng-băng)
3. [Giải Thích Tham Số Phase B — Fine-Tune Toàn Bộ](#3-phase-b--fine-tune-toàn-bộ)
4. [Tham Số Regularization (Chống Overfitting)](#4-tham-số-regularization-chống-overfitting)
5. [Tham Số Dữ Liệu](#5-tham-số-dữ-liệu)
6. [Kiến Trúc Model](#6-kiến-trúc-model)
7. [Hiệu Suất Huấn Luyện Thực Tế](#7-hiệu-suất-huấn-luyện-thực-tế)
8. [Kết Quả Domain Gap](#8-kết-quả-domain-gap)
9. [Ngưỡng Phát Hiện Bất Thường](#9-ngưỡng-phát-hiện-bất-thường)
10. [Tổng Kết Đánh Giá](#10-tổng-kết-đánh-giá)

---

## 1. Tổng Quan Chiến Lược

Model sử dụng phương pháp **Progressive Unfreezing** (mở khóa dần dần) — một kỹ thuật transfer learning phổ biến:

```
Phase 1 (đã hoàn thành trước đó)
  → Huấn luyện LSTM Autoencoder trên dữ liệu synthetic (giả lập)
  → Model học cách hiểu pattern hệ thống ở mức tổng quát

Phase 2 = Fine-Tune (notebook này)
  → Phase A: Đóng băng Encoder, chỉ huấn luyện Decoder
  → Phase B: Mở khóa toàn bộ, dùng learning rate khác nhau cho từng phần
```

**Tại sao chia 2 phase?**
- Encoder đã học cách **trích xuất feature thời gian** (temporal features) từ dữ liệu synthetic
- Nếu huấn luyện tất cả cùng lúc từ đầu → model có thể **quên mất** những gì đã học (catastrophic forgetting)
- Chia 2 phase giúp decoder thích nghi trước, rồi mới tinh chỉnh encoder nhẹ nhàng

---

## 2. Phase A — Khởi Động (Encoder Đóng Băng)

| Tham Số | Giá Trị | Giải Thích | Tác Động |
|---------|---------|------------|----------|
| `phase_a_lr` | **0.0001** (1e-4) | Learning rate (tốc độ học) vừa phải cho decoder. An toàn vì encoder bị đóng băng — không có rủi ro phá hỏng feature đã học. | Quá cao → decoder dao động, không hội tụ. Quá thấp → lãng phí epoch, học quá chậm. Giá trị 1e-4 là **chuẩn phổ biến** trong fine-tuning. |
| `phase_a_epochs` | **10** | Số vòng huấn luyện. 10 vòng là đủ để decoder điều chỉnh output theo phân phối dữ liệu thực. | Val loss giảm đều từ **0.422 → 0.373** qua 10 epoch — cho thấy model đang học ổn định, chưa bị overfitting. |
| `phase_a_patience` | **5** | Cho phép 5 epoch liên tiếp không cải thiện trước khi dừng sớm (early stopping). | Giá trị 5 là **bảo thủ** — cho optimizer có cơ hội thoát khỏi plateau. Thực tế: **KHÔNG BỊ TRIGGER** vì loss liên tục giảm mỗi epoch. |
| `freeze_encoder` | **True** | Đóng băng tất cả tham số encoder và bottleneck. Chỉ decoder được cập nhật. | Bảo vệ khả năng "hiểu" pattern thời gian. Decoder tự do thích nghi output mà không ảnh hưởng encoder. |

### Kết quả thực tế Phase A:
```
Epoch  1: val_loss = 0.4222  (bắt đầu)
Epoch  5: val_loss = 0.3862
Epoch 10: val_loss = 0.3726  (tốt nhất → lưu model)

→ Chạy hết 10 epoch, KHÔNG early stop
→ Val loss giảm 11.7% so với lúc bắt đầu
→ LR giữ nguyên 1e-4 suốt (scheduler không cần giảm)
```

---

## 3. Phase B — Fine-Tune Toàn Bộ (Discriminative LR)

| Tham Số | Giá Trị | Giải Thích | Tác Động |
|---------|---------|------------|----------|
| `phase_b_encoder_lr` | **0.00001** (1e-5) | LR cho encoder thấp hơn decoder **10 lần**. Temporal features quý giá — chỉ cần tinh chỉnh nhẹ, không cần thay đổi lớn. | Tỷ lệ 1:10 (encoder:decoder) là **chuẩn trong discriminative fine-tuning**. Quá cao → phá hỏng feature. Quá thấp → không tận dụng được fine-tuning. |
| `phase_b_decoder_lr` | **0.0001** (1e-4) | Giữ nguyên LR như Phase A. Decoder cần nhiều tự do hơn để tiếp tục thích nghi với biên độ tín hiệu thực. | Decoder tiếp tục học mạnh, encoder chỉ điều chỉnh nhẹ. |
| `phase_b_epochs` | **20** | Dài hơn Phase A vì full fine-tuning với 2 LR khác nhau cần thời gian hội tụ. | Chạy hết 20 epoch. Best model ở epoch 19 — cho thấy model vẫn đang cải thiện. |
| `phase_b_patience` | **5** | Tương tự Phase A. Dừng nếu 5 epoch không cải thiện. | **KHÔNG BỊ TRIGGER** — loss tiếp tục giảm gần như mỗi epoch. |

### Kết quả thực tế Phase B:
```
Epoch  1: val_loss = 0.3702  (tiếp nối từ Phase A)
Epoch 10: val_loss = 0.3614
Epoch 19: val_loss = 0.3525  (tốt nhất → lưu model)
Epoch 20: val_loss = 0.3539  (nhích lên chút)

→ Chạy hết 20 epoch, KHÔNG early stop
→ Val loss giảm thêm 5.4% so với cuối Phase A
→ LR giữ nguyên suốt (encoder 1e-5, decoder 1e-4)
```

---

## 4. Tham Số Regularization (Chống Overfitting)

| Tham Số | Giá Trị | Giải Thích | Tác Động |
|---------|---------|------------|----------|
| `weight_decay` | **0.0001** (1e-4) | **L2 regularization** — phạt các trọng số quá lớn. Rất quan trọng vì dataset thực chỉ có **6,492 dòng** sau dedup (nhỏ). | Giữ trọng số nhỏ gọn, giảm overfitting. Giá trị 1e-4 là chuẩn cho fine-tuning trên dataset nhỏ. |
| `grad_clip_norm` | **1.0** | Cắt gradient nếu norm vượt 1.0. LSTM thường gặp vấn đề **exploding gradient** (gradient bùng nổ). | Ổn định quá trình huấn luyện. Đặc biệt quan trọng khi dataset nhỏ, gradient có thể dao động mạnh. |
| `scheduler_factor` | **0.5** | Khi loss bị "kẹt" (plateau), **giảm LR còn 50%**. | Giúp model thoát khỏi vùng phẳng. Thực tế: **KHÔNG KÍCH HOẠT** — loss luôn giảm nên scheduler không cần can thiệp. |
| `scheduler_patience` | **3** | Đợi 3 epoch không cải thiện trước khi giảm LR. | Ngắn hơn early stopping patience (5) — LR giảm trước, nếu vẫn không cải thiện mới dừng hẳn. Thiết kế hợp lý. |
| `min_lr` | **1e-7** (0.0000001) | Sàn LR tối thiểu. Không cho LR giảm xuống 0. | Đảm bảo model luôn có khả năng học, dù rất chậm. Là mạng lưới an toàn. |

---

## 5. Tham Số Dữ Liệu

| Tham Số | Giá Trị | Giải Thích | Tác Động |
|---------|---------|------------|----------|
| `dedup_epsilon` | **0.01** | Ngưỡng loại bỏ dòng trùng lặp. Nếu tất cả features thay đổi < 0.01 so với dòng trước → loại bỏ. | Dữ liệu Zabbix thực có **~68% dòng trùng** (stale) do caching. Từ 20,089 → **6,492 dòng** sau dedup. Nếu không dedup, model sẽ học reconstruct tín hiệu phẳng — vô dụng. |
| `batch_size` | **64** | Số sample mỗi batch. 64 cân bằng giữa tốc độ và ổn định gradient. | Quá lớn trên dataset nhỏ (6,492 dòng) → ít batch/epoch. Quá nhỏ → gradient ồn. 64 là **chuẩn phổ biến**. |
| `window_size` | **10** | Mỗi sample = 10 bước thời gian liên tiếp. Giữ nguyên từ Phase 1. | Model nhìn 10 điểm dữ liệu liên tiếp để hiểu pattern. Nếu thay đổi → phải huấn luyện lại từ đầu. |
| `train_ratio` | **0.70** | 70% dữ liệu để huấn luyện. | Từ 6,492 dòng → khoảng 4,544 dòng train. |
| `val_ratio` | **0.15** | 15% dữ liệu để validation (đánh giá trong lúc train). | Khoảng 974 dòng val. Dùng để chọn best model và điều chỉnh LR. |
| `test_ratio` | **0.15** | 15% dữ liệu để test (đánh giá cuối cùng). | Khoảng 974 dòng test. Dùng để đánh giá khách quan — model KHÔNG THẤY dữ liệu này khi train. |
| `threshold_percentile` | **95** | Ngưỡng phát hiện bất thường = percentile 95 của lỗi trên validation set. | 5% dữ liệu bình thường sẽ bị coi là bất thường (false positive chấp nhận được). |

---

## 6. Kiến Trúc Model (Giữ Nguyên Từ Phase 1)

```
Input (10 timesteps × 11 features)
    ↓
┌─────────────────────────────────────┐
│ ENCODER                             │
│  LSTM(11 → 64) + Dropout(0.2)       │  ← Trích xuất features thô
│  LSTM(64 → 32) + Dropout(0.2)       │  ← Nén thành biểu diễn nhỏ gọn
│  Linear(32 → 32) [Bottleneck]       │  ← Biểu diễn nén 32 chiều
└─────────────────────────────────────┘
    ↓  (latent vector: 32-dim)
┌─────────────────────────────────────┐
│ DECODER                             │
│  RepeatVector(32 → 10×32)           │  ← Lặp lại cho 10 timesteps
│  LSTM(32 → 32) + Dropout(0.2)       │  ← Giải mã pattern
│  LSTM(32 → 64) + Dropout(0.2)       │  ← Mở rộng chiều
│  Linear(64 → 11)                    │  ← Tái tạo 11 features
└─────────────────────────────────────┘
    ↓
Output (10 timesteps × 11 features)
```

**11 Features giám sát:**

| # | Feature | Ý nghĩa |
|---|---------|---------|
| 1 | `cpu_user_pct` | % CPU dùng cho user process |
| 2 | `cpu_system_pct` | % CPU dùng cho system/kernel |
| 3 | `cpu_iowait_pct` | % CPU chờ I/O (đọc/ghi đĩa) |
| 4 | `cpu_idle_pct` | % CPU rảnh rỗi |
| 5 | `mem_used_pct` | % RAM đã dùng |
| 6 | `swap_used_pct` | % Swap đã dùng |
| 7 | `disk_used_pct` | % Dung lượng đĩa đã dùng |
| 8 | `disk_read_rate` | Tốc độ đọc đĩa |
| 9 | `disk_write_rate` | Tốc độ ghi đĩa |
| 10 | `net_in_bytes` | Lưu lượng mạng vào |
| 11 | `net_out_bytes` | Lưu lượng mạng ra |

---

## 7. Hiệu Suất Huấn Luyện Thực Tế

### 7.1 Tổng quan

| Chỉ số | Giá trị |
|--------|---------|
| Tổng thời gian huấn luyện | **15.4 giây** |
| Phase A epochs chạy | **10/10** (không early stop) |
| Phase B epochs chạy | **20/20** (không early stop) |
| Dữ liệu ban đầu | 20,089 dòng |
| Sau dedup | 6,492 dòng (loại 67.7% dòng trùng) |

### 7.2 Phase A — Quá trình val_loss

```
Epoch  1: ████████████████████████████████████████░░  0.4222
Epoch  2: ███████████████████████████████████████░░░  0.4097
Epoch  3: ██████████████████████████████████████░░░░  0.3995
Epoch  4: █████████████████████████████████████░░░░░  0.3920
Epoch  5: ████████████████████████████████████░░░░░░  0.3862
Epoch  6: ████████████████████████████████████░░░░░░  0.3821
Epoch  7: ███████████████████████████████████░░░░░░░  0.3763
Epoch  8: ███████████████████████████████████░░░░░░░  0.3751
Epoch  9: ███████████████████████████████████░░░░░░░  0.3739
Epoch 10: ███████████████████████████████████░░░░░░░  0.3726  ★ Best
```
**Nhận xét:** Loss giảm đều đặn, không dao động → Encoder frozen hoạt động tốt, decoder thích nghi ổn định.

### 7.3 Phase B — Quá trình val_loss

```
Epoch  1: ███████████████████████████████████░░░░░░░  0.3702
Epoch  5: ██████████████████████████████████░░░░░░░░  0.3657
Epoch 10: █████████████████████████████████░░░░░░░░░  0.3614
Epoch 15: ████████████████████████████████░░░░░░░░░░  0.3565
Epoch 19: ████████████████████████████████░░░░░░░░░░  0.3525  ★ Best
Epoch 20: ████████████████████████████████░░░░░░░░░░  0.3539
```
**Nhận xét:** Loss tiếp tục giảm nhưng chậm hơn Phase A → Encoder đang được tinh chỉnh cẩn thận nhờ LR thấp (1e-5).

### 7.4 MAE (Mean Absolute Error) — Xu hướng

| Giai đoạn | Train MAE đầu | Train MAE cuối | Val MAE đầu | Val MAE cuối |
|-----------|---------------|----------------|-------------|--------------|
| Phase A | 0.4427 | 0.3511 | 0.3365 | 0.2904 |
| Phase B | 0.3452 | 0.2908 | 0.2881 | 0.2783 |

**Nhận xét:** MAE giảm ổn định. Val MAE luôn thấp hơn Train MAE → **KHÔNG BỊ OVERFITTING** (dấu hiệu rất tốt).

---

## 8. Kết Quả Domain Gap (Khoảng Cách Giữa Dữ Liệu Giả Lập và Thực)

### 8.1 So sánh lỗi trên dữ liệu test thực

| Chỉ số | Phase 1 (synthetic) | Phase 2 (fine-tuned) | Cải thiện |
|--------|--------------------|--------------------|-----------|
| **Mean Error (test)** | 0.1021 | **0.0892** | **↓ 12.7%** |
| **Std Error (test)** | — | 0.0842 | — |
| **Val Error Mean** | — | 0.3705 | — |
| **Train Error Mean** | — | 0.2660 | — |

### 8.2 Ý nghĩa

- Phase 1 model (huấn luyện trên dữ liệu giả lập) có mean error **0.1021** khi chạy trên dữ liệu Zabbix thực
- Sau fine-tuning, mean error giảm xuống **0.0892** → cải thiện **12.7%**
- Model hiểu dữ liệu thực tốt hơn → ít false positive hơn → cảnh báo chính xác hơn

---

## 9. Ngưỡng Phát Hiện Bất Thường

### 9.1 So sánh ngưỡng Phase 1 vs Phase 2

| Ngưỡng | Phase 1 (synthetic) | Phase 2 (real) | Thay đổi |
|--------|--------------------|--------------------|----------|
| **P95 (Warning)** | 0.5362 | **1.3307** | +148.2% |
| **Mean+3σ (High)** | 1.9588 | **3.0484** | +55.6% |
| **P99 (Disaster)** | 3.2425 | **5.6230** | +73.4% |

### 9.2 Giải thích tại sao ngưỡng tăng

Ngưỡng tăng lên **KHÔNG phải** vì model kém hơn. Nguyên nhân:

1. **Dữ liệu thực đa dạng hơn dữ liệu synthetic** → phân phối lỗi trải rộng hơn
2. Phase 1 tính ngưỡng trên **validation của synthetic data** (rất sạch, ít biến động)
3. Phase 2 tính ngưỡng trên **validation của real data** (có nhiều biến động tự nhiên)
4. Ngưỡng cao hơn = **ít false positive hơn** trên dữ liệu thực → phù hợp hơn cho production

### 9.3 Cách sử dụng ngưỡng

```
Lỗi tái tạo < 1.3307 (P95)          → BÌNH THƯỜNG ✅
1.3307 ≤ Lỗi < 3.0484 (Mean+3σ)     → CẢNH BÁO ⚠️  (Warning)
3.0484 ≤ Lỗi < 5.6230 (P99)         → CAO 🔶        (High)
Lỗi ≥ 5.6230 (P99)                   → NGHIÊM TRỌNG 🔴 (Disaster)
```

---

## 10. Tổng Kết Đánh Giá

### ✅ Điểm tốt

| Yếu tố | Đánh giá |
|---------|----------|
| **Không overfitting** | Val MAE < Train MAE suốt quá trình huấn luyện |
| **Loss giảm ổn định** | Cả 2 phase đều giảm đều, không dao động |
| **Cải thiện 12.7%** | Domain gap giảm đáng kể trên dữ liệu test thực |
| **Thời gian nhanh** | Chỉ 15.4 giây cho toàn bộ quá trình |
| **LR ổn định** | Scheduler không cần can thiệp → LR ban đầu đã phù hợp |
| **Dedup hiệu quả** | Loại 67.7% dòng trùng → model học từ dữ liệu có ý nghĩa |

### ⚠️ Điểm cần lưu ý

| Yếu tố | Ghi chú |
|---------|---------|
| **Dataset nhỏ** | Chỉ 6,492 dòng sau dedup — có thể cần thêm dữ liệu cho fine-tuning sâu hơn |
| **Chưa early stop** | Cả 2 phase đều chạy hết epoch → có thể thử tăng epoch để xem model còn cải thiện không |
| **Val loss Phase B cuối** | Epoch 20 (0.3539) cao hơn epoch 19 (0.3525) → model gần đạt giới hạn |

### 📊 Tóm tắt hiệu suất

```
╔══════════════════════════════════════════════════════════════╗
║              HIỆU SUẤT MODEL SAU FINE-TUNING                ║
╠══════════════════════════════════════════════════════════════╣
║  Phase A best val loss:  0.3726                              ║
║  Phase B best val loss:  0.3525   (tốt nhất tổng thể)       ║
║                                                              ║
║  Test Error (mean):      0.0892                              ║
║  Test Error (std):       0.0842                              ║
║                                                              ║
║  Domain Gap cải thiện:   12.7%                               ║
║  Ngưỡng P95 (real):      1.3307                              ║
║                                                              ║
║  Tổng thời gian:         15.4 giây                           ║
║  Tổng epochs:            30 (10 + 20)                        ║
╚══════════════════════════════════════════════════════════════╝
```

---

*Tài liệu này được tạo tự động từ kết quả huấn luyện trong `finetuned_artifacts.json` và `finetune_config.json`.*
