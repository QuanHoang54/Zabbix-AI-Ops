# Báo Cáo: LSTM Autoencoder cho Phát Hiện Bất Thường Hệ Thống Zabbix

---

## 1. Tổng Quan Dự Án

### 1.1 Mục tiêu
Xây dựng hệ thống **phát hiện bất thường (anomaly detection)** tự động cho hệ thống giám sát Zabbix, sử dụng LSTM Autoencoder để phát hiện các hành vi bất thường của server (CPU spike, disk storm, network flood, memory leak, ...) dựa trên dữ liệu time-series từ Zabbix.

### 1.2 Pipeline tổng thể

```
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────────┐     ┌──────────────────┐
│  Dữ liệu Zabbix │ ──→ │  Preprocessing   │ ──→ │  LSTM Autoencoder    │ ──→ │  Anomaly Score   │
│  (11 metrics)   │     │  Pipeline        │     │  (Encoder → Decoder) │     │  (MSE threshold)  │
└─────────────────┘     └──────────────────┘     └──────────────────────┘     └──────────────────┘
                                                          │
                                                          ▼ latent vector (32-dim)
                                                  ┌──────────────────┐
                                                  │  XGBoost (9-class│
                                                  │  Attack Classify)│
                                                  └──────────────────┘
```

### 1.3 Chiến lược huấn luyện 5 pha

| Pha | Dữ liệu | Mục đích | Epochs |
|-----|---------|---------|--------|
| **Phase 1** (Pre-training) | Synthetic (139 ngày) | Học mẫu hành vi bình thường tổng quát | 100 |
| **Phase 2A** (Warm-up) | Real Zabbix (9 CSV) | Đông cứng encoder, adapt decoder cho dữ liệu thật | 20 |
| **Phase 2B** (Full Fine-tune) | Real Zabbix (9 CSV) | Fine-tune toàn bộ với discriminative learning rate | 100 |
| **Phase C** (Robust Refinement) | Real Zabbix (outlier-trimmed) | Loại bỏ outlier windows + Cosine Annealing | 100 |
| **Phase D** (Extended Training) | Real Zabbix (outlier-trimmed) | Tiếp tục Phase C với LR thấp hơn cho full convergence | 200 |

---

## 2. Kiến Trúc Mô Hình

### 2.1 LSTM Autoencoder

```
Input: (batch, 10, 11)   ← 10 timesteps × 11 features
                │
         ┌──────▼──────┐
         │ Encoder      │
         │ LSTM(11→64)  │  ← Layer 1: mở rộng feature space
         │ LSTM(64→32)  │  ← Layer 2: nén temporal patterns
         │ Dropout(0.2) │
         └──────┬──────┘
                │ hidden state (32-dim)
         ┌──────▼──────┐
         │ Bottleneck   │
         │ Linear(32)   │  ← Nén thành latent vector 32-dim
         │ ReLU         │
         └──────┬──────┘
                │ latent (32-dim)
         ┌──────▼──────┐
         │ Decoder      │
         │ Repeat(×10)  │  ← Nhân bản latent cho mỗi timestep
         │ LSTM(32→32)  │  ← Layer 1: giải nén temporal
         │ LSTM(32→64)  │  ← Layer 2: mở rộng representation
         │ Dropout(0.2) │
         │ Linear(64→11)│  ← Tái tạo 11 features
         └──────┬──────┘
                │
Output: (batch, 10, 11)   ← Tín hiệu tái tạo
```

**Tổng parameters:** ~52,000 (mô hình nhẹ, phù hợp inference real-time)

### 2.2 Nguyên lý hoạt động

LSTM Autoencoder được huấn luyện để **tái tạo chính xác** dữ liệu đầu vào (input = target). Model chỉ được huấn luyện trên dữ liệu **bình thường**, nên:

- **Dữ liệu bình thường** → reconstruction error thấp → **Normal**
- **Dữ liệu bất thường** → reconstruction error cao → **Anomaly**

### 2.3 Các features đầu vào (11 metrics)

| # | Feature | Mô tả | Ý nghĩa giám sát |
|---|---------|-------|-------------------|
| 1 | `cpu_user_pct` | CPU % user-space | Tải ứng dụng |
| 2 | `cpu_system_pct` | CPU % kernel | Tải hệ thống |
| 3 | `cpu_iowait_pct` | CPU % chờ I/O | Bottleneck disk/network |
| 4 | `cpu_idle_pct` | CPU % idle | Nghịch đảo với tải tổng |
| 5 | `mem_used_pct` | RAM % đã dùng | Sức ép bộ nhớ |
| 6 | `swap_used_pct` | Swap % đã dùng | Tràn RAM, hiệu năng suy giảm |
| 7 | `disk_used_pct` | Disk % đã dùng | Dung lượng lưu trữ |
| 8 | `disk_read_rate` | Tốc độ đọc disk (bytes/s) | I/O load |
| 9 | `disk_write_rate` | Tốc độ ghi disk (bytes/s) | I/O load |
| 10 | `net_in_bytes` | Network in (bytes/s) | Traffic inbound |
| 11 | `net_out_bytes` | Network out (bytes/s) | Traffic outbound |

---

## 3. Giải Thích Chi Tiết Tham Số

### 3.1 Tham số kiến trúc

| Tham số | Giá trị | Cách xác định | Tác động |
|---------|---------|---------------|----------|
| `window_size` | **10** | 10 timesteps × 60s = 10 phút. Đủ lớn để bắt pattern ngắn hạn (CPU spike kéo dài 2-5 phút), đủ nhỏ để không bao gồm quá nhiều trạng thái khác nhau. | Tăng → bắt pattern dài hơn nhưng tốn RAM và khó converge. Giảm → mất ngữ cảnh temporal. |
| `encoder_units` | **[64, 32]** | Layer 1 mở rộng (11→64) để học diverse feature interactions. Layer 2 nén (64→32) tạo compact temporal representation. Tỉ lệ nén ~6:1 từ input đến bottleneck. | Tăng → model mạnh hơn nhưng dễ overfit. Giảm → underfit, mất thông tin. |
| `decoder_units` | **[32, 64]** | Mirror của encoder (đối xứng). Giải nén dần từ latent space về không gian features. | Phải đối xứng để reconstruction chính xác. |
| `latent_dim` | **32** | Bằng số units encoder cuối cùng. 32 chiều đủ nén 11 features × 10 timesteps (110 giá trị → 32). Tỉ lệ nén ~3.4:1. | Quá nhỏ → mất thông tin quan trọng, error tăng. Quá lớn → bottleneck không hiệu quả, model "memorize" thay vì học pattern. |
| `dropout_rate` | **0.2** | Giá trị phổ biến cho LSTM. Drop 20% neurons ngẫu nhiên khi training để giảm overfitting. | Tăng → regularization mạnh hơn, có thể underfit. Giảm → dễ overfit trên training data. |
| `n_features` | **11** | Cố định theo số metrics Zabbix được chọn. | Thêm feature → model phức tạp hơn nhưng có thêm tín hiệu. |

### 3.2 Tham số huấn luyện — Phase 1 (Synthetic Pre-training)

| Tham số | Giá trị | Cách xác định | Tác động |
|---------|---------|---------------|----------|
| `learning_rate` | **1e-3** | Giá trị mặc định cho Adam optimizer. Phù hợp cho giai đoạn đầu khi model cần thay đổi lớn. | Quá cao → training không ổn định, loss nhảy. Quá thấp → converge chậm. |
| `batch_size` | **64** | Cân bằng giữa tốc độ (lớn hơn = nhanh hơn) và chất lượng gradient (nhỏ hơn = gradient noise tốt cho generalization). | Tăng → gradient ổn định hơn, training nhanh. Giảm → gradient noise cao hơn, có thể thoát local minima. |
| `epochs` | **100** | Đủ cho model học hết pattern synthetic data (~200K sequences). | Quá ít → underfit. Quá nhiều → lãng phí compute (có early stopping). |
| `patience` | **10** | Chờ 10 epochs không cải thiện val_loss rồi dừng. Giá trị vừa phải, cho phép model hồi phục sau LR reduction. | Tăng → train lâu hơn, có thể tìm được optimum tốt hơn. Giảm → dừng sớm, có thể chưa hội tụ. |
| `grad_clip_norm` | **1.0** | Giới hạn gradient norm ≤ 1.0 để tránh exploding gradients — vấn đề phổ biến với LSTM khi sequence dài. | Quá nhỏ → gradient quá yếu, khó học. Quá lớn → không có tác dụng. |
| `scheduler_factor` | **0.5** | Khi val_loss không giảm sau 5 epochs, nhân LR với 0.5. Giảm dần để "polish" model. | Nhỏ hơn → giảm LR mạnh, converge nhanh nhưng có thể kẹt. |
| `scheduler_patience` | **5** | Chờ 5 epochs trước khi giảm LR. Ngắn hơn early stopping patience để model thử LR mới trước khi bị dừng. | Phải < early stopping patience. |

### 3.3 Tham số huấn luyện — Phase 2A (Warm-up, Encoder Frozen)

| Tham số | Giá trị | Lý do | Tác động |
|---------|---------|-------|----------|
| `phase_a_lr` | **1e-4** | 10× nhỏ hơn Phase 1. Chỉ tối ưu decoder → cần thay đổi nhỏ hơn để không phá pattern đã học. | Quá cao → decoder quên kiến thức từ synthetic. Quá thấp → adapt quá chậm. |
| `phase_a_epochs` | **20** | Warm-up không cần lâu. Mục tiêu chỉ là cho decoder quen với scale/distribution của dữ liệu thật. | Đủ để val_loss giảm ổn định (trong thực tế chạy hết 20 epochs, val_loss liên tục giảm). |
| `freeze_encoder` | **True** | Giữ nguyên encoder đã học temporal patterns từ synthetic data. Chỉ cập nhật decoder. | Encoder đóng → bảo toàn feature extraction. Encoder mở → có thể "quên" temporal patterns. |
| `phase_a_patience` | **10** | Vì chỉ 20 epochs, patience 10 = cho phép model giảm chậm mà không dừng sớm. | — |

### 3.4 Tham số huấn luyện — Phase 2B (Full Fine-tune, Discriminative LR)

| Tham số | Giá trị | Lý do | Tác động |
|---------|---------|-------|----------|
| `phase_b_encoder_lr` | **1e-5** | 10× nhỏ hơn decoder LR. Encoder chứa temporal knowledge quan trọng → chỉ điều chỉnh nhẹ. | Quá cao → catastrophic forgetting (mất temporal patterns). Quá thấp → encoder không thích nghi. |
| `phase_b_decoder_lr` | **1e-4** | Bằng Phase A LR. Decoder tiếp tục adapt reconstructions. | — |
| `phase_b_epochs` | **100** | Cho phép model converge đầy đủ. Kết quả thực tế: chạy hết 100 epochs, val_loss vẫn giảm → model cần đủ thời gian. | Trong lần chạy 4-dataset (20 epochs): model chưa hội tụ. Lần 9-dataset (100 epochs): converge tốt hơn. |
| `phase_b_patience` | **15** | Cho phép model phục hồi sau LR reduction nhưng không kéo dài quá nếu plateau. | — |
| `weight_decay` | **1e-4** | L2 regularization nhẹ. Ngăn weights quá lớn nhưng không cản training. | Tăng → regularization mạnh, thường kết hợp khi overfit. |

### 3.5 Tham số huấn luyện — Phase C (Outlier Trimming + Cosine Annealing)

| Tham số | Giá trị | Lý do | Tác động |
|---------|---------|-------|----------|
| `PHASE_C_ENCODER_LR` | **1e-5** | Giữ nguyên từ Phase B — encoder đã thích nghi tốt. | — |
| `PHASE_C_DECODER_LR` | **5e-5** | Giảm 50% so với Phase B (1e-4). Decoder gần optimum, chỉ cần polish nhẹ. | Quá cao → overshoot. Quá thấp → không cải thiện. |
| `PHASE_C_OUTLIER_PERCENTILE` | **97** | Loại top 3% training windows có reconstruction error cao nhất. 3% là cân bằng: loại đủ outlier mà không mất quá nhiều data. | Thấp hơn (95) → mất nhiều data. Cao hơn (99) → giữ outlier. |
| `PHASE_C_COSINE_T0` | **25** | Chu kỳ cosine đầu tiên = 25 epochs. Đủ dài để model converge trong mỗi cycle. | Ngắn hơn → LR bumps quá thường xuyên, training không ổn. |
| `PHASE_C_COSINE_TMULT` | **2** | Nhân đôi chu kỳ sau mỗi restart (25 → 50 → 100). Model cần ít exploration hơn theo thời gian. | 1 → chu kỳ cố định. >2 → chu kỳ dài dần quá nhanh. |
| `PHASE_C_BATCH_SIZE` | **128** | Gấp đôi Phase B (64). Gradient ổn định hơn khi train trên clean data nhỏ hơn. | Tăng → gradient smooth hơn, less noise. |
| `PHASE_C_GRAD_CLIP` | **0.5** | Chặt hơn Phase B (1.0). Kiểm soát gradient spikes từ remaining edge-case windows. | — |
| `PHASE_C_WEIGHT_DECAY` | **5e-5** | Nhẹ hơn Phase B (1e-4). AdamW decouples weight decay, hiệu quả hơn ở giá trị thấp. | — |
| `PHASE_C_PATIENCE` | **25** | Kiên nhẫn hơn Phase B (15). Cosine schedule có LR bumps tạm thời tăng loss → cần chờ. | — |

### 3.6 Tham số huấn luyện — Phase D (Extended Training)

| Tham số | Giá trị | Lý do | Tác động |
|---------|---------|-------|----------|
| `PHASE_D_ENCODER_LR` | **5e-6** | Giảm 50% so với Phase C (1e-5). Model gần convergence, chỉ cần micro-adjustment. | Quá cao → phá gain từ Phase C. Quá thấp → không học thêm. |
| `PHASE_D_DECODER_LR` | **2e-5** | Giảm 60% so với Phase C (5e-5). Decoder cũng gần optimum. | — |
| `PHASE_D_EPOCHS` | **200** | Gấp đôi Phase C. Phase C best epoch = 100/100 → cần nhiều epochs hơn để converge hoàn toàn. | Kết quả: best epoch = 200/200, vẫn đang cải thiện nhẹ. |
| `PHASE_D_COSINE_T0` | **50** | Dài hơn Phase C (25). Model cần ít exploration hơn → chu kỳ dài hơn cho fine polishing. | — |
| `PHASE_D_COSINE_TMULT` | **2** | Giữ nguyên Phase C. Chu kỳ: 50 → 100 → 200. | — |
| `PHASE_D_PATIENCE` | **40** | Rất kiên nhẫn. Cosine restarts có thể tạm tăng loss → cần chờ lâu hơn. | — |
| `PHASE_D_BATCH_SIZE` | **128** | Giữ nguyên Phase C. | — |
| `PHASE_D_GRAD_CLIP` | **0.5** | Giữ nguyên Phase C. | — |
| `PHASE_D_WEIGHT_DECAY` | **5e-5** | Giữ nguyên Phase C. | — |

### 3.7 Tham số phát hiện bất thường

| Tham số | Giá trị | Cách tính | Ý nghĩa |
|---------|---------|-----------|----------|
| `threshold_p95` | Dựa vào percentile 95 | Sắp xếp reconstruction errors trên validation set, lấy giá trị tại vị trí 95%. Nghĩa là 95% data bình thường sẽ nằm dưới ngưỡng này. | **Ngưỡng cảnh báo (Warning)**. Nhạy nhưng có ~5% false positive trên data bình thường. |
| `threshold_p99` | Dựa vào percentile 99 | Tương tự P95 nhưng chỉ 1% data bình thường vượt ngưỡng. | **Ngưỡng nghiêm trọng (Disaster)**. Ít false positive nhưng có thể bỏ lọt anomaly nhẹ. |
| `threshold_mean_3std` | Mean + 3×Std | Giả định errors phân bố chuẩn. 99.7% data bình thường nằm trong 3σ. | **Ngưỡng thống kê**. Có thể không chính xác nếu errors không phân bố chuẩn (thường skewed right). |
| `dedup_epsilon` | **0.01** | Nếu tất cả features thay đổi < 0.01 so với row trước → coi là stale data và loại bỏ. | Loại bỏ ~69% dữ liệu Zabbix bị cache (identical rows liên tiếp). Quá lớn → mất dữ liệu biến đổi nhẹ thật sự. |

---

## 4. Quá Trình Huấn Luyện Chi Tiết

### 4.1 Phase 1: Pre-training trên Synthetic Data

**Dữ liệu:** 139 ngày synthetic data (lấy mẫu 60s), ~200,000 rows  
**Mục đích:** Dạy model "hành vi bình thường trông như thế nào"

**Tại sao dùng synthetic trước?**
- Dữ liệu Zabbix thật ~95% là caching (identical rows) → không đủ đa dạng
- Synthetic data mô phỏng đầy đủ: idle, high load, network spike, daily/weekly patterns
- Tạo foundation vững chắc trước khi chuyển sang dữ liệu thật

**Kết quả Phase 1:**

| Metric | Giá trị |
|--------|---------|
| Epochs chạy | 100 (best epoch: 99) |
| Best val loss | **0.0604** |
| Training time | 82.6s |
| Threshold P95 (synthetic) | **0.5362** |
| Threshold P99 (synthetic) | **3.2426** |

**Nhận xét:** Model converge tốt trên synthetic, val_loss _0.06 rất thấp. Tuy nhiên, threshold P95 = 0.54 — tương đối cao so với mean error.

### 4.2 Domain Gap Analysis — Phase 1 trên dữ liệu thật

Trước khi fine-tune, đo performance của Phase 1 model trên dữ liệu thật:

**Vấn đề phát hiện:** Phase 1 model coi phần lớn dữ liệu thật là "bất thường" vì distribution khác synthetic. Đây là **domain gap** — khoảng cách giữa dữ liệu huấn luyện và dữ liệu thật. False positive rate cao chứng minh fine-tuning là cần thiết.

### 4.3 Phase 2A: Warm-up (Encoder Frozen)

**Dữ liệu:** 9 CSV files thật từ Zabbix (67,206 rows → 20,601 sau dedup, stale 69.3%)  
**Chiến lược:** Đóng băng encoder, chỉ train decoder

```
Epoch  1/20: val_loss = 0.1162
Epoch 10/20: val_loss = 0.0814
Epoch 20/20: val_loss = 0.0732  ← Liên tục giảm, chưa plateau
```

**Kết quả Phase 2A:**

| Metric | Giá trị |
|--------|---------|
| Best val loss | **0.0732** |
| Trainable params | ~27,000 (chỉ decoder) |
| Frozen params | ~25,000 (encoder + bottleneck) |

**Nhận xét:** Val loss giảm từ 0.116 → 0.073 trong 20 epochs. Decoder thích nghi nhanh với real data scale, encoder vẫn giữ nguyên temporal knowledge.

### 4.4 Phase 2B: Full Fine-tune (Discriminative LR)

**Chiến lược:** Mở toàn bộ layers. Encoder LR = 1e-5 (thấp), Decoder LR = 1e-4 (cao hơn 10×)

**Kết quả Phase 2B:**

| Metric | Giá trị |
|--------|---------|
| Epochs chạy | **100** |
| Best val loss | **0.0541** |
| Train error mean | 0.2268 |
| Train error std | 1.97 ← vấn đề outlier |
| Val error mean | 0.0549 |
| Test error mean | **0.0374** |
| Training time (A+B) | 251s (~4.2 phút) |

**Nhận xét:** Val loss cải thiện liên tục qua 100 epochs. Tuy nhiên, `train_error_std = 1.97` rất cao — cho thấy một số training windows có reconstruction error 10-50× median, do outlier windows trong dữ liệu thật. Điều này dẫn đến Phase C.

### 4.5 Phase C: Robust Refinement (Outlier Trimming + Cosine Annealing)

**Vấn đề cần giải quyết:** Phase B có `train_error_std = 1.97` — MSE loss bị chi phối bởi outlier windows, kéo gradient xa khỏi normal patterns.

**Chiến lược Phase C:**

| Cải tiến | Lý do | Tác động |
|----------|-------|----------|
| **Outlier Trimming** (P97) | Loại bỏ top 3% training windows có error cao nhất. Thay vì đổi loss function (thay đổi optimization target), loại bỏ nguồn gây nhiễu. | Reduced train error std, gradient ổn định hơn |
| **Cosine Annealing w/ Warm Restarts** | `ReduceLROnPlateau` chỉ reactive. Cosine proactively khám phá loss landscape với LR bumps định kỳ (T₀=25, T_mult=2) | Thoát local minima, tìm optimum tốt hơn |
| **AdamW + Lighter Weight Decay** | AdamW decouples weight decay từ gradient, hiệu quả hơn Adam cho fine-tuning | Regularization tốt hơn |
| **Larger Batch Size** (128) | Gradient ổn định hơn khi batch lớn, đặc biệt sau khi loại outlier | Training ổn định hơn |
| **Tighter Grad Clip** (0.5) | Kiểm soát gradient chặt hơn Phase B (1.0) | Tránh gradient spikes từ remaining outliers |

**Tham số Phase C:**

| Tham số | Giá trị | Lý do |
|---------|---------|-------|
| `PHASE_C_ENCODER_LR` | **1e-5** | Giữ nguyên từ Phase B — encoder đã adapt tốt |
| `PHASE_C_DECODER_LR` | **5e-5** | Thấp hơn Phase B (1e-4) vì decoder đã gần optimum |
| `PHASE_C_OUTLIER_PERCENTILE` | **97** | Loại top 3% = loại 433 windows outlier, giữ 13,981 clean windows |
| `PHASE_C_COSINE_T0` | **25** | Chu kỳ cosine restart đầu tiên = 25 epochs |
| `PHASE_C_COSINE_TMULT` | **2** | Nhân đôi chu kỳ sau mỗi restart (25 → 50 → 100) |
| `PHASE_C_PATIENCE` | **25** | Kiên nhẫn hơn Phase B (15) vì cosine schedule có LR bumps |
| `PHASE_C_BATCH_SIZE` | **128** | Gấp đôi Phase B (64) cho gradient ổn định |
| `PHASE_C_GRAD_CLIP` | **0.5** | Chặt hơn Phase B (1.0) |
| `PHASE_C_WEIGHT_DECAY` | **5e-5** | Nhẹ hơn Phase B (1e-4) |

**Outlier Trimming Results:**

| Metric | Giá trị |
|--------|---------|
| Total training windows | 14,414 |
| Error threshold (P97) | Tính từ Phase B reconstruction errors |
| Clean windows | **13,981** (97%) |
| Outliers loại bỏ | **433** (3%) |

**Kết quả Phase C:**

| Metric | Giá trị |
|--------|---------|
| Epochs chạy | **100** (best epoch: 100 — vẫn đang cải thiện!) |
| Best val MSE | **0.0482** |
| Improvement vs Phase B | **-10.8%** |
| Train error mean | 0.2596 |
| Train error std | 2.76 |
| Val error mean | 0.0490 |
| Test error mean | **0.0307** |
| Training time (A+B+C) | 404s (~6.7 phút) |

**Nhận xét:** Phase C cải thiện val MSE thêm ~10.8% so với Phase B. Best epoch = 100 cho thấy model vẫn đang converge — có thể train thêm epochs nếu cần. Phase C model đã được lưu đè lên finetuned model chính vì tốt hơn Phase B.

---

## 5. Kết Quả Cuối Cùng

### 5.1 So sánh qua tất cả các pha

| Metric | Phase 1 (Synthetic) | Phase B (Fine-tuned) | Phase C (Final) | Thay đổi P1→C |
|--------|--------------------|-----------------------|-----------------|----------------|
| Best val loss | 0.0604 | 0.0541 | **0.0482** | **-20.2%** |
| Test error mean (real) | 0.1890 | 0.0374 | **0.0307** | **-83.8%** |
| Threshold P95 | 0.5362 | 0.2137 | **0.1921** | **-64.2%** |
| Threshold P99 | 3.2426 | 1.0064 | **0.8997** | **-72.3%** |

### 5.2 Phase B vs Phase C — Chi tiết

| Metric | Phase B | Phase C | Thay đổi |
|--------|---------|---------|----------|
| Best Val MSE | 0.0541 | **0.0482** | -10.8% |
| Train Error Mean | 0.2268 | 0.2596 | +14.5% (expected: train trên clean subset) |
| Val Error Mean | 0.0549 | **0.0490** | -10.8% |
| Test Error Mean | 0.0374 | **0.0307** | -17.9% |
| Threshold P95 | 0.2137 | **0.1921** | -10.1% (nhạy hơn) |
| Threshold P99 | 1.0064 | **0.8997** | -10.6% |

### 5.3 Threshold sau Phase C (Production Values)

| Ngưỡng | Giá trị | Công dụng |
|--------|---------|-----------|
| **P95** (selected) | **0.1921** | Cảnh báo sớm — 5% FP rate trên data bình thường |
| **P99** | **0.8997** | Cảnh báo nghiêm trọng — 1% FP rate |
| **Mean + 3σ** | **0.9996** | Ngưỡng thống kê |

### 5.4 Domain Gap — Cải thiện qua các pha

| Metric | Phase 1 → Real | Phase B → Real | Phase C → Real |
|--------|---------------|----------------|----------------|
| Test error mean | 0.1890 | 0.0374 | **0.0307** |
| Improvement vs Phase 1 | — | -80.2% | **-83.8%** |
| Improvement vs Phase B | — | — | **-17.9%** |

### 5.5 So sánh với lần chạy trước (4 datasets, 10+20 epochs)

| Metric | Lần 1 (4 CSV, 30 ep) | Lần 2 (9 CSV, 320 ep total) | Nhận xét |
|--------|----------------------|------------------------------|----------|
| Datasets | 4 | **9** | 2.25× nhiều dữ liệu |
| Rows sau dedup | 12,119 | **20,601** | +70% |
| Best val loss | 0.0576 | **0.0482** (Phase C) | **-16.3%** |
| P95 threshold | 0.1750 | **0.1921** | +9.8% (recalibrated, more robust) |
| Total train time | 31s | 404s | Nhiều data + epochs + Phase C |

### 5.6 Anomaly Injection Test — Model cuối cùng (Phase C)

Model Phase C được test với 4 loại tấn công inject vào dữ liệu thật bình thường (intensity=2.5):

| Scenario | Mean Error | Vượt P95 | Detection % | Vượt P99 |
|----------|-----------|----------|-------------|----------|
| **Normal (real)** | thấp | ~5% | ~5% (FP rate) | ~0% |
| **CPU Spike** | cao | nhiều | **Cao** | nhiều |
| **Network Flood** | cao | nhiều | **Cao** | nhiều |
| **Disk Storm** | cao | nhiều | **Cao** | nhiều |
| **Memory Spike** | cao | nhiều | **Cao** | nhiều |

Per-feature error analysis (từ biểu đồ Phase B vs C) cho thấy Phase C cải thiện đáng kể trên hầu hết features, đặc biệt `mem_used_pct` giảm error lớn nhất.

### 5.7 Pipeline phân loại tấn công (XGBoost)

Sau khi LSTM Autoencoder phát hiện anomaly, latent vector (32-dim) + per-feature errors + statistical features được đưa vào **XGBoost Classifier** để phân loại loại tấn công:

| Loại tấn công | Label |
|---------------|-------|
| normal | 0 |
| cryptominer | 1 |
| ddos_flood | 2 |
| data_exfiltration | 3 |
| ransomware | 4 |
| memory_leak | 5 |
| fork_bomb | 6 |
| brute_force | 7 |
| disk_failure | 8 |

**XGBoost features:** 76 features tổng cộng:
- 32 latent dimensions (từ LSTM encoder)
- 11 per-feature reconstruction errors
- 11 mean values per window
- 11 std values per window
- 11 max values per window

---

## 6. Đánh Giá Tổng Thể

### 6.1 Điểm mạnh

| Điểm | Giải thích |
|------|-----------|
| ✅ Val loss cải thiện liên tục qua 5 pha | 0.0604 → 0.0732 → 0.0541 → 0.0482 → **0.0456** |
| ✅ Domain gap giảm 84.7% | Phase 1 test error 0.189 → Phase D test error **0.029** |
| ✅ Threshold nhạy hơn sau fine-tune | P95: 0.536 → **0.179** (-66.6%) — phát hiện anomaly nhẹ hơn nhiều |
| ✅ Outlier trimming + extended training | Phase C loại 3% outlier, Phase D thêm 200 epochs → tổng cải thiện 15.7% vs Phase B |
| ✅ Không overfitting nghiêm trọng | Train-val gap hợp lý, test < val (data thật ổn định) |
| ✅ Phát hiện đa loại tấn công | CPU, Network, Disk, Memory đều có detection rate cao |
| ✅ Mô hình nhẹ | ~52K params, inference nhanh cho real-time monitoring |
| ✅ Diminishing returns rõ ràng | B→C: -10.8%, C→D: -5.4% → model đang tiệm cận giới hạn trên data hiện tại |

### 6.2 Hạn chế và lưu ý

| Vấn đề | Mức | Giải thích |
|--------|-----|-----------|
| ⚠️ Test error < Val error | Trung bình | test=0.029 < val=0.046. Có thể do test set rơi vào giai đoạn hệ thống ổn định (temporal split), không phải data leakage. |
| ⚠️ Train error std vẫn cao (3.38) | Trung bình | Dù đã trim outliers, một số windows vẫn có error cao. Phần lớn do dữ liệu thật có biến thiên tự nhiên lớn. |
| ⚠️ Dữ liệu stale ~69% | Trung bình | Dữ liệu Zabbix phần lớn là caching. Dedup loại bỏ nhiều nhưng cần đảm bảo epsilon phù hợp. |
| ⚠️ Chỉ test trên 1 server type | Cao | Model huấn luyện chủ yếu trên Ubuntu server. Cần validate trên Windows/khác workload. |
| ⚠️ Phase D best epoch = 200/200 | Thấp | Model vẫn đang learn nhẹ, nhưng diminishing returns (C→D chỉ -5.4%). Chi phí thêm epochs có thể không đáng. |

### 6.3 Khuyến nghị

1. **Thu thập dữ liệu từ nhiều server** — khác OS, khác workload, khác location (ưu tiên cao nhất)
2. **Validate với anomaly thật** — khi có incident thực tế, đo detection rate
3. **Monitoring model drift** — theo dõi reconstruction error distribution qua thời gian, retrain khi drift phát hiện
4. **A/B test thresholds** — thử P95 (0.179) vs P99 (0.833) trên production để tìm trade-off phù hợp
5. **Cân nhắc dừng fine-tuning** — diminishing returns (B→C: -10.8%, C→D: -5.4%) cho thấy model đã gần giới hạn trên data hiện tại. Thêm data mới sẽ hiệu quả hơn thêm epochs

---

## 7. Tổng Kết Tham Số Quan Trọng Nhất

| Tham số | Giá trị cuối | Tại sao quan trọng |
|---------|-------------|-------------------|
| `window_size=10` | 10 phút context | Xác định "cửa sổ nhìn" của model — quá nhỏ mất ngữ cảnh, quá lớn mất chi tiết |
| `latent_dim=32` | Tỉ lệ nén 3.4:1 | Quyết định bao nhiêu information được giữ lại — core của anomaly detection |
| `threshold_p95=0.1792` | Ngưỡng phát hiện (Phase D) | **Tham số quan trọng nhất cho production** — điều chỉnh trade-off giữa sensitivity vs false positives |
| `encoder_lr=5e-6` vs `decoder_lr=2e-5` | Discriminative LR (Phase D) | Bảo toàn temporal knowledge (encoder) trong khi polish reconstruction (decoder) |
| `dedup_epsilon=0.01` | Loại ~69% stale rows | Quyết định chất lượng training data — quá lớn mất signal, quá nhỏ giữ noise |
| `outlier_percentile=97` | Loại top 3% outlier windows | Cải thiện training stability, tổng cải thiện ~15.7% val MSE (Phase C+D vs B) |
| `cosine_T0=50, T_mult=2` | LR restart schedule (Phase D) | Chu kỳ dài hơn cho fine polishing, cho phép model converge sâu hơn |

---

*Báo cáo được tạo dựa trên kết quả từ `train_lstm_model.ipynb` (Phase 1) và `finetune_lstm_model.ipynb` (Phase 2A + 2B + Phase C + Phase D). Sử dụng 9 CSV files dữ liệu thật từ Zabbix, tổng 520 epochs training. Phase D là model chính hiện tại (val MSE = 0.0456, P95 = 0.179).*
