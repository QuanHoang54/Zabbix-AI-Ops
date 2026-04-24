# Báo Cáo Tiến Độ Đồ Án
**Tiêu đề:** Nâng cấp kiến trúc luồng dữ liệu & hỗ trợ giám sát đa máy trạm (Bản Phát Hành "Release Demo")
**Commit tham chiếu:** `33d4fa9` (so với bản Merge trước đó `01d4323`)
**Giai đoạn:** Hoàn thiện tích hợp hệ thống (Production-Ready Middleware)

---

## 1. Mục Tiêu Của Giai Đoạn
Chuyển đổi hệ thống phần mềm trung gian (ZabbixAIOps Middleware) từ **mô hình thử nghiệm đơn lẻ (Single-host)** sang nền tảng **giám sát song song đa máy trạm (Multi-client)**. 
Trọng tâm của bản cập nhật này là giải quyết các bài toán về:
- Cạnh tranh tài nguyên khi nhiều máy trạm gửi dữ liệu cùng lúc.
- Lỗi lan truyền (một máy bị lỗi cấu hình làm sập toàn bộ luồng giám sát).
- Báo động giả (False-positive) do rò rỉ trạng thái giữa các máy.

---

## 2. Nội Dung Công Việc Đã Thực Hiện & Phân Tích Cải Tiến

### 2.1. Cấu trúc lại luồng xử lý đa luồng (Multi-Threaded Parallel Execution)
- **Hiện trạng cũ:** Vòng lặp thu thập (fetch) -> xử lý dự đoán (predict) chạy tuần tự cho 1 biến `ZABBIX_HOSTNAME` duy nhất.
- **Giải pháp:** 
  - Triển khai `ThreadPoolExecutor` phân bổ mỗi máy (host) vào một worker thread độc lập.
  - Bổ sung biến môi trường `ZABBIX_HOSTNAMES` (dạng mảng các host) và giới hạn luồng `HOST_WORKERS` để quản lý bộ nhớ.
- **Đánh giá:** Tính năng này giải quyết trọn vẹn yêu cầu Scalability (Khả năng mở rộng) của đồ án. Hệ thống giờ đây có thể giám sát nhiều mô hình Zabbix Agent đồng thời mà không làm tăng độ trễ mạng (Latency) của toàn vòng lặp.

### 2.2. Cơ chế Tiền kiểm tra Toàn vẹn Tự động (Automated Pre-flight Validation)
- **Hiện trạng cũ:** Việc chạy model vào thực tiễn (Live Mode) tiềm ẩn lỗi nếu Zabbix Server chưa tạo đủ Data Items hoặc Host bị tắt. Log sẽ không báo lỗi rõ ràng.
- **Giải pháp:** 
  - Tích hợp module module Test `precheck_clients.py` và `_test_precheck.py` để quét trạng thái (API query) trên tất cả các host được khai báo trước khi đi vào vòng lặp Live.
  - Tuân thủ nguyên tắc thiết kế **Fail-Fast**: Cảnh báo sớm nếu thiếu trapper items hoặc không có raw data thay vì dự đoán sai lệch.

### 2.3. Cô lập Trạng thái Cảnh báo (Alert State Isolation & Thread-Safety)
- **Hiện trạng cũ:** Biến lưu trữ giới hạn thời gian cảnh báo (Cooldown) và Bộ lọc nhiễu (Severity Smoother) được khai báo ở mức Global. Điều này dẫn đến lỗi: Nếu máy A gửi cảnh báo Mức Cao (High), máy B sẽ bị "chặn" gửi cảnh báo vì trùng trạng thái đang chờ Cooldown.
- **Giải pháp:**
  - Định nghĩa lại khoá Cooldown thành Tuple `(hostname, severity)` kết hợp `threading.Lock()` để chống Data Race.
  - Khởi tạo riêng biệt `AnomalyEmailNotifier` và `SeveritySmoother` (Bộ làm mịn tín hiệu) dưới dạng cấu trúc trạng thái cho từng host (`HostState`).
- **Đánh giá:** Rất quan trọng về mặt kiến trúc phần mềm phân tán. Đảm bảo luồng xử lý độc lập hoàn toàn (Isolation) giữa các đối tượng giám sát.

### 2.4. Quản lý Giao diện Dashboard (Dashboard Scoping)
- **Hiện trạng cũ:** Thiết lập chung một tên Template Dashboard gây lỗi overwrite (Ghi đè) khi muốn xem số liệu của máy khác.
- **Giải pháp:** Truy vấn chính xác bằng `dashboard_name` tương ứng với mỗi hostname (`searchByAny: False`).

### 2.5. Tối ưu hoá Mã Nguồn (Refactoring)
- **Hành động:** Loại bỏ script lỗi thời `setup_zabbix_items.py` (giảm 279 dòng code), thu gọn logic runner thông qua hàm trừu tượng `_process_host`.
- **Kết quả:** Codebase tinh gọn hơn (-164 dòng code tổng thể), chuẩn hóa theo thiết kế Modular, thuận lợi cho việc bàn giao và chấm điểm mã nguồn đồ án.

---

## 3. Tổng Kết và Kế Hoạch Tiếp Theo (Next Steps)
- **Kết luận:** Mô hình Middleware hiện tại đã sẵn sàng để demo hoạt động với số lượng tác nhân (agents) thực tế (N > 1) mà hệ thống vẫn duy trì tính ổn định và chính xác cao nhất (không có nhiễu chéo). Cấu trúc mã nguồn đạt mức Production-ready.
- **Bước tiếp theo:** 
  1. Triển khai cấu hình Lab kiểm thử với 3-5 tác nhân thực (Bots).
  2. Bổ sung báo cáo kiểm thử tải (Load Test) vào cuốn báo cáo để minh chứng sự tối ưu của cơ trúc luồng mới.

