# MỤC LỤC FILE – ĐÃ LÀM GÌ / CẦN CHẠY GÌ

Đây là **bản nguyên sơ**: phần mã đã được viết và kiểm tra cú pháp/kiểm thử,
còn các kết quả train, hình thực nghiệm và file PBIX chưa được sinh ra trong bản này.

| File/thư mục | Dùng để làm gì | Trạng thái khi nhận bản sạch | Khi nào chạy / dùng |
|---|---|---|---|
| `data/beijing_uci_source.zip` | Dữ liệu gốc 12 trạm, tải từ UCI | **Đã có** | Không sửa/xóa |
| `data/manifest.json` | Thông tin nguồn, dấu vết dữ liệu | **Đã có** | Truy xuất nguồn |
| `src/data.py` | Đọc/kiểm định nguồn | **Đã viết** | Bước 1 và 2 gọi tự động |
| `src/aqi.py` | Nowcast, AQI thành phần và tổng hợp | **Đã viết** | Bước 2 gọi tự động |
| `src/features.py` | Lag, rolling, các tập thời gian | **Đã viết** | Bước 3 và 5 gọi tự động |
| `src/train.py` | RF, XGBoost, baseline, đánh giá | **Đã viết** | Bước 5 gọi tự động |
| `hoc_tung_buoc.py` | Lệnh chạy 7 giai đoạn | **Mới bổ sung, chưa chạy bản chính thức** | Chạy lần lượt 1→7 |
| `run.py` | Lệnh gộp tất cả (fast/full) | **Đã viết** | Không cần dùng khi học từng bước |
| `experiments.py` | Đối chiếu look-back validation | **Đã viết** | Bước 4 |
| `predict.py` | Dự báo 1 trạm / một thời điểm | **Đã viết** | Dùng sau bước 5 |
| `app.py` | Ứng dụng Streamlit | **Đã viết, chưa kiểm tra trên máy bạn** | Chạy sau bước 5 |
| `make_figures.py` | 6 hình cơ bản Chương 4 | **Đã viết** | Bước 6 |
| `make_report_figures.py` | 5 hình thực nghiệm bổ sung | **Đã viết** | Bước 6 sau bước 4 |
| `export_powerbi.py` | Fact/dimension CSV | **Đã viết** | Bước 7 |
| `create_offline_dashboard.py` | Tạo HTML demo không cần Streamlit | **Đã viết** | Tùy chọn sau bước 5 |
| `powerbi/DAX_MEASURES.txt` | Công thức KPI trong Power BI | **Đã có** | Sau bước 7 |
| `powerbi/README_POWER_BI.md` | Hướng dẫn Power BI | **Đã có** | Sau bước 7 |
| `assets/workflow.png` | Sơ đồ minh họa quy trình | **Đã có** | Chèn vào báo cáo |
| `tests/` + `pytest.ini` | Kiểm tra hàm Python | **Đã viết** | Chạy trước các bước |
| `models/` | Lưu mô hình .joblib | **Trống** | Sinh ra sau bước 5 |
| `results/` | Lưu CSV, biểu đồ, config | **Trống** | Sinh dần ở bước 1–6 |
| `powerbi/data/` | Dữ liệu để nhập Power BI | **Trống** | Sinh sau bước 7 |
| `requirements.txt` | Các thư viện cần cài | **Đã có** | Cài một lần |
| `start_demo_windows.bat` | Lệnh mở demo nhanh | **Đã có** | Chỉ dùng sau khi có results/ |

## Không có sẵn trong bản sạch

- `models/*.joblib` (mô hình huấn luyện), `results/hourly.csv`, `results/predictions.csv`,
  `results/metrics.csv`, `results/figures/*.png`.
- `demo_offline_AQI.html` (có thể tạo khi hoàn thiện).
- File Power BI `.pbix` và ảnh chụp Streamlit trên máy Windows.
- Kết quả định lượng Chương 4 của **lần huấn luyện chính thức trên máy bạn**.

## Phân biệt 4 mức kiểm chứng

1. **Mã đã viết** không đồng nghĩa đã chạy trên máy bạn.
2. **Kiểm thử 14 bài** chứng minh một số hàm/logic, không chứng minh mô hình đã huấn luyện đầy đủ.
3. **Huấn luyện fast giới hạn 35.000 mẫu** chỉ là thực nghiệm minh họa.
4. **Huấn luyện full `--max-train-rows 0`** dùng toàn train; kết quả chính thức phụ thuộc
   phiên bản thư viện, cấu hình và dữ liệu. Không dùng kết quả V2 demo ghi là chính thức.

## Nhắc về phương pháp

- `lookback` 6/12/24 được so sánh bằng validation trước khi chốt cấu hình.
- Dữ liệu test chỉ dùng đánh giá cuối cùng, không dùng để điều chỉnh tham số.
- `src/train.py` hiện fit mô hình trên **train**; validation để đánh giá/tìm cấu hình, chưa
  có bước huấn luyện lại trên train+validation. Không tuyên bố có bước này nếu chưa viết code.
- Script `run.py` mặc định giới hạn 35.000 mẫu ở `fast` và 100.000 mẫu ở `full`; phải đặt
  `--max-train-rows 0` để dùng hết tập train.
