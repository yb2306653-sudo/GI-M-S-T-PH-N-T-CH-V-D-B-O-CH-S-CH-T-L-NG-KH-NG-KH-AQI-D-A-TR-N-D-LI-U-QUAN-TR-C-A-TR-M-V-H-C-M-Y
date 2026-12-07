# CT255 – AQI Beijing | BẢN SẠCH DÙNG CHO PHƯƠNG ÁN B

**Đây là mã nguồn + dữ liệu gốc, chưa có mô hình huấn luyện hoặc kết quả demo.**
Không xóa bản V2 cũ; lưu làm đối chiếu và dự phòng. Bản sạch này chạy trong thư mục riêng.

## Trước hết: xác định đúng thư mục

Trong VS Code: **File → Open Folder** chọn đúng thư mục có `hoc_tung_buoc.py`, `app.py`,
`requirements.txt` và `data/`. Ở Terminal PowerShell chạy `dir requirements.txt`;
nếu báo không tìm thấy, đang mở sai thư mục.

## Cài môi trường (chỉ làm 1 lần trên Windows)

Khuyến nghị Python **3.11 hoặc 3.12** để giảm rủi ro thư viện. Máy đang có Python 3.13.5
vẫn có thể thử nhưng nếu `pip install` báo phiên bản không tương thích, hãy dùng Python 3.11/3.12.

```powershell
py -0p
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

**Tuyệt đối không cần cài lại pip chỉ vì có dòng `[notice]` cập nhật pip.**
Kỳ vọng 14 kiểm thử đạt; kiểm thử không chứng minh đã huấn luyện mô hình.

Để dễ nhập lệnh, các ví dụ dưới đây dùng `python` chỉ khi bạn đã kích hoạt venv.
Kích hoạt bằng ` .\.venv\Scripts\Activate.ps1 ` (nếu bị Execution Policy chặn, dùng
đường dẫn ` .\.venv\Scripts\python.exe ` thay cho `python`, không phải đổi chính sách bảo mật).

## Từng bước (làm theo thứ tự)

| Bước | Lệnh chạy trong thư mục dự án | Tạo ra | Đặt vào báo cáo |
|---|---|---|---|
| 1. Kiểm tra dữ liệu | `python hoc_tung_buoc.py 1` | `results/quality_by_station.csv`, `kiem_tra_nguon.json` | Chương 2, bảng chất lượng dữ liệu |
| 2. Tính AQI | `python hoc_tung_buoc.py 2` | `results/hourly.csv`, `quality_overview.csv` | Chương 3 (phương pháp), Chương 4 (phân bố AQI) |
| 3. Tạo mẫu | `python hoc_tung_buoc.py 3 --lookback 24` | `samples_overview.csv`, `samples_summary.csv` | Chia tập train/validation/test |
| 4. Thử nghiệm validation | `python hoc_tung_buoc.py 4` | `validation_experiments.csv` | Ảnh hưởng look-back 6/12/24 |
| 5. Huấn luyện & test | `python hoc_tung_buoc.py 5 --mode full --max-train-rows 0 --lookback 24` | `models/*.joblib`, `metrics.csv`, `predictions.csv`, `alerts.csv`, ... | Bảng MAE/RMSE/R² và cảnh báo |
| 6. Vẽ biểu đồ | `python hoc_tung_buoc.py 6` | `results/figures/*.png` | Chương 4 |
| 7. Xuất Power BI | `python hoc_tung_buoc.py 7` | `powerbi/data/*.csv` | Đưa vào Power BI Desktop |

Nếu chưa kích hoạt venv, ví dụ thay:
`python hoc_tung_buoc.py 1` → `.\.venv\Scripts\python.exe hoc_tung_buoc.py 1`.

### Cảnh báo khi huấn luyện chính thức

Lệnh bước 5 có `--max-train-rows 0` dùng **toàn bộ các mẫu train hợp lệ**;
Random Forest có thể cần RAM lớn. Nên chuẩn bị **16 GB RAM** hoặc hơn, đóng ứng dụng khác.
Nếu máy có 8 GB RAM hoặc cần thử nhanh, chạy cấu hình demo trước:

```powershell
python hoc_tung_buoc.py 5 --mode fast --max-train-rows 35000
```

**Kết quả demo không được ghi là kết quả huấn luyện toàn bộ dữ liệu.**
Khi đã chọn look-back bằng validation, chạy lại bước 3 và bước 5 với cùng `--lookback`.
Chú ý: kết quả bảng `metrics.csv` của mỗi lần chạy sẽ bị ghi đè; hãy sao lưu
kết quả chính thức trước khi thử cấu hình khác.

### Sau bước 5 và 6: mở Streamlit

```powershell
python -m streamlit run app.py
```

Trình duyệt: `http://localhost:8501`. Ứng dụng chỉ **phát lại dữ liệu lịch sử**,
không dùng cảm biến trực tuyến. Chụp ảnh giao diện thật để chèn vào Chương 4.

### Sau bước 7: hoàn thiện Power BI

Mở `powerbi/README_POWER_BI.md`, nhập CSV đã xuất và dùng các measure trong
`powerbi/DAX_MEASURES.txt`. Cần **Power BI Desktop trên Windows** để tự lưu `.pbix`.
Dự án nguyên sơ này chưa có `.pbix`.

## Bạn nên giữ lại những gì?

Giữ toàn bộ `src/`, `run.py`, `hoc_tung_buoc.py`, `tests/`, `requirements.txt`,
`data/beijing_uci_source.zip`, `powerbi/DAX_MEASURES.txt`, và sau khi chạy là
`results/*.csv`, `results/figures/*.png`, `models/*.joblib`, file `.pbix`.

Không cần giữ `.venv` hoặc `__pycache__` khi bàn giao cuối: chúng có thể tạo lại.
Không xóa dữ liệu gốc hay code khi dọn thư mục.

Đọc tiếp `01_DANH_SACH_FILE_TRANG_THAI.md` để hiểu từng file trước khi chạy.
