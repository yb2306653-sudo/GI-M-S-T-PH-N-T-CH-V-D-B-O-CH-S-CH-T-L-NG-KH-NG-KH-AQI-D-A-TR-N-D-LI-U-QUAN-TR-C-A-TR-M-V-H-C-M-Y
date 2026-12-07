# CT255 AQI Beijing – Dự án sạch, chạy lại từ đầu

**Đọc đầu tiên:** `00_BAT_DAU_O_DAY.md` (lệnh chạy) và
`01_DANH_SACH_FILE_TRANG_THAI.md` (ý nghĩa từng tệp).

Dữ liệu gốc 12 trạm Beijing (UCI). Tính AQI giờ nghiên cứu từ PM2.5, PM10,
SO₂, NO₂, CO và O₃ theo phương pháp VN_AQI (QĐ 1459/QĐ-TCMT), dự báo
+1 giờ và +6 giờ bằng Persistence, Random Forest và XGBoost.

**LƯU Ý:** Mã nguồn được giữ từ V2, nhưng **đã bỏ mô hình, CSV/ảnh đầu ra, HTML demo**
để người thực hiện tự tái lập, không trộn lẫn với kết quả V2 cũ.
File `.pbix` chưa có, phải tạo bằng Power BI Desktop sau khi xuất CSV.

## Danh sách lệnh

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe hoc_tung_buoc.py 1
.\.venv\Scripts\python.exe hoc_tung_buoc.py 2
.\.venv\Scripts\python.exe hoc_tung_buoc.py 3 --lookback 24
.\.venv\Scripts\python.exe hoc_tung_buoc.py 4
.\.venv\Scripts\python.exe hoc_tung_buoc.py 5 --mode full --max-train-rows 0 --lookback 24
.\.venv\Scripts\python.exe hoc_tung_buoc.py 6
.\.venv\Scripts\python.exe hoc_tung_buoc.py 7
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Không chạy nối một lượt nếu chưa hiểu các đầu ra hoặc chưa kiểm tra RAM**.
Ưu tiên làm lần lượt, sau mỗi bước mở CSV/JSON vừa được tạo để đối chiếu.

Nguồn: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
DOI: 10.24432/C5RK5G, giấy phép CC BY 4.0.
