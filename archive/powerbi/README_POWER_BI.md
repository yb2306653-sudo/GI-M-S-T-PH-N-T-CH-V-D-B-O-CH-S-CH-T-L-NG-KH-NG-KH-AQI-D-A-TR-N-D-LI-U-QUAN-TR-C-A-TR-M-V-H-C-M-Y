# Bộ dựng báo cáo Power BI – CT255 AQI Beijing

## Tình trạng

Đã chuẩn bị **mô hình dữ liệu thực**, các bảng CSV, danh mục measure DAX và thiết kế trang. **Chưa có tệp `.pbix` được mở/kiểm thử bằng Power BI Desktop** vì môi trường tạo dự án không có Power BI Desktop (Windows). Đây là gói nhập và xây báo cáo, không phải `.pbix` hoàn thành.

## 1. Nguồn dữ liệu

Chạy `python export_powerbi.py` trong thư mục dự án. Các file sinh trong `powerbi/data`:

- `FactAQIHourly.csv`: 420.768 mốc trạm–giờ, nồng độ, AQI và cờ hợp lệ.
- `FactForecastTest.csv`: dự báo AQI trên tập test, mỗi dòng là một model/horizon/origin; lưu actual, predicted, abs_error.
- `DimStation.csv`: 12 mã trạm.
- `DimDate.csv`: ngày và các thuộc tính năm/tháng/quý.
- `DataQualityLong.csv`: tỷ lệ thiếu của mỗi chất trên từng trạm.
- `metrics.csv`, `metrics_by_station.csv`, `alerts.csv`, `validation_experiments.csv`: bảng kết quả độc lập.

## 2. Nạp và chỉnh kiểu dữ liệu

Power BI Desktop → **Get Data** → **Text/CSV** (nạp từng file), bấm **Transform Data**:

- `FactAQIHourly[datetime]`, `FactForecastTest[datetime]`, `[target_time]`: Date/Time.
- `FactAQIHourly[date]`, `FactForecastTest[target_date]`, `DimDate[date]`: Date (không phải Date/Time).
- `FactForecastTest[horizon]`: Whole number; `[actual]`, `[predicted]`, `[abs_error]`: Decimal number.
- `FactAQIHourly[aqi_6]`, `[PM2.5]` và nồng độ: Decimal number; `aqi_6_valid`, `raw_6_valid`: True/False.
- `DataQualityLong[missing_rate_pct]`: Decimal number.
- Tách kiểu với **Locale English (United States)** nếu dấu thập phân `.` bị hiểu sai do thiết lập vùng của Windows.
- Không xóa các dòng có giá trị AQI trống khi tính tỷ lệ dữ liệu hợp lệ: mẫu số phải bao gồm cả giờ thiếu.

## 3. Quan hệ (Model view)

- `DimStation[station]` **1 → nhiều** `FactAQIHourly[station]`.
- `DimStation[station]` **1 → nhiều** `FactForecastTest[station]`.
- `DimStation[station]` **1 → nhiều** `DataQualityLong[station]`.
- `DimDate[date]` **1 → nhiều** `FactAQIHourly[date]`.
- `DimDate[date]` **1 → nhiều** `FactForecastTest[target_date]` (nếu cần lọc cùng ngày đích).

Chỉ dùng quan hệ **lọc một chiều** từ dimension sang fact; không nối trực tiếp hai fact theo thời gian (gây nhân bản dự báo). `metrics` chỉ dùng bảng đối chiếu cố định, nên không tự động nối vào `FactForecastTest` để tránh cộng nhầm.

## 4. Các measure DAX

Sử dụng `DAX_MEASURES.txt` (Modeling → New measure). Khi tạo slicer `model`, `horizon` cho bảng dự báo, bật **Single select** để một thời điểm chỉ chọn một mô hình/horizon. Measure MAE, RMSE, R² được tính trực tiếp từ `FactForecastTest`, vì vậy sẽ thay đổi đúng theo trạm/ngày/mô hình/horizon.

Nếu muốn so kết quả test với `results/metrics.csv`, lọc đủ **tất cả 12 trạm**, **không lọc ngày**, cùng model/horizon. Tránh dùng measure MAE trên bảng `metrics.csv` bằng cách lấy trung bình các MAE của trạm, vì số mẫu từng trạm không bằng nhau.

## 5. Năm trang đề xuất

1. **Tổng quan**: KPI AQI trung bình (mô tả), AQI lớn nhất, tỷ lệ AQI ≥151, tỷ lệ giờ AQI hợp lệ; biểu đồ AQI theo ngày, slicer trạm/năm/tháng.
2. **Chất lượng dữ liệu**: bar chart tỷ lệ thiếu theo chất và trạm, bảng số giờ đủ sáu, cờ PM2.5 > PM10.
3. **Phân tích môi trường**: line chart PM2.5/PM10, phân bố mức AQI, chất chi phối, chu kỳ giờ.
4. **Dự báo**: KPI MAE, RMSE, R², % cải thiện, biểu đồ hai đường Actual–Predicted dùng `target_time` và slicer model/horizon.
5. **Cảnh báo**: Precision, Recall, F1, bốn ô TP/FP/FN/TN và heatmap biểu thị nhầm lẫn.

**Caption hình chụp cho báo cáo:** Hình 4-x. Trang tổng quan dashboard Power BI; Hình 4-y. Phân tích chất lượng dữ liệu; Hình 4-z. Phân tích AQI theo chất; Hình 4-a. So sánh sai số dự báo; Hình 4-b. Đánh giá cảnh báo AQI.

## 6. Lưu trữ và chụp minh chứng

Lưu `CT255_AQI_Beijing.pbix` ở thư mục dự án `powerbi`. Chụp ảnh từng trang khi đã kết nối dữ liệu thật, rồi chèn vào Chương 4. Không chụp giao diện HTML rồi ghi là ảnh Power BI.

## 7. Giới hạn

AQI là chỉ số nghiên cứu tính theo VN_AQI trên dữ liệu Bắc Kinh, không phải số đo công bố chính thức. Tổng hợp AQI nhiều trạm chỉ là thống kê mô tả; không dùng `SUM(AQI)` để biểu diễn AQI toàn thành phố.
