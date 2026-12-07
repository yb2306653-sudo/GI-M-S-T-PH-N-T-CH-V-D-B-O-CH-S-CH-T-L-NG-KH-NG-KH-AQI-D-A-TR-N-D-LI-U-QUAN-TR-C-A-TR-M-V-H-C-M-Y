# Hướng dẫn dựng Power BI (đầu ra từ run.py)

**Lưu ý:** Chưa có tệp `.pbix` trong gói này. Thực hiện các bước sau để tạo sản phẩm đúng dữ liệu chạy thực tế, không dựng KPI giả.

## Nạp dữ liệu

Power BI Desktop → Get Data → Text/CSV → chọn `results/hourly.csv`, `results/predictions.csv`, `results/quality_by_station.csv` và `results/metrics.csv`. Sửa kiểu `datetime`, `target_time` sang Date/Time. Đặt tên bảng `Hourly`, `Predictions`, `Quality`, `Metrics`.

Nên tạo bảng chiều `DimStation` = DISTINCT(Hourly[station]) và bảng ngày `DimDate` riêng cho lọc lịch sử. Quan hệ DimStation → Hourly và DimStation → Predictions (một-nhiều). Không nối trực tiếp Hourly với Predictions theo thời gian, vì một origin có nhiều mô hình và horizon, dễ gây nhân bản số liệu. Thay vào đó tạo bộ lọc mô hình và horizon trực tiếp trên Predictions.

## Measure mẫu DAX

```DAX
AQI Trung Binh = AVERAGE(Hourly[aqi_6])
AQI Lon Nhat = MAX(Hourly[aqi_6])
So Gio Co AQI6 = COUNT(Hourly[aqi_6])
So Gio Quan Trac = COUNTROWS(Hourly)
Ty Le AQI6 Hop Le = DIVIDE([So Gio Co AQI6], [So Gio Quan Trac], 0)
So Gio AQI Xau = CALCULATE(COUNTROWS(Hourly), FILTER(Hourly, Hourly[aqi_6] >= 151))
Ty Le Gio Xau = DIVIDE([So Gio AQI Xau], [So Gio Co AQI6], 0)
MAE Du Bao = AVERAGE(Predictions[abs_error])
```

**Không dùng SUM(AQI) làm AQI thành phố.** AQI là thang chỉ số; trung bình giữa các trạm là thống kê mô tả, không phải một chỉ số môi trường chính thức. Tỷ lệ giờ AQI>=151 không đồng nghĩa tỷ lệ vi phạm quy chuẩn nồng độ.

## Trang đề xuất

1. Tổng quan: bộ lọc trạm/ngày, KPI AQI TB, AQI Max, độ đầy đủ, tỷ lệ giờ xấu; diễn biến AQI.
2. Chất lượng dữ liệu: biểu đồ thiếu 6 chất theo trạm, số giờ đủ 6, PM2.5>PM10, cờ vượt breakpoint.
3. Phân tích môi trường: chu kỳ giờ, phân bố AQI, chất chi phối, PM2.5/PM10.
4. Dự báo: chọn model/horizon, biểu đồ actual vs predicted, MAE/RMSE/R² từ `Metrics`, MAE theo trạm.
5. Cảnh báo: nạp `alerts.csv`, chọn horizon/model/split, vẽ precision/recall/F1 và 4 ô nhầm lẫn.

Sau khi hoàn thành, lưu thành `CT255_AQI_Beijing.pbix`, chụp màn hình từng trang làm minh chứng trong báo cáo.
