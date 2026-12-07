# Minh chứng cần đưa vào Chương 4

Chỉ báo cáo kết quả **sau khi chạy lại** bằng đúng cấu hình sẽ nộp. Không sao chép điểm số từ bộ dữ liệu khác.

| Vị trí trong báo cáo | Tệp / thao tác | Hình hoặc bảng cần chèn |
|---|---|---|
| 4.1 | `run_config.json`, `training_log.csv` | Bảng cấu hình, phiên bản phần mềm và thời gian chạy |
| 4.2 | `quality_by_station.csv`, `quality_overview.csv` | Bảng tỷ lệ thiếu, hình heatmap thiếu dữ liệu 12 trạm × 6 chất |
| 4.2 | `hourly.csv` | Hình phân bố AQI, diễn biến tại 2 trạm, tỷ lệ AQI>=151 |
| 4.3 | `metrics.csv` | Bảng MAE/RMSE/R²/% cải thiện theo mô hình và horizon |
| 4.3 | `predictions.csv` | Hình actual vs predicted; histogram sai số trên test |
| 4.3 | `metrics_by_station.csv` | Biểu đồ MAE theo 12 trạm và mốc +1/+6 |
| 4.3 | `feature_importance.csv` | Biểu đồ 15 đặc trưng quan trọng nhất (không suy ra nhân quả) |
| 4.3 | `alerts.csv` | Bảng TP FP FN TN, Precision Recall F1 (AQI >=151) |
| 4.4 | `streamlit run app.py` | Ảnh 5 tab và bộ lọc: tổng quan, phân tích, dự báo, cảnh báo, phát lại |
| 4.4 | Power BI `.pbix` | Ảnh dashboard BI với các bộ lọc và KPI tương ứng |

## Kịch bản trình diễn

1. Chạy `python -m pytest -q`, cho thấy các kiểm thử.
2. Chạy `python run.py --mode fast` hoặc hiển thị log đã lưu.
3. Streamlit: chọn Aotizhongxin, 01/07/2016–31/07/2016, xem diễn biến AQI.
4. Tab Dự báo: chọn 1h rồi 6h, so sánh Persistence, RF, XGBoost trên cùng test.
5. Tab Cảnh báo: minh họa precision, recall, F1 của ngưỡng 151.
6. Tab Phát lại: chọn một giờ và dự báo từ model joblib, chỉ dùng dữ liệu lịch sử.
7. Power BI: xem các KPI, xu hướng theo trạm, chất lượng dữ liệu, sai số mô hình.

## Thử nghiệm mở rộng

- `--lookback 6/12/24` dùng cùng ranh giới thời gian. Cần chuẩn bị cùng tập origin nếu muốn kết luận tác động độ dài lookback khách quan.
- So sánh nhóm đặc trưng: chỉ AQI lag, thêm thời tiết, thêm mã trạm. Phải giữ tập mẫu test chung.
- `--include-pm25` dự báo PM2.5 riêng (µg/m³) đối chiếu với dự báo AQI.
- Tìm tham số trên validation, báo cáo test duy nhất sau chọn. Không dùng kết quả test để tối ưu.
