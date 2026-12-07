"""CT255 – Giám sát, phân tích và dự báo AQI trên dữ liệu lịch sử Bắc Kinh.

Chạy trong thư mục dự án:
    python -m streamlit run app.py

Ứng dụng sử dụng dữ liệu nghiên cứu đã xử lý, không phải quan trắc trực tuyến.
"""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.aqi import aqi_level
from src.features import TEST_START, TRAIN_END, VAL_END, VAL_START

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="CT25502-12", layout="wide")

# ------------------------------------------------------------
# HẰNG SỐ GIAO DIỆN
# ------------------------------------------------------------
PALETTE = {
    "Tốt": "#16a34a", "Trung bình": "#eab308", "Kém": "#f97316",
    "Xấu": "#ef4444", "Rất xấu": "#9333ea", "Nguy hại": "#7f1d1d",
    "Không đủ dữ liệu": "#64748b",
}
LEVEL_ORDER = ["Tốt", "Trung bình", "Kém", "Xấu", "Rất xấu", "Nguy hại"]
AQI_BANDS = [(0, 50, "Tốt"), (50, 100, "Trung bình"),
             (100, 150, "Kém"), (150, 200, "Xấu"),
             (200, 300, "Rất xấu"), (300, 500, "Nguy hại")]
HEALTH_ADVICE = {
    "Tốt": "Không khí tốt, phù hợp mọi hoạt động ngoài trời.",
    "Trung bình": "Chấp nhận được; người rất nhạy cảm nên hạn chế hoạt động ngoài trời kéo dài.",
    "Kém": "Nhóm nhạy cảm nên hạn chế thời gian ở ngoài trời.",
    "Xấu": "Mọi người nên giảm hoạt động ngoài trời; nhóm nhạy cảm nên tránh.",
    "Rất xấu": "Nên ở trong nhà và hạn chế tối đa hoạt động ngoài trời.",
    "Nguy hại": "Mức khẩn cấp: nên ở trong nhà, tránh mọi hoạt động ngoài trời.",
}
MODEL_ORDER = ["Persistence", "SeasonalNaive", "RandomForest", "XGBoost"]
MODEL_COLORS = {"Persistence": "#94a3b8", "SeasonalNaive": "#38bdf8",
                "RandomForest": "#22c55e", "XGBoost": "#f97316"}
POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER_LABELS = {"TEMP": "Nhiệt độ", "PRES": "Áp suất", "DEWP": "Điểm sương",
                  "RAIN": "Mưa", "WSPM": "Tốc độ gió", "aqi_6": "AQI"}
WIND_DIRECTIONS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                   "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
FEATURE_NAMES = {
    "day_and_environment": "Ngày + môi trường",
    "AQI_only": "Chỉ AQI",
    "AQI_and_weather": "AQI + thời tiết",
}
FEATURE_LABELS = {
    "PM2.5": "PM2.5 hiện tại", "PM10": "PM10 hiện tại", "SO2": "SO2 hiện tại",
    "NO2": "NO2 hiện tại", "CO": "CO hiện tại", "O3": "O3 hiện tại",
    "TEMP": "Nhiệt độ", "PRES": "Áp suất khí quyển", "DEWP": "Điểm sương",
    "RAIN": "Lượng mưa", "WSPM": "Tốc độ gió",
    "n_components_t": "Số thành phần AQI hợp lệ",
    "hour_sin": "Giờ trong ngày", "hour_cos": "Giờ trong ngày",
    "month_sin": "Tháng", "month_cos": "Tháng", "weekday": "Thứ trong tuần",
}
VI_COLUMNS = {
    "station": "Trạm", "datetime": "Thời gian", "model": "Mô hình",
    "horizon": "Mốc (giờ)", "origin_time": "Thời điểm phát",
    "target_time": "Thời điểm đích", "target": "Biến",
    "predicted": "Dự báo", "actual": "Thực tế", "abs_error": "Sai số tuyệt đối",
    "n": "Số mẫu", "R2": "R²", "P95AE": "Sai số P95",
    "improvement_pct": "Cải thiện MAE (%)",
    "aqi_6": "AQI đủ 6 chất", "n_components": "Số thành phần",
    "dominant_pollutant": "Chất chi phối", "lookback": "Cửa sổ (giờ)",
    "feature_set": "Bộ đặc trưng", "n_features": "Số đặc trưng",
    "n_train": "Số mẫu train", "n_val": "Số mẫu validation",
    "train_seconds": "Thời gian train (giây)",
    "n_train_full": "Mẫu train (đầy đủ)", "n_train_used": "Mẫu train (đã dùng)",
    "n_test": "Số mẫu test",
}


# ------------------------------------------------------------
# HÀM TIỆN ÍCH
# ------------------------------------------------------------
def full_width():
    """Tương thích cả phiên bản Streamlit cũ và mới."""
    parts = []
    for part in st.__version__.split(".")[:2]:
        digits = "".join(x for x in part if x.isdigit())
        parts.append(int(digits) if digits else 0)
    return {"width": "stretch"} if tuple(parts) >= (1, 49) else {"use_container_width": True}


WIDTH = full_width()


def vi(frame):
    return frame.rename(columns=VI_COLUMNS)


def ordered(models):
    """Sắp xếp tên mô hình theo thứ tự cố định, mô hình lạ xếp cuối."""
    models = set(models)
    return [m for m in MODEL_ORDER if m in models] + sorted(models - set(MODEL_ORDER))


def aqi_badge(value):
    level = aqi_level(value)
    fg = "#1f2937" if level == "Trung bình" else "#ffffff"
    return (f"<span style='background:{PALETTE[level]};color:{fg};padding:2px 10px;"
            f"border-radius:999px;font-weight:600;font-size:0.85rem'>{level}</span>")


def feature_label(name):
    if name.startswith("aqi_lag_"):
        k = int(name.rsplit("_", 1)[-1])
        return "AQI hiện tại (t)" if k == 0 else f"AQI trước {k} giờ"
    if name.startswith("aqi_roll_"):
        return f"AQI trung bình {name.rsplit('_', 1)[-1]} giờ"
    if name.startswith("station_"):
        return "Trạm quan trắc (one-hot)"
    return FEATURE_LABELS.get(name, name)


def show(fig, legend_title=""):
    fig.update_layout(margin=dict(l=12, r=12, t=65, b=12), legend_title_text=legend_title)
    st.plotly_chart(fig, **WIDTH)


def add_aqi_lines(fig, bands=False):
    if bands:
        for lo, hi, level in AQI_BANDS:
            fig.add_hrect(y0=lo, y1=hi, fillcolor=PALETTE[level],
                          opacity=0.09, line_width=0)
    fig.add_hline(y=150.5, line_dash="dot", line_color="#ef4444",
                  annotation_text="Ngưỡng cảnh báo (AQI ≥ 151)",
                  annotation_position="top left")


def time_series_frame(frame, columns, days):
    """Khoảng dài hơn 120 ngày được gộp theo ngày để biểu đồ nhẹ và dễ đọc."""
    if days > 120:
        daily = frame.set_index("datetime")[columns].resample("D").mean().reset_index()
        return daily, "trung bình ngày", "Ngày"
    return frame[["datetime", *columns]], "theo giờ", "Thời gian"


def confusion_chart(row):
    matrix = np.array([[row["TN"], row["FP"]],
                       [row["FN"], row["TP"]]], dtype=int)
    percentages = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1) * 100
    labels = [[f"{matrix[i, j]:,}<br>{percentages[i, j]:.1f}%"
               for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=percentages, text=labels, texttemplate="%{text}", colorscale="Blues",
        zmin=0, zmax=100, showscale=False, hoverinfo="skip",
        x=["Không cảnh báo", "Cảnh báo"],
        y=["Thực tế không", "Thực tế có"],
    ))
    fig.update_yaxes(autorange="reversed", title_text="Thực tế (AQI ≥ 151)")
    fig.update_xaxes(title_text="Dự báo")
    fig.update_layout(title=f"Ma trận nhầm lẫn – {row['model']}", height=360)
    return fig


@st.cache_resource(show_spinner="Đang đọc dữ liệu...", max_entries=20)
def cached_csv(path_str, date_columns, signature):
    # signature chứa thời điểm sửa và kích thước; CSV mới sẽ được tải lại.
    # Đối tượng được dùng chung giữa các lần chạy lại, vì vậy chỉ đọc, không sửa tại chỗ.
    return pd.read_csv(path_str, parse_dates=list(date_columns))


def read_table(name, date_columns=()):
    path = RESULTS / name
    if not path.is_file():
        return pd.DataFrame()
    stat = path.stat()
    return cached_csv(str(path), tuple(date_columns), (stat.st_mtime_ns, stat.st_size))


def read_json(name):
    for folder in (RESULTS, ROOT):
        path = folder / name
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
    return {}


@st.cache_data(show_spinner=False)
def station_means(_frame, signature):
    return (_frame.groupby("station")["aqi_6"].mean()
            .sort_values().reset_index(name="AQI trung bình"))


@st.cache_resource(show_spinner=False)
def get_predictor():
    """Nạp predict_at và lưu đệm việc đọc mô hình để các lần bấm sau nhanh hơn."""
    import predict as predict_module
    predict_module.load_model_bundle = st.cache_resource(show_spinner=False)(
        predict_module.load_model_bundle)
    return predict_module.predict_at


hourly = read_table("hourly.csv", ("datetime",))
pred = read_table("predictions.csv", ("datetime", "target_time"))
metrics = read_table("metrics.csv")
alerts = read_table("alerts.csv")
quality = read_table("quality_by_station.csv")
importance = read_table("feature_importance.csv")
validation = read_table("validation_experiments.csv")
training_log = read_table("training_log.csv")
run_config = read_json("run_config.json")
validation_config = read_json("validation_experiments_config.json")
manifest = read_json("manifest.json")
LOOKBACK = int(run_config.get("lookback", 12))

# ------------------------------------------------------------
# TIÊU ĐỀ
# ------------------------------------------------------------
st.title("Giám sát, phân tích và dự báo chất lượng không khí (AQI)")
st.caption("CT255 – Nghiệp vụ thông minh | Bắc Kinh, 12 trạm (2013–2017) | "
           "Mô phỏng trên dữ liệu lịch sử, không phải dữ liệu thời gian thực")
with st.expander("Phương pháp và giới hạn sử dụng"):
    st.markdown(
        "- AQI được tính theo phương pháp **VN_AQI** (QĐ 1459/QĐ-TCMT) "
        "trên dữ liệu Bắc Kinh, chỉ phục vụ nghiên cứu.\n"
        "- AQI chính chỉ tính khi đủ **6 thành phần hợp lệ**; "
        "không phải giá trị AQI do cơ quan quản lý công bố.\n"
        "- Cảnh báo là kết quả nghiên cứu, không thay thế cảnh báo sức khỏe chính thức."
    )

if hourly.empty:
    st.error("Không tìm thấy `results/hourly.csv`. Hãy chuẩn bị dữ liệu trước khi mở web.")
    st.stop()

stations = sorted(hourly["station"].dropna().unique().tolist())
if not stations:
    st.error("Không có trạm hợp lệ trong hourly.csv.")
    st.stop()

# ------------------------------------------------------------
# SIDEBAR – CHỌN TRẠM VÀ KHOẢNG THỜI GIAN
# ------------------------------------------------------------
st.sidebar.header("Bộ lọc dữ liệu")
station = st.sidebar.selectbox("Trạm quan trắc", stations)
view = (hourly.loc[hourly["station"] == station]
        .sort_values("datetime").reset_index(drop=True))
start, end = view["datetime"].min().date(), view["datetime"].max().date()

period = st.sidebar.radio(
    "Khoảng thời gian quan sát",
    ["7 ngày cuối", "30 ngày cuối", "Toàn bộ dữ liệu", "Tùy chọn khoảng ngày"],
    index=1,
)
# Tính đúng số ngày lịch, bao gồm cả ngày bắt đầu và kết thúc.
if period == "7 ngày cuối":
    day_from, day_to = max(start, end - timedelta(days=6)), end
elif period == "30 ngày cuối":
    day_from, day_to = max(start, end - timedelta(days=29)), end
elif period == "Toàn bộ dữ liệu":
    day_from, day_to = start, end
else:
    chosen_dates = st.sidebar.date_input(
        "Từ ngày – đến ngày",
        value=(max(start, end - timedelta(days=29)), end),
        min_value=start, max_value=end,
    )
    if isinstance(chosen_dates, (list, tuple)) and len(chosen_dates) == 2:
        day_from, day_to = sorted(chosen_dates)
    elif isinstance(chosen_dates, (list, tuple)) and len(chosen_dates) == 1:
        day_from = day_to = chosen_dates[0]
        st.sidebar.info("Chọn thêm ngày kết thúc để hoàn tất khoảng thời gian.")
    else:
        day_from, day_to = max(start, end - timedelta(days=29)), end

range_start = pd.Timestamp(day_from)
range_end = pd.Timestamp(day_to) + pd.Timedelta(days=1)
segment = view.loc[(view["datetime"] >= range_start) & (view["datetime"] < range_end)]
span_days = (day_to - day_from).days + 1

st.sidebar.caption(
    f"Đang xem: **{day_from:%d/%m/%Y} – {day_to:%d/%m/%Y}** "
    "(áp dụng cho Tổng quan và Khám phá dữ liệu)."
)
st.sidebar.markdown("---")
source_url = manifest.get(
    "source_url",
    "https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data")
st.sidebar.markdown(
    f"**Nguồn dữ liệu**  \n[UCI Beijing Multi-Site Air Quality]({source_url})  \n"
    f"DOI: {manifest.get('doi', '10.24432/C5RK5G')} · "
    f"Giấy phép {manifest.get('license', 'CC BY 4.0')}"
)

tabs = st.tabs([
    "Tổng quan", "Khám phá dữ liệu", "Dự báo & đánh giá",
    "Cảnh báo", "Phát lại & dự báo", "Kiểm định cấu hình",
])

# ------------------------------------------------------------
# TAB 1 – TỔNG QUAN
# ------------------------------------------------------------
with tabs[0]:
    st.subheader(f"Tổng quan AQI – trạm {station}")
    valid = segment.loc[segment["aqi_6"].notna()]
    avg = valid["aqi_6"].mean() if len(valid) else np.nan
    peak = valid["aqi_6"].max() if len(valid) else np.nan
    alert_rate = (100 * (valid["aqi_6"] >= 151).mean()) if len(valid) else np.nan

    if len(valid):
        last = valid.iloc[-1]
        last_level = aqi_level(last["aqi_6"])
        prev = view.loc[view["datetime"] == last["datetime"] - pd.Timedelta(hours=24), "aqi_6"]
        prev_value = float(prev.iloc[0]) if len(prev) and pd.notna(prev.iloc[0]) else None
        s1, s2 = st.columns([1, 2])
        with s1:
            st.metric(
                f"AQI giờ gần nhất ({last['datetime']:%d/%m/%Y %H:%M})",
                f"{last['aqi_6']:.0f}",
                delta=(f"{last['aqi_6'] - prev_value:+.0f} so với 24 giờ trước"
                       if prev_value is not None else None),
                delta_color="inverse",
            )
            st.markdown(aqi_badge(last["aqi_6"]), unsafe_allow_html=True)
        with s2:
            st.markdown(f"**Khuyến nghị tham khảo – mức {last_level}**")
            st.write(HEALTH_ADVICE[last_level])
        st.divider()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("AQI trung bình", f"{avg:.1f}" if len(valid) else "—")
    if len(valid):
        k1.markdown(aqi_badge(avg), unsafe_allow_html=True)
    k2.metric("AQI cao nhất", f"{peak:.0f}" if len(valid) else "—")
    if len(valid):
        k2.markdown(aqi_badge(peak), unsafe_allow_html=True)
    k3.metric("Giờ có AQI đủ 6 thành phần", f"{len(valid):,} / {len(segment):,}")
    k4.metric("Tỷ lệ giờ AQI ≥ 151", f"{alert_rate:.1f}%" if len(valid) else "—")

    if segment.empty:
        st.warning("Khoảng thời gian đã chọn không có dữ liệu.")
    else:
        plot_df, grain, x_title = time_series_frame(
            segment, ["aqi_6", "aqi_available"], span_days)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=plot_df.iloc[:, 0], y=plot_df["aqi_6"], mode="lines",
            name="AQI đủ 6 thành phần", line=dict(color="#38bdf8", width=2)))
        fig.add_trace(go.Scatter(
            x=plot_df.iloc[:, 0], y=plot_df["aqi_available"], mode="lines",
            name="AQI theo thành phần sẵn có",
            line=dict(color="#facc15", width=1.5, dash="dot")))
        add_aqi_lines(fig, bands=True)
        fig.update_layout(title=f"Diễn biến AQI ({grain})", xaxis_title=x_title,
                          yaxis_title="Điểm AQI", hovermode="x unified")
        show(fig)

        c1, c2 = st.columns(2)
        with c1:
            if len(valid):
                levels = (valid["aqi_level"].value_counts()
                          .reindex(LEVEL_ORDER, fill_value=0)
                          .rename_axis("Mức AQI").reset_index(name="Số giờ"))
                fig = px.bar(
                    levels, x="Mức AQI", y="Số giờ", color="Mức AQI",
                    color_discrete_map=PALETTE,
                    category_orders={"Mức AQI": LEVEL_ORDER},
                    text_auto=True, title="Phân bố mức chất lượng không khí",
                )
                fig.update_layout(showlegend=False)
                show(fig)
        with c2:
            if len(valid):
                dominant = (valid["dominant_pollutant"].value_counts()
                            .reindex(POLLUTANTS, fill_value=0)
                            .rename_axis("Chất ô nhiễm").reset_index(name="Số giờ"))
                show(px.bar(dominant, x="Chất ô nhiễm", y="Số giờ",
                            text_auto=True, title="Chất ô nhiễm chi phối"))
        st.caption("AQI trung bình là thống kê mô tả theo giờ hợp lệ, "
                   "không phải AQI ngày hoặc AQI của toàn thành phố.")

# ------------------------------------------------------------
# TAB 2 – KHÁM PHÁ DỮ LIỆU
# ------------------------------------------------------------
with tabs[1]:
    st.subheader("Chất lượng dữ liệu và thông số quan trắc")
    if quality.empty:
        st.info("Chưa có `results/quality_by_station.csv` để thống kê độ thiếu dữ liệu.")
    else:
        q_station = quality.loc[quality["station"] == station]
        if not q_station.empty:
            q = q_station.iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Số mốc giờ", f"{int(q['rows']):,}")
            c2.metric("Giờ đo đủ 6 chất (dữ liệu gốc)", f"{int(q['raw6_complete']):,}")
            c3.metric("Giờ PM2.5 > PM10", f"{int(q['pm25_gt_pm10']):,}")
            missing = pd.DataFrame({
                "Thông số": POLLUTANTS,
                "Tỷ lệ thiếu (%)": [q[f"missing_rate_{x}"] for x in POLLUTANTS],
            })
            show(px.bar(missing, x="Thông số", y="Tỷ lệ thiếu (%)",
                        text_auto=".2f", title="Tỷ lệ thiếu dữ liệu gốc theo thông số"))

    if not segment.empty:
        st.markdown("**Diễn biến từng thông số**")
        chosen = st.multiselect("Chọn thông số cần xem", POLLUTANTS,
                                default=["PM2.5", "PM10"])
        for j in range(0, len(chosen), 2):
            cols = st.columns(2)
            for col, name in zip(cols, chosen[j:j + 2]):
                with col:
                    plot_df, grain, x_title = time_series_frame(segment, [name], span_days)
                    fig = px.line(plot_df, x=plot_df.columns[0], y=name,
                                  title=f"Nồng độ {name} ({grain})")
                    fig.update_layout(xaxis_title=x_title,
                                      yaxis_title=f"{name} (µg/m³)")
                    show(fig)

    st.subheader(f"Mẫu hình theo thời gian và thời tiết – trạm {station}")
    st.caption("Tính trên toàn bộ dữ liệu của trạm, không phụ thuộc bộ lọc ngày.")
    p1, p2 = st.columns(2)
    with p1:
        hour_month = (view.assign(_m=view["datetime"].dt.month,
                                  _h=view["datetime"].dt.hour)
                      .pivot_table(index="_m", columns="_h", values="aqi_6", aggfunc="mean"))
        if not hour_month.empty:
            fig = go.Figure(go.Heatmap(
                z=hour_month.values, x=list(hour_month.columns),
                y=[f"Tháng {m}" for m in hour_month.index],
                colorscale="YlOrRd", colorbar=dict(title="AQI TB"),
                hovertemplate="%{y}, %{x}h: AQI %{z:.0f}<extra></extra>",
            ))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(title="AQI trung bình theo giờ và tháng",
                              xaxis_title="Giờ trong ngày", yaxis_title="Tháng",
                              xaxis=dict(dtick=2))
            show(fig)
    with p2:
        ranking = station_means(hourly, (len(hourly), str(hourly["datetime"].max())))
        ranking["Trạm đang chọn"] = np.where(ranking["station"] == station, "Có", "Không")
        fig = px.bar(
            ranking, x="AQI trung bình", y="station", orientation="h",
            color="Trạm đang chọn",
            color_discrete_map={"Có": "#f97316", "Không": "#94a3b8"},
            text_auto=".1f", labels={"station": "Trạm"},
            title="AQI trung bình theo trạm (toàn bộ dữ liệu)",
        )
        show(fig, legend_title="Trạm đang chọn")

    p3, p4 = st.columns(2)
    with p3:
        wind = (view.dropna(subset=["wd", "aqi_6"]).groupby("wd")["aqi_6"].mean()
                .reindex(WIND_DIRECTIONS).reset_index())
        wind = wind.dropna()
        if not wind.empty:
            fig = px.bar_polar(
                wind, r="aqi_6", theta="wd", color="aqi_6",
                color_continuous_scale="YlOrRd", category_orders={"wd": WIND_DIRECTIONS},
                labels={"aqi_6": "AQI trung bình", "wd": "Hướng gió"},
                title="AQI trung bình theo hướng gió",
            )
            fig.update_layout(
                polar=dict(angularaxis=dict(direction="clockwise", rotation=90),
                           radialaxis=dict(title="AQI trung bình")),
                coloraxis_showscale=False)
            show(fig)
    with p4:
        corr_cols = POLLUTANTS + ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "aqi_6"]
        corr = view[corr_cols].corr()
        names = [WEATHER_LABELS.get(c, c) for c in corr_cols]
        corr.index, corr.columns = names, names
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                        color_continuous_scale="RdBu_r",
                        title="Tương quan Pearson giữa thông số, thời tiết và AQI")
        fig.update_layout(coloraxis_colorbar=dict(title="r"))
        show(fig)

    if not segment.empty:
        st.markdown("**100 giờ gần nhất trong khoảng đang chọn**")
        cols = ["datetime", *POLLUTANTS, "aqi_6", "n_components", "dominant_pollutant"]
        st.dataframe(
            vi(segment[cols].tail(100)), **WIDTH, hide_index=True,
            column_config={
                "Thời gian": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
                "AQI đủ 6 chất": st.column_config.NumberColumn(format="%.0f"),
                "Số thành phần": st.column_config.NumberColumn(format="%d"),
            },
        )
        st.caption("Đơn vị nồng độ: µg/m³.")

# ------------------------------------------------------------
# TAB 3 – DỰ BÁO & ĐÁNH GIÁ
# ------------------------------------------------------------
with tabs[2]:
    st.subheader("Đánh giá dự báo trên tập kiểm thử độc lập")
    if pred.empty:
        st.warning("Chưa có `results/predictions.csv`.")
    else:
        f1, f2 = st.columns([2, 1])
        with f1:
            targets = sorted(pred["target"].dropna().unique())
            if len(targets) == 1:
                target = targets[0]
                st.markdown("**Biến dự báo:** "
                            + ("AQI (điểm)" if target == "aqi" else "PM2.5 (µg/m³)"))
            else:
                target = st.selectbox(
                    "Biến dự báo", targets,
                    format_func=lambda x: "AQI (điểm)" if x == "aqi" else "PM2.5 (µg/m³)",
                )
        with f2:
            horizon = st.radio("Mốc dự báo", [1, 6], horizontal=True,
                               format_func=lambda h: f"+{h} giờ")
        unit = "điểm AQI" if target == "aqi" else "µg/m³"

        subset_metrics = pd.DataFrame()
        if not metrics.empty:
            subset_metrics = metrics.loc[
                (metrics["target"] == target)
                & (metrics["horizon"] == horizon)
                & (metrics["split"] == "test")
            ]
        if not subset_metrics.empty:
            best = subset_metrics.loc[subset_metrics["MAE"].idxmin()]
            a, b, c = st.columns(3)
            a.metric("Mô hình có MAE thấp nhất", str(best["model"]))
            b.metric(f"MAE tương ứng ({unit})", f"{best['MAE']:.2f}")
            gain = best["improvement_pct"]
            c.metric("Cải thiện so với Persistence",
                     f"{gain:.1f}%" if pd.notna(gain) else "—")
            if subset_metrics["n"].nunique() != 1:
                st.warning("Các mô hình có số mẫu test khác nhau: "
                           "chỉ xếp hạng sau khi đối chiếu tập mẫu chung.")

            test_times = pred.loc[pred["split"] == "test", "target_time"]
            period_text = (f"{test_times.min():%d/%m/%Y} – {test_times.max():%d/%m/%Y}"
                           if test_times.notna().any() else "không rõ")
            st.markdown(f"**Tổng hợp tất cả trạm** (toàn bộ tập test, {period_text})")
            table_cols = [c for c in ["model", "n", "MAE", "RMSE", "R2", "P95AE",
                                      "improvement_pct"] if c in subset_metrics.columns]
            table = vi(subset_metrics[table_cols].copy())
            st.dataframe(
                table.style.format({
                    "Số mẫu": "{:,.0f}", "MAE": "{:.2f}", "RMSE": "{:.2f}",
                    "R²": "{:.3f}", "Sai số P95": "{:.2f}",
                    "Cải thiện MAE (%)": "{:.1f}%",
                }, na_rep="—").highlight_min(subset=["MAE", "RMSE"],
                                            color="rgba(34,197,94,0.22)"),
                **WIDTH, hide_index=True,
            )
            comparison = subset_metrics[["model", "MAE", "RMSE"]].melt(
                id_vars="model", var_name="Chỉ số", value_name="Sai số"
            )
            fig = px.bar(
                comparison, x="model", y="Sai số", color="model",
                facet_col="Chỉ số", text_auto=".2f",
                color_discrete_map=MODEL_COLORS,
                category_orders={"model": ordered(subset_metrics["model"]),
                                 "Chỉ số": ["MAE", "RMSE"]},
                title=f"So sánh MAE và RMSE – +{horizon} giờ",
            )
            fig.update_yaxes(matches=None, title_text=None)
            fig.update_yaxes(title_text=f"Sai số ({unit})", col=1)
            fig.update_xaxes(title_text=None)
            fig.for_each_annotation(lambda ann: ann.update(text=ann.text.split("=")[-1]))
            fig.update_layout(showlegend=False)
            show(fig)
        else:
            st.info("Chưa có metrics cho biến đích và mốc dự báo đã chọn.")

        subset = pred.loc[
            (pred["target"] == target) & (pred["horizon"] == horizon)
            & (pred["split"] == "test") & (pred["station"] == station)
        ]
        if subset.empty:
            st.info("Không có mẫu test của trạm này để hiển thị kết quả chi tiết.")
        else:
            by_model = (
                subset.assign(_sq=(subset["predicted"] - subset["actual"]) ** 2)
                .groupby("model")
                .agg(n=("abs_error", "size"), MAE=("abs_error", "mean"),
                     RMSE=("_sq", lambda x: float(np.sqrt(x.mean()))),
                     P95AE=("abs_error", lambda x: float(x.quantile(0.95))))
                .reset_index()
            )
            base = by_model.loc[by_model["model"] == "Persistence", "MAE"]
            by_model["improvement_pct"] = (
                100 * (base.iloc[0] - by_model["MAE"]) / base.iloc[0]
                if len(base) and base.iloc[0] > 0 else np.nan
            )
            by_model["model"] = pd.Categorical(
                by_model["model"], ordered(by_model["model"]), ordered=True)
            by_model = by_model.sort_values("model")
            by_model["model"] = by_model["model"].astype(str)
            st.markdown(f"**Riêng trạm {station}** (cùng tập test, chỉ các giờ của trạm này)")
            st.dataframe(
                vi(by_model).style.format({
                    "Số mẫu": "{:,.0f}", "MAE": "{:.2f}", "RMSE": "{:.2f}",
                    "Sai số P95": "{:.2f}", "Cải thiện MAE (%)": "{:.1f}%",
                }, na_rep="—").highlight_min(subset=["MAE", "RMSE"],
                                            color="rgba(34,197,94,0.22)"),
                **WIDTH, hide_index=True,
            )

            model_options = ordered(subset["model"].unique())
            selected_model = st.selectbox("Mô hình để xem chi tiết", model_options,
                                          key="test_chart_model")
            ss = (subset.loc[subset["model"] == selected_model]
                  .sort_values("target_time"))
            st.markdown(f"**Diễn biến dự báo tại trạm {station}**")
            window = st.radio("Khoảng hiển thị",
                              ["7 ngày cuối", "30 ngày cuối", "Toàn bộ tập kiểm thử"],
                              horizontal=True, key="test_window")
            plot = ss.drop_duplicates("target_time").set_index("target_time")
            hours = {"7 ngày cuối": 168, "30 ngày cuối": 720}.get(window)
            if hours:
                plot = plot.loc[plot.index >= plot.index.max() - pd.Timedelta(hours=hours - 1)]
            plot = plot.reindex(pd.date_range(plot.index.min(), plot.index.max(), freq="h"))
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=plot.index, y=plot["actual"], mode="lines", name="Thực tế",
                line=dict(color="#94a3b8", width=2),
            ))
            fig.add_trace(go.Scatter(
                x=plot.index, y=plot["predicted"], mode="lines",
                name=f"Dự báo {selected_model}",
                line=dict(color=MODEL_COLORS.get(selected_model, "#f97316"),
                          width=2, dash="dash"),
            ))
            if target == "aqi":
                add_aqi_lines(fig, bands=True)
            fig.update_layout(
                title=f"Thực tế so với dự báo – {station}, +{horizon} giờ",
                xaxis_title="Thời điểm đích", yaxis_title=f"AQI ({unit})" if target == "aqi" else unit,
                hovermode="x unified",
            )
            show(fig)

            h1, h2 = st.columns([4, 1])
            with h2:
                log_y = st.toggle("Trục y theo thang log", value=False)
            with h1:
                fig = px.histogram(
                    ss, x="abs_error", nbins=40,
                    labels={"abs_error": f"Sai số tuyệt đối ({unit})"},
                    title="Phân bố sai số tuyệt đối tại trạm đang chọn",
                )
                mean_error = ss["abs_error"].mean()
                fig.add_vline(x=mean_error, line_dash="dash", line_color="#f97316",
                              annotation_text=f"Trung bình = {mean_error:.1f}",
                              annotation_position="top right")
                fig.update_layout(yaxis_title="Số mẫu")
                if log_y:
                    fig.update_yaxes(type="log")
                show(fig)

            if not importance.empty:
                ranked = importance.loc[
                    (importance["model"] == selected_model)
                    & (importance["target"] == target)
                    & (importance["horizon"] == horizon)
                ].copy()
                if not ranked.empty:
                    ranked["Đặc trưng"] = ranked["feature"].map(feature_label)
                    top = (ranked.groupby("Đặc trưng", as_index=False)["importance"].sum()
                           .nlargest(15, "importance").sort_values("importance"))
                    show(px.bar(
                        top, x="importance", y="Đặc trưng", orientation="h",
                        title=f"15 đặc trưng quan trọng nhất – {selected_model}, +{horizon} giờ",
                        labels={"importance": "Độ quan trọng (tổng bằng 1)"},
                    ))

        with st.expander("Cách chia dữ liệu và thiết lập huấn luyện"):
            bounds = [
                ("Train", hourly["datetime"].min(), TRAIN_END),
                ("Validation", VAL_START, VAL_END),
                ("Test", TEST_START, hourly["datetime"].max()),
            ]
            split_df = pd.DataFrame(bounds, columns=["Tập", "Bắt đầu", "Kết thúc"])
            fig = px.timeline(split_df, x_start="Bắt đầu", x_end="Kết thúc", y="Tập",
                              color="Tập",
                              color_discrete_map={"Train": "#38bdf8",
                                                  "Validation": "#eab308",
                                                  "Test": "#f97316"},
                              title="Các giai đoạn chia theo thời gian")
            fig.update_layout(showlegend=False, height=260, xaxis_title="Thời gian",
                              yaxis_title=None)
            show(fig)
            samples = run_config.get("samples_by_split")
            if samples:
                sample_df = pd.DataFrame({
                    "Tập": [k.capitalize() for k in samples],
                    "Số mẫu": list(samples.values()),
                })
                st.dataframe(sample_df.style.format({"Số mẫu": "{:,.0f}"}),
                             **WIDTH, hide_index=True)
            if not training_log.empty:
                st.dataframe(
                    vi(training_log).style.format({
                        "Thời gian train (giây)": "{:,.1f}",
                        "Mẫu train (đầy đủ)": "{:,.0f}", "Mẫu train (đã dùng)": "{:,.0f}",
                        "Số mẫu validation": "{:,.0f}", "Số mẫu test": "{:,.0f}",
                    }), **WIDTH, hide_index=True)
        with st.expander("Giải thích chỉ số và mô hình"):
            st.markdown(
                "**MAE:** sai số tuyệt đối trung bình (đơn vị của biến đích). "
                "**RMSE:** nhấn mạnh các sai lệch lớn. "
                "**Sai số P95:** 95% mẫu có sai số không vượt giá trị này. "
                "**R²:** mức độ giải thích biến thiên, không phải tỷ lệ % dự báo đúng.\n\n"
                "**Persistence:** lấy AQI hiện tại làm dự báo (mô hình cơ sở). "
                "**SeasonalNaive:** lấy AQI cùng giờ của ngày hôm trước."
            )

# ------------------------------------------------------------
# TAB 4 – CẢNH BÁO
# ------------------------------------------------------------
with tabs[3]:
    st.subheader("Đánh giá cảnh báo AQI từ kết quả hồi quy")
    st.caption("Cảnh báo khi AQI tại thời điểm đích ≥ 151. "
               "Dự báo được làm tròn theo quy tắc đánh giá trước khi phân loại.")
    if alerts.empty:
        st.warning("Chưa có `results/alerts.csv` để xem đánh giá cảnh báo.")
    else:
        alert_h = st.radio("Mốc dự báo", [1, 6], horizontal=True,
                           key="alert_horizon", format_func=lambda h: f"+{h} giờ")
        a = alerts.loc[(alerts["horizon"] == alert_h) & (alerts["split"] == "test")]
        if a.empty:
            st.info("Không có kết quả cảnh báo cho mốc đã chọn.")
        else:
            a = a.assign(_order=a["model"].map({m: i for i, m in enumerate(ordered(a["model"]))}))
            a = a.sort_values("_order").drop(columns="_order")
            alert_table = vi(a[["model", "TP", "FP", "FN", "TN",
                                "Precision", "Recall", "F1"]].copy())
            st.dataframe(
                alert_table.style.format({
                    "TP": "{:,.0f}", "FP": "{:,.0f}", "FN": "{:,.0f}",
                    "TN": "{:,.0f}", "Precision": "{:.3f}",
                    "Recall": "{:.3f}", "F1": "{:.3f}",
                }).highlight_max(subset=["Precision", "Recall", "F1"],
                                 color="rgba(34,197,94,0.22)"),
                **WIDTH, hide_index=True,
            )
            long = a.melt(id_vars="model", value_vars=["Precision", "Recall", "F1"],
                          var_name="Chỉ số", value_name="Giá trị")
            fig = px.bar(
                long, x="Chỉ số", y="Giá trị", color="model", barmode="group",
                text_auto=".3f", color_discrete_map=MODEL_COLORS,
                category_orders={"model": ordered(a["model"]),
                                 "Chỉ số": ["Precision", "Recall", "F1"]},
                title=f"Precision, Recall và F1 – +{alert_h} giờ",
                labels={"model": "Mô hình"},
            )
            fig.update_yaxes(range=[0, 1.05], title_text="Giá trị (0–1)")
            show(fig, legend_title="Mô hình")

            options = ordered(a["model"].values)
            selected = st.selectbox("Chọn mô hình xem ma trận nhầm lẫn", options)
            rr = a.loc[a["model"] == selected].iloc[0]
            c1, c2 = st.columns([3, 2])
            with c1:
                show(confusion_chart(rr))
            with c2:
                st.markdown("**Cách đọc ma trận**")
                st.markdown(
                    "**TP:** dự báo có cảnh báo, thực tế có cảnh báo.\n\n"
                    "**FP:** cảnh báo nhầm.\n\n"
                    "**FN:** bỏ sót trường hợp AQI cao.\n\n"
                    "**TN:** dự báo không cảnh báo, thực tế không cảnh báo."
                )
                st.caption("Phần trăm được tính theo từng hàng thực tế.")
    with st.expander("Ý nghĩa các chỉ số"):
        st.markdown("**Precision:** tỷ lệ cảnh báo đúng trong những lần cảnh báo. "
                    "**Recall:** tỷ lệ phát hiện được các giờ ô nhiễm cao. "
                    "**F1:** trung bình điều hòa của Precision và Recall.")

# ------------------------------------------------------------
# TAB 5 – PHÁT LẠI VÀ DỰ BÁO TRỰC TIẾP
# ------------------------------------------------------------
with tabs[4]:
    st.subheader("Phát lại lịch sử tại một trạm và thời điểm")
    replay_scope = st.radio(
        "Phạm vi chọn thời điểm",
        ["Giai đoạn kiểm thử", "Toàn bộ lịch sử"],
        horizontal=True,
    )
    low = int(view["datetime"].searchsorted(TEST_START)) if replay_scope == "Giai đoạn kiểm thử" else 0
    low = min(low, len(view) - 1)
    time_min = view["datetime"].iloc[low].to_pydatetime()
    time_max = view["datetime"].iloc[-1].to_pydatetime()
    time_default = view["datetime"].iloc[max(low, len(view) - 7)].to_pydatetime()
    if time_min < time_max:
        chosen_time = st.slider(
            "Thời điểm quan sát", min_value=time_min, max_value=time_max,
            value=time_default, step=timedelta(hours=1),
            format="DD/MM/YYYY HH:mm", key=f"replay_{station}_{replay_scope}",
        )
    else:
        chosen_time = time_min
    idx = int(np.clip(view["datetime"].searchsorted(pd.Timestamp(chosen_time)),
                      0, len(view) - 1))
    item = view.iloc[idx]
    origin = item["datetime"]
    st.markdown(f"**Trạm {station} – {origin:%d/%m/%Y %H:%M}**")
    c1, c2, c3 = st.columns(3)
    current_aqi = item["aqi_6"]
    c1.metric("AQI đủ 6 chất", f"{current_aqi:.0f}"
              if pd.notna(current_aqi) else "Không đủ dữ liệu")
    c1.markdown(aqi_badge(current_aqi), unsafe_allow_html=True)
    n_comp = int(item["n_components"]) if pd.notna(item["n_components"]) else None
    c2.metric("Độ phủ thành phần", f"{n_comp}/6" if n_comp is not None else "—")
    dominant_label = ("Chất chi phối" if n_comp == 6
                      else "Chất chi phối (theo thành phần có sẵn)")
    c3.metric(dominant_label,
              str(item["dominant_pollutant"]) if pd.notna(item["dominant_pollutant"]) else "—")

    chart_slot = st.container()

    st.divider()
    st.subheader("Dự báo trực tiếp từ mô hình đã huấn luyện")
    st.caption(f"Dự báo dựa trên AQI {LOOKBACK} giờ trước thời điểm phát "
               "và các đặc trưng có tại thời điểm đó.")
    direct_model = st.selectbox(
        "Chọn mô hình dự báo trực tiếp", ["XGBoost", "RandomForest"],
        key="direct_model",
    )
    history_window = view.iloc[max(0, idx - LOOKBACK + 1):idx + 1]
    missing_hours = LOOKBACK - int(history_window["aqi_6"].notna().sum())
    can_predict = missing_hours == 0
    if not can_predict:
        st.warning(f"Thiếu AQI hợp lệ ở {missing_hours}/{LOOKBACK} giờ trước thời điểm này. "
                   "Hãy chọn thời điểm khác để dự báo.")
    clicked = st.button("Dự báo +1 giờ và +6 giờ", type="primary", disabled=not can_predict)
    current_context = (station, str(origin), direct_model)
    if clicked:
        try:
            output = get_predictor()(
                hourly=hourly, station=station, moment=str(origin),
                model_name=direct_model, target="aqi",
            )
            st.session_state["prediction_result"] = output
            st.session_state["prediction_context"] = current_context
        except Exception as exc:
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("prediction_context", None)
            st.error(f"Không thể dự báo tại thời điểm này: {exc}")
    result = st.session_state.get("prediction_result")
    if result is not None and st.session_state.get("prediction_context") != current_context:
        result = None
    if result is not None:
        st.success(f"Đã dự báo thành công bằng {direct_model}.")
        forecast_rows = result.sort_values("horizon")
        cols = st.columns(len(forecast_rows))
        for col, (_, record) in zip(cols, forecast_rows.iterrows()):
            estimate = float(record["predicted"])
            target_datetime = pd.Timestamp(record["target_time"])
            actual = view.loc[view["datetime"] == target_datetime, "aqi_6"]
            actual_value = float(actual.iloc[0]) if len(actual) and pd.notna(actual.iloc[0]) else None
            col.metric(
                f"Dự báo +{int(record['horizon'])} giờ", f"{estimate:.2f}",
                delta=(f"{estimate - actual_value:+.2f} so với thực tế ({actual_value:.0f})"
                       if actual_value is not None else None),
                delta_color="off",
            )
            col.markdown(aqi_badge(estimate), unsafe_allow_html=True)
        st.caption("Giá trị thực tế (nếu có) chỉ dùng để đối chiếu sau dự báo.")
        with st.expander("Bảng dự báo chi tiết"):
            st.dataframe(vi(result), **WIDTH, hide_index=True)

    # Biểu đồ được vẽ sau khi có kết quả dự báo để hiển thị cùng lịch sử.
    saved_forecasts = pd.DataFrame()
    if not pred.empty:
        saved_forecasts = pred.loc[
            (pred["station"] == station)
            & (pred["datetime"] == origin)
            & (pred["split"] == "test")
            & (pred["target"] == "aqi")
        ]
    recent = view.iloc[max(0, idx - 72):idx + 1]
    future = view.iloc[idx:idx + 7]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent["datetime"], y=recent["aqi_6"],
                             mode="lines", name="AQI lịch sử",
                             line=dict(color="#38bdf8", width=2)))
    fig.add_trace(go.Scatter(x=future["datetime"], y=future["aqi_6"],
                             mode="lines", name="AQI thực tế sau thời điểm phát",
                             line=dict(color="#94a3b8", width=2, dash="dot")))
    for name, frame in saved_forecasts.groupby("model"):
        frame = frame.drop_duplicates(["horizon", "target_time"])
        fig.add_trace(go.Scatter(
            x=frame["target_time"], y=frame["predicted"],
            mode="markers", name=f"Dự báo đã lưu – {name}",
            marker=dict(symbol="x", size=11, color=MODEL_COLORS.get(name, "#f97316")),
        ))
    if result is not None:
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(result["target_time"]), y=result["predicted"],
            mode="markers", name=f"Dự báo trực tiếp – {direct_model}",
            marker=dict(symbol="star", size=14, color="#e11d48",
                        line=dict(width=1, color="#ffffff")),
        ))
    # Dùng add_shape để tương thích Plotly với trục thời gian datetime.
    fig.add_shape(
        type="line", x0=origin, x1=origin, y0=0, y1=1, yref="paper",
        line=dict(color="#94a3b8", dash="dot"),
    )
    fig.add_annotation(x=origin, y=1, yref="paper", text="Thời điểm phát",
                       showarrow=False, yanchor="bottom", xanchor="right")
    add_aqi_lines(fig)
    fig.update_layout(title="AQI lịch sử, giá trị thực tế và dự báo",
                      xaxis_title="Thời gian", yaxis_title="Điểm AQI")
    with chart_slot:
        show(fig)
        if not saved_forecasts.empty:
            with st.expander("Dự báo đã lưu trong tập kiểm thử"):
                st.dataframe(vi(saved_forecasts[[
                    "model", "horizon", "target_time", "predicted", "actual", "abs_error"
                ]]), **WIDTH, hide_index=True)

# ------------------------------------------------------------
# TAB 6 – KIỂM ĐỊNH CẤU HÌNH
# ------------------------------------------------------------
with tabs[5]:
    st.subheader("Thực nghiệm lựa chọn cửa sổ lịch sử và đặc trưng")
    if validation.empty:
        st.warning("Chưa có `results/validation_experiments.csv`.")
    else:
        model_cfg = validation_config.get("model", {})
        if model_cfg:
            st.caption(
                f"Kết quả trên tập validation, không dùng tập test. "
                f"Mô hình {model_cfg.get('name', 'XGBoost')} "
                f"({model_cfg.get('n_estimators', '?')} cây, "
                f"độ sâu {model_cfg.get('max_depth', '?')}); "
                f"{validation_config.get('train_rows', 0):,} mẫu train và "
                f"{validation_config.get('val_rows', 0):,} mẫu validation."
            )
        ve = validation.copy()
        ve["Bộ đặc trưng"] = ve["feature_set"].map(lambda x: FEATURE_NAMES.get(x, x))
        ve["Mốc dự báo"] = ve["horizon"].map(lambda h: f"+{int(h)} giờ")
        ve["Cửa sổ lịch sử"] = ve["lookback"].map(lambda v: f"{int(v)} giờ")
        ordered_lookbacks = [f"{int(x)} giờ" for x in sorted(ve["lookback"].unique())]
        # Chọn cửa sổ có nhiều bộ đặc trưng nhất (thường là 24 giờ) để so sánh được.
        _n_sets = ve.groupby("lookback")["feature_set"].nunique()
        chosen_lookback = int(_n_sets[_n_sets == _n_sets.max()].index.max())
        a, b = st.columns(2)
        with a:
            subset = ve.loc[ve["feature_set"] == "day_and_environment"]
            if not subset.empty:
                fig = px.bar(
                    subset, x="Cửa sổ lịch sử", y="MAE", color="Mốc dự báo",
                    barmode="group", text_auto=".1f",
                    category_orders={"Cửa sổ lịch sử": ordered_lookbacks},
                    title="Ảnh hưởng cửa sổ lịch sử đến MAE (bộ Ngày + môi trường)",
                )
                fig.update_yaxes(title_text="MAE (điểm AQI)")
                show(fig, legend_title="Mốc dự báo")
            else:
                st.info("Không có cấu hình 'Ngày + môi trường'.")
        with b:
            subset = ve.loc[ve["lookback"] == chosen_lookback]
            fig = px.bar(
                subset, x="Bộ đặc trưng", y="MAE", color="Mốc dự báo",
                barmode="group", text_auto=".1f",
                title=f"Ảnh hưởng bộ đặc trưng đến MAE (cửa sổ {chosen_lookback} giờ)",
            )
            fig.update_yaxes(title_text="MAE (điểm AQI)")
            show(fig, legend_title="Mốc dự báo")

        table_cols = [c for c in ["lookback", "feature_set", "horizon", "n_features",
                                  "n_train", "n_val", "MAE", "RMSE", "R2", "P95AE"]
                      if c in ve.columns]
        table = vi(ve[table_cols].copy())
        table["Bộ đặc trưng"] = table["Bộ đặc trưng"].map(
            lambda x: FEATURE_NAMES.get(x, x))

        def mark_best(data):
            styles = pd.DataFrame("", index=data.index, columns=data.columns)
            for _, group in data.groupby("Mốc (giờ)"):
                if group["Số mẫu validation"].nunique() == 1:
                    styles.loc[group["MAE"].idxmin(), "MAE"] = (
                        "background-color: rgba(34,197,94,0.22)")
            return styles

        st.markdown("**Kết quả validation** (ô xanh: MAE nhỏ nhất theo từng mốc dự báo)")
        st.dataframe(
            table.style.apply(mark_best, axis=None).format({
                "Số mẫu train": "{:,.0f}", "Số mẫu validation": "{:,.0f}",
                "MAE": "{:.2f}", "RMSE": "{:.2f}", "R²": "{:.3f}",
                "Sai số P95": "{:.2f}",
            }), **WIDTH, hide_index=True,
        )
        st.info("Validation dùng mẫu con nên chỉ phản ánh xu hướng tương đối; "
                "không diễn giải MAE nhỏ nhất là cấu hình tối ưu tuyệt đối.")
