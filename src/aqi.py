"""Tính AQI giờ phục vụ NGHIÊN CỨU theo QĐ 1459/QĐ-TCMT (2019).

Dữ liệu Trung Quốc không có hồ sơ kiểm chuẩn VN_AQI: KHÔNG công bố AQI chính thức.
Tất cả nồng độ dùng đơn vị µg/m³. Chỉ sử dụng O3 trung bình 1 giờ.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

SCORES = np.array([0, 50, 100, 150, 200, 300, 400, 500], dtype=float)
# Bảng 2 của Hướng dẫn VN_AQI, breakpoint cho AQI GIỜ (không dùng O3 8h).
BREAKPOINTS = {
    "PM2.5": [0, 25, 50, 80, 150, 250, 350, 500],
    "PM10": [0, 50, 150, 250, 350, 420, 500, 600],
    "SO2": [0, 125, 350, 550, 800, 1600, 2100, 2630],
    "NO2": [0, 100, 200, 700, 1200, 2350, 3100, 3850],
    "CO": [0, 10000, 30000, 45000, 60000, 90000, 120000, 150000],
    "O3": [0, 160, 200, 300, 400, 800, 1000, 1200],
}
POLLUTANTS = tuple(BREAKPOINTS.keys())
DUST = ("PM2.5", "PM10")


def pollutant_index(values, pollutant: str) -> np.ndarray:
    """Nội suy theo breakpoint; >= breakpoint cuối gán 500 và để cờ riêng."""
    v = np.asarray(values, dtype=float)
    return np.where(np.isfinite(v) & (v >= 0),
                    np.interp(np.nan_to_num(v, nan=0), BREAKPOINTS[pollutant], SCORES), np.nan)


def nowcast_hourly(series: pd.Series) -> pd.Series:
    """Nowcast 12 giờ, c1 = giờ hiện tại (theo công thức QĐ 1459).

    Với w=0,5: tổng 0,5^(i+1)*ci, không chuẩn hoá (đúng công thức văn bản).
    Với w>0,5: trung bình có trọng số, chỉ các giờ có dữ liệu vào mẫu số.
    Chỉ tính khi >=2 trong 3 giờ gần nhất có giá trị. Không nội suy giờ thiếu.
    """
    x = series.to_numpy(dtype=float)
    lag = np.full((len(x), 12), np.nan, dtype=np.float64)
    for k in range(min(12, len(x))):
        lag[k:, k] = x[:len(x)-k]
    valid = np.isfinite(lag)
    nrecent = valid[:, :3].sum(axis=1)
    # Tránh RuntimeWarning all-NaN, dùng +/-inf thay cho missing.
    low = np.where(valid, lag, np.inf).min(axis=1)
    high = np.where(valid, lag, -np.inf).max(axis=1)
    all_zero = (high == 0) & np.isfinite(high)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.divide(low, high, out=np.zeros_like(high), where=high > 0)
    weights = np.where(all_zero, 1.0, np.maximum(0.5, ratio))
    powers = np.arange(12)
    pow_arr = weights[:, None] ** powers[None, :]
    nom = (np.where(valid, lag, 0.0) * pow_arr).sum(axis=1)
    denom = (pow_arr * valid).sum(axis=1)
    # Cách viết khác của 0,5*c1 + (0,5)^2*c2 + ...
    result = np.where(np.isclose(weights, 0.5), 0.5 * nom,
                      np.divide(nom, denom, out=np.full(len(x), np.nan), where=denom > 0))
    result[nrecent < 2] = np.nan
    return pd.Series(result, index=series.index, name=f"nowcast_{series.name}")


def aqi_level(aqi: float | None) -> str:
    if pd.isna(aqi): return "Không đủ dữ liệu"
    aqi = float(aqi)
    if aqi <= 50: return "Tốt"
    if aqi <= 100: return "Trung bình"
    if aqi <= 150: return "Kém"
    if aqi <= 200: return "Xấu"
    if aqi <= 300: return "Rất xấu"
    return "Nguy hại"


def compute_hourly_aqi(frame: pd.DataFrame) -> pd.DataFrame:
    """Input phải sắp xếp theo ['station','datetime'], mỗi trạm liên tục theo giờ.

    aqi_6: chỉ số với đủ sáu AQI thành phần hợp lệ (nhãn ML chính).
    aqi_available: chỉ số trên các chất sẵn có và có ít nhất một chất bụi;
                   CHỈ dùng trong BI kèm số thành phần, không dùng làm nhãn chính.
    """
    d = frame.sort_values(["station", "datetime"]).reset_index(drop=True).copy()
    for dust in DUST:
        d[f"nowcast_{dust}"] = d.groupby("station", sort=False)[dust].transform(nowcast_hourly)
    for p in POLLUTANTS:
        v = d[f"nowcast_{p}"] if p in DUST else d[p]
        d[f"aqi_{p}"] = pollutant_index(v, p)
        d[f"capped_{p}"] = (v > BREAKPOINTS[p][-1]).fillna(False)
    comps = [f"aqi_{p}" for p in POLLUTANTS]
    d["n_components"] = d[comps].notna().sum(axis=1).astype("int8")
    d["aqi_6_valid"] = d["n_components"] == 6
    d["raw_6_valid"] = d[list(POLLUTANTS)].notna().all(axis=1)
    d["dust_available"] = d[["aqi_PM2.5", "aqi_PM10"]].notna().any(axis=1)
    # floor(x+0.5) làm tròn số nguyên 0.5 lên; AQI thành phần lưu dạng thực.
    max_aqi = d[comps].max(axis=1)
    d["aqi_available"] = np.floor(max_aqi + 0.5).where(d["dust_available"])
    d["aqi_6"] = d["aqi_available"].where(d["aqi_6_valid"])
    # Với các đồng hạng, ưu tiên thứ tự POLLUTANTS; ghi rõ cách chọn.
    arr = d[comps].to_numpy(dtype=float)
    safe = np.where(np.isfinite(arr), arr, -np.inf)
    top = np.argmax(safe, axis=1)
    d["dominant_pollutant"] = pd.Series(np.asarray(POLLUTANTS)[top]).where(d["dust_available"])
    d["any_capped"] = d[[f"capped_{p}" for p in POLLUTANTS]].any(axis=1)
    d["aqi_level"] = d["aqi_6"].map(aqi_level)
    return d
