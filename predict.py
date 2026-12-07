
"""Dự báo tại thời điểm bất kỳ có đủ AQI lịch sử.

Lookback được xác định từ đặc trưng của mô hình (hiện tại là 12 giờ).

Ví dụ:
    python predict.py --station Aotizhongxin --time "2017-02-28 17:00" --model XGBoost

XGBoost sử dụng JSON + imputer + features để tương thích với Windows.
Random Forest tiếp tục sử dụng file joblib gốc.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import load

from src.features import make_feature_frame


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def load_model_bundle(
    model_name: str,
    target: str,
    horizon: int,
) -> dict:
    """Nạp mô hình cùng bộ tiền xử lý và danh sách đặc trưng."""

    if model_name == "XGBoost" and target == "aqi":
        prefix = f"{target}_XGBoost_{horizon}h"

        model_path = MODELS_DIR / f"{prefix}.json"
        imputer_path = MODELS_DIR / f"{prefix}_imputer.joblib"
        features_path = MODELS_DIR / f"{prefix}_features.json"

        for path in (model_path, imputer_path, features_path):
            if not path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy file mô hình: {path}"
                )

        model = xgb.XGBRegressor()
        model.load_model(str(model_path))

        imputer = load(imputer_path)

        features = json.loads(
            features_path.read_text(encoding="utf-8")
        )

        if not isinstance(features, list):
            raise ValueError(
                f"Danh sách đặc trưng không hợp lệ: {features_path}"
            )

        if model.n_features_in_ != len(features):
            raise ValueError(
                f"Số đặc trưng XGBoost không khớp: "
                f"model={model.n_features_in_}, "
                f"features={len(features)}"
            )

        if imputer.n_features_in_ != len(features):
            raise ValueError(
                f"Số đặc trưng của imputer không khớp: "
                f"imputer={imputer.n_features_in_}, "
                f"features={len(features)}"
            )

        return {
            "model": model,
            "imputer": imputer,
            "features": features,
        }

    # Random Forest và các mô hình chưa chuyển đổi sang JSON.
    # Riêng XGBoost/pm25 vẫn cần file joblib tương ứng nếu sử dụng.
    path = MODELS_DIR / f"{target}_{model_name}_{horizon}h.joblib"

    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình: {path}"
        )

    return load(path)


def align_model_features(
    row: pd.DataFrame,
    expected: list[str],
) -> pd.DataFrame:
    """Khôi phục các cột one-hot station cho mô hình gộp đa trạm."""

    missing = set(expected) - set(row.columns)

    invalid_missing = sorted(
        col for col in missing
        if not col.startswith("station_")
    )

    if invalid_missing:
        raise ValueError(
            f"Thiếu đặc trưng: {invalid_missing}"
        )

    return row.reindex(
        columns=expected,
        fill_value=0,
    )


def predict_at(
    hourly: pd.DataFrame,
    station: str,
    moment: str,
    model_name: str = "XGBoost",
    target: str = "aqi",
) -> pd.DataFrame:
    """Dự báo +1h và +6h cho một trạm tại thời điểm được chọn."""

    # Nạp mô hình +1h để xác định lookback.
    first_bundle = load_model_bundle(
        model_name=model_name,
        target=target,
        horizon=1,
    )

    lag_names = [
        name
        for name in first_bundle["features"]
        if name.startswith("aqi_lag_")
    ]

    if not lag_names:
        raise ValueError(
            "Mô hình không có đặc trưng aqi_lag_; "
            "không thể xác định lookback."
        )

    lookback = 1 + max(
        int(name.rsplit("_", 1)[-1])
        for name in lag_names
    )

    ts = pd.Timestamp(moment)

    # Chỉ lấy dữ liệu của một trạm, không sử dụng dữ liệu tương lai.
    # Giữ cửa sổ tối thiểu 25 dòng như code ban đầu.
    history = (
        hourly.loc[
            (hourly["station"] == station)
            & (hourly["datetime"] <= ts),
            :
        ]
        .sort_values("datetime")
        .tail(max(lookback, 24) + 1)
    )

    if history.empty or history["datetime"].iloc[-1] != ts:
        raise ValueError(
            "Không có dữ liệu cho trạm và thời điểm yêu cầu."
        )

    # Tạo đặc trưng bằng cùng hàm đã sử dụng trong dự án.
    df, _ = make_feature_frame(
        history,
        lookback=lookback,
    )

    row = df.loc[df["datetime"] == ts]

    if row.empty:
        raise ValueError(
            "Không tạo được đặc trưng tại thời điểm yêu cầu."
        )

    required_lags = [
        f"aqi_lag_{i}"
        for i in range(lookback)
    ]

    if row[required_lags].isna().any(axis=None):
        raise ValueError(
            f"Thiếu dữ liệu AQI trong {lookback} giờ lịch sử; "
            "không thể dự báo."
        )

    outputs = []

    for h in (1, 6):
        if h == 1:
            bundle = first_bundle
        else:
            bundle = load_model_bundle(
                model_name=model_name,
                target=target,
                horizon=h,
            )

        # Khôi phục đúng thứ tự các đặc trưng đã dùng khi huấn luyện.
        aligned_row = align_model_features(
            row,
            bundle["features"],
        )

        # Sử dụng đúng imputer đã lưu cùng mô hình.
        x = bundle["imputer"].transform(aligned_row)

        # Dự báo bằng mô hình tương ứng.
        value = float(
            bundle["model"].predict(x)[0]
        )

        if target == "aqi":
            value = float(np.clip(value, 0, 500))
        else:
            value = max(0.0, value)

        outputs.append(
            {
                "station": station,
                "origin_time": moment,
                "horizon": h,
                "target_time": str(
                    ts + pd.Timedelta(hours=h)
                ),
                "model": model_name,
                "target": target,
                "predicted": round(value, 2),
            }
        )

    return pd.DataFrame(outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dự báo chất lượng không khí +1h và +6h."
    )

    parser.add_argument(
        "--station",
        default="Aotizhongxin",
    )

    parser.add_argument(
        "--time",
        default="2017-02-28 17:00",
    )

    parser.add_argument(
        "--model",
        choices=["RandomForest", "XGBoost"],
        default="XGBoost",
    )

    parser.add_argument(
        "--target",
        choices=["aqi", "pm25"],
        default="aqi",
    )

    args = parser.parse_args()

    hourly_path = ROOT / "results" / "hourly.csv"

    if not hourly_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu: {hourly_path}"
        )

    hourly = pd.read_csv(
        hourly_path,
        parse_dates=["datetime"],
    )

    result = predict_at(
        hourly=hourly,
        station=args.station,
        moment=args.time,
        model_name=args.model,
        target=args.target,
    )

    print(result.to_string(index=False))
