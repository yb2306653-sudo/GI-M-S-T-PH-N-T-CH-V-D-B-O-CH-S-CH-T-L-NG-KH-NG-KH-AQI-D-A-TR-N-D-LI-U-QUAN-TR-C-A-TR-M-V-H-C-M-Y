from pathlib import Path
import json
import joblib
import xgboost as xgb

folder = Path("models")

for h in (1, 6):
    model = xgb.XGBRegressor()
    model.load_model(folder / f"aqi_XGBoost_{h}h.json")

    imputer = joblib.load(
        folder / f"aqi_XGBoost_{h}h_imputer.joblib"
    )

    features = json.loads(
        (folder / f"aqi_XGBoost_{h}h_features.json").read_text(
            encoding="utf-8"
        )
    )

    print(f"\nDự báo +{h}h")
    print("Model:", model.n_features_in_)
    print("Imputer:", imputer.n_features_in_)
    print("Features:", len(features))

    assert model.n_features_in_ == len(features)
    assert imputer.n_features_in_ == len(features)

print("\nKIỂM TRA THÀNH CÔNG")