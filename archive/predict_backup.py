"""Dự báo tại thời điểm bất kỳ có đủ 24 AQI lịch sử (không cần nhãn tương lai).

Ví dụ: python predict.py --station Aotizhongxin --time '2017-02-28 17:00' --model XGBoost
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load
from src.features import make_feature_frame
ROOT=Path(__file__).resolve().parent

def align_model_features(row: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
    """Khôi phục đủ cột one-hot station cho mô hình gộp đa trạm."""
    missing = set(expected) - set(row.columns)
    if any(not col.startswith('station_') for col in missing):
        raise ValueError(f'Thiếu đặc trưng: {sorted(missing)}')
    return row.reindex(columns=expected, fill_value=0)


def predict_at(hourly:pd.DataFrame,station:str,moment:str,model_name:str='XGBoost',target:str='aqi'):
    first=ROOT/f'models/{target}_{model_name}_1h.joblib'
    if not first.exists():raise FileNotFoundError(f'Chưa có mô hình {first}')
    first_bundle=load(first)
    lag_names=[x for x in first_bundle['features'] if x.startswith('aqi_lag_')]
    lookback=1+max(int(x.rsplit('_',1)[-1]) for x in lag_names)
    # Chỉ tính đặc trưng cho một trạm và đoạn dữ liệu đủ để dự báo.
    # Tránh tạo lại ~420 nghìn hàng mỗi lần bấm nút trên Streamlit.
    ts = pd.Timestamp(moment)
    history = (hourly.loc[(hourly.station == station) &
                          (hourly.datetime <= ts), :]
               .sort_values('datetime').tail(max(lookback, 24) + 1))
    if history.empty or history.datetime.iloc[-1] != ts:
        raise ValueError('Không có trạm–giờ yêu cầu')
    df,_=make_feature_frame(history,lookback=lookback)
    row=df[df.datetime == ts]
    if row.empty:raise ValueError('Không có trạm–giờ yêu cầu')
    if row[[f'aqi_lag_{i}' for i in range(lookback)]].isna().any(axis=None):
        raise ValueError(f'Thiếu dữ liệu AQI trong {lookback} giờ lịch sử; không thể dự báo')
    outputs=[]
    for h in (1,6):
        p=ROOT/f'models/{target}_{model_name}_{h}h.joblib'
        if not p.exists():raise FileNotFoundError(f'Không tìm thấy mô hình {p}; chạy run.py trước')
        bundle=load(p)
        # Bộ đặc trưng khi train gồm one-hot của 12 trạm;
        # khi dự báo một trạm cần tái lập các cột one-hot còn lại bằng 0.
        x=bundle['imputer'].transform(align_model_features(row, bundle['features']))
        value=float(bundle['model'].predict(x)[0])
        value=float(np.clip(value,0,500)) if target=='aqi' else max(0,value)
        outputs.append({'station':station,'origin_time':moment,'horizon':h,
                        'target_time':str(pd.Timestamp(moment)+pd.Timedelta(hours=h)),
                        'model':model_name,'target':target,'predicted':round(value,2)})
    return pd.DataFrame(outputs)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--station',default='Aotizhongxin')
    p.add_argument('--time',default='2017-02-28 17:00')
    p.add_argument('--model',choices=['RandomForest','XGBoost'],default='XGBoost')
    p.add_argument('--target',choices=['aqi','pm25'],default='aqi')
    args=p.parse_args()
    df=pd.read_csv(ROOT/'results/hourly.csv',parse_dates=['datetime'])
    print(predict_at(df,args.station,args.time,args.model,args.target).to_string(index=False))
