"""Tạo đặc trưng không nhìn vào tương lai và chia train/val/test đúng theo thời gian."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .aqi import POLLUTANTS

HORIZONS = (1,6)
BASE_FEATURES = list(POLLUTANTS) + ['TEMP','PRES','DEWP','RAIN','WSPM']
TRAIN_END = pd.Timestamp('2015-12-31 23:00:00')
VAL_START = pd.Timestamp('2016-01-01 00:00:00')
VAL_END = pd.Timestamp('2016-06-30 23:00:00')
TEST_START = pd.Timestamp('2016-07-01 00:00:00')


def make_feature_frame(hourly:pd.DataFrame,lookback:int=24) -> tuple[pd.DataFrame,list[str]]:
    if lookback<1:raise ValueError('lookback >=1')
    d=hourly.sort_values(['station','datetime']).copy().reset_index(drop=True)
    g=d.groupby('station',sort=False)
    names=[]
    # Giá trị tại t và các giá trị trễ của chính trạm.
    lag_cols={f'aqi_lag_{k}':g['aqi_6'].shift(k) for k in range(lookback)}
    for name,values in lag_cols.items():
        d[name]=values
        names.append(name)
    for k in [6,12,24]:
        if k > lookback:
            continue  # so sánh 6/12/24 giờ: không lấy thống kê vượt quá cửa sổ
        name=f'aqi_roll_{k}'
        d[name]=g['aqi_6'].transform(lambda s:s.rolling(k,min_periods=k).mean())
        names.append(name)
    hour=d.datetime.dt.hour;month=d.datetime.dt.month
    d['hour_sin']=np.sin(2*np.pi*hour/24)
    d['hour_cos']=np.cos(2*np.pi*hour/24)
    d['month_sin']=np.sin(2*np.pi*(month-1)/12)
    d['month_cos']=np.cos(2*np.pi*(month-1)/12)
    d['weekday']=d.datetime.dt.weekday
    d['n_components_t']=d.n_components
    names += BASE_FEATURES + ['n_components_t','hour_sin','hour_cos','month_sin','month_cos','weekday']
    for station in sorted(d.station.unique()):
        name=f'station_{station}'
        d[name]=(d.station==station).astype('int8')
        names.append(name)
    return d,names


def make_supervised(hourly:pd.DataFrame,lookback:int=24,include_pm25:bool=False) -> tuple[pd.DataFrame,list[str]]:
    d,names=make_feature_frame(hourly,lookback)
    g=d.groupby('station',sort=False)
    for h in HORIZONS:
        d[f'target_aqi_{h}']=g['aqi_6'].shift(-h)
        if include_pm25:d[f'target_pm25_{h}']=g['PM2.5'].shift(-h)
    ok=d[[f'aqi_lag_{k}' for k in range(lookback)]].notna().all(axis=1)
    ok &= d[[f'target_aqi_{h}' for h in HORIZONS]].notna().all(axis=1)
    d=d.loc[ok].copy()
    # Cả hai nhãn của một origin cùng một split, tránh train nhìn qua validation.
    d['target_time_6']=d.datetime+pd.to_timedelta(max(HORIZONS),unit='h')
    d['split']=np.select([
        d.target_time_6 <= TRAIN_END,
        (d.datetime >= VAL_START)&(d.target_time_6 <= VAL_END),
        d.datetime>=TEST_START,
    ],['train','val','test'],default='gap')
    d=d.loc[d.split!='gap'].copy()
    return d,names
