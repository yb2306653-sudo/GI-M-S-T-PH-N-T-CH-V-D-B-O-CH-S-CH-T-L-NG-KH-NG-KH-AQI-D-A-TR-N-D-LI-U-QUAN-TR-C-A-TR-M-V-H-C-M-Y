import numpy as np
import pandas as pd
from src.features import make_feature_frame


def test_short_history_same_features_as_full():
    times = pd.date_range('2016-01-01', periods=120, freq='h')
    d = pd.DataFrame({'station':'Aotizhongxin', 'datetime':times,
                      'aqi_6':np.arange(120,dtype=float) + 2, 'n_components':6})
    for c in ['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']:
        d[c]=2.0
    full, f1 = make_feature_frame(d, 24)
    slim, f2 = make_feature_frame(d.tail(25),24)
    assert f1 == f2
    pd.testing.assert_series_equal(full.iloc[-1][f1], slim.iloc[-1][f2], check_names=False)


def test_lookback_excludes_longer_rolling_features():
    times=pd.date_range('2016-01-01', periods=50, freq='h')
    d = pd.DataFrame({'station':'Aotizhongxin','datetime':times,
                      'aqi_6':np.arange(50,dtype=float), 'n_components':6})
    for c in ['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']:
        d[c] = 2.0
    _,f6=make_feature_frame(d,6)
    _,f12=make_feature_frame(d,12)
    _,f24=make_feature_frame(d,24)
    assert 'aqi_roll_24' not in f6 and 'aqi_roll_12' not in f6
    assert 'aqi_roll_12' in f12 and 'aqi_roll_24' not in f12
    assert 'aqi_roll_24' in f24


def test_align_features_restores_other_station_onehot():
    from predict import align_model_features
    df=pd.DataFrame({'aqi_lag_0':[75.0], 'station_Aotizhongxin':[1]})
    expected=['aqi_lag_0','station_Aotizhongxin','station_Dongsi']
    aligned=align_model_features(df,expected)
    assert list(aligned.columns)==expected
    assert aligned.iloc[0].station_Dongsi==0
