import pandas as pd
import numpy as np
from src.features import make_supervised,make_feature_frame

def make_frame():
    date=pd.date_range('2015-12-29',periods=170,freq='h')
    d=pd.DataFrame({'datetime':date,'station':'S','aqi_6':range(170),'n_components':6,
                    'PM2.5':range(170)})
    for p in ['PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']:
        d[p]=1.
    return d

def test_lag_no_future():
    d,feat=make_feature_frame(make_frame(),24)
    row=d.iloc[30]
    assert row.aqi_lag_0==30 and row.aqi_lag_23==7
    assert row.aqi_roll_24==18.5

def test_target_is_exact_hour_and_split_gap():
    d,cols=make_supervised(make_frame(),24)
    assert (d.target_aqi_1 == d.aqi_lag_0+1).all()
    assert (d.target_aqi_6 == d.aqi_lag_0+6).all()
    assert ((d[d.split=='train'].target_time_6<=pd.Timestamp('2015-12-31 23:00')).all())
