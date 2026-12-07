import numpy as np
import pandas as pd
from src.aqi import BREAKPOINTS, pollutant_index, nowcast_hourly, aqi_level,compute_hourly_aqi

def test_breakpoint_exact():
    for p,br in BREAKPOINTS.items():
        np.testing.assert_allclose(pollutant_index(br,p),[0,50,100,150,200,300,400,500])

def test_missing_and_cap():
    v=pollutant_index([np.nan,-1,40,10000],'PM2.5')
    assert np.isnan(v[0]) and np.isnan(v[1])
    assert v[2]==80 and v[3]==500

def test_nowcast_constant_and_zero():
    vals=pd.Series([40.]*20,name='PM2.5')
    out=nowcast_hourly(vals)
    assert np.isnan(out.iloc[0]);assert out.iloc[-1]==40
    zeros=nowcast_hourly(pd.Series([0.]*20,name='PM2.5'))
    assert zeros.iloc[-1]==0

def test_nowcast_half_branch():
    vals=pd.Series([0.,40.,40.],name='PM2.5')
    # giờ 2: w=0,5 và c1=c2=40,c3=0 => 20+10=30
    assert np.isclose(nowcast_hourly(vals).iloc[2],30)

def test_nowcast_requires_two_of_three():
    v=pd.Series([10.,np.nan,np.nan,np.nan,20.],name='PM10')
    assert np.isnan(nowcast_hourly(v).iloc[-1])

def test_max_dominant_and_six_valid():
    rows=[]
    for k in range(14):
        rows.append({'station':'X','datetime':pd.Timestamp('2013-01-01')+pd.Timedelta(hours=k),
            'PM2.5':40,'PM10':60,'SO2':100,'NO2':100,'CO':1000,'O3':400})
    d=compute_hourly_aqi(pd.DataFrame(rows))
    assert d.aqi_6_valid.iloc[-1]
    assert d.aqi_6.iloc[-1]==200
    assert d.dominant_pollutant.iloc[-1]=='O3'

def test_aqi_levels():
    assert [aqi_level(x) for x in [50,51,100,101,150,151,201,301]]==[
        'Tốt','Trung bình','Trung bình','Kém','Kém','Xấu','Rất xấu','Nguy hại']
