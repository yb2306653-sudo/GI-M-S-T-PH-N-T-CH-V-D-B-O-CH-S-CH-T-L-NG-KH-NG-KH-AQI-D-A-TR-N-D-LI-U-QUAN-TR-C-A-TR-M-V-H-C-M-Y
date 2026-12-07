"""Xuất mô hình dữ liệu CSV cho Power BI Desktop từ dữ liệu thực nghiệm.

python export_powerbi.py

Không tạo .pbix vì định dạng cần phần mềm Power BI Desktop trên Windows.
"""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
PBI=ROOT/'powerbi/data'
PBI.mkdir(exist_ok=True,parents=True)


def export():
    fields=['station','datetime','PM2.5','PM10','SO2','NO2','CO','O3','aqi_6','aqi_available',
            'aqi_6_valid','raw_6_valid','n_components','aqi_level','dominant_pollutant',
            'pm25_gt_pm10','any_capped']
    hourly=pd.read_csv(RES/'hourly.csv',usecols=fields,parse_dates=['datetime'])
    hourly['date']=hourly.datetime.dt.strftime('%Y-%m-%d')
    hourly['datetime']=hourly.datetime.dt.strftime('%Y-%m-%d %H:%M:%S')
    hourly.to_csv(PBI/'FactAQIHourly.csv',index=False)
    forecast_cols=['station','datetime','target_time','target','split','horizon','model','actual','predicted','abs_error']
    pred=pd.read_csv(RES/'predictions.csv',usecols=forecast_cols,parse_dates=['datetime','target_time'])
    test=pred[(pred.target=='aqi')&(pred.split=='test')].copy()
    test['target_date']=test.target_time.dt.strftime('%Y-%m-%d')
    test['datetime']=test.datetime.dt.strftime('%Y-%m-%d %H:%M:%S')
    test['target_time']=test.target_time.dt.strftime('%Y-%m-%d %H:%M:%S')
    test.to_csv(PBI/'FactForecastTest.csv',index=False)
    stations=pd.DataFrame({'station':sorted(hourly.station.unique())})
    stations.to_csv(PBI/'DimStation.csv',index=False)
    dates=pd.date_range('2013-03-01','2017-03-01',freq='D')
    pd.DataFrame({'date':dates.strftime('%Y-%m-%d'), 'year':dates.year,
                  'month':dates.month, 'year_month':dates.strftime('%Y-%m'),
                  'quarter':dates.quarter}).to_csv(PBI/'DimDate.csv',index=False)
    q=pd.read_csv(RES/'quality_by_station.csv')
    names=['PM2.5','PM10','SO2','NO2','CO','O3']
    rows=[]
    for _,r in q.iterrows():
        for name in names:
            rows.append({'station':r.station,'pollutant':name,'missing_hours':int(r[f'missing_{name}']),
                         'missing_rate_pct':float(r[f'missing_rate_{name}'])})
    pd.DataFrame(rows).to_csv(PBI/'DataQualityLong.csv',index=False)
    for name in ['metrics','alerts','metrics_by_station','validation_experiments']:
        f=RES/f'{name}.csv'
        if f.exists():
            d=pd.read_csv(f)
            if name in ('metrics','metrics_by_station'):d=d[(d.target=='aqi')&(d.split=='test')]
            if name=='alerts':d=d[d.split=='test']
            d.to_csv(PBI/(name+'.csv'),index=False)
    print('Exported Power BI files:',[(f.name,round(f.stat().st_size/1e6,2)) for f in sorted(PBI.glob('*.csv'))])

if __name__=='__main__':export()
