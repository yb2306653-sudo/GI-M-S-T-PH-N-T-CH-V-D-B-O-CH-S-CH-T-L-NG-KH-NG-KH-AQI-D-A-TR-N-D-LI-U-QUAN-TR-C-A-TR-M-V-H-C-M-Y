"""Xuất ảnh minh chứng Chương 4 từ KẾT QUẢ THẬT; chạy sau python run.py.
python make_figures.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; FIG=OUT/'figures'; FIG.mkdir(parents=True,exist_ok=True)

def save(name):
    plt.tight_layout(); plt.savefig(FIG/name,dpi=180,bbox_inches='tight'); plt.close()

def main():
    quality=pd.read_csv(OUT/'quality_by_station.csv')
    pols=['PM2.5','PM10','SO2','NO2','CO','O3']
    heat=quality[[f'missing_rate_{x}' for x in pols]].to_numpy()
    plt.figure(figsize=(10,5))
    im=plt.imshow(heat,aspect='auto',vmin=0,vmax=max(10,float(np.max(heat))),cmap='YlOrRd')
    plt.yticks(range(len(quality)),quality.station)
    plt.xticks(range(6),pols)
    plt.colorbar(im,label='Missing (%)');plt.title('Missing data by station and pollutant')
    save('01_missing_heatmap.png')
    met=pd.read_csv(OUT/'metrics.csv').query("target=='aqi' and split=='test'")
    piv=met.pivot(index='model',columns='horizon',values='MAE')
    piv.plot(kind='bar',rot=0,figsize=(9,5))
    plt.ylabel('MAE (AQI points)');plt.title('Test MAE by model and horizon')
    save('02_mae_comparison.png')
    by=pd.read_csv(OUT/'metrics_by_station.csv').query("target=='aqi' and split=='test' and model=='XGBoost'")
    by.pivot(index='station',columns='horizon',values='MAE').plot(kind='bar',figsize=(11,5))
    plt.ylabel('MAE (AQI points)');plt.title('XGBoost MAE across stations')
    save('03_mae_by_station.png')
    p=pd.read_csv(OUT/'predictions.csv',parse_dates=['target_time']).query("target=='aqi' and split=='test' and model=='XGBoost' and horizon==1 and station=='Aotizhongxin'")
    p=p.sort_values('target_time').head(200)
    plt.figure(figsize=(11,4))
    plt.plot(p.target_time,p.actual,label='Actual',lw=1.3)
    plt.plot(p.target_time,p.predicted,label='Forecast',lw=1.3)
    plt.legend();plt.ylabel('AQI points');plt.title('Actual vs forecast: Aotizhongxin +1h')
    save('04_actual_vs_predicted.png')
    imp=pd.read_csv(OUT/'feature_importance.csv').query("target=='aqi' and model=='XGBoost' and horizon==1").nlargest(15,'importance')
    plt.figure(figsize=(9,5))
    plt.barh(imp.feature.iloc[::-1],imp.importance.iloc[::-1])
    plt.title('XGBoost feature importance +1h');plt.xlabel('Importance')
    save('05_feature_importance.png')
    h=pd.read_csv(OUT/'hourly.csv',usecols=['station','datetime','aqi_6'],parse_dates=['datetime'])
    g=h[h.station=='Aotizhongxin'].dropna().copy()
    plt.figure(figsize=(9,4))
    plt.hist(g.aqi_6,bins=40);plt.xlabel('AQI point');plt.ylabel('Hourly observations')
    plt.title('Distribution of hourly AQI – Aotizhongxin')
    save('06_aqi_distribution.png')
    print('Đã tạo 6 ảnh thực nghiệm trong',FIG)

if __name__=='__main__':main()
