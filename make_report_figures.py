"""Xuất 5 hình Chương 4 trực tiếp từ CSV thực nghiệm (không tạo dữ liệu giả)."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'; OUT=R/'figures';OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def save(name):
    plt.tight_layout();plt.savefig(OUT/name,dpi=170,bbox_inches='tight');plt.close()

def run():
    h=pd.read_csv(R/'hourly.csv',usecols=['station','datetime','PM2.5','PM10','aqi_6','dominant_pollutant','any_capped'],parse_dates=['datetime'])
    # Source concentration histograms and capping rate.
    fig,axs=plt.subplots(1,2,figsize=(11,4.3))
    for ax,p in zip(axs,['PM2.5','PM10']):
        vals=h[p].dropna()
        ax.hist(vals.clip(upper=np.quantile(vals,.995)),bins=55)
        ax.set(title=f'{p} concentration (clipped display at P99.5)',xlabel='µg/m³',ylabel='Hourly observations')
    fig.suptitle(f'Beijing hourly particulate matter | AQI capped in {h.any_capped.sum():,} station-hours')
    save('09_pm_concentration_distributions.png')
    # Selected 10-day period + dominant pollutant legend.
    view=h[(h.station=='Aotizhongxin') & h.datetime.between('2016-12-10','2016-12-20')].copy()
    fig,ax=plt.subplots(figsize=(11,4.0))
    ax.plot(view.datetime,view.aqi_6,color='#234e7a',lw=1.6,label='AQI6')
    for pol,col in [('PM2.5','#0b9b7b'),('PM10','#e49b2e'),('O3','#9a56a2')]:
        sub=view[view.dominant_pollutant==pol]
        if len(sub):ax.scatter(sub.datetime,sub.aqi_6,color=col,s=13,label=f'Dominant {pol}',zorder=3)
    ax.set(title='Aotizhongxin | AQI6 and dominant pollutant | 10–20 Dec 2016',ylabel='AQI points')
    ax.legend(loc='upper left',ncol=4,fontsize=9)
    save('10_aqi_dominant_timeline.png')
    # Heatmap errors best by horizon (1=RF, 6=XGB).
    by=pd.read_csv(R/'metrics_by_station.csv');a=by[(by.target=='aqi') & (by.split=='test')]
    left=a[(a.horizon==1)&(a.model=='RandomForest')].set_index('station').MAE
    right=a[(a.horizon==6)&(a.model=='XGBoost')].set_index('station').MAE
    vals=pd.concat([left,right],axis=1).sort_index()
    fig,ax=plt.subplots(figsize=(7.3,6.2))
    im=ax.imshow(vals.to_numpy(),cmap='YlGnBu',aspect='auto')
    ax.set(yticks=np.arange(len(vals)),yticklabels=vals.index,xticks=[0,1],
           xticklabels=['RF +1h','XGBoost +6h'],title='MAE by station – test set (AQI points)')
    for i in range(len(vals)):
        for j in range(2):ax.text(j,i,f'{vals.iloc[i,j]:.1f}',ha='center',va='center',fontsize=9,
                                  color='white' if vals.iloc[i,j] > vals.values.max()*.65 else '#23364c')
    fig.colorbar(im,ax=ax,label='MAE (AQI points)',shrink=.8)
    save('11_mae_station_heatmap.png')
    # Validation lookback + importance combined.
    a=pd.read_csv(R/'validation_experiments.csv'); a=a[a.feature_set=='day_and_environment']
    impt=pd.read_csv(R/'feature_importance.csv')
    top=(impt[(impt.target=='aqi')&(impt.model=='XGBoost')&(impt.horizon==1)]
         .nlargest(10,'importance').sort_values('importance'))
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.3),gridspec_kw={'width_ratios':[1,1.25]})
    width=.32;x=np.arange(3)
    for j,horizon in enumerate([1,6]):
        m=a[a.horizon==horizon].sort_values('lookback')
        axs[0].bar(x+(j-.5)*width,m.MAE.to_numpy(),width,label=f'+{horizon}h')
    axs[0].set(xticks=x,xticklabels=['6h','12h','24h'],ylabel='Validation MAE',title='Look-back comparison')
    axs[0].legend();axs[0].set_ylim(0,35)
    axs[1].barh(top.feature,top.importance,color='#17838b')
    axs[1].set(title='XGBoost +1h: 10 highest feature importances',xlabel='Importance')
    fig.suptitle('Same validation origins for look-back experiments; no test set used',fontsize=11)
    save('12_validation_lookback_importance.png')
    # Confusion matrices for models with best MAE at each horizon.
    alert=pd.read_csv(R/'alerts.csv');alert=alert[alert.split=='test']
    fig,axes=plt.subplots(1,2,figsize=(10,4.3))
    for ax,horizon,name in [(axes[0],1,'RandomForest'),(axes[1],6,'XGBoost')]:
        z=alert[(alert.horizon==horizon)&(alert.model==name)].iloc[0]
        matrix=np.array([[z.TN,z.FP],[z.FN,z.TP]],dtype=int)
        ax.imshow(matrix,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,f'{matrix[i,j]:,}',ha='center',va='center',color='black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['No alert','Alert'],yticklabels=['No alert','Alert'],
               xlabel='Predicted',ylabel='Actual',title=f'{name} +{horizon}h | F1={z.F1:.3f}')
    fig.suptitle('AQI ≥151 alert confusion matrix – test set')
    save('13_alert_confusion_matrices.png')
    print('Generated extra images:',[f.name for f in OUT.glob('0[9]*.png')]+[f.name for f in OUT.glob('1[0-3]*.png')])

if __name__=='__main__':run()
