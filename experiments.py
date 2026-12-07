"""Thực nghiệm validation bổ sung, KHÔNG dùng tập test để chọn cấu hình.

python experiments.py --train-per-station 1200 --val-per-station 300

So sánh look-back 6/12/24 và nhóm đặc trưng trên CÙNG thời điểm
(đủ lịch sử 24h), cùng nhãn và cùng tập train/val.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from src.features import make_feature_frame, TRAIN_END, VAL_START, VAL_END
from src.train import build_model, metric_row
from src.aqi import POLLUTANTS

ROOT = Path(__file__).resolve().parent


def common_origins(hourly: pd.DataFrame) -> pd.DataFrame:
    data = hourly[['station', 'datetime', 'aqi_6']].sort_values(['station','datetime']).copy()
    grouped = data.groupby('station', sort=False)['aqi_6']
    valid_history = grouped.transform(lambda x: x.notna().rolling(24,min_periods=24).sum().eq(24))
    data['y1'] = grouped.shift(-1)
    data['y6'] = grouped.shift(-6)
    data['end'] = data.datetime + pd.Timedelta(hours=6)
    train = data.end.le(TRAIN_END)
    val = data.datetime.ge(VAL_START) & data.end.le(VAL_END)
    valid = valid_history & data[['y1','y6']].notna().all(axis=1)
    data['split'] = np.select([train,val],['train','val'],default='unused')
    return data.loc[valid & (train | val), ['station','datetime','split','y1','y6']]


def balanced_sample(anchors: pd.DataFrame, tr=1200, va=300, seed=42):
    samples=[]
    for (station, split),g in anchors.groupby(['station','split']):
        limit=tr if split=='train' else va
        samples.append(g.sample(n=min(limit,len(g)),random_state=seed))
    return pd.concat(samples,ignore_index=True)


def run_experiments(results_dir: Path, train_per_station=1200, val_per_station=300):
    hourly = pd.read_csv(results_dir/'hourly.csv',parse_dates=['datetime'])
    anchors = balanced_sample(common_origins(hourly),train_per_station,val_per_station)
    # Output only validation, no test leakage, fixed anchors for all comparisons.
    outputs=[]
    model_cfg={'name':'XGBoost','n_estimators':140,'max_depth':4,'learning_rate':0.07,
               'subsample':0.8,'colsample_bytree':0.8,'seed':42}
    weather=['TEMP','PRES','DEWP','RAIN','WSPM']
    for lookback in (6,12,24):
        feat_frame,all_cols=make_feature_frame(hourly,lookback)
        selected=feat_frame.merge(anchors,on=['station','datetime'],how='inner',validate='one_to_one')
        del feat_frame
        lag=[c for c in all_cols if c.startswith('aqi_lag_') or c.startswith('aqi_roll_')]
        feature_sets=[('day_and_environment',all_cols)]
        if lookback==24:
            feature_sets += [('AQI_only',lag),('AQI_and_weather',lag+weather)]
        for featset,cols in feature_sets:
            tr=selected[selected.split=='train']
            va=selected[selected.split=='val']
            imputer=SimpleImputer(strategy='median',keep_empty_features=True)
            Xtr=imputer.fit_transform(tr[cols]); Xva=imputer.transform(va[cols])
            for h in (1,6):
                model=build_model('XGBoost',fast=True,seed=42)
                model.fit(Xtr,tr[f'y{h}'].to_numpy())
                p=np.clip(model.predict(Xva),0,500)
                outputs.append({'lookback':lookback,'feature_set':featset,'horizon':h,
                                'n_train':len(tr),'n_val':len(va),'n_features':len(cols),
                                **metric_row(va[f'y{h}'].to_numpy(),p)})
                print(f'lookback={lookback}, {featset}, +{h}h: MAE={outputs[-1]["MAE"]:.3f}',flush=True)
        del selected
    out=pd.DataFrame(outputs)
    out.to_csv(results_dir/'validation_experiments.csv',index=False)
    config={'description':'Validation-only ablation on identical temporal origins; no test selection.',
            'sample_method':'Per station, fixed random seed 42, anchors require 24 valid AQI past hours and both targets.',
            'train_per_station':train_per_station,'val_per_station':val_per_station,
            'train_rows':int(anchors.split.eq('train').sum()),'val_rows':int(anchors.split.eq('val').sum()),
            'model':model_cfg,
            'note':'Feature-set comparisons alter number/types of features, not timestamps. '
                   'AQI_only includes lag and rolling features; day_and_environment includes time and station.'}
    (results_dir/'validation_experiments_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train-per-station',type=int,default=1200)
    p.add_argument('--val-per-station',type=int,default=300)
    a=p.parse_args()
    run_experiments(ROOT/'results',a.train_per_station,a.val_per_station)
