"""Train/validation/test theo thời gian; train+val fit cuối, test chỉ đánh giá."""
from __future__ import annotations
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix
from xgboost import XGBRegressor


def build_model(name: str, fast: bool, seed: int=42):
    if name == 'RandomForest':
        return RandomForestRegressor(n_estimators=60 if fast else 140,
                                     max_depth=12 if fast else 18,
                                     min_samples_leaf=4, n_jobs=2, random_state=seed)
    if name == 'XGBoost':
        return XGBRegressor(n_estimators=140 if fast else 340,
                            max_depth=4 if fast else 6,
                            learning_rate=.07 if fast else .04,
                            subsample=.8, colsample_bytree=.8,
                            tree_method='hist', n_jobs=2, random_state=seed,
                            objective='reg:squarederror')
    raise ValueError(name)


def metric_row(y, pred):
    y = np.asarray(y, dtype=float); pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    yy,pp = y[ok],pred[ok]
    return dict(n=int(ok.sum()),
                MAE=float(mean_absolute_error(yy,pp)) if len(yy) else np.nan,
                RMSE=float(np.sqrt(mean_squared_error(yy,pp))) if len(yy) else np.nan,
                R2=float(r2_score(yy,pp)) if len(yy)>1 else np.nan,
                P95AE=float(np.percentile(np.abs(yy-pp),95)) if len(yy) else np.nan)


def alert_scores(y,p,threshold=151):
    ok=np.isfinite(y)&np.isfinite(p)
    truth=np.asarray(y)[ok]>=threshold
    # Các dự báo AQI được làm tròn số nguyên khi phân loại/cảnh báo
    pred=np.floor(np.clip(np.asarray(p)[ok],0,500)+.5)>=threshold
    tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[False,True]).ravel()
    def divide(a,b):return float(a/b) if b else 0.0
    prec=divide(tp,tp+fp); rec=divide(tp,tp+fn)
    return {'TP':int(tp),'FP':int(fp),'FN':int(fn),'TN':int(tn),
            'Precision':prec,'Recall':rec,'F1':divide(2*prec*rec,prec+rec)}


def _add_rows(origin, y, prediction, model, target, h, split, pred_rows, summary, alerts):
    part=origin[['datetime','station']].copy()
    part['target_time']=part.datetime+pd.to_timedelta(h,unit='h')
    part['target']=target
    part['horizon']=h; part['split']=split; part['model']=model
    part['actual']=y
    part['predicted']=np.clip(np.asarray(prediction,dtype=float),0,500) if target=='aqi' else np.maximum(0,np.asarray(prediction,dtype=float))
    part['abs_error']=np.abs(part.actual-part.predicted)
    pred_rows.append(part)
    summary.append({'target':target,'horizon':h,'split':split,'model':model, **metric_row(part.actual,part.predicted)})
    if target=='aqi':
        alerts.append({'horizon':h,'split':split,'model':model,**alert_scores(part.actual.to_numpy(),part.predicted.to_numpy())})


def train_evaluate(samples:pd.DataFrame, features:list[str], output:str|Path,
                   fast:bool=True, max_train_rows:int=35000, include_pm25:bool=False,
                   save_models:bool=True, seed:int=42):
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    model_dir=out.parent/'models'; model_dir.mkdir(parents=True,exist_ok=True)
    metrics=[]; alerts=[]; preds=[]; importances=[]; elapsed=[]
    for target in (['aqi','pm25'] if include_pm25 else ['aqi']):
        for h in [1,6]:
            y_col=f'target_{target}_{h}'
            df=samples.loc[samples[y_col].notna()]
            if target == 'pm25':
                # Baseline PM2.5 tại t phải có dữ liệu để so sánh CÙNG mẫu test.
                df=df.loc[df['PM2.5'].notna()]
            subsets={s:df[df.split==s] for s in ['train','val','test']}
            if any(len(v)==0 for v in subsets.values()):
                raise ValueError(f'Chia tập {target} +{h} giờ không có đủ mẫu')
            # Giới hạn train để demo thuận tiện; val/test KHÔNG lấy mẫu.
            tr=subsets['train']; va=subsets['val']; te=subsets['test']
            if max_train_rows and len(tr)>max_train_rows:
                tr=tr.sample(n=max_train_rows,random_state=seed).sort_values('datetime')
            Xtr=tr[features]; Xva=va[features]; Xte=te[features]
            imputer=SimpleImputer(strategy='median',keep_empty_features=True)
            Xtr=imputer.fit_transform(Xtr)
            Xva=imputer.transform(Xva); Xte=imputer.transform(Xte)
            for split,orig in [('val',va),('test',te)]:
                y=orig[y_col].to_numpy()
                current=orig['aqi_lag_0'].to_numpy() if target=='aqi' else orig['PM2.5'].to_numpy()
                _add_rows(orig,y,current,'Persistence',target,h,split,preds,metrics,alerts)
                if target=='aqi':
                    # Seasonal Naïve: y(t+h) ~ y(t+h-24), h<=6, lịch sử hoàn toàn <=t.
                    lag=24-h
                    if f'aqi_lag_{lag}' in orig.columns:
                        _add_rows(orig,y,orig[f'aqi_lag_{lag}'].to_numpy(),
                                  'SeasonalNaive',target,h,split,preds,metrics,alerts)
            for name in ['RandomForest','XGBoost']:
                t0=time.monotonic()
                model=build_model(name,fast,seed)
                model.fit(Xtr,tr[y_col].to_numpy())
                elapsed.append(dict(model=name,target=target,horizon=h,train_seconds=round(time.monotonic()-t0,2),
                                    n_train_full=len(subsets['train']),n_train_used=len(tr),n_val=len(va),n_test=len(te)))
                for split,orig,X in [('val',va,Xva),('test',te,Xte)]:
                    pr=model.predict(X)
                    _add_rows(orig,orig[y_col].to_numpy(),pr,name,target,h,split,preds,metrics,alerts)
                if hasattr(model,'feature_importances_'):
                    for feat,imp in zip(features,model.feature_importances_):
                        importances.append(dict(model=name,target=target,horizon=h,feature=feat,importance=float(imp)))
                if save_models:
                    dump({'model':model,'imputer':imputer,'features':features,'horizon':h,'target':target,
                          'train_limit':max_train_rows,'fast':fast},model_dir/f'{target}_{name}_{h}h.joblib',compress=3)
    predictions=pd.concat(preds,ignore_index=True)
    metric_df=pd.DataFrame(metrics)
    # Comparison only on identical evaluation samples/horizon/target.
    baseline=metric_df.query("model=='Persistence'")[['target','horizon','split','MAE']].rename(columns={'MAE':'MAE_persistence'})
    metric_df=metric_df.merge(baseline,on=['target','horizon','split'],how='left')
    metric_df['improvement_pct']=(metric_df.MAE_persistence-metric_df.MAE)/metric_df.MAE_persistence*100
    metric_df.to_csv(out/'metrics.csv',index=False)
    predictions.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(alerts).to_csv(out/'alerts.csv',index=False)
    pd.DataFrame(importances).to_csv(out/'feature_importance.csv',index=False)
    pd.DataFrame(elapsed).to_csv(out/'training_log.csv',index=False)
    grouped=(predictions.groupby(['target','split','model','horizon','station'],observed=True)
             .agg(n=('actual','count'),MAE=('abs_error','mean'),P95AE=('abs_error',lambda x:x.quantile(.95))).reset_index())
    grouped.to_csv(out/'metrics_by_station.csv',index=False)
    return metric_df
