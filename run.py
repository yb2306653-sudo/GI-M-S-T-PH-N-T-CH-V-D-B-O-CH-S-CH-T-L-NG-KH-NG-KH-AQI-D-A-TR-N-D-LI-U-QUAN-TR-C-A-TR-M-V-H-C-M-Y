"""Chạy từ thư mục gốc: python run.py --mode fast"""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path
import pandas as pd
import numpy as np
from src.data import read_uci_dataset,make_quality_table
from src.aqi import compute_hourly_aqi,POLLUTANTS
from src.features import make_supervised
from src.train import train_evaluate

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description='Dự án CT255: giám sát + dự báo AQI Beijing')
    p.add_argument('--mode',choices=['fast','full'],default='fast',help='fast chạy trên laptop; full nhiều cây hơn')
    p.add_argument('--max-train-rows',type=int,default=None,help='0 để dùng toàn bộ train (rất nặng)')
    p.add_argument('--lookback',type=int,default=24)
    p.add_argument('--include-pm25',action='store_true',help='Thực nghiệm PM2.5 bổ sung')
    p.add_argument('--no-save-models',action='store_true')
    p.add_argument('--data',default=str(ROOT/'data/beijing_uci_source.zip'))
    args=p.parse_args()
    max_rows = (35000 if args.mode=='fast' else 100000) if args.max_train_rows is None else args.max_train_rows
    print('[1/5] Đọc 12 CSV từ ZIP PRSA (không dùng data.csv/test.csv ngoài ZIP) ...',flush=True)
    raw=read_uci_dataset(args.data)
    result=ROOT/'results';result.mkdir(exist_ok=True)
    make_quality_table(raw).to_csv(result/'quality_by_station.csv',index=False)
    print(f'    Dữ liệu: {len(raw):,} hàng, {raw.station.nunique()} trạm, {raw.datetime.min()}–{raw.datetime.max()}',flush=True)
    print('[2/5] Nowcast và AQI giờ ...',flush=True)
    hourly=compute_hourly_aqi(raw)
    hourly.to_csv(result/'hourly.csv',index=False)
    counts={'total_rows':len(hourly),'raw_6_valid':int(hourly.raw_6_valid.sum()),
            'aqi_6_valid':int(hourly.aqi_6_valid.sum()),
            'pm25_gt_pm10':int(hourly.pm25_gt_pm10.sum()),
            'any_capped':int(hourly.any_capped.sum()),
            'stations':int(hourly.station.nunique())}
    pd.DataFrame([counts]).to_csv(result/'quality_overview.csv',index=False)
    print('[3/5] Sinh đặc trưng, cắt tập đúng thứ tự thời gian ...',flush=True)
    supervised, cols=make_supervised(hourly,args.lookback,include_pm25=args.include_pm25)
    print('    Số mẫu:', supervised.split.value_counts().to_dict(),'features=',len(cols),flush=True)
    supervised[['datetime','station','split','target_aqi_1','target_aqi_6']].to_csv(result/'samples_overview.csv',index=False)
    print('[4/5] Huấn luyện + đánh giá RF, XGBoost, Persistence, SeasonalNaive ...',flush=True)
    met=train_evaluate(supervised,cols,result,fast=args.mode=='fast',max_train_rows=max_rows,
                       include_pm25=args.include_pm25,save_models=not args.no_save_models)
    print('[5/5] Lưu metadata & tài liệu tái lập ...',flush=True)
    meta={'mode':args.mode,'lookback':args.lookback,'max_train_rows':max_rows,
          'include_pm25':args.include_pm25,'raw_counts':counts,
          'split':{'train_end':'2015-12-31 23:00','val':'2016-01-01 / 2016-06-30','test_start':'2016-07-01'},
          'python':platform.python_version(),'pandas':pd.__version__,
          'aqi_definition':'AQI 6 thành phần hợp lệ, giờ, theo QĐ 1459, phục vụ nghiên cứu',
          'formula_note':'Nowcast w=0.5 là tổng không chuẩn hóa theo công thức văn bản',
          'data_source':'UCI #501, doi:10.24432/C5RK5G, CC BY 4.0'}
    (result/'run_config.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    print('\nKẾT QUẢ TEST (MAE điểm AQI / thấp hơn tốt hơn):',flush=True)
    print(met.query("split=='test' and target=='aqi'")[['horizon','model','n','MAE','RMSE','R2','improvement_pct']].round(3).to_string(index=False),flush=True)
    print('\nXong. Chạy giao diện: streamlit run app.py',flush=True)

if __name__=='__main__':main()
