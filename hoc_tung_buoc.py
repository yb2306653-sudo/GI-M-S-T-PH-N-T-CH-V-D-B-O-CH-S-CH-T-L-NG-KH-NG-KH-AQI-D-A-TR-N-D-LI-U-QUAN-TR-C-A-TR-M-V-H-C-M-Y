"""Chạy từng công đoạn độc lập; kết quả luôn đọc từ dữ liệu thật.

Lệnh ví dụ:
  python hoc_tung_buoc.py 1
  python hoc_tung_buoc.py 2
  python hoc_tung_buoc.py 3 --lookback 24
  python hoc_tung_buoc.py 4
  python hoc_tung_buoc.py 5 --mode full --max-train-rows 0 --lookback 24
  python hoc_tung_buoc.py 6
  python hoc_tung_buoc.py 7
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
from src.data import read_uci_dataset, make_quality_table
from src.aqi import compute_hourly_aqi
from src.features import make_supervised
from src.train import train_evaluate

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'beijing_uci_source.zip'
RESULTS = ROOT / 'results'

def need(file: Path, suggestion: str) -> None:
    if not file.is_file():
        raise SystemExit(f"THIẾU FILE: {file.relative_to(ROOT)}. Hãy chạy: {suggestion}")

def read_hourly() -> pd.DataFrame:
    need(RESULTS / 'hourly.csv', 'python hoc_tung_buoc.py 2')
    print('Đang đọc hourly.csv; file lớn nên có thể mất một lúc...', flush=True)
    return pd.read_csv(RESULTS / 'hourly.csv', parse_dates=['datetime'])

def step1() -> None:
    need(RAW, 'giải nén lại ZIP dự án sạch có data/beijing_uci_source.zip')
    print('[1] Đọc đúng 12 CSV PRSA, đối chiếu thời gian / trạm / giá trị thiếu...', flush=True)
    d = read_uci_dataset(RAW)
    q = make_quality_table(d)
    q.to_csv(RESULTS / 'quality_by_station.csv', index=False)
    summary = {
        'n_rows':int(len(d)), 'n_stations':int(d.station.nunique()),
        'start':str(d.datetime.min()),'end':str(d.datetime.max()),
        'rows_complete_six_raw':int(d[['PM2.5','PM10','SO2','NO2','CO','O3']].notna().all(axis=1).sum()),
        'pm25_gt_pm10':int(d.pm25_gt_pm10.sum()),
        'source_sha256':hashlib.sha256(RAW.read_bytes()).hexdigest(),
    }
    (RESULTS / 'kiem_tra_nguon.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print('ĐÃ TẠO: results/quality_by_station.csv; results/kiem_tra_nguon.json')

def step2() -> None:
    need(RAW, 'giải nén lại ZIP dự án sạch có data/beijing_uci_source.zip')
    print('[2] Tính Nowcast, AQI thành phần, AQI đủ sáu chất...',flush=True)
    d = read_uci_dataset(RAW)
    h = compute_hourly_aqi(d)
    h.to_csv(RESULTS / 'hourly.csv', index=False)
    counts = {
        'total_rows':len(h), 'raw_6_valid':int(h.raw_6_valid.sum()),
        'aqi_6_valid':int(h.aqi_6_valid.sum()),
        'pm25_gt_pm10':int(h.pm25_gt_pm10.sum()),
        'any_capped':int(h.any_capped.sum()),
        'stations':int(h.station.nunique()),
    }
    pd.DataFrame([counts]).to_csv(RESULTS/'quality_overview.csv',index=False)
    print('ĐÃ TẠO: results/hourly.csv; results/quality_overview.csv')
    print('Số giờ AQI đủ 6 thành phần:',counts['aqi_6_valid'])

def step3(lookback:int) -> None:
    print('[3] Tạo cửa sổ, nhãn tại +1h/+6h và chia theo thời gian...',flush=True)
    d, features = make_supervised(read_hourly(),lookback=lookback)
    d[['datetime','station','split','target_aqi_1','target_aqi_6']].to_csv(
        RESULTS/'samples_overview.csv',index=False)
    counts=d.split.value_counts().reindex(['train','val','test'],fill_value=0)
    print('Số mẫu:', counts.to_dict(),'Số đặc trưng:',len(features))
    pd.DataFrame([{'lookback':lookback,'features':len(features), **counts.to_dict()}]).to_csv(
        RESULTS/'samples_summary.csv',index=False)
    print('ĐÃ TẠO: results/samples_overview.csv; results/samples_summary.csv')
    print('Lưu ý: Bước 5 tạo lại đặc trưng trong RAM; bước 3 giúp bạn kiểm tra mẫu trước.')

def step4(train_per_station:int,val_per_station:int) -> None:
    from experiments import run_experiments
    print('[4] So sánh look-back 6/12/24 trên validation, không dùng test...',flush=True)
    r=run_experiments(RESULTS,train_per_station,val_per_station)
    print(r[['lookback','feature_set','horizon','MAE','RMSE','R2']].to_string(index=False))
    print('ĐÃ TẠO: results/validation_experiments.csv; results/validation_experiments_config.json')

def step5(mode:str,max_train_rows:int,lookback:int,include_pm25:bool) -> None:
    need(RESULTS/'hourly.csv','python hoc_tung_buoc.py 2')
    if max_train_rows == 0:
        print('CẢNH BÁO: sử dụng TOÀN BỘ tập train. Cần đủ RAM; nên đóng ứng dụng khác.',flush=True)
    else:
        print(f'Đang dùng tối đa {max_train_rows:,} mẫu train mỗi mục tiêu (chỉ là cấu hình giới hạn).',flush=True)
    print('[5] Tạo mẫu trong RAM, huấn luyện RF/XGBoost, đánh giá val/test...',flush=True)
    samples, feats = make_supervised(read_hourly(),lookback=lookback,include_pm25=include_pm25)
    metric=train_evaluate(samples,feats,RESULTS,fast=(mode=='fast'),
                          max_train_rows=max_train_rows,include_pm25=include_pm25,save_models=True)
    metadata={
        'run_at':datetime.now().isoformat(timespec='seconds'),
        'source':'UCI Beijing Multi-Site Air Quality',
        'definition':'AQI giờ đủ 6 thành phần, nghiên cứu theo VN_AQI',
        'lookback':lookback,'mode':mode,'max_train_rows':max_train_rows,
        'include_pm25':include_pm25,'features_count':len(feats),
        'samples_by_split':{str(k):int(v) for k,v in samples.split.value_counts().items()},
        'test_not_for_tuning':True,
        'training_scope_note':'Mô hình gốc chỉ fit trên train, so sánh validation/test riêng',
        'python':platform.python_version(), 'pandas':pd.__version__,
    }
    (RESULTS/'run_config.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    print('ĐÃ TẠO: models/*.joblib, results/metrics.csv, predictions.csv, alerts.csv, ...')
    print(metric.query("target=='aqi' and split=='test'")[['horizon','model','n','MAE','RMSE','R2']].round(3).to_string(index=False))
    print('LƯU Ý: Bảng test chỉ để báo cáo cuối; không chọn tham số dựa theo kết quả test.')

def step6() -> None:
    from make_figures import main as make_basic
    from make_report_figures import run as make_extra
    for file in ('hourly.csv','metrics.csv','predictions.csv','alerts.csv','feature_importance.csv'):
        need(RESULTS/file,'python hoc_tung_buoc.py 5 --mode full --max-train-rows 0')
    print('[6] Vẽ hình dữ liệu thật, không dùng số liệu giả...',flush=True)
    make_basic()
    if (RESULTS/'validation_experiments.csv').exists():
        make_extra()
    else:
        print('Bỏ qua hình 12 (look-back) và nhóm hình bổ sung; chạy bước 4 rồi chạy lại bước 6.')
    print('ĐÃ TẠO: results/figures/*.png')

def step7() -> None:
    from export_powerbi import export
    print('[7] Xuất các bảng CSV cho Power BI; bước tạo .pbix sẽ làm trong Power BI Desktop.',flush=True)
    need(RESULTS/'hourly.csv','python hoc_tung_buoc.py 2')
    need(RESULTS/'predictions.csv','python hoc_tung_buoc.py 5 --mode full --max-train-rows 0')
    export()
    print('ĐÃ TẠO: powerbi/data/*.csv (chưa có file .pbix)')

def main() -> None:
    parser=argparse.ArgumentParser(description='CT255 – học và chạy dự án theo từng bước')
    parser.add_argument('step',type=int,choices=range(1,8),metavar='{1,2,3,4,5,6,7}')
    parser.add_argument('--lookback',type=int,default=24)
    parser.add_argument('--mode',choices=['fast','full'],default='fast')
    parser.add_argument('--max-train-rows',type=int,default=35000,
                        help='Bước 5: 0 = toàn bộ train; >0 = giới hạn số mẫu')
    parser.add_argument('--include-pm25',action='store_true')
    parser.add_argument('--train-per-station',type=int,default=1200)
    parser.add_argument('--val-per-station',type=int,default=300)
    a=parser.parse_args()
    if a.lookback<1: parser.error('lookback phải >= 1')
    if a.max_train_rows<0: parser.error('max-train-rows không được âm')
    RESULTS.mkdir(exist_ok=True,parents=True)
    if a.step==1:step1()
    elif a.step==2:step2()
    elif a.step==3:step3(a.lookback)
    elif a.step==4:step4(a.train_per_station,a.val_per_station)
    elif a.step==5:step5(a.mode,a.max_train_rows,a.lookback,a.include_pm25)
    elif a.step==6:step6()
    elif a.step==7:step7()

if __name__=='__main__':main()
