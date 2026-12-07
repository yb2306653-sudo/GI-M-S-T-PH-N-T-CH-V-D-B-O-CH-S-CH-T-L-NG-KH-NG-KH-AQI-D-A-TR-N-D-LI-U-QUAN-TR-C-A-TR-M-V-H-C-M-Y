r"""Kiểm chứng Bước 4.5 trên hourly.csv đã sinh, không sửa dữ liệu gốc.
Chạy tại gốc dự án: .\.venv\Scripts\python.exe kiem_chung_buoc_4_5.py
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
hourly_file = ROOT / 'results' / 'hourly.csv'
if not hourly_file.exists():
    raise SystemExit('Không thấy results/hourly.csv. Hãy chạy tại thư mục D:\\CT255\\demo và đặt script ở đó.')
df = pd.read_csv(hourly_file, parse_dates=['datetime'])
required = ['station','datetime','raw_6_valid','aqi_6_valid','aqi_6','n_components','PM2.5','PM10','SO2','NO2','CO','O3','nowcast_PM2.5','nowcast_PM10']
missing = [x for x in required if x not in df.columns]
if missing:
    raise SystemExit('Thiếu cột: ' + ', '.join(missing))

def boolean(col):
    if pd.api.types.is_bool_dtype(col): return col.fillna(False)
    return col.astype(str).str.lower().eq('true')

raw = boolean(df['raw_6_valid'])
aqi = boolean(df['aqi_6_valid'])
only_aqi = df.loc[aqi & ~raw].copy()
only_raw = df.loc[raw & ~aqi].copy()
both = int((raw & aqi).sum())
summary = {
    'total_rows': len(df),
    'raw_6_valid': int(raw.sum()),
    'aqi_6_valid': int(aqi.sum()),
    'both_valid': both,
    'aqi_valid_but_raw_incomplete': len(only_aqi),
    'raw_complete_but_aqi_invalid': len(only_raw),
    'net_difference': int(aqi.sum() - raw.sum()),
    'net_difference_check': len(only_aqi) - len(only_raw),
    'aqi_valid_missing_target': int((aqi & df['aqi_6'].isna()).sum()),
    'aqi_invalid_has_target': int((~aqi & df['aqi_6'].notna()).sum()),
    'aqi_range_min': float(df['aqi_6'].min()),
    'aqi_range_max': float(df['aqi_6'].max()),
}
columns = required
outdir = ROOT / 'results'
only_aqi[columns].head(50).to_csv(outdir / 'kiem_chung_aqi_co_nhung_raw_thieu.csv', index=False)
only_raw[columns].head(50).to_csv(outdir / 'kiem_chung_raw_du_nhung_aqi_thieu.csv', index=False)
(outdir / 'kiem_chung_4_5_tong_hop.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print('=== ĐỐI CHIẾU RAW VÀ AQI ===')
print(json.dumps(summary, indent=2, ensure_ascii=False))
print('ĐÃ TẠO: results/kiem_chung_4_5_tong_hop.json')
print('ĐÃ TẠO: results/kiem_chung_aqi_co_nhung_raw_thieu.csv')
print('ĐÃ TẠO: results/kiem_chung_raw_du_nhung_aqi_thieu.csv')
print('Không chỉnh sửa hourly.csv hoặc các mô hình.')
