"""Bước 4.5: phân tích các trường hợp vượt breakpoint VN_AQI.
Chạy tại D:\\CT255\\demo bằng Python trong .venv. Không chỉnh sửa hourly.csv.
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
FILE = RESULTS / 'hourly.csv'
if not FILE.exists():
    raise SystemExit('Thiếu results/hourly.csv. Đặt script tại thư mục gốc dự án.')

d = pd.read_csv(FILE, parse_dates=['datetime'], low_memory=False)
POLLUTANTS = ['PM2.5','PM10','SO2','NO2','CO','O3']
thresholds = {'PM2.5':500, 'PM10':600, 'SO2':2630, 'NO2':3850, 'CO':150000, 'O3':1200}
# Bụi so sánh với giá trị Nowcast, không phải nồng độ gốc tức thời.
inputs = {p: (f'nowcast_{p}' if p in ('PM2.5','PM10') else p) for p in POLLUTANTS}
needed = ['station','datetime','aqi_6_valid','aqi_6','any_capped'] + list(inputs.values())
missing = [c for c in needed if c not in d.columns]
if missing:
    raise SystemExit('Thiếu cột trong hourly.csv: ' + ', '.join(missing))

flags = pd.DataFrame({p: d[inputs[p]].gt(thresholds[p]).fillna(False) for p in POLLUTANTS})
any_derived = flags.any(axis=1)
any_stored = d['any_capped'].astype(str).str.lower().eq('true')
valid_aqi = d['aqi_6_valid'].astype(str).str.lower().eq('true')

by_pollutant = []
for p in POLLUTANTS:
    f = flags[p]
    by_pollutant.append({
        'pollutant': p,
        'input_column': inputs[p],
        'maximum_breakpoint_ug_m3': thresholds[p],
        'n_rows_over_breakpoint': int(f.sum()),
        'n_rows_over_breakpoint_and_aqi6_valid': int((f & valid_aqi).sum()),
        'observed_max_input_ug_m3': float(d[inputs[p]].max()) if d[inputs[p]].notna().any() else None,
    })
by_pollutant = pd.DataFrame(by_pollutant).sort_values('n_rows_over_breakpoint',ascending=False)

by_station = (d.assign(capped=any_derived).groupby('station',as_index=False)
              .agg(n_rows=('capped','size'), n_capped=('capped','sum')))
by_station['pct_capped'] = (by_station['n_capped'] / by_station['n_rows'] * 100).round(4)
by_station = by_station.sort_values('n_capped',ascending=False)

capped = d.loc[any_derived,['station','datetime','aqi_6','aqi_6_valid']].copy()
capped['pollutants_over_limit'] = flags.loc[any_derived].apply(
    lambda row: ', '.join(row.index[row.to_numpy()]),axis=1)
capped['aqi_equals_500'] = capped['aqi_6'].eq(500)
capped['year'] = capped['datetime'].dt.year

by_year = capped.groupby('year').agg(n_capped=('station','size'),
                                    n_aqi6_valid=('aqi_6_valid',lambda col: int(col.astype(str).str.lower().eq('true').sum())),
                                    n_aqi500=('aqi_equals_500','sum')).reset_index()
summary = {
    'total_rows': int(len(d)),
    'n_rows_capped_recalculated': int(any_derived.sum()),
    'n_rows_capped_saved_flag': int(any_stored.sum()),
    'n_flag_mismatch': int((any_derived != any_stored).sum()),
    'n_capped_with_aqi6_valid': int((any_derived & valid_aqi).sum()),
    'n_capped_without_aqi6_valid': int((any_derived & ~valid_aqi).sum()),
    'n_capped_with_aqi6_equal_500': int((any_derived & d['aqi_6'].eq(500)).sum()),
    'n_capped_with_aqi6_less_than_500': int((any_derived & d['aqi_6'].lt(500)).sum()),
    'n_rows_over_more_than_one_pollutant': int(flags.sum(axis=1).gt(1).sum()),
    'note': 'Cờ vượt ngưỡng dùng Nowcast của bụi; giá trị bị giới hạn ở AQI thành phần 500. Không phải mọi giờ có cờ vượt ngưỡng đều có nhãn AQI_6 hợp lệ.'
}
RESULTS.mkdir(parents=True,exist_ok=True)
(RESULTS/'kiem_chung_4_5_vuot_nguong_tong_hop.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
by_pollutant.to_csv(RESULTS/'kiem_chung_4_5_vuot_nguong_theo_chat.csv',index=False)
by_station.to_csv(RESULTS/'kiem_chung_4_5_vuot_nguong_theo_tram.csv',index=False)
by_year.to_csv(RESULTS/'kiem_chung_4_5_vuot_nguong_theo_nam.csv',index=False)
capped.head(100).to_csv(RESULTS/'kiem_chung_4_5_vuot_nguong_100_mau.csv',index=False)
print('=== KIEM TRA VUOT BREAKPOINT (AQI GIO) ===')
print(json.dumps(summary,indent=2,ensure_ascii=False))
print('\n--- THEO CHAT ---')
print(by_pollutant[['pollutant','n_rows_over_breakpoint','n_rows_over_breakpoint_and_aqi6_valid']].to_string(index=False))
print('\n--- THEO TRAM ---')
print(by_station[['station','n_capped']].to_string(index=False))
print('\nĐÃ TẠO 5 FILE kiểm_chứng_4_5_* trong results/. Không chỉnh sửa hourly.csv.')
