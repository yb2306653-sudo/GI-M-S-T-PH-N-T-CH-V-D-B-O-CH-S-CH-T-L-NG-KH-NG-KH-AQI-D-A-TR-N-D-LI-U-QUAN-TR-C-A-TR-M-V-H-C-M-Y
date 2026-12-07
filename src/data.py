"""Đọc và kiểm định 12 tệp PRSA 2017; KHÔNG đọc data.csv/test.csv ngoài ZIP."""
from __future__ import annotations
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .aqi import POLLUTANTS

WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
NUMERIC = list(POLLUTANTS) + WEATHER


def read_uci_dataset(source: str | Path) -> pd.DataFrame:
    source = Path(source)
    frames = []
    if source.is_dir():
        files = sorted(source.rglob('PRSA_Data_*.csv'))
        if len(files) != 12:
            raise ValueError(f"Cần đúng 12 CSV PRSA, tìm thấy {len(files)}")
        frames = [pd.read_csv(f, na_values=['NA']) for f in files]
    else:
        # Gói ZIP gốc UCI chứa ZIP con PRSA2017... và hai CSV khác không liên quan.
        with zipfile.ZipFile(source) as outer:
            inner_file = next((p for p in outer.namelist() if p.endswith('PRSA2017_Data_20130301-20170228.zip')), None)
            if inner_file:
                payload = outer.read(inner_file)
            else:
                payload = source.read_bytes()
        with zipfile.ZipFile(io.BytesIO(payload)) as inner:
            files = sorted(p for p in inner.namelist() if p.endswith('.csv') and 'PRSA_Data_' in p)
            if len(files) != 12:
                raise ValueError(f"Cần đúng 12 CSV PRSA, tìm thấy {len(files)}")
            frames = [pd.read_csv(io.BytesIO(inner.read(p)), na_values=['NA']) for p in files]
    d = pd.concat(frames, ignore_index=True)
    d['datetime'] = pd.to_datetime(d[['year','month','day','hour']])
    d = d.drop(columns=['No','year','month','day','hour'], errors='ignore')
    for col in NUMERIC:
        d[col] = pd.to_numeric(d[col], errors='coerce')
        if col not in ('TEMP', 'DEWP'):
            d.loc[d[col] < 0, col] = np.nan # nhiệt độ âm và điểm sương âm vẫn hợp lệ
    # Kiểm tra thông số khí tượng có điều kiện vật lý
    d.loc[(d['RAIN'] < 0) | (d['WSPM'] < 0), ['RAIN', 'WSPM']] = np.nan
    d['pm25_gt_pm10'] = d['PM2.5'].gt(d['PM10']) & d['PM2.5'].notna() & d['PM10'].notna()
    if d.duplicated(['station', 'datetime']).any():
        raise ValueError('Dữ liệu bị trùng station–datetime. Hãy đối soát trước khi xử lý.')
    d = d.sort_values(['station','datetime']).reset_index(drop=True)
    # Không tạo dòng quan trắc giả; PRSA có mốc giờ đầy đủ.
    for station, group in d.groupby('station'):
        if len(group) != len(pd.date_range(group.datetime.min(), group.datetime.max(), freq='h')):
            raise ValueError(f"Có giờ thiếu hoặc không đều ở trạm {station}")
    return d


def make_quality_table(d: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for station,g in d.groupby('station', sort=True):
        rec={"station":station,"rows":len(g),"start":g.datetime.min(),"end":g.datetime.max(),
             "pm25_gt_pm10":int(g['pm25_gt_pm10'].sum()),
             "raw6_complete":int(g[list(POLLUTANTS)].notna().all(axis=1).sum())}
        for p in POLLUTANTS:
            rec[f"missing_{p}"] = int(g[p].isna().sum())
            rec[f"missing_rate_{p}"] = float(100*g[p].isna().mean())
        rows.append(rec)
    return pd.DataFrame(rows)
