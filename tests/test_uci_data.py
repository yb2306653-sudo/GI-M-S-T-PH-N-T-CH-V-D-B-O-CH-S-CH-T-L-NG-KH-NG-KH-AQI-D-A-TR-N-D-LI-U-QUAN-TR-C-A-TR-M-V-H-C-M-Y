from pathlib import Path
from src.data import read_uci_dataset

def test_uci_source_zip_has_12_stations_and_no_duplicate_hours():
    p=Path(__file__).parents[1]/'data/beijing_uci_source.zip'
    if not p.exists(): return   # tệp đầu vào có thể đặt ngoài gói mã nguồn
    df=read_uci_dataset(p)
    assert len(df)==420768
    assert df.station.nunique()==12
    assert not df.duplicated(['station','datetime']).any()
