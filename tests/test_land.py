"""태풍 궤적 × ASOS 일자료 연결 (합성 데이터, Spark·xarray 불필요)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sstpipe import land


def _stations() -> pd.DataFrame:
    return pd.DataFrame({
        "지점": [108, 159, 184, 159],
        "시작일": ["1907-10-01", "2000-01-01", "1923-05-01", "1904-04-09"],
        "종료일": [None, None, None, "1999-12-31"],                 # 159는 이전 이력이 있다
        "지점명": ["서울", "부산", "제주", "부산(옛)"],
        "위도": [37.5714, 35.1047, 33.5141, 30.0],
        "경도": [126.9658, 129.0320, 126.5297, 120.0],
    })


def _track() -> pd.DataFrame:
    """제주 남쪽에서 부산 쪽으로 북동진, 9/6 00시에 부산 바로 앞을 지난다."""
    t = pd.date_range("2022-09-05 00:00", "2022-09-06 18:00", freq="6h")
    lat = np.linspace(31.0, 36.5, len(t))
    lon = np.linspace(126.0, 130.4, len(t))
    return pd.DataFrame({"sid": "2022X", "name": "TESTX", "season": 2022, "time": t, "lat": lat, "lon": lon,
                         "wind_kt": np.linspace(110, 70, len(t))})


def _obs() -> pd.DataFrame:
    days = pd.date_range("2022-08-25", "2022-09-12", freq="D")
    rows = []
    for stn in (108, 159, 184):
        for d in days:
            storm = pd.Timestamp("2022-09-05") <= d <= pd.Timestamp("2022-09-07")
            rows.append({"지점": stn, "일시": d.strftime("%Y-%m-%d"), "평균기온(°C)": 25.0 if storm else 28.0,
                         "최저기온(°C)": 22.0, "최고기온(°C)": 31.0, "일강수량(mm)": 100.0 if storm and stn == 159 else 0.0})
    return pd.DataFrame(rows)


def test_column_aliases_portal_and_api(tmp_path):
    p = tmp_path / "asos.csv"
    _obs().to_csv(p, index=False, encoding="cp949")              # 포털 CSV는 cp949
    portal = land.load_asos_daily(p)
    assert set(portal.columns) == {"stn_id", "date", "ta_avg", "ta_min", "ta_max", "rn_day"}
    api = {"response": {"body": {"items": {"item": [
        {"tm": "2022-09-06", "stnId": "159", "avgTa": "24.1", "minTa": "", "maxTa": "27.0", "sumRn": "189.5"}]}}}}
    j = tmp_path / "asos.json"
    j.write_text(json.dumps(api), encoding="utf-8")
    one = land.load_asos_daily(j)
    assert one.loc[0, "stn_id"] == 159 and one.loc[0, "rn_day"] == 189.5 and np.isnan(one.loc[0, "ta_min"])


def test_missing_required_column_is_reported():
    with pytest.raises(ValueError, match="필수 열"):
        land.load_stations(pd.DataFrame({"지점": [1], "위도": [35.0]}))


def test_nearest_approach_uses_active_station_and_radius():
    st = land.load_stations(_stations())
    got = land.nearest_approach(_track(), st, radius_km=300).set_index("stn_id")
    assert set(got.index) == {159, 184}                         # 서울(약 324km)은 반경 밖
    assert got.loc[159, "dist_km"] < 30                         # 옛 위치(30N,120E)가 아니라 현재 위치로 계산
    assert got.loc[159, "time"] == pd.Timestamp("2022-09-06 06:00")
    assert 100 < got.loc[184, "dist_km"] < 150
    assert set(land.nearest_approach(_track(), st, radius_km=400)["stn_id"]) == {108, 159, 184}
    assert land.nearest_approach(_track(), st, radius_km=10).empty


def test_station_events_rain_and_temperature():
    st = land.load_stations(_stations())
    ev = land.station_events(land.nearest_approach(_track(), st, 300), land.load_asos_daily(_obs())).set_index("stn_id")
    busan = ev.loc[159]
    assert busan["n_rain_days"] == 3
    assert busan["rain_sum_mm"] >= 200 and busan["rain_max_mm"] == 100.0
    assert busan["ta_before"] == 28.0 and busan["ta_change"] < 0
    assert ev.loc[184, "rain_max_mm"] == 0.0


def test_rain_sum_needs_full_window():
    st = land.load_stations(_stations())
    obs = land.load_asos_daily(_obs())
    obs.loc[(obs["stn_id"] == 159) & (obs["date"] == pd.Timestamp("2022-09-06")), "rn_day"] = np.nan   # 결측 하루
    ev = land.station_events(land.nearest_approach(_track(), st, 300), obs).set_index("stn_id")
    assert np.isnan(ev.loc[159, "rain_sum_mm"]) and ev.loc[159, "n_rain_days"] == 2


def test_summary_runs():
    st = land.load_stations(_stations())
    ev = land.station_events(land.nearest_approach(_track(), st, 300), land.load_asos_daily(_obs()))
    s = land.summarize_events(ev)
    assert s["storms"] == 1 and s["events"] == len(ev) and "n" in s["dist_vs_rain_sum"]
