"""태풍 궤적 × 국내 지상 관측(ASOS 일자료) 연결 — README 향후 과제 5번 검토용.

입력 (기상청 자료는 로그인·API 키가 필요해 이 저장소가 내려받지 않는다. 사용자가 받아 둔 파일을 읽는다):
  - ASOS 일자료: 기상자료개방포털 종관기상관측(ASOS) 일자료 CSV, 또는 공공데이터포털
    '기상청_지상(종관, ASOS) 일자료 조회서비스'(getWthrDataList) 응답을 CSV/JSON으로 저장한 파일
  - 관측지점정보: 기상자료개방포털 메타데이터 > 관측지점정보 CSV (지점번호, 시작일, 종료일, 위도, 경도 …)
열 이름은 포털 CSV(한글)와 API(영문) 표기를 모두 받는다(_COLUMN_CANDIDATES).

연결 방법:
  1. 태풍 관측점(6시간)마다 반경 radius_km 안의 관측소를 하버사인 거리로 찾는다.
  2. (태풍, 관측소)마다 가장 가까웠던 시각을 '최근접'으로 잡는다.
  3. 최근접 날짜 D 기준으로 D−1~D+1 강수 합·일 최대, 같은 창의 평균기온과 D−7~D−2 평균기온의 차이를 낸다.
해석 주의: 강수·기온은 태풍만이 아니라 장마전선·지형의 영향도 받는다. 결과는 '경향'으로만 쓴다.

사용 예:
  python -m sstpipe.land --asos asos_daily.csv --stations stations.csv --radius-km 300
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OUTPUT_DIR, TRACKS_PARQUET, ensure_dirs
from .core import haversine_km

DEFAULT_RADIUS_KM = 300.0
RAIN_WINDOW = (-1, 1)        # 최근접일 기준 강수 창
TA_BEFORE_WINDOW = (-7, -2)  # 기온 비교 기준 창 (태풍 영향 전)

# 표준 열 이름 → 받을 수 있는 원본 열 이름 (공백·단위 기호 차이는 _norm으로 흡수)
_COLUMN_CANDIDATES = {
    "stn_id": ["지점", "지점번호", "stnId", "stn_id", "STN"],
    "date": ["일시", "tm", "date", "TM"],
    "ta_avg": ["평균기온(°C)", "평균기온", "avgTa"],
    "ta_min": ["최저기온(°C)", "최저기온", "minTa"],
    "ta_max": ["최고기온(°C)", "최고기온", "maxTa"],
    "rn_day": ["일강수량(mm)", "일강수량", "sumRn"],
    "name": ["지점명", "stnNm"],
    "lat": ["위도", "lat", "LAT"],
    "lon": ["경도", "lon", "LON"],
    "start": ["시작일", "start"],
    "end": ["종료일", "end"],
}


def _norm(name: str) -> str:
    return str(name).replace(" ", "").replace("℃", "°C").replace("(C)", "(°C)").lower()


def _rename(df: pd.DataFrame, fields: list[str], required: list[str]) -> pd.DataFrame:
    lookup = {_norm(c): c for c in df.columns}
    mapping = {}
    for f in fields:
        for cand in _COLUMN_CANDIDATES[f]:
            if _norm(cand) in lookup:
                mapping[lookup[_norm(cand)]] = f
                break
    missing = [f for f in required if f not in mapping.values()]
    if missing:
        raise ValueError(f"필수 열 없음: {missing} (받은 열: {list(df.columns)})")
    return df.rename(columns=mapping)[[f for f in fields if f in mapping.values()]]


def _read_table(path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        items = obj
        for key in ("response", "body", "items", "item"):     # 공공데이터포털 JSON 응답 구조
            if isinstance(items, dict) and key in items:
                items = items[key]
        return pd.DataFrame(items)
    for enc in ("utf-8-sig", "cp949"):                       # 포털 CSV는 보통 cp949
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없음: {path}")


def load_asos_daily(path_or_df) -> pd.DataFrame:
    """ASOS 일자료 → stn_id, date, ta_avg, ta_min, ta_max, rn_day.

    일강수량 공란은 0으로 바꾸지 않고 NaN으로 둔다(무강수인지 결측인지 원본만으로 구분되지 않는다).
    """
    raw = path_or_df if isinstance(path_or_df, pd.DataFrame) else _read_table(path_or_df)
    df = _rename(raw, ["stn_id", "date", "ta_avg", "ta_min", "ta_max", "rn_day"], ["stn_id", "date"])
    df["stn_id"] = pd.to_numeric(df["stn_id"], errors="coerce").astype("Int64")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    for c in ("ta_avg", "ta_min", "ta_max", "rn_day"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    return df.dropna(subset=["stn_id", "date"]).drop_duplicates(["stn_id", "date"]).reset_index(drop=True)


def load_stations(path_or_df) -> pd.DataFrame:
    """관측지점정보 → stn_id, name, lat, lon, start, end. 지점 이전 이력은 행이 여러 개다."""
    raw = path_or_df if isinstance(path_or_df, pd.DataFrame) else _read_table(path_or_df)
    df = _rename(raw, ["stn_id", "name", "lat", "lon", "start", "end"], ["stn_id", "lat", "lon"])
    df["stn_id"] = pd.to_numeric(df["stn_id"], errors="coerce").astype("Int64")
    for c in ("lat", "lon"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("start", "end"):
        df[c] = pd.to_datetime(df[c], errors="coerce") if c in df.columns else pd.NaT
    if "name" not in df.columns:
        df["name"] = pd.NA
    return df.dropna(subset=["stn_id", "lat", "lon"]).reset_index(drop=True)


def _active(stations: pd.DataFrame, when: pd.Timestamp) -> pd.DataFrame:
    """그 날짜에 운영 중인 위치. 시작·종료일이 없으면 그대로 쓴다."""
    ok = (stations["start"].isna() | (stations["start"] <= when)) & (stations["end"].isna() | (stations["end"] >= when))
    return stations[ok].drop_duplicates("stn_id", keep="last")


def nearest_approach(tracks: pd.DataFrame, stations: pd.DataFrame, radius_km: float = DEFAULT_RADIUS_KM) -> pd.DataFrame:
    """(태풍, 관측소)마다 반경 안 최근접 관측점: sid, name, season, stn_id, time, dist_km, wind_kt, lat, lon."""
    rows = []
    for (sid, name, season), g in tracks.groupby(["sid", "name", "season"], sort=False):
        st = _active(stations, pd.Timestamp(g["time"].min()).normalize())
        if st.empty:
            continue
        d = haversine_km(g["lat"].to_numpy()[:, None], g["lon"].to_numpy()[:, None],
                         st["lat"].to_numpy()[None, :], st["lon"].to_numpy()[None, :])   # (점, 관측소)
        best = d.argmin(axis=0)
        dmin = d[best, np.arange(d.shape[1])]
        for j in np.flatnonzero(dmin <= radius_km):
            p = g.iloc[best[j]]
            rows.append({"sid": sid, "name": name, "season": season, "stn_id": int(st["stn_id"].iloc[j]),
                         "stn_name": st["name"].iloc[j], "time": p["time"], "dist_km": float(dmin[j]),
                         "wind_kt": float(p["wind_kt"]), "storm_lat": float(p["lat"]), "storm_lon": float(p["lon"])})
    cols = ["sid", "name", "season", "stn_id", "stn_name", "time", "dist_km", "wind_kt", "storm_lat", "storm_lon"]
    return pd.DataFrame(rows, columns=cols)


def _window(obs: pd.DataFrame, stn: int, day: pd.Timestamp, lo: int, hi: int) -> pd.DataFrame:
    return obs[(obs["stn_id"] == stn) & obs["date"].between(day + pd.Timedelta(days=lo), day + pd.Timedelta(days=hi))]


def station_events(approach: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    """최근접 이벤트마다 강수·기온 지표. 창의 관측일이 모자라면 해당 지표는 NaN, n_rain_days로 확인한다."""
    out = approach.copy()
    rn_sum, rn_max, n_rn, ta_during, ta_before = [], [], [], [], []
    n_need = RAIN_WINDOW[1] - RAIN_WINDOW[0] + 1
    for stn, t in zip(out["stn_id"], out["time"]):
        day = pd.Timestamp(t).normalize()
        w = _window(obs, stn, day, *RAIN_WINDOW)
        r = w["rn_day"].dropna()
        n_rn.append(int(r.size))
        rn_sum.append(float(r.sum()) if r.size == n_need else np.nan)
        rn_max.append(float(r.max()) if r.size else np.nan)
        ta_during.append(float(w["ta_avg"].mean()) if w["ta_avg"].notna().any() else np.nan)
        b = _window(obs, stn, day, *TA_BEFORE_WINDOW)["ta_avg"]
        ta_before.append(float(b.mean()) if b.notna().any() else np.nan)
    out["rain_sum_mm"] = rn_sum
    out["rain_max_mm"] = rn_max
    out["n_rain_days"] = n_rn
    out["ta_during"] = ta_during
    out["ta_before"] = ta_before
    out["ta_change"] = out["ta_during"] - out["ta_before"]
    return out


def summarize_events(ev: pd.DataFrame) -> dict:
    from scipy import stats as st

    def corr(x, y):
        m = ev[x].notna() & ev[y].notna()
        if m.sum() < 10:
            return {"n": int(m.sum())}
        r, p = st.spearmanr(ev.loc[m, x], ev.loc[m, y])
        return {"n": int(m.sum()), "spearman_rho": round(float(r), 3), "p": float(p)}

    return {
        "events": int(len(ev)), "storms": int(ev["sid"].nunique()), "stations": int(ev["stn_id"].nunique()),
        "dist_vs_rain_sum": corr("dist_km", "rain_sum_mm"),
        "wind_vs_rain_sum": corr("wind_kt", "rain_sum_mm"),
        "dist_vs_ta_change": corr("dist_km", "ta_change"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asos", required=True, help="ASOS 일자료 CSV/JSON")
    ap.add_argument("--stations", required=True, help="관측지점정보 CSV")
    ap.add_argument("--radius-km", type=float, default=DEFAULT_RADIUS_KM)
    a = ap.parse_args()

    ensure_dirs()
    tracks = pd.read_parquet(TRACKS_PARQUET)
    ev = station_events(nearest_approach(tracks, load_stations(a.stations), a.radius_km), load_asos_daily(a.asos))
    ev.to_csv(OUTPUT_DIR / "land_events.csv", index=False)
    summary = summarize_events(ev)
    (OUTPUT_DIR / "land_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
