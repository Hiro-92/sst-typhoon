"""Spark/xarray에 의존하지 않는 순수 로직 (pandas/numpy).

- 격자 인덱스 변환: 두 데이터셋을 동일 키 (date, lat_idx, lon_idx)로 정렬하는 핵심
- IBTrACS 정제 / 강도 변화 계산
- pandas 기준(reference) 조인: Spark 결과 교차검증용
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import (
    COASTAL_BOXES,
    COASTAL_DIST_KM,
    GRID_RES,
    N_LAT,
    N_LON,
    REINT_DROP_KT,
    REINT_RISE_KT,
    RI_THRESHOLD_KT,
    Region,
)

# --------------------------------------------------------------------------- #
# 격자 인덱스
# --------------------------------------------------------------------------- #

def lat_to_idx(lat) -> np.ndarray:
    """위도 → OISST 행 인덱스. 셀 [−90+0.25i, −90+0.25(i+1)) 에 속하는 i."""
    idx = np.floor((np.asarray(lat, dtype="float64") + 90.0) / GRID_RES).astype("int32")
    return np.clip(idx, 0, N_LAT - 1)


def lon_to_idx(lon) -> np.ndarray:
    """경도(−180~180 또는 0~360) → OISST 열 인덱스 (0~360 체계)."""
    lon360 = np.mod(np.asarray(lon, dtype="float64"), 360.0)
    return (np.floor(lon360 / GRID_RES).astype("int32")) % N_LON


def idx_to_lat(idx) -> np.ndarray:
    return -90.0 + GRID_RES * (np.asarray(idx) + 0.5)


def idx_to_lon(idx) -> np.ndarray:
    return GRID_RES * (np.asarray(idx) + 0.5)


def neighbor_offsets(radius_cells: int) -> pd.DataFrame:
    """원형 이웃 셀 오프셋 (di, dj). radius 4 → 49셀."""
    r = int(radius_cells)
    rng = np.arange(-r, r + 1)
    di, dj = np.meshgrid(rng, rng, indexing="ij")
    mask = di**2 + dj**2 <= r * r
    return pd.DataFrame({"di": di[mask].astype("int32"), "dj": dj[mask].astype("int32")})


def key_offsets(radius_cells: int, day_offsets: Sequence[int]) -> pd.DataFrame:
    """(di, dj, day_offset) 전체 조합 — Spark에서 broadcast cross join 대상."""
    nb = neighbor_offsets(radius_cells)
    days = pd.DataFrame({"day_offset": np.asarray(day_offsets, dtype="int32")})
    return nb.merge(days, how="cross")


# --------------------------------------------------------------------------- #
# IBTrACS 정제
# --------------------------------------------------------------------------- #

IBTRACS_COLS = [
    "SID", "SEASON", "NAME", "ISO_TIME", "NATURE", "LAT", "LON",
    "TRACK_TYPE", "DIST2LAND", "LANDFALL", "USA_WIND", "USA_PRES",
]


def read_ibtracs_csv(path) -> pd.DataFrame:
    """IBTrACS CSV는 2번째 줄이 단위 행이므로 건너뛴다. 결측은 공백 문자열."""
    return pd.read_csv(
        path,
        skiprows=[1],
        usecols=IBTRACS_COLS,
        na_values=[" ", ""],
        keep_default_na=True,
        low_memory=False,
    )


def clean_tracks(raw: pd.DataFrame, years: Iterable[int], region: Region) -> pd.DataFrame:
    """분석용 궤적 테이블.

    결정 근거:
    - 풍속은 USA_WIND(JTWC, 1분 평균)만 사용. WMO_WIND(JMA, 10분 평균)와 섞으면
      평균 시간 차이로 강도 변화량이 왜곡된다.
    - TRACK_TYPE == MAIN (재분석 반영 주 궤적), NATURE == TS (열대 구조일 때만 SST 영향 해석이 유효)
    - 6시간 정규 관측 시각만 사용 (보간된 3시간 점 제외)
    """
    df = raw.copy()
    df["time"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    for c in ("SEASON", "LAT", "LON", "DIST2LAND", "LANDFALL", "USA_WIND", "USA_PRES"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    years = set(int(y) for y in years)
    lon360 = np.mod(df["LON"], 360.0)
    m = (
        df["time"].notna()
        & df["SEASON"].isin(years)
        & (df["TRACK_TYPE"].astype(str).str.upper() == "MAIN")
        & (df["NATURE"].astype(str).str.upper() == "TS")
        & (df["time"].dt.hour % 6 == 0)
        & (df["time"].dt.minute == 0)
        & df["USA_WIND"].notna()
        & df["LAT"].between(region.lat_min, region.lat_max)
        & lon360.between(region.lon_min, region.lon_max)
    )
    out = pd.DataFrame({
        "sid": df.loc[m, "SID"].astype(str),
        "season": df.loc[m, "SEASON"].astype("int32"),
        "name": df.loc[m, "NAME"].astype(str).str.upper(),
        "time": df.loc[m, "time"],
        "lat": df.loc[m, "LAT"].astype("float64"),
        "lon": lon360[m].astype("float64"),
        "wind_kt": df.loc[m, "USA_WIND"].astype("float64"),
        "pres_hpa": df.loc[m, "USA_PRES"].astype("float64"),
        "dist2land_km": df.loc[m, "DIST2LAND"].astype("float64"),
        "landfall_km": df.loc[m, "LANDFALL"].astype("float64"),
    })
    out = out.sort_values(["sid", "time"]).drop_duplicates(["sid", "time"]).reset_index(drop=True)
    return out


def add_intensity_change(tracks: pd.DataFrame, hours: int = 24) -> pd.DataFrame:
    """정확히 ±hours 시각의 동일 태풍 관측과 시간 기준 self-merge (관측 공백 시 NaN)."""
    base = tracks[["sid", "time", "wind_kt"]]
    fwd = base.assign(time=base["time"] - pd.Timedelta(hours=hours)).rename(columns={"wind_kt": "wind_fwd"})
    bwd = base.assign(time=base["time"] + pd.Timedelta(hours=hours)).rename(columns={"wind_kt": "wind_bwd"})
    out = tracks.merge(fwd, on=["sid", "time"], how="left").merge(bwd, on=["sid", "time"], how="left")
    out[f"dv{hours}"] = out["wind_fwd"] - out["wind_kt"]          # 향후 24h 강도 변화
    out[f"dv{hours}_prev"] = out["wind_kt"] - out["wind_bwd"]     # 직전 24h 강도 변화
    out["is_ri"] = out[f"dv{hours}"] >= RI_THRESHOLD_KT
    out["is_reint"] = (out[f"dv{hours}_prev"] <= -REINT_DROP_KT) & (out[f"dv{hours}"] >= REINT_RISE_KT)
    return out.drop(columns=["wind_fwd", "wind_bwd"])


def label_coast(tracks: pd.DataFrame) -> pd.DataFrame:
    """연안 근사 라벨: DIST2LAND ≤ 300km 이면서 국가 박스 내부. 겹치면 먼저 매칭된 국가."""
    out = tracks.copy()
    out["coast"] = pd.Series(pd.NA, index=out.index, dtype="object")
    near = out["dist2land_km"] <= COASTAL_DIST_KM
    for name, (la0, la1, lo0, lo1) in COASTAL_BOXES.items():
        hit = near & out["coast"].isna() & out["lat"].between(la0, la1) & out["lon"].between(lo0, lo1)
        out.loc[hit, "coast"] = name
    return out


def add_grid_keys(tracks: pd.DataFrame) -> pd.DataFrame:
    out = tracks.copy()
    out["date"] = out["time"].dt.normalize()
    out["lat_idx"] = lat_to_idx(out["lat"])
    out["lon_idx"] = lon_to_idx(out["lon"])
    out = out.reset_index(drop=True)
    out["point_id"] = np.arange(len(out), dtype="int64")
    return out


def build_tracks(raw: pd.DataFrame, years: Iterable[int], region: Region) -> pd.DataFrame:
    t = clean_tracks(raw, years, region)
    t = add_intensity_change(t, 24)
    t = label_coast(t)
    return add_grid_keys(t)


# --------------------------------------------------------------------------- #
# SST 행 변환 + pandas 기준 조인
# --------------------------------------------------------------------------- #

def sst_frame(date, lat, lon, sst, anom) -> pd.DataFrame:
    """1일치 격자(1D로 펼친 배열) → 표준 SST 행 스키마. NaN(육지/해빙) 제거."""
    sst = np.asarray(sst, dtype="float32")
    keep = ~np.isnan(sst)
    lat = np.asarray(lat)[keep]
    lon = np.asarray(lon)[keep]
    ts = pd.Timestamp(date).normalize()
    n = int(keep.sum())
    return pd.DataFrame({
        "date": [ts.date()] * n,
        "year": np.full(n, ts.year, dtype="int32"),
        "month": np.full(n, ts.month, dtype="int32"),
        "lat_idx": lat_to_idx(lat),
        "lon_idx": lon_to_idx(lon),
        "sst": sst[keep],
        "anom": np.asarray(anom, dtype="float32")[keep],
    })


def expand_keys(tracks: pd.DataFrame, offsets: pd.DataFrame) -> pd.DataFrame:
    k = tracks[["point_id", "date", "lat_idx", "lon_idx"]].merge(offsets, how="cross")
    k["date"] = (pd.to_datetime(k["date"]) + pd.to_timedelta(k["day_offset"], unit="D")).dt.date
    k["lat_idx"] = (k["lat_idx"] + k["di"]).clip(0, N_LAT - 1)
    k["lon_idx"] = (k["lon_idx"] + k["dj"]) % N_LON
    return k[["point_id", "day_offset", "date", "lat_idx", "lon_idx"]]


def aggregate_point_sst(joined: pd.DataFrame) -> pd.DataFrame:
    g = (joined.groupby(["point_id", "day_offset"], as_index=False)
               .agg(sst=("sst", "mean"), anom=("anom", "mean"), n=("sst", "size")))
    return g


def pivot_point_sst(agg: pd.DataFrame) -> pd.DataFrame:
    """(point_id, day_offset) → 한 행. 열 이름: sst_m3, sst_0, sst_p3 등."""
    def tag(d: int) -> str:
        return "0" if d == 0 else (f"m{abs(d)}" if d < 0 else f"p{d}")

    wide = agg.pivot(index="point_id", columns="day_offset", values=["sst", "anom", "n"])
    wide.columns = [f"{v}_{tag(int(d))}" for v, d in wide.columns]
    wide = wide.reset_index()
    if {"sst_m3", "sst_p3"}.issubset(wide.columns):
        wide["cooling"] = wide["sst_p3"] - wide["sst_m3"]   # 음수 = 통과 후 냉각(용승/혼합)
    return wide


def join_pandas(tracks: pd.DataFrame, sst: pd.DataFrame, offsets: pd.DataFrame) -> pd.DataFrame:
    """Spark 결과 교차검증용 기준 구현 (소규모 데이터 전용)."""
    keys = expand_keys(tracks, offsets)
    s = sst[["date", "lat_idx", "lon_idx", "sst", "anom"]]
    joined = keys.merge(s, on=["date", "lat_idx", "lon_idx"], how="inner")
    return pivot_point_sst(aggregate_point_sst(joined))
