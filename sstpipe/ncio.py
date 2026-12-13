"""NetCDF4(OISST v2.1 daily) 입출력. xarray 의존 모듈.

OISST v2.1 daily 파일 구조 (NCEI 배포본):
  dims: time(1), zlev(1), lat(720), lon(1440)
  vars: sst, anom, err, ice  (scale_factor/_FillValue는 xarray가 자동 디코딩)
lat 정렬 방향은 파일마다 가정하지 않고 런타임에 확인한다.
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

from .config import REGION, Region
from .core import sst_frame


def _lat_slice(lat_values: np.ndarray, lo: float, hi: float) -> slice:
    # 내림차순 좌표에 slice(lo, hi)를 주면 빈 배열이 반환되므로 방향을 맞춘다.
    return slice(lo, hi) if lat_values[0] <= lat_values[-1] else slice(hi, lo)


def read_oisst_region(path: str, region: Region = REGION, engine: str | None = None) -> pd.DataFrame:
    """일별 OISST 파일 1개 → 영역 슬라이싱 → 표준 SST 행(DataFrame)."""
    import xarray as xr

    with xr.open_dataset(path, engine=engine) as ds:
        sub = ds[["sst", "anom"]]
        if "zlev" in sub.dims:
            sub = sub.isel(zlev=0)
        sub = sub.sel(
            lat=_lat_slice(ds["lat"].values, region.lat_min, region.lat_max),
            lon=slice(region.lon_min, region.lon_max),
        ).isel(time=0).load()   # 라벨 기반 슬라이싱 후 필요한 블록만 읽는다

    lat2d, lon2d = np.meshgrid(sub["lat"].values, sub["lon"].values, indexing="ij")
    return sst_frame(
        sub["time"].values,
        lat2d.ravel(),
        lon2d.ravel(),
        sub["sst"].values.ravel(),
        sub["anom"].values.ravel(),
    )


def regional_daily_mean(path: str, region: Region = REGION) -> tuple[str, int, float]:
    """벤치마크 공통 작업 단위: (date, 유효 셀 수, 영역 평균 SST)."""
    df = read_oisst_region(path, region)
    return str(df["date"].iloc[0]), len(df), float(df["sst"].astype("float64").mean())


def describe(path: str) -> None:
    """스키마 확인용: 좌표 범위·정렬 방향·변수 속성 출력."""
    import xarray as xr

    with xr.open_dataset(path) as ds:
        print(ds)
        lat = ds["lat"].values
        lon = ds["lon"].values
        print(f"\nlat: {lat[0]} → {lat[-1]} ({'ascending' if lat[0] < lat[-1] else 'DESCENDING'}), n={lat.size}")
        print(f"lon: {lon[0]} → {lon[-1]}, n={lon.size}")
        for v in ("sst", "anom"):
            print(f"\n[{v}] attrs: {dict(ds[v].attrs)}")
        # 기후값 기준 기간은 anom 변수 속성이 아니라 전역 속성(references) 문장 안에 있다
        for k, val in ds.attrs.items():
            for sent in re.split(r"(?<=\.)\s+|(?<=submitted\.)", str(val)):   # 'OI.v2' 같은 약어에서 끊지 않음
                if "climatology" in sent.lower():
                    print(f"[global:{k}] {sent.strip()}")
    df = read_oisst_region(path)
    print(f"\n영역 슬라이스 결과: {len(df):,} 해양 셀 (최대 48,000), "
          f"sst {df['sst'].min():.2f}~{df['sst'].max():.2f} °C, date={df['date'].iloc[0]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="OISST 파일 스키마 확인")
    ap.add_argument("path")
    describe(ap.parse_args().path)


if __name__ == "__main__":
    main()
