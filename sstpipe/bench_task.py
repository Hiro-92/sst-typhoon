"""벤치마크 단일 실행 (benchmark.py가 별도 프로세스로 호출 → 매 실행 깨끗한 JVM/프로세스).

공통 작업 T: N개 파일 읽기 → 영역 슬라이싱 → 해양 셀만 남김 → 날짜별 (셀 수, 평균 SST) 계산.
세 모드 모두 동일 결과를 내므로 결과 checksum으로 정합성도 확인한다.
"""
from __future__ import annotations

import argparse
import json
import time

from .config import REGION


def run_serial(files: list[str]) -> list[tuple]:
    from .ncio import regional_daily_mean
    return [regional_daily_mean(f) for f in files]


def run_dask(files: list[str], cores: int, scheduler: str) -> list[tuple]:
    """Xarray Parallel I/O: open_mfdataset(parallel=True) + dask 스케줄러.
    threads: netCDF4/HDF5 백엔드는 전역 락으로 I/O가 직렬화될 수 있다 → processes와 비교 포인트."""
    import dask
    import xarray as xr

    from .ncio import _lat_slice

    def pre(ds):
        ds = ds[["sst"]]
        if "zlev" in ds.dims:
            ds = ds.isel(zlev=0)
        return ds.sel(lat=_lat_slice(ds["lat"].values, REGION.lat_min, REGION.lat_max),
                      lon=slice(REGION.lon_min, REGION.lon_max))

    # threads: pip 배포 netCDF4가 번들한 netCDF-C는 스레드 안전하지 않아 parallel=True(스레드 동시 open)에서
    # segfault 발생 → 파일 open은 직렬, 데이터 읽기·계산만 스레드 병렬 (읽기는 xarray의 HDF5 락으로 직렬화됨)
    with dask.config.set(scheduler=scheduler, num_workers=cores):
        ds = xr.open_mfdataset(files, combine="by_coords", parallel=scheduler != "threads", preprocess=pre,
                               chunks={"time": max(1, len(files) // (cores * 4))})
        mean = ds["sst"].astype("float64").mean(dim=("lat", "lon"))
        count = ds["sst"].notnull().sum(dim=("lat", "lon"))
        mean, count = dask.compute(mean, count)
    return [(str(t)[:10], int(c), float(m)) for t, c, m in zip(mean["time"].values, count.values, mean.values)]


def run_spark(files: list[str], cores: int, partitions: int) -> tuple[list[tuple], float, float]:
    from pyspark.sql import functions as F

    from .spark_utils import get_spark, paths_df, read_files_partition, sst_schema

    t0 = time.perf_counter()
    spark = get_spark(f"local[{cores}]", app=f"bench-{cores}", shuffle_partitions=max(cores * 2, 2))
    startup = time.perf_counter() - t0
    try:
        df = (paths_df(spark, files, partitions)
              .mapInPandas(read_files_partition, schema=sst_schema())
              .groupBy("date").agg(F.count("*").alias("n"), F.avg("sst").alias("m")))
        t1 = time.perf_counter()
        rows = df.collect()
        run_s = time.perf_counter() - t1
    finally:
        spark.stop()
    return [(str(r["date"]), int(r["n"]), float(r["m"])) for r in rows], startup, run_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["serial", "dask-threads", "dask-procs", "spark"], required=True)
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--partitions", type=int, default=None)
    ap.add_argument("--filelist", required=True, help="파일 경로 목록 텍스트(한 줄 1개)")
    a = ap.parse_args()
    files = [l.strip() for l in open(a.filelist, encoding="utf-8") if l.strip()]

    startup = 0.0
    if a.mode == "spark":
        res, startup, seconds = run_spark(files, a.cores, a.partitions or a.cores * 3)
    else:
        t0 = time.perf_counter()
        if a.mode == "serial":
            res = run_serial(files)
        else:
            res = run_dask(files, a.cores, "threads" if a.mode == "dask-threads" else "processes")
        seconds = time.perf_counter() - t0

    res.sort()
    print(json.dumps({
        "mode": a.mode, "cores": 1 if a.mode == "serial" else a.cores, "files": len(files),
        "seconds": round(seconds, 3), "startup_seconds": round(startup, 3),
        "cells": sum(r[1] for r in res),
        "checksum": round(sum(r[2] for r in res), 3),   # 모드 간 결과 일치 확인용
    }))


if __name__ == "__main__":
    main()
