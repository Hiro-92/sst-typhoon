"""벤치마크 단일 실행 (benchmark.py가 별도 프로세스로 호출 → 매 실행 깨끗한 JVM/프로세스).

공통 작업 T: N개 파일 읽기 → 영역 슬라이싱 → 해양 셀만 남김 → 날짜별 (셀 수, 평균 SST) 계산.
모든 모드가 동일 결과를 내므로 결과 checksum으로 정합성도 확인한다.

mp-decode: 프레임워크 없이 multiprocessing 프로세스 풀로 같은 작업을 나눠 하고, 파일 1개 디코딩 시간(ms)을
워커 안에서 잰다. 동시 실행 수(코어)를 1~8로 바꿔 파일당 디코딩 시간이 언제부터 늘어나는지 본다
(README 향후 과제 2번: 물리 코어 수 이하의 동시 실행에서도 디코딩이 느려지는가).
serial도 같은 방식으로 파일당 시간을 기록해 1개 실행의 기준값으로 쓴다.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from .config import REGION


def _timed_daily_mean(path: str) -> tuple[tuple, float]:
    """파일 1개: (결과, 디코딩 ms). 워커 프로세스에서도 그대로 쓰인다."""
    from .ncio import regional_daily_mean

    t0 = time.perf_counter()
    res = regional_daily_mean(path)
    return res, (time.perf_counter() - t0) * 1000.0


def _warm_worker() -> None:
    """풀 기동 시 xarray·netCDF4 import를 끝내 둔다 (파일당 시간에 import 비용이 섞이지 않도록)."""
    import netCDF4  # noqa: F401
    import xarray  # noqa: F401

    from . import ncio  # noqa: F401


def _noop(_: int) -> int:
    return 0


def decode_stats(ms: list[float]) -> dict:
    if not ms:
        return {}
    q = sorted(ms)
    return {
        "decode_ms_median": round(statistics.median(q), 2),
        "decode_ms_mean": round(statistics.fmean(q), 2),
        "decode_ms_p90": round(q[min(len(q) - 1, int(round(0.9 * (len(q) - 1))))], 2),
    }


def run_serial(files: list[str]) -> tuple[list[tuple], list[float]]:
    _warm_worker()
    out = [_timed_daily_mean(f) for f in files]
    return [r for r, _ in out], [ms for _, ms in out]


def run_mp_decode(files: list[str], cores: int) -> tuple[list[tuple], list[float], float, float]:
    """multiprocessing 풀 (spawn: fork는 netCDF-C/HDF5 상태를 자식에 복제하므로 피한다).

    startup = 풀 생성 + 모든 워커가 import를 마칠 때까지, seconds = 파일 작업만.
    """
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(processes=cores, initializer=_warm_worker) as pool:
        pool.map(_noop, range(cores * 4), chunksize=1)   # 워커 기동·import 완료 대기
        startup = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = pool.map(_timed_daily_mean, files, chunksize=1)
        seconds = time.perf_counter() - t1
    return [r for r, _ in out], [ms for _, ms in out], startup, seconds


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
    ap.add_argument("--mode", choices=["serial", "dask-threads", "dask-procs", "spark", "mp-decode"], required=True)
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--partitions", type=int, default=None)
    ap.add_argument("--filelist", required=True, help="파일 경로 목록 텍스트(한 줄 1개)")
    a = ap.parse_args()
    files = [l.strip() for l in open(a.filelist, encoding="utf-8") if l.strip()]

    startup = 0.0
    decode_ms: list[float] = []
    if a.mode == "spark":
        res, startup, seconds = run_spark(files, a.cores, a.partitions or a.cores * 3)
    elif a.mode == "mp-decode":
        res, decode_ms, startup, seconds = run_mp_decode(files, a.cores)
    else:
        t0 = time.perf_counter()
        if a.mode == "serial":
            res, decode_ms = run_serial(files)
        else:
            res = run_dask(files, a.cores, "threads" if a.mode == "dask-threads" else "processes")
        seconds = time.perf_counter() - t0

    res.sort()
    print(json.dumps({
        "mode": a.mode, "cores": 1 if a.mode == "serial" else a.cores, "files": len(files),
        "seconds": round(seconds, 3), "startup_seconds": round(startup, 3),
        "cells": sum(r[1] for r in res),
        "checksum": round(sum(r[2] for r in res), 3),   # 모드 간 결과 일치 확인용
        **decode_stats(decode_ms),
    }))


if __name__ == "__main__":
    main()
