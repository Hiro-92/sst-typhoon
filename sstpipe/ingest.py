"""NetCDF4 → (PySpark Parallel I/O) → Parquet(year/month 파티션).

사용 예:
  python -m sstpipe.ingest --years 2022 --cores 8
  python -m sstpipe.ingest --years 2015-2024 --cores 8 --partitions 48
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import OUTPUT_DIR, RAW_SST_DIR, SST_PARQUET, ensure_dirs
from .download import parse_years
from .spark_utils import get_spark, paths_df, read_files_partition, sst_schema


def list_files(years: list[int], limit: int | None = None) -> list[str]:
    files: list[str] = []
    for y in years:
        files += sorted(str(p) for p in RAW_SST_DIR.glob(f"{y}??/oisst-avhrr-v02r01.{y}*.nc"))
    return files[:limit] if limit else files


def ingest(spark, files: list[str], out: Path, partitions: int) -> dict:
    from pyspark.sql import functions as F

    df = paths_df(spark, files, partitions).mapInPandas(read_files_partition, schema=sst_schema())
    t0 = time.perf_counter()
    df.write.mode("overwrite").partitionBy("year", "month").parquet(str(out))
    t_write = time.perf_counter() - t0

    # 적재 검증: 파일 수 = 고유 날짜 수, 날짜당 셀 수 범위
    written = spark.read.parquet(str(out))
    years = sorted({int(Path(f).name.split(".")[1][:4]) for f in files})
    per_day = (written.where(F.col("year").isin(years))
                      .groupBy("date").count()
                      .agg(F.count("*").alias("days"), F.min("count").alias("min_cells"),
                           F.max("count").alias("max_cells"), F.sum("count").alias("rows"))
                      .first())
    return {
        "files": len(files), "partitions": partitions, "write_seconds": round(t_write, 2),
        "days": per_day["days"], "rows": per_day["rows"],
        "cells_per_day_min": per_day["min_cells"], "cells_per_day_max": per_day["max_cells"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2022")
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--partitions", type=int, default=None, help="기본: cores×3")
    ap.add_argument("--limit", type=int, default=None, help="스모크 테스트용 파일 수 제한")
    ap.add_argument("--memory", default=None, help="spark.driver.memory (예: 8g)")
    a = ap.parse_args()

    ensure_dirs()
    files = list_files(parse_years(a.years), a.limit)
    if not files:
        raise SystemExit(f"NetCDF 파일 없음: {RAW_SST_DIR} — 먼저 sstpipe.download 실행")
    parts = a.partitions or a.cores * 3
    kw = {"driver_memory": a.memory} if a.memory else {}
    spark = get_spark(f"local[{a.cores}]", app="sst-ingest", **kw)
    try:
        stats = ingest(spark, files, SST_PARQUET, parts)
    finally:
        spark.stop()
    stats["cores"] = a.cores
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if stats["days"] != stats["files"]:
        print("⚠ 고유 날짜 수와 파일 수가 다르다 — 중복/손상 파일을 확인할 것")
    (OUTPUT_DIR / "ingest_log.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
