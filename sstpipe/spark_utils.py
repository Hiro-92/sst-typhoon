"""SparkSession 생성 및 공통 스키마."""
from __future__ import annotations

import contextlib
import io
import os
import sys

from .config import SPARK_DRIVER_MEMORY, SPARK_TMP


def get_spark(master: str = "local[*]", app: str = "sst-typhoon",
              driver_memory: str = SPARK_DRIVER_MEMORY, shuffle_partitions: int | None = None):
    from pyspark.sql import SparkSession

    # PySpark 워커 기본값은 PATH의 'python3' → venv 미활성 셸에서는 시스템 Python이 잡혀
    # pyspark/sstpipe import 실패. 드라이버와 같은 인터프리터로 고정한다.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    SPARK_TMP.mkdir(parents=True, exist_ok=True)
    b = (
        SparkSession.builder.appName(app).master(master)
        # local 모드에서는 driver JVM이 곧 executor → driver.memory가 실제 힙 크기
        .config("spark.driver.memory", driver_memory)
        .config("spark.local.dir", str(SPARK_TMP))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        # 연도 단위 재적재 시 다른 연도 파티션을 지우지 않도록
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.ui.showConsoleProgress", "false")
    )
    if shuffle_partitions:
        b = b.config("spark.sql.shuffle.partitions", str(shuffle_partitions))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def sst_schema():
    from pyspark.sql.types import DateType, FloatType, IntegerType, StructField, StructType

    return StructType([
        StructField("date", DateType(), False),
        StructField("year", IntegerType(), False),
        StructField("month", IntegerType(), False),
        StructField("lat_idx", IntegerType(), False),
        StructField("lon_idx", IntegerType(), False),
        StructField("sst", FloatType(), True),
        StructField("anom", FloatType(), True),
    ])


def read_files_partition(batches):
    """mapInPandas 함수: 각 파티션이 담당하는 파일 경로들을 executor에서 직접 연다.

    Spark에는 NetCDF reader가 없으므로, '파일 경로 분배 → executor-side xarray 디코딩'으로
    Parallel I/O를 구현한다. 결과는 Arrow로 JVM에 전달된다.
    """
    from sstpipe.ncio import read_oisst_region  # executor 프로세스에서 import

    for pdf in batches:
        for path in pdf["path"]:
            yield read_oisst_region(path)


def paths_df(spark, files: list[str], partitions: int):
    """파일 목록을 '연속 구간' 단위로 분할한다 (parallelize의 슬라이싱 특성).
    날짜순 정렬된 파일이 같은 파티션에 모이므로, partitionBy(year, month) 쓰기 시 작은 파일 폭증을 막는다."""
    rdd = spark.sparkContext.parallelize([(f,) for f in sorted(files)], numSlices=partitions)
    return spark.createDataFrame(rdd, "path string")


def explain_string(df, mode: str = "formatted") -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()
