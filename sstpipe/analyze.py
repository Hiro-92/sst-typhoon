"""분산 공간 조인: 태풍 관측점 × 주변 격자 × 통과 전/후 날짜 → SST 지표 → 통계.

조인 전략 (근거):
- 궤적은 10년치도 ~수천 점 → (di, dj, day_offset) 오프셋과 cross join 해도 ~10^5~10^6 행.
- SST는 ~10^8 행. 작은 쪽을 broadcast 하면 SST 쪽 셔플 없이 BroadcastHashJoin으로 처리된다.
- 공간 조인을 격자 인덱스 동등 조인 (date, lat_idx, lon_idx)으로 환원 → 거리 계산(range join) 불필요.

사용 예:
  python -m sstpipe.analyze --cores 8 --verify HINNAMNOR:2022
  python -m sstpipe.analyze --cores 8 --window adaptive    # 고정 ±3일 + 이동 속도 맞춤 창(cooling_adapt)
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from .config import (
    ADAPTIVE_DISTANCE_KM, DAY_OFFSETS, N_LAT, N_LON, NEIGHBOR_RADIUS_CELLS, OUTPUT_DIR, SST_PARQUET,
    TRACKS_PARQUET, ensure_dirs,
)
from .core import (
    add_adaptive_cooling, add_translation_speed, adaptive_window_days, join_pandas, key_offsets,
    neighbor_offsets, pivot_point_sst, point_day_offsets,
)
from .spark_utils import explain_string, get_spark
from . import stats as S


def _day_range(tracks: pd.DataFrame, day_offsets) -> tuple:
    d0 = (pd.to_datetime(tracks["date"]).min() + pd.Timedelta(days=int(min(day_offsets)))).date()
    d1 = (pd.to_datetime(tracks["date"]).max() + pd.Timedelta(days=int(max(day_offsets)))).date()
    return d0, d1


def spark_point_sst(spark, tracks: pd.DataFrame, radius: int, day_offsets,
                    point_days: pd.DataFrame | None = None) -> tuple[pd.DataFrame, str]:
    """point_days(point_id, day_offset)가 있으면 관측점별 날짜 오프셋으로 키를 만든다 (속도 맞춤 창).

    두 경우 모두 키 쪽만 broadcast 되므로 SST 쪽 셔플 없는 BroadcastHashJoin 구조는 같다.
    """
    from pyspark.sql import functions as F

    tp = tracks[["point_id", "date", "lat_idx", "lon_idx"]].copy()
    tp["date"] = pd.to_datetime(tp["date"]).dt.date
    tsdf = spark.createDataFrame(tp, "point_id long, date date, lat_idx int, lon_idx int")
    if point_days is None:
        offs = spark.createDataFrame(key_offsets(radius, day_offsets), "di int, dj int, day_offset int")
        base = tsdf.crossJoin(F.broadcast(offs))
    else:
        pdays = spark.createDataFrame(point_days[["point_id", "day_offset"]], "point_id long, day_offset int")
        nb = spark.createDataFrame(neighbor_offsets(radius), "di int, dj int")
        base = tsdf.join(pdays, "point_id").crossJoin(F.broadcast(nb))
        day_offsets = point_days["day_offset"].unique()

    keys = (base
                .select("point_id", "day_offset",
                        F.date_add("date", F.col("day_offset")).alias("date"),
                        F.least(F.greatest(F.col("lat_idx") + F.col("di"), F.lit(0)), F.lit(N_LAT - 1)).alias("lat_idx"),
                        F.pmod(F.col("lon_idx") + F.col("dj"), F.lit(N_LON)).alias("lon_idx")))

    d0, d1 = _day_range(tracks, day_offsets)
    sst = (spark.read.parquet(str(SST_PARQUET))
                .where(F.col("year").between(d0.year, d1.year))      # 파티션 프루닝
                .where(F.col("date").between(F.lit(d0), F.lit(d1)))  # row-group 통계 기반 필터
                .select("date", "lat_idx", "lon_idx", "sst", "anom"))

    agg = (sst.join(F.broadcast(keys), ["date", "lat_idx", "lon_idx"], "inner")
              .groupBy("point_id", "day_offset")
              .agg(F.avg("sst").alias("sst"), F.avg("anom").alias("anom"), F.count("*").alias("n")))
    plan = explain_string(agg)
    return agg.toPandas(), plan


def verify_against_pandas(spark, tracks, wide_spark, case: str, radius: int, day_offsets,
                          point_days: pd.DataFrame | None = None) -> dict:
    """사례 태풍 1개에 대해 Spark 결과 == pandas 기준 구현 결과인지 교차검증."""
    from pyspark.sql import functions as F

    name, season = case.split(":")
    t = tracks[(tracks["name"] == name.upper()) & (tracks["season"] == int(season))]
    if t.empty:
        return {"case": case, "status": "not found"}
    if point_days is not None:
        point_days = point_days[point_days["point_id"].isin(t["point_id"])]
        day_offsets = point_days["day_offset"].unique()
    d0, d1 = _day_range(t, day_offsets)
    sst_pdf = (spark.read.parquet(str(SST_PARQUET))
                    .where(F.col("date").between(F.lit(d0), F.lit(d1)))
                    .select("date", "lat_idx", "lon_idx", "sst", "anom").toPandas())
    ref = join_pandas(t, sst_pdf, key_offsets(radius, day_offsets), point_days).set_index("point_id").sort_index()
    got = wide_spark.set_index("point_id").loc[ref.index].sort_index()
    cols = [c for c in ref.columns if c.startswith(("sst_", "anom_")) or c == "cooling"]
    diff = (ref[cols] - got[cols]).abs().max().max()
    return {"case": case, "points": len(ref), "max_abs_diff": float(diff), "status": "PASS" if diff < 1e-4 else "FAIL"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--radius", type=int, default=NEIGHBOR_RADIUS_CELLS)
    ap.add_argument("--verify", default="HINNAMNOR:2022", help="NAME:SEASON (빈 문자열이면 생략)")
    ap.add_argument("--memory", default=None)
    ap.add_argument("--window", choices=("fixed", "adaptive"), default="fixed",
                    help="adaptive: 고정 ±3일 결과에 더해 이동 속도 맞춤 창의 cooling_adapt를 계산")
    ap.add_argument("--adaptive-distance-km", type=float, default=ADAPTIVE_DISTANCE_KM)
    a = ap.parse_args()

    ensure_dirs()
    tracks = pd.read_parquet(TRACKS_PARQUET)
    point_days = None
    if a.window == "adaptive":
        if "speed_kt" not in tracks.columns:          # 이 기능 이전에 만든 tracks.parquet
            tracks = add_translation_speed(tracks)
        tracks["window_days"] = adaptive_window_days(tracks["speed_kt"], a.adaptive_distance_km)
        point_days = point_day_offsets(tracks)
    kw = {"driver_memory": a.memory} if a.memory else {}
    spark = get_spark(f"local[{a.cores}]", app="sst-analyze", shuffle_partitions=a.cores * 4, **kw)
    try:
        t0 = time.perf_counter()
        agg, plan = spark_point_sst(spark, tracks, a.radius, DAY_OFFSETS, point_days)
        elapsed = time.perf_counter() - t0
        wide = pivot_point_sst(agg)
        check = (verify_against_pandas(spark, tracks, wide, a.verify, a.radius, DAY_OFFSETS, point_days)
                 if a.verify else None)
    finally:
        spark.stop()

    metrics = tracks.merge(wide, on="point_id", how="left")
    if point_days is not None:
        metrics = add_adaptive_cooling(metrics)
    metrics.to_parquet(OUTPUT_DIR / "point_metrics.parquet", index=False)
    metrics.to_csv(OUTPUT_DIR / "point_metrics.csv", index=False)
    (OUTPUT_DIR / "join_plan.txt").write_text(plan, encoding="utf-8")

    summary = S.summarize(metrics)
    summary["join_seconds"] = round(elapsed, 2)
    summary["verify"] = check
    tables = {
        "SST 편차 구간별 24h 강도 변화": S.anomaly_vs_intensification(metrics),
        "강도 등급별 통과 후 냉각(cooling)": S.cooling_by_category(metrics),
        "연안 근사 구역별 요약": S.coastal_summary(metrics),
    }
    if point_days is not None:
        tables["강도 등급별 통과 후 냉각(이동 속도 맞춤 창)"] = S.cooling_by_category(metrics, "cooling_adapt")
    for name, t in tables.items():
        t.to_csv(OUTPUT_DIR / f"table_{list(tables).index(name) + 1}.csv", index=False)
    S.storm_level(metrics).to_csv(OUTPUT_DIR / "storm_level.csv", index=False)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUTPUT_DIR / "summary.md").write_text(S.to_markdown(summary, tables), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print("BroadcastHashJoin 사용:", "BroadcastHashJoin" in plan)


if __name__ == "__main__":
    main()
