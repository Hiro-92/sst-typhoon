"""발표용 그림 4종.

  fig1_case_map.png    사례 태풍: (a) 통과 전 SST 편차 + 궤적(풍속) (b) 통과 후−전 ΔSST(냉각 흔적)
  fig2_anom_vs_dv24.png 사전 SST 편차 구간별 24h 강도 변화 / RI 비율
  fig3_cooling.png     강도 등급별 통과 후 냉각
  fig4_benchmark.png   코어 수별 실행 시간·speedup (benchmark.csv 있을 때)

사용 예:
  python -m sstpipe.visualize --case HINNAMNOR:2022
"""
from __future__ import annotations

import argparse
import datetime as dt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import OUTPUT_DIR, REGION, SST_PARQUET  # noqa: E402
from .core import idx_to_lat, idx_to_lon, lat_to_idx, lon_to_idx  # noqa: E402
from . import stats as S  # noqa: E402

LAT_IDX = np.arange(lat_to_idx(REGION.lat_min + 0.125), lat_to_idx(REGION.lat_max - 0.125) + 1)
LON_IDX = np.arange(lon_to_idx(REGION.lon_min + 0.125), lon_to_idx(REGION.lon_max - 0.125) + 1)


def load_day(day: dt.date) -> pd.DataFrame:
    df = pd.read_parquet(SST_PARQUET, filters=[("year", "=", day.year), ("month", "=", day.month)],
                         columns=["date", "lat_idx", "lon_idx", "sst", "anom"])
    return df[pd.to_datetime(df["date"]).dt.date == day]


def to_grid(df: pd.DataFrame, col: str) -> np.ndarray:
    g = np.full((LAT_IDX.size, LON_IDX.size), np.nan, dtype="float32")
    i = df["lat_idx"].to_numpy() - LAT_IDX[0]
    j = df["lon_idx"].to_numpy() - LON_IDX[0]
    ok = (i >= 0) & (i < LAT_IDX.size) & (j >= 0) & (j < LON_IDX.size)
    g[i[ok], j[ok]] = df[col].to_numpy()[ok]
    return g


def _axes(n: int, figsize):
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        fig, axes = plt.subplots(1, n, figsize=figsize, layout="constrained",
                                 subplot_kw={"projection": ccrs.PlateCarree()})
        for ax in np.atleast_1d(axes):
            ax.add_feature(cfeature.LAND, facecolor="#d9d9d9", zorder=2)
            ax.coastlines("50m", linewidth=0.6, zorder=3)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
            gl.top_labels = gl.right_labels = False   # 오른쪽 라벨이 컬러바와 겹치지 않게
            ax.set_extent([REGION.lon_min, REGION.lon_max, REGION.lat_min, REGION.lat_max], ccrs.PlateCarree())
        return fig, np.atleast_1d(axes), {"transform": ccrs.PlateCarree()}
    except ImportError:  # cartopy 없으면 해안선 없이 위경도 평면
        fig, axes = plt.subplots(1, n, figsize=figsize, layout="constrained")
        for ax in np.atleast_1d(axes):
            ax.set_xlim(REGION.lon_min, REGION.lon_max)
            ax.set_ylim(REGION.lat_min, REGION.lat_max)
            ax.set_xlabel("Lon (°E)")
            ax.set_ylabel("Lat (°N)")
        return fig, np.atleast_1d(axes), {}


def plot_case_map(track: pd.DataFrame, pre: pd.DataFrame, post: pd.DataFrame,
                  title: str, out_path) -> None:
    lon, lat = idx_to_lon(LON_IDX), idx_to_lat(LAT_IDX)
    anom = to_grid(pre, "anom")
    dsst = to_grid(post, "sst") - to_grid(pre, "sst")

    d_pre = pre["date"].iloc[0] if len(pre) else "?"
    d_post = post["date"].iloc[0] if len(post) else "?"
    fig, axes, tr = _axes(2, (14, 6.4))
    m0 = axes[0].pcolormesh(lon, lat, anom, cmap="RdBu_r", vmin=-3, vmax=3, shading="auto", **tr)
    fig.colorbar(m0, ax=axes[0], shrink=0.85, pad=0.02, label="SST anomaly (°C)")
    axes[0].set_title(f"(a) Pre-storm SST anomaly ({d_pre})")
    m1 = axes[1].pcolormesh(lon, lat, dsst, cmap="BrBG_r", vmin=-4, vmax=4, shading="auto", **tr)
    fig.colorbar(m1, ax=axes[1], shrink=0.85, pad=0.02, label="ΔSST (°C)")
    # 사례 전체 기간의 차이이므로 계절 변화가 섞인다 → 비교 날짜를 제목에 명시
    axes[1].set_title(f"(b) Cold wake: SST {d_post} − {d_pre}")

    for ax in axes:
        ax.plot(track["lon"], track["lat"], color="k", lw=1, zorder=4, **tr)
        sc = ax.scatter(track["lon"], track["lat"], c=track["wind_kt"], cmap="plasma",
                        s=22, vmin=30, vmax=150, edgecolor="k", lw=0.3, zorder=5, **tr)
        re = track[track["is_reint"].fillna(False).astype(bool)]
        if len(re):
            ax.scatter(re["lon"], re["lat"], marker="*", s=180, facecolor="none",
                       edgecolor="lime", lw=1.5, zorder=6, label="re-intensification", **tr)
    if len(re):
        axes[0].legend(loc="lower left")   # 범례는 한 번만
    fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.05, shrink=0.5, aspect=40,
                 label="Max wind (kt, JTWC)")
    fig.suptitle(title, fontsize=14)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_anom_vs_dv24(metrics: pd.DataFrame, out_path) -> None:
    t = S.anomaly_vs_intensification(metrics)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(t))
    ax1.bar(x, t["mean_dv24"], color="#4C72B0", alpha=0.85, label="mean ΔV24 (kt)")
    ax1.axhline(0, color="k", lw=0.6)
    ax1.set_xticks(x, t["anom_bin"].astype(str))
    ax1.set_xlabel("Pre-storm SST anomaly at track point, day −3 (°C)")
    ax1.set_ylabel("Mean 24h intensity change (kt)")
    ax2 = ax1.twinx()
    ax2.plot(x, t["ri_rate"] * 100, "o-", color="#C44E52", label="RI rate (%)")
    ax2.set_ylabel("RI rate (%)  [ΔV24 ≥ 30kt]")
    for xi, n in zip(x, t["n"]):
        ax1.annotate(f"n={n}", (xi, 0), textcoords="offset points", xytext=(0, -28), ha="center", fontsize=8)
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.92))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_cooling(metrics: pd.DataFrame, out_path) -> None:
    d = metrics.dropna(subset=["cooling"]).copy()
    d["category"] = pd.cut(d["wind_kt"], S.WIND_BINS, labels=S.WIND_LABELS, right=False)
    groups = [d.loc[d["category"] == c, "cooling"].to_numpy() for c in S.WIND_LABELS]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(groups, tick_labels=S.WIND_LABELS, showfliers=False)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Intensity category at passage (JTWC wind)")
    ax.set_ylabel("ΔSST day+3 − day−3 (°C)")
    ax.set_title("Post-passage SST cooling by intensity")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_benchmark(bench: pd.DataFrame, out_path) -> None:
    # warm/cold 측정이 한 CSV에 누적되므로 cache별로 분리한다 (warm 실선, cold 점선). speedup 기준도 같은 cache의 serial
    if "cache" not in bench:
        bench = bench.assign(cache="warm")
    g = bench.groupby(["cache", "mode", "cores"], as_index=False)["seconds"].median()
    style = {"warm": "o-", "cold": "s--"}
    colors: dict[str, str] = {}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for (cache, mode), sub in g.groupby(["cache", "mode"], sort=False):
        sub = sub.sort_values("cores")
        label = f"{mode} ({cache})"
        (line,) = a1.plot(sub["cores"], sub["seconds"], style.get(cache, "o-"), color=colors.get(mode), label=label)
        colors.setdefault(mode, line.get_color())
        base = g.loc[(g["cache"] == cache) & (g["mode"] == "serial"), "seconds"]
        if len(base):
            a2.plot(sub["cores"], float(base.iloc[0]) / sub["seconds"], style.get(cache, "o-"), color=colors[mode], label=label)
    a1.set_xlabel("cores")
    a1.set_ylabel("wall time (s, median)")
    a1.set_title("Read + slice + aggregate")
    if (g["mode"] == "serial").any():
        cmax = int(g["cores"].max())
        a2.plot([1, cmax], [1, cmax], "k:", lw=0.8, label="ideal")
        a2.set_xlabel("cores")
        a2.set_ylabel("speedup vs serial xarray (same cache)")
    for ax in (a1, a2):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def case_dates(track: pd.DataFrame, pre_days: int = 3, post_days: int = 3) -> tuple[dt.date, dt.date]:
    t = pd.to_datetime(track["date"])
    return (t.min() - pd.Timedelta(days=pre_days)).date(), (t.max() + pd.Timedelta(days=post_days)).date()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="HINNAMNOR:2022")
    a = ap.parse_args()

    metrics = pd.read_parquet(OUTPUT_DIR / "point_metrics.parquet")
    name, season = a.case.split(":")
    track = metrics[(metrics["name"] == name.upper()) & (metrics["season"] == int(season))].sort_values("time")
    if len(track):
        d_pre, d_post = case_dates(track)
        plot_case_map(track, load_day(d_pre), load_day(d_post),
                      f"Typhoon {name.title()} ({season}) — OISST v2.1 × IBTrACS",
                      OUTPUT_DIR / "fig1_case_map.png")
    else:
        print(f"⚠ 사례 태풍 {a.case} 없음 — fig1 생략")
    plot_anom_vs_dv24(metrics, OUTPUT_DIR / "fig2_anom_vs_dv24.png")
    plot_cooling(metrics, OUTPUT_DIR / "fig3_cooling.png")
    bench_csv = OUTPUT_DIR / "benchmark.csv"
    if bench_csv.exists():
        plot_benchmark(pd.read_csv(bench_csv), OUTPUT_DIR / "fig4_benchmark.png")
    print(f"그림 저장: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
