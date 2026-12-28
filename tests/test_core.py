"""Spark/xarray 없이 실행 가능한 로직 테스트 (합성 데이터).

  pytest -q
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from sstpipe import core, stats
from sstpipe.config import REGION

# --------------------------------------------------------------------------- #
# 격자 인덱스: OISST 셀 중심과 정확히 맞아야 두 데이터셋이 같은 키로 조인된다
# --------------------------------------------------------------------------- #

def test_grid_index_matches_oisst_centers():
    assert core.lat_to_idx(-89.875) == 0
    assert core.lat_to_idx(89.875) == 719
    assert core.lat_to_idx(0.125) == 360
    assert core.lon_to_idx(0.125) == 0
    assert core.lon_to_idx(359.875) == 1439
    assert core.lon_to_idx(100.125) == 400
    # −180~180 입력도 0~360 체계로 변환
    assert core.lon_to_idx(-170.0) == core.lon_to_idx(190.0)
    # 왕복 변환
    idx = np.arange(720)
    assert np.array_equal(core.lat_to_idx(core.idx_to_lat(idx)), idx)


def test_region_cell_count():
    lat = np.arange(REGION.lat_min + 0.125, REGION.lat_max, 0.25)
    lon = np.arange(REGION.lon_min + 0.125, REGION.lon_max, 0.25)
    assert lat.size * lon.size == 48_000


def test_neighbor_offsets():
    nb = core.neighbor_offsets(4)
    assert len(nb) == 49
    assert ((nb.di ** 2 + nb.dj ** 2) <= 16).all()
    assert len(core.key_offsets(4, (-3, 0, 3))) == 147


# --------------------------------------------------------------------------- #
# IBTrACS 정제
# --------------------------------------------------------------------------- #

def _ibtracs_csv(rows: list[dict]) -> io.StringIO:
    header = core.IBTRACS_COLS
    units = ["", "Year", "", "", "", "degrees_north", "degrees_east", "", "km", "km", "kts", "mb"]
    lines = [",".join(header), ",".join(units)]
    for r in rows:
        lines.append(",".join(str(r.get(c, " ")) for c in header))
    return io.StringIO("\n".join(lines))


def _storm(sid, name, start, winds, lat0=15.0, lon0=135.0, **kw):
    t0 = pd.Timestamp(start)
    out = []
    for k, w in enumerate(winds):
        out.append({
            "SID": sid, "SEASON": t0.year, "NAME": name,
            "ISO_TIME": (t0 + pd.Timedelta(hours=6 * k)).strftime("%Y-%m-%d %H:%M:%S"),
            "NATURE": kw.get("nature", "TS"), "LAT": lat0 + 0.5 * k, "LON": lon0 - 0.5 * k,
            "TRACK_TYPE": kw.get("track_type", "main"), "DIST2LAND": kw.get("d2l", 500),
            "LANDFALL": 400, "USA_WIND": w, "USA_PRES": 1000 - w // 2,
        })
    return out


@pytest.fixture
def raw_tracks():
    winds_a = [30, 40, 50, 60, 80, 100, 120, 120, 100, 85, 80, 95, 110, 110]   # 약화 후 재발달
    rows = _storm("2022A", "TESTA", "2022-08-28 00:00", winds_a)
    rows += _storm("2022B", "SPUR", "2022-08-28 00:00", [40] * 6, track_type="spur")   # 제외 대상
    rows += _storm("2022C", "EXTRA", "2022-08-28 00:00", [40] * 6, nature="ET")       # 제외 대상
    rows += _storm("2010D", "OLD", "2010-08-28 00:00", [40] * 6)                       # 연도 제외
    # 3시간 보간점(제외 대상)
    rows.append({**rows[0], "ISO_TIME": "2022-08-28 03:00:00"})
    return core.read_ibtracs_csv(_ibtracs_csv(rows))


def test_clean_tracks_filters(raw_tracks):
    t = core.clean_tracks(raw_tracks, [2022], REGION)
    assert set(t["sid"]) == {"2022A"}
    assert len(t) == 14
    assert (t["time"].dt.hour % 6 == 0).all()
    assert t["lon"].between(100, 160).all()


def test_intensity_change_and_reint(raw_tracks):
    t = core.add_intensity_change(core.clean_tracks(raw_tracks, [2022], REGION), 24)
    first = t.iloc[0]
    assert first["dv24"] == 80 - 30            # 4스텝(24h) 뒤 80kt
    assert first["is_ri"]                      # +50kt ≥ 30kt
    assert pd.isna(t.iloc[-1]["dv24"])         # 24h 뒤 관측 없음
    # 120→80 (−40, prev24) 지점 이후 80→110 (+30) : 재발달
    reint = t[t["is_reint"]]
    assert len(reint) >= 1
    assert (reint["dv24_prev"] <= -10).all() and (reint["dv24"] >= 10).all()


def test_coast_label():
    df = pd.DataFrame({"lat": [35.0, 35.0, 10.0], "lon": [127.0, 127.0, 150.0],
                       "dist2land_km": [100, 900, 50]})
    out = core.label_coast(df)
    assert out["coast"].iloc[0] == "Korea"
    assert pd.isna(out["coast"].iloc[1])   # 거리 조건 불충족
    assert pd.isna(out["coast"].iloc[2])   # 박스 밖


# --------------------------------------------------------------------------- #
# 조인: 해석적으로 답을 아는 합성 SST 필드
# --------------------------------------------------------------------------- #

def _synthetic_sst(dates, value_fn):
    lat = np.arange(REGION.lat_min + 0.125, REGION.lat_max, 0.25)
    lon = np.arange(REGION.lon_min + 0.125, REGION.lon_max, 0.25)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    frames = []
    for d in dates:
        v = value_fn(pd.Timestamp(d), la, lo).astype("float32")
        v[(la > 30) & (lo < 110)] = np.nan          # 육지 흉내 (NaN 제거 확인)
        frames.append(core.sst_frame(d, la.ravel(), lo.ravel(), v.ravel(), (v - 27.0).ravel()))
    return pd.concat(frames, ignore_index=True)


def test_sst_frame_drops_nan():
    df = _synthetic_sst(["2022-09-01"], lambda d, la, lo: np.full(la.shape, 28.0))
    assert len(df) < 48_000 and df["sst"].notna().all()
    assert set(df.columns) == {"date", "year", "month", "lat_idx", "lon_idx", "sst", "anom"}


def test_join_pandas_cooling(raw_tracks):
    tracks = core.build_tracks(raw_tracks, [2022], REGION)
    dates = pd.date_range("2022-08-20", "2022-09-10", freq="D")
    # 9/1 이전 29°C, 이후 26°C → 통과 전/후가 이 경계를 넘는 점은 cooling = −3
    sst = _synthetic_sst(dates, lambda d, la, lo: np.full(la.shape, 29.0 if d < pd.Timestamp("2022-09-01") else 26.0))
    wide = core.join_pandas(tracks, sst, core.key_offsets(4, (-3, 0, 3)))
    assert len(wide) == len(tracks)
    assert (wide["n_m3"] == 49).all()                     # 전부 해양 → 49셀
    m = tracks.merge(wide, on="point_id")
    pre = m["date"] - pd.Timedelta(days=3)
    post = m["date"] + pd.Timedelta(days=3)
    crosses = (pre < "2022-09-01") & (post >= "2022-09-01")
    assert np.allclose(m.loc[crosses, "cooling"], -3.0)
    assert np.allclose(m.loc[~crosses, "cooling"], 0.0)


def test_join_spatial_gradient(raw_tracks):
    """SST = lat 의 선형함수 → 대칭 이웃 평균 = 중심 셀 값 (공간 키 정렬 검증)."""
    tracks = core.build_tracks(raw_tracks, [2022], REGION)
    dates = pd.date_range("2022-08-20", "2022-09-10", freq="D")
    sst = _synthetic_sst(dates, lambda d, la, lo: 30.0 - 0.1 * la)
    wide = core.join_pandas(tracks, sst, core.key_offsets(4, (-3, 0, 3)))
    m = tracks.merge(wide, on="point_id")
    center_lat = core.idx_to_lat(m["lat_idx"])
    assert np.allclose(m["sst_0"], 30.0 - 0.1 * center_lat, atol=1e-4)


# --------------------------------------------------------------------------- #
# 통계 요약이 끝까지 실행되는지
# --------------------------------------------------------------------------- #

def test_stats_pipeline(raw_tracks):
    tracks = core.build_tracks(raw_tracks, [2022], REGION)
    rng = np.random.default_rng(0)
    dates = pd.date_range("2022-08-20", "2022-09-10", freq="D")
    sst = _synthetic_sst(dates, lambda d, la, lo: 28 + rng.normal(0, 0.5, la.shape))
    m = tracks.merge(core.join_pandas(tracks, sst, core.key_offsets(2, (-3, 0, 3))), on="point_id")
    s = stats.summarize(m)
    assert s["points"] == len(tracks)
    assert "n" in s["corr_anom_m3_vs_dv24"]
    assert len(stats.anomaly_vs_intensification(m)) == 5
    assert len(stats.cooling_by_category(m)) == 7
    md = stats.to_markdown(s, {"t": stats.cooling_by_category(m)})
    assert md.startswith("# 분석 결과 요약")


# --------------------------------------------------------------------------- #
# 이동 속도 맞춤 비교 창
# --------------------------------------------------------------------------- #

def test_translation_speed(raw_tracks):
    t = core.add_translation_speed(core.clean_tracks(raw_tracks, [2022], REGION))
    # 합성 궤적은 6시간마다 위도 +0.5°, 경도 −0.5° → 중앙 차분 = 12시간에 두 스텝
    d = core.haversine_km(t["lat"].shift(1), t["lon"].shift(1), t["lat"].shift(-1), t["lon"].shift(-1))
    mid = t.index[1:-1]
    assert np.allclose(t.loc[mid, "speed_kt"], d[1:-1] / 12 / core.KT_TO_KMH)
    # 양 끝은 편측 차분, 값은 있다
    assert t["speed_kt"].notna().all()
    assert 5 < t["speed_kt"].median() < 9     # ≈ 76km / 6h ≈ 6.9kt
    # 위도 1° ≈ 111km 확인
    assert abs(core.haversine_km(0, 130, 1, 130) - 111.19) < 0.1


def test_translation_speed_isolated_point():
    t = pd.DataFrame({"sid": ["X"], "time": [pd.Timestamp("2022-09-01")], "lat": [20.0], "lon": [130.0]})
    assert core.add_translation_speed(t)["speed_kt"].isna().all()


def test_adaptive_window_days():
    # 10.4kt(README 중앙값) → 고정 창과 같은 3일, 느릴수록 길고 빠를수록 짧다. 범위 밖은 2~5일로 자른다
    k = core.adaptive_window_days([10.4, 4.7, 20.0, 40.0, 0.0, np.nan])
    assert k.tolist() == [3, 5, 2, 2, 5, 3]
    assert core.adaptive_window_days([10.4], distance_km=2000).tolist() == [5]


def test_point_day_offsets_no_duplicates():
    t = pd.DataFrame({"point_id": [0, 1, 2], "window_days": [3, 2, 5]})
    pdays = core.point_day_offsets(t)
    got = pdays.groupby("point_id")["day_offset"].apply(list).to_dict()
    assert got == {0: [-3, 0, 3], 1: [-3, -2, 0, 2, 3], 2: [-5, -3, 0, 3, 5]}
    assert not pdays.duplicated().any()      # k = 3이 고정 창과 겹쳐도 한 번만 집계


def test_join_pandas_adaptive_cooling(raw_tracks):
    """SST가 날짜에 따라 −0.5°C/일로 선형 감소 → cooling_adapt = −0.5 × 2k, 고정 cooling = −3."""
    tracks = core.build_tracks(raw_tracks, [2022], REGION)
    tracks["window_days"] = np.where(tracks.index % 2 == 0, 2, 5).astype("int32")   # 두 창이 섞이도록 지정
    dates = pd.date_range("2022-08-15", "2022-09-15", freq="D")
    d0 = pd.Timestamp("2022-08-15")
    sst = _synthetic_sst(dates, lambda d, la, lo: np.full(la.shape, 30.0 - 0.5 * (d - d0).days))
    pdays = core.point_day_offsets(tracks)
    wide = core.join_pandas(tracks, sst, core.key_offsets(4, (-3, 0, 3)), pdays)
    m = core.add_adaptive_cooling(tracks.merge(wide, on="point_id"))
    assert np.allclose(m["cooling"], -3.0)
    assert np.allclose(m["cooling_adapt"], -0.5 * 2 * m["window_days"])
    assert (m["n_m3"] == 49).all()            # 고정 창 집계는 중복 없이 그대로


def test_join_pandas_adaptive_matches_fixed_when_k3(raw_tracks):
    tracks = core.build_tracks(raw_tracks, [2022], REGION)
    tracks["window_days"] = np.int32(3)
    rng = np.random.default_rng(1)
    dates = pd.date_range("2022-08-20", "2022-09-10", freq="D")
    sst = _synthetic_sst(dates, lambda d, la, lo: 28 + rng.normal(0, 0.5, la.shape))
    fixed = core.join_pandas(tracks, sst, core.key_offsets(4, (-3, 0, 3)))
    adapt = core.join_pandas(tracks, sst, core.key_offsets(4, (-3, 0, 3)), core.point_day_offsets(tracks))
    m = core.add_adaptive_cooling(tracks.merge(adapt, on="point_id"))
    pd.testing.assert_frame_equal(fixed, adapt)
    assert np.allclose(m["cooling_adapt"], m["cooling"])


def test_stats_adaptive_summary(raw_tracks):
    tracks = core.build_tracks(raw_tracks, [2022], REGION)
    tracks["window_days"] = core.adaptive_window_days(tracks["speed_kt"])
    rng = np.random.default_rng(2)
    dates = pd.date_range("2022-08-15", "2022-09-15", freq="D")
    sst = _synthetic_sst(dates, lambda d, la, lo: 28 + rng.normal(0, 0.5, la.shape))
    wide = core.join_pandas(tracks, sst, core.key_offsets(2, (-3, 0, 3)), core.point_day_offsets(tracks))
    m = core.add_adaptive_cooling(tracks.merge(wide, on="point_id"))
    s = stats.summarize(m)
    aw = s["adaptive_window"]
    assert sum(aw["window_days_counts"].values()) == len(m)
    assert "n" in aw["corr_wind_vs_cooling_adapt"]
    assert "mean_cooling_adapt" in stats.storm_level(m).columns
    assert len(stats.cooling_by_category(m, "cooling_adapt")) == 7
    assert "adaptive_window" in stats.to_markdown(s, {})
