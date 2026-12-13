"""IBTrACS WP CSV → 정제된 궤적 Parquet.

사용 예:
  python -m sstpipe.tracks --years 2015-2024 --case HINNAMNOR:2022
"""
from __future__ import annotations

import argparse

from .config import RAW_TRACK_CSV, REGION, TRACKS_PARQUET, ensure_dirs
from .core import build_tracks, read_ibtracs_csv
from .download import parse_years


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2015-2024")
    ap.add_argument("--case", default="HINNAMNOR:2022", help="NAME:SEASON — 사례 태풍 존재 확인")
    a = ap.parse_args()

    ensure_dirs()
    tracks = build_tracks(read_ibtracs_csv(RAW_TRACK_CSV), parse_years(a.years), REGION)
    tracks.to_parquet(TRACKS_PARQUET, index=False)

    print(f"저장: {TRACKS_PARQUET}")
    print(f"태풍 {tracks['sid'].nunique()}개, 6시간 관측점 {len(tracks):,}개, "
          f"RI {int(tracks['is_ri'].sum())}점, 재발달 {int(tracks['is_reint'].sum())}점")
    print(tracks.groupby("coast", dropna=True).size().rename("연안 근접 관측점").to_string())

    name, season = a.case.split(":")
    case = tracks[(tracks["name"] == name.upper()) & (tracks["season"] == int(season))]
    if case.empty:
        print(f"⚠ 사례 태풍 {a.case} 없음 — 이름 철자/연도 확인")
    else:
        cols = ["time", "lat", "lon", "wind_kt", "pres_hpa", "dv24", "dist2land_km", "coast", "is_reint"]
        print(f"\n[{a.case}] {len(case)}점 · 최대풍속 {case['wind_kt'].max():.0f}kt")
        print(case[cols].to_string(index=False))


if __name__ == "__main__":
    main()
