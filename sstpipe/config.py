"""프로젝트 전역 설정.

데이터 경로는 환경변수 SST_DATA_DIR로 덮어쓸 수 있다.
WSL2에서는 반드시 Linux 파일시스템(~/...)을 가리키게 한다. /mnt/c 경유 I/O는 측정값을 왜곡한다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Region:
    lat_min: float
    lat_max: float
    lon_min: float  # 0~360 체계 (OISST 원본 체계)
    lon_max: float


# 연구 영역: 서태평양·동아시아 (0–50°N, 100–160°E)
REGION = Region(lat_min=0.0, lat_max=50.0, lon_min=100.0, lon_max=160.0)

# OISST v2.1: 0.25° 격자, 셀 중심 = -89.875 + 0.25*i (lat), 0.125 + 0.25*j (lon)
GRID_RES = 0.25
N_LAT = 720
N_LON = 1440

# 기본 분석 기간
DEFAULT_YEARS = list(range(2015, 2025))

# 경로
DATA_DIR = Path(os.environ.get("SST_DATA_DIR", Path.home() / "sstdata")).expanduser()
RAW_SST_DIR = DATA_DIR / "raw" / "oisst"
RAW_TRACK_CSV = DATA_DIR / "raw" / "ibtracs" / "ibtracs.WP.list.v04r01.csv"
SST_PARQUET = DATA_DIR / "parquet" / "sst"
TRACKS_PARQUET = DATA_DIR / "parquet" / "tracks.parquet"
OUTPUT_DIR = DATA_DIR / "output"
SPARK_TMP = DATA_DIR / "spark-tmp"

# 원격 소스
OISST_URL = (
    "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/"
    "v2.1/access/avhrr/{ym}/oisst-avhrr-v02r01.{ymd}{suffix}.nc"
)
IBTRACS_URL = (
    "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.WP.list.v04r01.csv"
)

# 분석 파라미터
NEIGHBOR_RADIUS_CELLS = 4        # 궤적 중심 ±4셀(≈1°, ~110km) 원형 이웃
DAY_OFFSETS = (-3, 0, 3)         # 통과 전/당일/후
# 이동 속도 맞춤 비교 창 (--window adaptive): 관측점마다 ±k일, k = ceil(거리 ÷ 하루 이동 거리)
# 거리 1300km는 README의 중앙값 이동 속도 10.4kt(≈462km/일)에서 k = 3, 즉 고정 창(±3일)과 같아지도록 정한 값이다.
# 결과에 맞춰 고른 값이 아니며, 범위 2~5일은 민감도 분석에서 쓴 ±2·±3·±5일과 맞춘 것이다.
ADAPTIVE_DISTANCE_KM = 1300.0
ADAPTIVE_DAYS_MIN = 2
ADAPTIVE_DAYS_MAX = 5
RI_THRESHOLD_KT = 30             # Rapid Intensification: 24h 내 +30kt (Kaplan & DeMaria 2003)
REINT_DROP_KT = 10               # 재발달: 직전 24h −10kt 이하 약화 후
REINT_RISE_KT = 10               #         이후 24h +10kt 이상 강화

# 연안 근사 박스 (lat_min, lat_max, lon_min, lon_max) — 국경 정밀도 아님, 보고서에 '근사'로 명시
COASTAL_BOXES = {
    "Korea": (33.0, 39.0, 124.0, 131.0),
    "Japan": (30.0, 46.0, 129.0, 146.0),
    "Taiwan": (21.5, 25.5, 119.5, 122.5),
    "Philippines": (5.0, 19.5, 116.5, 127.0),
}
COASTAL_DIST_KM = 300

# Spark 기본값 (데스크탑 사양에 맞게 CLI로 덮어쓴다)
SPARK_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "6g")   # WSL memory=12GB 기준


def ensure_dirs() -> None:
    for p in (RAW_SST_DIR, RAW_TRACK_CSV.parent, SST_PARQUET.parent, OUTPUT_DIR, SPARK_TMP):
        p.mkdir(parents=True, exist_ok=True)
