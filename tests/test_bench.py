"""mp-decode 벤치마크 모드: OISST 구조를 흉내 낸 작은 NetCDF 파일로 실행 (Spark 불필요, xarray·netCDF4 필요).

  pytest -q tests/test_bench.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("netCDF4")

from sstpipe import bench_task  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _write_oisst(path: Path, day: str, offset: float) -> None:
    """OISST v2.1 일별 파일과 같은 차원(time, zlev, lat, lon)·변수(sst, anom). 격자는 1°로 줄였다."""
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    sst = (28.0 - 0.1 * np.abs(la) + offset).astype("float32")
    sst[(la > 30) & (lo < 110)] = np.nan
    ds = xr.Dataset(
        {"sst": (("time", "zlev", "lat", "lon"), sst[None, None]),
         "anom": (("time", "zlev", "lat", "lon"), (sst - 27.0)[None, None])},
        coords={"time": [pd.Timestamp(day)], "zlev": [0.0], "lat": lat, "lon": lon},
    )
    ds.to_netcdf(path, engine="netcdf4")


@pytest.fixture
def filelist(tmp_path: Path) -> Path:
    paths = []
    for k, day in enumerate(pd.date_range("2022-09-01", periods=6, freq="D")):
        p = tmp_path / f"oisst-avhrr-v02r01.{day:%Y%m%d}.nc"
        _write_oisst(p, str(day.date()), 0.1 * k)
        paths.append(str(p))
    fl = tmp_path / "files.txt"
    fl.write_text("\n".join(paths), encoding="utf-8")
    return fl


def _run(mode: str, cores: int, filelist: Path) -> dict:
    out = subprocess.run([sys.executable, "-m", "sstpipe.bench_task", "--mode", mode, "--cores", str(cores),
                          "--filelist", str(filelist)], capture_output=True, text=True, cwd=ROOT, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_decode_stats():
    s = bench_task.decode_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert s == {"decode_ms_median": 30.0, "decode_ms_mean": 30.0, "decode_ms_p90": 50.0}
    assert bench_task.decode_stats([]) == {}


def test_mp_decode_matches_serial(filelist):
    serial = _run("serial", 1, filelist)
    mp2 = _run("mp-decode", 2, filelist)
    assert mp2["files"] == serial["files"] == 6
    assert mp2["checksum"] == serial["checksum"]      # 같은 작업, 같은 결과
    assert mp2["cells"] == serial["cells"]
    for rec in (serial, mp2):
        assert rec["decode_ms_median"] > 0 and rec["decode_ms_p90"] >= rec["decode_ms_median"] * 0.5
    assert mp2["startup_seconds"] > 0                  # 풀 기동은 작업 시간과 따로 잰다
