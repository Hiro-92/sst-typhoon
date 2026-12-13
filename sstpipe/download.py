"""데이터 수집: NOAA OISST v2.1 daily NetCDF + IBTrACS WP CSV.

사용 예:
  python -m sstpipe.download --years 2022            # 스모크 테스트용 1년
  python -m sstpipe.download --years 2015-2024 --workers 8
  python -m sstpipe.download --tracks-only
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import IBTRACS_URL, OISST_URL, RAW_SST_DIR, RAW_TRACK_CSV, ensure_dirs

MIN_NC_BYTES = 1_000_000          # 정상 일별 파일 ≈ 1.5~1.7MB
UA = {"User-Agent": "sst-typhoon-course-project/1.0"}


def parse_years(spec: str) -> list[int]:
    years: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            years.extend(range(int(a), int(b) + 1))
        else:
            years.append(int(part))
    return sorted(set(years))


def _fetch(url: str, dest: Path, retries: int = 3) -> int:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return dest.stat().st_size
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(2 ** attempt)
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"failed after {retries} retries: {url} ({err})")


def oisst_target(day: dt.date) -> Path:
    return RAW_SST_DIR / f"{day:%Y%m}" / f"oisst-avhrr-v02r01.{day:%Y%m%d}.nc"


def download_day(day: dt.date) -> tuple[dt.date, str]:
    dest = oisst_target(day)
    if dest.exists() and dest.stat().st_size >= MIN_NC_BYTES:
        return day, "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = OISST_URL.format(ym=f"{day:%Y%m}", ymd=f"{day:%Y%m%d}", suffix="")
    try:
        _fetch(url, dest)
        return day, "ok"
    except urllib.error.HTTPError:
        # 최근 ~2주는 최종본 대신 _preliminary 파일만 존재
        try:
            _fetch(OISST_URL.format(ym=f"{day:%Y%m}", ymd=f"{day:%Y%m%d}", suffix="_preliminary"), dest)
            return day, "ok(preliminary)"
        except Exception as e:  # noqa: BLE001
            return day, f"FAIL {e}"
    except Exception as e:  # noqa: BLE001
        return day, f"FAIL {e}"


def download_sst(years: list[int], workers: int) -> None:
    today = dt.date.today()
    days = [d for y in years
            for d in (dt.date(y, 1, 1) + dt.timedelta(n) for n in range(366))
            if d.year == y and d < today - dt.timedelta(days=1)]
    print(f"[OISST] {len(days)}일치 대상, workers={workers}")
    fails, done, t0 = [], 0, time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(download_day, d) for d in days]):
            day, status = fut.result()
            done += 1
            if status.startswith("FAIL"):
                fails.append((day, status))
            if done % 100 == 0 or done == len(days):
                print(f"  {done}/{len(days)}  ({time.perf_counter() - t0:.0f}s)")
    if fails:
        print(f"[OISST] 실패 {len(fails)}건 — 다시 실행하면 실패분만 재시도한다:")
        for d, s in fails[:20]:
            print(f"  {d}: {s}")
    else:
        print("[OISST] 완료")


def download_tracks(force: bool = False) -> None:
    if RAW_TRACK_CSV.exists() and not force:
        print(f"[IBTrACS] 존재: {RAW_TRACK_CSV} (재다운로드는 --force)")
        return
    size = _fetch(IBTRACS_URL, RAW_TRACK_CSV)
    print(f"[IBTrACS] 완료: {RAW_TRACK_CSV} ({size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2022", help="예: 2022 | 2015-2024 | 2019,2022")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sst-only", action="store_true")
    ap.add_argument("--tracks-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="IBTrACS 재다운로드")
    a = ap.parse_args()
    ensure_dirs()
    if not a.sst_only:
        download_tracks(a.force)
    if not a.tracks_only:
        download_sst(parse_years(a.years), a.workers)


if __name__ == "__main__":
    main()
