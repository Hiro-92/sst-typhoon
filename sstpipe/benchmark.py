"""성능 측정 러너: 모드 × 코어 수 × 반복을 각각 새 프로세스로 실행하고 benchmark.csv 저장.

사용 예:
  python -m sstpipe.benchmark --years 2022 --cores 1,2,4,8 --repeats 3
  python -m sstpipe.benchmark --years 2022 --cores 1,2,4,8 --repeats 3 --drop-caches   # 콜드 캐시
  python -m sstpipe.benchmark --years 2022 --modes serial,mp-decode --cores 1,2,3,4,5,6,8 --repeats 3   # 파일당 디코딩 시간

측정 원칙:
- 매 실행 별도 프로세스 (JVM/워커 재사용에 따른 이득 제거)
- spark는 세션 기동 시간(startup_seconds)을 분리 기록, seconds는 작업 시간만
- 기본은 웜 캐시(OS 페이지 캐시에 파일이 올라간 상태). --drop-caches는 sudo 필요
- 반복 측정의 중앙값을 보고한다
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import pandas as pd

from .config import OUTPUT_DIR, ensure_dirs
from .download import parse_years
from .ingest import list_files


def drop_caches() -> bool:
    # root(Colab 등)는 직접 쓰고, 일반 사용자는 sudo -n. sudo가 없거나 /proc/sys가 읽기 전용이면 False
    cmd = ["sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]
    if os.geteuid() != 0:
        cmd = ["sudo", "-n", *cmd]
    try:
        return subprocess.run(cmd, capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="2022")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cores", default="1,2,4,8")
    ap.add_argument("--modes", default="serial,dask-threads,dask-procs,spark")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--drop-caches", action="store_true")
    a = ap.parse_args()

    ensure_dirs()
    files = list_files(parse_years(a.years), a.limit)
    if not files:
        raise SystemExit("벤치마크 대상 파일 없음")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("\n".join(files))
        filelist = f.name

    cores = [int(c) for c in a.cores.split(",")]
    plan = []
    for mode in a.modes.split(","):
        for c in ([1] if mode == "serial" else cores):
            plan += [(mode, c)] * a.repeats

    if a.drop_caches and not drop_caches():
        raise SystemExit("drop_caches 실패: `sudo -v`로 먼저 인증하거나 --drop-caches 없이 실행")
    # 웜 캐시 측정 시 첫 실행만 디스크 읽기를 하는 편향 제거: 사전 1회 전체 읽기
    if not a.drop_caches:
        subprocess.run([sys.executable, "-m", "sstpipe.bench_task", "--mode", "serial",
                        "--filelist", filelist], check=True, capture_output=True)

    rows = []
    for i, (mode, c) in enumerate(plan, 1):
        if a.drop_caches:
            drop_caches()
        cmd = [sys.executable, "-m", "sstpipe.bench_task", "--mode", mode, "--cores", str(c), "--filelist", filelist]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            print(f"[{i}/{len(plan)}] {mode} c={c} FAILED\n{out.stderr[-2000:]}")
            continue
        rec = json.loads(out.stdout.strip().splitlines()[-1])
        rec["cache"] = "cold" if a.drop_caches else "warm"
        rows.append(rec)
        print(f"[{i}/{len(plan)}] {mode:12s} cores={c:<2d} {rec['seconds']:8.2f}s  checksum={rec['checksum']}")

    df = pd.DataFrame(rows)
    out_csv = OUTPUT_DIR / "benchmark.csv"
    if out_csv.exists():   # warm/cold 결과 누적
        df = pd.concat([pd.read_csv(out_csv), df], ignore_index=True)
    df.to_csv(out_csv, index=False)

    cur = pd.DataFrame(rows)
    cols = ["seconds"] + (["decode_ms_median"] if "decode_ms_median" in cur.columns else [])
    med = cur.groupby(["mode", "cores"], as_index=False)[cols].median()
    base = med.loc[med["mode"] == "serial", "seconds"]
    if len(base):
        med["speedup"] = (float(base.iloc[0]) / med["seconds"]).round(2)
    if "decode_ms_median" in med.columns:
        # 파일당 디코딩 시간이 1개 실행(serial) 대비 몇 배로 늘었는지: 1.0이면 동시 실행에 따른 감속 없음
        d0 = med.loc[med["mode"] == "serial", "decode_ms_median"]
        if len(d0) and float(d0.iloc[0]) > 0:
            med["decode_slowdown"] = (med["decode_ms_median"] / float(d0.iloc[0])).round(2)
    print("\n" + med.to_string(index=False))
    if cur["checksum"].max() - cur["checksum"].min() > 0.05:   # float 누적 오차 허용
        print("⚠ 모드 간 checksum 불일치 — 결과 정합성 확인 필요:", cur.groupby("mode")["checksum"].first().to_dict())


if __name__ == "__main__":
    main()
