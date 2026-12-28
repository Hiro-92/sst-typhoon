# SST × Typhoon — NOAA OISST NetCDF4 × IBTrACS 분산 공간 분석

서태평양·동아시아(0–50°N, 100–160°E) 일별 해수면 온도(OISST v2.1, 0.25°)와 태풍 베스트 트랙(IBTrACS WP)을
PySpark로 연계해 **통과 전 SST ↔ 24h 강도 변화**, **통과 후 냉각(cold wake)**, **고수온 구역과 재발달**,
**연안 접근 시 세력 변화**를 분석한다. 기간은 2015–2024년(10년)이고, 빅데이터분산처리시스템(DCCS410) 기말 프로젝트이다.

## 주요 결과

수치는 모두 이 저장소의 코드로 실행한 결과이며, 통계는 인과가 아닌 경향으로 해석한다.

| 구분 | 결과 |
|---|---|
| 적재 | NetCDF4 3,653개 파일(5.6 GB) → 120,830,281행 Parquet, 8코어 79.1초. 행 수 = 3,653일 × 해양 셀 33,077개 |
| 공간 조인 | 궤적 키 843,192개 × SST 1.21억 행, 13.4초. BroadcastHashJoin, pandas 기준 구현과 최대 오차 3.0 × 10⁻⁶ °C |
| 세기 ↔ 냉각 | 태풍 단위 r = −0.435 (n = 282, r² = 0.19), 관측점 단위 r = −0.345 (n = 5,618) |
| 등급별 냉각 중앙값 | C3에서 최대(−0.96 °C), C4 −0.76 °C, C5 −0.78 °C |
| 통과 전 SST ↔ dv24 | r = 0.309 (n = 4,559, r² = 0.10). 위도 통제 편상관 0.264 |
| 통과 전 SST 편차 ↔ dv24 | r = 0.035. 단, 편차 < −0.5 °C 구간(n = 241)은 평균 dv24 −5.35 kt, 급강화 비율 1.7%(다른 구간 11–13%) |
| 고수온 ↔ 재발달 | 재발달 95점 평균 편차 0.597 °C 대 비재발달 1,105점 0.576 °C, 단측 Mann-Whitney p = 0.30 (차이 없음) |
| 민감도 | 이웃 반경 2·4·8셀 × 비교 시점 ±2·±3·±5일 9조합에서 세기↔냉각 −0.39 ~ −0.44, 통과 전 SST↔dv24 0.30 ~ 0.33 |
| 이상치 | NAKRI(2019): 65 kt인데 평균 냉각 −2.27 °C(풍속 회귀 예측 −0.43 °C, z = −4.15), 평균 이동 속도 4.7 kt(중앙값 10.4 kt) |
| 성능 (2022년 1년치, warm cache) | 순차 7.92초 → 8코어 dask-threads 6.31초, dask-procs 6.67초, Spark 6.46초. 순차 대비 최대 1.25배(cold cache 1.32배) |
| Spark 시간 내역 | 1코어 12.32초 → 8코어 6.26초(1.97배). 직렬 부분(드라이버 계획 0.8초 + 워커 콜드 스타트 1.5–2.1초)으로 계산한 암달 예측은 3.4배(사후 계산). 예측과의 차이 2.6초 중 약 2/3는 동시 실행 시 디코딩 감속(+1.2초)과 워커 기동 증가(+0.6초) |

## 구조

```
sstpipe/
  config.py       영역·경로·분석 파라미터 (SST_DATA_DIR 환경변수)
  core.py         순수 로직: 격자 인덱스, 궤적 정제, 강도 변화, pandas 기준 조인
  ncio.py         NetCDF4 → xarray .sel() 슬라이싱 → 행 변환 / 스키마 확인 CLI
  spark_utils.py  SparkSession, 스키마, executor-side NetCDF 읽기(mapInPandas)
  download.py     OISST 일별 파일(병렬·재시도·이어받기) + IBTrACS CSV
  ingest.py       NetCDF → Spark Parallel I/O → Parquet(year/month 파티션)
  tracks.py       IBTrACS 정제 → tracks.parquet
  analyze.py      Broadcast Hash Join → 관측점 SST 지표 → 통계, Spark↔pandas 교차검증
  stats.py        상관·구간 통계·재발달 비교·연안 요약
  visualize.py    발표용 그림 4종
  bench_task.py   벤치마크 단일 실행 (serial / dask-threads / dask-procs / spark)
  benchmark.py    벤치마크 러너 (모드×코어×반복, 별도 프로세스)
tests/test_core.py  합성 데이터 테스트 (Spark 불필요)
```

## 핵심 설계 결정

| 결정 | 근거 |
|---|---|
| executor가 NetCDF 파일을 직접 연다 (`mapInPandas`) | Spark에는 NetCDF reader가 없다. 파일 경로만 분배하고 디코딩을 executor에서 하면 I/O 자체가 병렬화된다 |
| 파일 목록을 **연속 구간**으로 분할 (`parallelize`) | 각 태스크가 연속된 날짜를 담당 → `partitionBy(year, month)` 쓰기 시 작은 파일 폭증 방지 |
| 공간 조인 → 격자 인덱스 동등 조인 `(date, lat_idx, lon_idx)` | 궤적 좌표를 OISST 셀 인덱스로 변환하면 거리 계산(range join) 없이 해시 조인 가능 |
| 궤적 측(×이웃 오프셋)을 `broadcast` | 궤적 ~10³–10⁴점 ≪ SST ~10⁸행. SST 쪽 셔플 제거 (`join_plan.txt`에서 BroadcastHashJoin 확인) |
| 풍속은 `USA_WIND`(JTWC 1분 평균)만 | JMA 10분 평균과 섞으면 강도 변화량이 평균 시간 차이로 왜곡 |
| `TRACK_TYPE=MAIN`, `NATURE=TS`, 6시간 정규 시각만 | 재분석 반영 주 궤적, 열대 구조일 때만 SST 영향 해석이 유효, 보간점 제외 |
| 사전 SST = 통과 3일 전, 냉각 = (3일 후 − 3일 전) | 태풍 자신이 만든 냉각이 사전 환경값에 섞이지 않도록 |
| 속도 맞춤 창은 기본값이 아닌 옵션(`--window adaptive`), 고정 창 결과와 함께 계산 | 기존 결과를 그대로 재현하면서, 같은 관측점끼리 두 창을 비교할 수 있도록 |

## 데스크탑 셋업 (WSL2, 1회)

```powershell
# PowerShell (관리자)
wsl --install -d Ubuntu-24.04
```

`C:\Users\<사용자>\.wslconfig` (호스트 사양에 맞게 조정 후 `wsl --shutdown`):

```ini
# 데스크탑: RAM 16GB, 논리 코어 12 → Windows 몫 4GB를 남긴다
[wsl2]
memory=12GB
processors=8
```

Spark 드라이버 힙 기본값은 6g이다(`SPARK_DRIVER_MEMORY` 환경변수 또는 `--memory`로 변경).
local 모드에서는 JVM 힙 + Python 워커(코어당 1개)가 모두 WSL 메모리 안에 있어야 하므로 `memory`보다 충분히 작게 둔다.

```bash
# Ubuntu
sudo apt update && sudo apt install -y openjdk-17-jdk-headless python3-venv python3-dev
java -version                                   # 17 확인 (PySpark 4.x 요구)

git clone https://github.com/Hiro-92/sst-typhoon.git && cd sst-typhoon   # 코드는 /mnt/c 아래에 있어도 된다 (경로에 공백이 있으면 따옴표 필수)
python3 -m venv ~/venvs/sst && source ~/venvs/sst/bin/activate
pip install -r requirements.txt
pip install -e .                                # ★ Spark 워커 프로세스가 sstpipe를 import하려면 필수

echo 'export SST_DATA_DIR=$HOME/sstdata' >> ~/.bashrc && source ~/.bashrc
pytest -q                                       # 25 passed
```

> **데이터는 반드시 WSL 내부(`~/sstdata`)에 둔다.** 코드는 `/mnt/c`에 있어도 무방하지만,
> 데이터가 `/mnt/c`에 있으면 파일시스템 간 I/O 오버헤드가 벤치마크 수치를 왜곡한다.

## 실행 순서

### 1단계 — 스모크 테스트 (2022년 1년, 사례: 힌남노)

```bash
python -m sstpipe.download --years 2022                     # ~365파일 × 1.6MB ≈ 0.6GB
python -m sstpipe.ncio ~/sstdata/raw/oisst/202209/oisst-avhrr-v02r01.20220901.nc   # 스키마 확인
python -m sstpipe.tracks --years 2022 --case HINNAMNOR:2022
python -m sstpipe.ingest --years 2022 --cores 8
python -m sstpipe.analyze --cores 8 --verify HINNAMNOR:2022
python -m sstpipe.visualize --case HINNAMNOR:2022
```

체크포인트:
- `ncio` 출력: lat 정렬 방향, 영역 해양 셀 수(최대 48,000), `anom` 속성(기후값 기준 기간) — 보고서에 그대로 인용
- `ingest` 출력: `days == files`, 날짜당 셀 수 min/max가 일정
- `analyze` 출력: `verify.status == PASS`(Spark 결과 = pandas 기준 구현), `BroadcastHashJoin 사용: True`
- `output/fig1_case_map.png`에서 궤적을 따라 냉각 띠가 보이는지

### 2단계 — 전체 기간 (2015–2024)

```bash
python -m sstpipe.download --years 2015-2024 --workers 8    # ≈ 6GB, 실패분은 재실행 시 이어받기
python -m sstpipe.tracks --years 2015-2024
python -m sstpipe.ingest --years 2015-2024 --cores 8
python -m sstpipe.analyze --cores 8
python -m sstpipe.visualize
```

### 선택 — 이동 속도 맞춤 비교 창

```bash
python -m sstpipe.tracks --years 2015-2024                    # speed_kt 열 추가 (기존 parquet이면 analyze가 계산)
python -m sstpipe.analyze --cores 8 --window adaptive          # cooling(고정 ±3일) + cooling_adapt(관측점별 ±k일)
python -m sstpipe.analyze --cores 8 --window adaptive --adaptive-distance-km 1000   # 거리 기준 민감도
```

- 이동 속도 `speed_kt`: 같은 태풍의 ±6시간 관측으로 중앙 차분(한쪽만 있으면 편측 차분). 전후 관측이 없으면 고정 창(3일)을 쓴다.
- 창 길이 k = ceil(1300 km ÷ 하루 이동 거리)를 2~5일로 자른다. 1300 km는 중앙값 속도 10.4 kt에서 k = 3(고정 창과 같음)이 되도록 정한 값이다. 예: 4.7 kt → 5일, 20 kt → 2일.
- 관측점마다 고정 오프셋(−3, 0, +3)과 자기 창(−k, +k)의 합집합만 조인하므로, 겹치는 날짜는 한 번만 읽고 고정 창 결과는 바뀌지 않는다.
- `summary.json`의 `adaptive_window`에 창 길이 분포, 풍속↔냉각 상관(같은 관측점에서 고정 창과 비교), 이동 속도↔냉각 상관이 들어가고, `table_4.csv`가 속도 맞춤 창의 등급별 냉각이다.

### 선택 — 국내 지상 관측(ASOS)과 연결

기상청 자료는 로그인이나 API 키가 필요해 직접 받아 둔다.

- ASOS 일자료: 기상자료개방포털 > 지상 > 종관기상관측(ASOS) > 일자료 CSV, 또는 공공데이터포털 '기상청_지상(종관, ASOS) 일자료 조회서비스'(`getWthrDataList`) 응답 JSON
- 관측지점정보: 기상자료개방포털 > 메타데이터 > 관측지점정보 CSV (지점번호·시작일·종료일·위도·경도)

```bash
python -m sstpipe.land --asos ~/sstdata/raw/asos_daily.csv --stations ~/sstdata/raw/asos_stations.csv --radius-km 300
```

- 태풍마다 반경 안 관측소별 최근접 시각을 찾고, 최근접일 D 기준 D−1~D+1 강수 합·일 최대와 평균기온 변화(D−1~D+1 평균 − D−7~D−2 평균)를 낸다.
- 열 이름은 포털 CSV(한글)와 API(영문) 표기를 모두 받고, CSV 인코딩은 UTF-8·CP949를 자동으로 고른다. 지점 이전 이력이 있으면 태풍 날짜에 운영 중이던 위치를 쓴다.
- 일강수량 공란은 0으로 바꾸지 않는다(무강수와 결측을 원본만으로 구분할 수 없다). 창 안 3일이 모두 있을 때만 강수 합을 낸다.
- 산출물: `land_events.csv`(태풍 × 관측소), `land_summary.json`(거리·풍속 ↔ 강수, 거리 ↔ 기온 변화 Spearman 상관).

### 3단계 — 성능 측정 (1년치 고정, 데스크탑 1대에서만)

```bash
python -m sstpipe.benchmark --years 2022 --cores 1,2,4,8 --repeats 3                 # warm cache
sudo -v && python -m sstpipe.benchmark --years 2022 --cores 1,2,4,8 --repeats 3 --drop-caches   # cold cache
python -m sstpipe.visualize                                                         # fig4 생성
python -m sstpipe.benchmark --years 2022 --modes serial,mp-decode --cores 1,2,3,4,5,6,8 --repeats 3   # 파일당 디코딩 시간
```

- `mp-decode`는 프레임워크 없이 multiprocessing 프로세스 풀(spawn)로 같은 작업을 나누고, 파일 1개 디코딩 시간을 워커 안에서 잰다. 풀 기동·import 시간은 `startup_seconds`로 따로 기록한다.
- `benchmark.csv`에 `decode_ms_median/mean/p90`가 들어가고, 요약 표의 `decode_slowdown`은 파일당 디코딩 시간이 serial 대비 몇 배인지다(1.0이면 동시 실행에 따른 감속 없음). 물리 코어 수(6) 전후로 이 값이 언제부터 1보다 커지는지 보면 된다.

- 측정 중에는 다른 무거운 프로그램(로컬 LLM, 게임, 브라우저 다수 탭)을 끈다.
- 각 실행은 별도 프로세스이며 코어 수·방식별 3회 반복의 중앙값을 보고한다. warm 39회 + cold 39회 모두 결과 checksum(9026.927)이 일치했다.
- `dask-threads`는 `open_mfdataset(parallel=False)`로 파일 open만 직렬화한다. pip 배포 netCDF4에 번들된 netCDF-C가
  스레드 안전하지 않아 `parallel=True`(스레드 동시 open)에서 segfault가 재현됐기 때문이다(3회 중 3회). 데이터 읽기·계산은 스레드 병렬이다.
- 측정 결과 해석:
  - Spark와 Dask 모두 4코어부터 약 6.3–6.7초에서 정체했다. 프레임워크 없는 multiprocessing 디코딩은 8프로세스에서 2.21초(약 3.8배)였고 원본 파일 읽기는 0.03초였으므로, 정체 원인은 원본 I/O가 아니다.
  - `dask-threads`는 1.2배에서 막혔다. xarray가 HDF5·netCDF-C 호출을 전역 락(`HDF5_LOCK`, `NETCDFC_LOCK`)으로 직렬화하기 때문으로 해석되며, 락 대기 시간은 측정하지 않았다.
  - Spark는 드라이버 실행 계획과 Python 워커 콜드 스타트가 코어 수와 무관한 직렬 부분이었다. 8개 동시 실행 시 파일당 디코딩 시간은 22.7 → 48.3 ms로 늘었다(CPU 물리 6코어 영향으로 추정, 원인은 미측정).

## 산출물 (`~/sstdata/output/`)

| 파일 | 내용 |
|---|---|
| `point_metrics.parquet/.csv` | 관측점별 궤적 + `sst_m3/0/p3`, `anom_*`, `cooling`, `dv24`, `is_ri`, `is_reint`, `coast` (`--window adaptive`이면 `speed_kt`, `window_days`, `cooling_adapt`, `sst_m2~p5` 추가) |
| `summary.json`, `summary.md` | 상관계수(Pearson/Spearman), 재발달 비교(Mann-Whitney), 교차검증 결과 |
| `table_1~3.csv`, `storm_level.csv` | 편차 구간별 강도 변화, 등급별 냉각, 연안 요약, 태풍 단위 집계 |
| `join_plan.txt` | Spark 물리 실행 계획 (발표 근거 자료) |
| `ingest_log.json`, `benchmark.csv` | 적재·성능 측정 로그 |
| `fig1~4_*.png` | 발표용 그림 |

## 해석 시 주의와 한계

- 같은 태풍의 6시간 관측점들은 독립이 아니다 → 관측점 단위 p-value는 과대평가. `storm_level.csv` 결과를 함께 제시하고 "인과"가 아닌 "경향"으로 서술한다.
- OISST v2.1 AVHRR는 적외선 위성 SST와 선박·부이 관측을 최적 내삽한 산출물이다. 구름이 많은 태풍 아래 냉각은 내삽에 더 의존해 실제보다 작게 나타났을 수 있다(Reynolds et al., 2007 근거의 추정, 크기는 미확인).
- 기본 결과의 냉각은 이동 속도와 관계없이 통과 ±3일 고정 창으로 정의했다. 창을 ±2·±5일로 바꿔도 결론은 같았다. 관측점별 속도 맞춤 창은 `--window adaptive`로 계산할 수 있으며, 위 주요 결과 표의 수치는 고정 창 기준이다.
- 냉각을 계산할 수 없는 118점(2.1%)은 모두 상륙 후 내륙 관측점이다(이웃 49셀이 전부 육지).
- 연안 구역은 위경도 박스 + `DIST2LAND ≤ 300km` 근사이며 국경 정밀도가 아니다.
- 분석 범위는 바다–태풍 상호작용이다. 육지 기온·강수 영향, 연직 시어·혼합층 깊이 등 다른 변수는 포함하지 않았다.
- 성능 수치는 "단일 데스크탑(i5-12400F, 물리 6코어), Spark local 모드" 기준이다. 노드 간 네트워크·broadcast 비용은 측정하지 않았고, 코어 수별 측정은 1년치(0.6 GB)로만 했다.

## 향후 과제

1. 마이크로파 위성 SST로 냉각 크기를 다시 비교한다.
2. 물리 코어 수(6) 이하의 동시 실행에서도 디코딩이 느려지는지 측정한다. → 측정 모드 `mp-decode`를 추가했다(위 3단계). 데스크탑 측정은 아직 하지 않았다.
3. 10년치 데이터와 다중 노드 클러스터에서 코어 수별로 다시 측정해 고정비 비중이 줄어드는지 확인한다.
4. 태풍별 이동 속도에 맞춘 비교 창과 연직 시어·혼합층 깊이 등의 변수를 더한다. → 비교 창은 `--window adaptive`로 구현했다(10년치 결과는 아직 실행하지 않음). 연직 시어·혼합층 깊이는 남아 있다.
5. 태풍 궤적과 국내 기온·강수 관측을 연결할 수 있는지 검토한다. → `sstpipe.land`로 ASOS 일자료와 연결하는 경로를 만들었다(합성 데이터 테스트만, 실제 ASOS 자료로는 아직 실행하지 않음).

## 참고 자료

- Lloyd, I. D., & Vecchi, G. A. (2011). Observational evidence for oceanic controls on hurricane intensity. *Journal of Climate*, 24(4), 1138–1153. https://doi.org/10.1175/2010JCLI3763.1
- Reynolds, R. W. et al. (2007). Daily high-resolution-blended analyses for sea surface temperature. *Journal of Climate*, 20(22), 5473–5496. https://doi.org/10.1175/2007JCLI1824.1
- Huang, B. et al. (2021). Improvements of the Daily Optimum Interpolation Sea Surface Temperature (DOISST) Version 2.1. *Journal of Climate*, 34(8), 2923–2939. https://doi.org/10.1175/JCLI-D-20-0166.1
- Knapp, K. R. et al. (2010). The International Best Track Archive for Climate Stewardship (IBTrACS). *BAMS*, 91(3), 363–376. https://doi.org/10.1175/2009BAMS2755.1
- Zaharia, M. et al. (2016). Apache Spark: A unified engine for big data processing. *Communications of the ACM*, 59(11), 56–65. https://doi.org/10.1145/2934664
- Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. *AFIPS '67 (Spring)*, 483–. https://doi.org/10.1145/1465482.1465560
- 데이터: NOAA NCEI Daily OISST v2.1 (AVHRR), https://doi.org/10.25921/RE9P-PT57 · NOAA NCEI IBTrACS v04r01 Western Pacific CSV 및 컬럼 문서
- 문서: netCDF4-python 문서(netCDF-C 스레드 안전성), xarray `backends/locks.py`, Apache Spark 4.3 문서, Microsoft Learn "Working across file systems (WSL)"

## 문제 해결

| 증상 | 원인/조치 |
|---|---|
| `ModuleNotFoundError: sstpipe` (워커 로그) | `pip install -e .` 미실행 |
| `UnsupportedClassVersionError` / Java 오류 | Java 17 미설치 또는 `JAVA_HOME`이 구버전 |
| `OutOfMemoryError` | `--memory 8g` (WSL `memory` − 약 4GB 이내) 또는 `--cores` 축소 |
| Python 워커에서 `ModuleNotFoundError: pyspark` | 워커가 venv 밖 `python3`를 사용 — `get_spark()`가 `PYSPARK_PYTHON`을 현재 인터프리터로 고정하므로 `sstpipe` 경유 실행 시 발생하지 않아야 함 |
| 영역 셀 수 0 | `ncio`로 lat 방향/lon 체계 확인 (코드는 방향 자동 처리) |
| 사례 태풍 없음 | IBTrACS 이름은 대문자 영문 (`HINNAMNOR`), 연도 확인 |
