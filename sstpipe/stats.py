"""관측점 단위 지표(point_metrics) → 통계 요약. pandas/scipy만 사용.

해석 주의: 관측점은 같은 태풍 내에서 자기상관이 있으므로 p-value는 과대평가될 수 있다.
보고서에는 '경향'으로 서술하고, 태풍 단위 집계(storm_level)도 함께 제시한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

ANOM_BINS = [-np.inf, -0.5, 0.0, 0.5, 1.0, np.inf]
ANOM_LABELS = ["< -0.5", "-0.5~0", "0~0.5", "0.5~1.0", ">= 1.0"]
WIND_BINS = [0, 34, 64, 83, 96, 113, 137, np.inf]
WIND_LABELS = ["TD", "TS", "C1", "C2", "C3", "C4", "C5"]


def _corr(x: pd.Series, y: pd.Series) -> dict:
    m = x.notna() & y.notna()
    n = int(m.sum())
    if n < 10:
        return {"n": n}
    pr, pp = st.pearsonr(x[m], y[m])
    sr, sp = st.spearmanr(x[m], y[m])
    return {"n": n, "pearson_r": round(float(pr), 3), "pearson_p": float(pp),
            "spearman_rho": round(float(sr), 3), "spearman_p": float(sp)}


def anomaly_vs_intensification(m: pd.DataFrame) -> pd.DataFrame:
    d = m.dropna(subset=["anom_m3", "dv24"]).copy()
    d["anom_bin"] = pd.cut(d["anom_m3"], ANOM_BINS, labels=ANOM_LABELS)
    return (d.groupby("anom_bin", observed=False)
             .agg(n=("dv24", "size"), mean_dv24=("dv24", "mean"), ri_rate=("is_ri", "mean"))
             .round(3).reset_index())


def cooling_by_category(m: pd.DataFrame, col: str = "cooling") -> pd.DataFrame:
    d = m.dropna(subset=[col]).copy()
    d["category"] = pd.cut(d["wind_kt"], WIND_BINS, labels=WIND_LABELS, right=False)
    return (d.groupby("category", observed=False)
             .agg(n=(col, "size"), median_cooling=(col, "median"),
                  mean_cooling=(col, "mean"))
             .round(3).reset_index())


def reint_comparison(m: pd.DataFrame) -> dict:
    d = m.dropna(subset=["anom_m3"])
    a = d.loc[d["is_reint"], "anom_m3"]
    b = d.loc[~d["is_reint"] & d["dv24_prev"].le(-10), "anom_m3"]   # 같은 '약화 직후' 조건의 비교군
    out = {"n_reint": int(a.size), "n_weakened_no_reint": int(b.size)}
    if a.size >= 5 and b.size >= 5:
        u, p = st.mannwhitneyu(a, b, alternative="greater")
        out |= {"mean_anom_reint": round(float(a.mean()), 3),
                "mean_anom_no_reint": round(float(b.mean()), 3),
                "mannwhitney_p_greater": float(p)}
    return out


def coastal_summary(m: pd.DataFrame) -> pd.DataFrame:
    d = m.dropna(subset=["coast"])
    if d.empty:
        return pd.DataFrame(columns=["coast", "n", "storms", "mean_anom_m3", "mean_dv24", "spearman_rho"])
    rows = []
    for c, g in d.groupby("coast"):
        cr = _corr(g["anom_m3"], g["dv24"])
        rows.append({"coast": c, "n": len(g), "storms": g["sid"].nunique(),
                     "mean_anom_m3": round(g["anom_m3"].mean(), 3),
                     "mean_dv24": round(g["dv24"].mean(), 2),
                     "spearman_rho": cr.get("spearman_rho")})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def storm_level(m: pd.DataFrame) -> pd.DataFrame:
    """자기상관 완화용 태풍 단위 집계: 평균 사전 SST 편차 vs 생애 최대 풍속."""
    agg = dict(points=("point_id", "size"), mean_anom_m3=("anom_m3", "mean"),
               max_wind=("wind_kt", "max"), mean_cooling=("cooling", "mean"),
               ri_points=("is_ri", "sum"))
    if "cooling_adapt" in m.columns:
        agg |= dict(mean_cooling_adapt=("cooling_adapt", "mean"), mean_speed_kt=("speed_kt", "mean"))
    return m.groupby(["sid", "name", "season"], as_index=False).agg(**agg)


def adaptive_window_summary(m: pd.DataFrame) -> dict:
    """속도 맞춤 창: 창 길이 분포와 냉각 상관을 고정 창과 같은 점끼리 비교."""
    both = m.dropna(subset=["cooling", "cooling_adapt"])
    sl = storm_level(m)
    return {
        "window_days_counts": {int(k): int(v) for k, v in m["window_days"].value_counts().sort_index().items()},
        "corr_wind_vs_cooling_adapt": _corr(m["wind_kt"], m["cooling_adapt"]),
        "corr_wind_vs_cooling_same_points": _corr(both["wind_kt"], both["cooling"]),
        "corr_speed_vs_cooling_fixed": _corr(m["speed_kt"], m["cooling"]),
        "corr_speed_vs_cooling_adapt": _corr(m["speed_kt"], m["cooling_adapt"]),
        "storm_level_corr_maxwind_vs_cooling_adapt": _corr(sl["max_wind"], sl["mean_cooling_adapt"]),
    }


def summarize(m: pd.DataFrame) -> dict:
    sl = storm_level(m)
    return {
        "points": int(len(m)),
        "storms": int(m["sid"].nunique()),
        "corr_anom_m3_vs_dv24": _corr(m["anom_m3"], m["dv24"]),
        "corr_sst_m3_vs_dv24": _corr(m["sst_m3"], m["dv24"]),
        "corr_wind_vs_cooling": _corr(m["wind_kt"], m["cooling"]),
        "storm_level_corr_anom_vs_maxwind": _corr(sl["mean_anom_m3"], sl["max_wind"]),
        "reintensification": reint_comparison(m),
    } | ({"adaptive_window": adaptive_window_summary(m)} if "cooling_adapt" in m.columns else {})


def to_markdown(summary: dict, tables: dict[str, pd.DataFrame]) -> str:
    lines = ["# 분석 결과 요약", "", f"- 관측점 {summary['points']:,}개 / 태풍 {summary['storms']}개", ""]
    for k in ("corr_anom_m3_vs_dv24", "corr_sst_m3_vs_dv24", "corr_wind_vs_cooling",
              "storm_level_corr_anom_vs_maxwind"):
        lines.append(f"- **{k}**: {summary[k]}")
    lines += [f"- **reintensification**: {summary['reintensification']}"]
    if "adaptive_window" in summary:
        lines += [f"- **adaptive_window**: {summary['adaptive_window']}"]
    lines += [""]
    for name, t in tables.items():
        try:
            body = t.to_markdown(index=False)      # tabulate 필요
        except ImportError:
            body = "```\n" + t.to_string(index=False) + "\n```"
        lines += [f"## {name}", "", body, ""]
    return "\n".join(lines)
