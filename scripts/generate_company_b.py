"""B사 합성 PVD 데이터 생성기. 실제 공정 데이터가 아니다 ("합성 데이터 기준").

  python scripts/generate_company_b.py [저장폴더]   (기본: data/company_b)

출력
  pvd_b.csv             웨이퍼 3,000장, 9지점 두께 THK_P1..THK_P9 (nm)
  truth_variables.json  데이터를 만들 때 실제로 쓴 정답 변수 (LLM Recall 측정용, LLM에 주지 않는다)

심어 둔 것
  - 핵심 변수는 GAS1_SLM / GAS2_SLM 비율 (두 유량을 따로 보면 효과가 잘 안 드러난다)
  - 누수 METRO_AVG = 계측한 9지점 두께의 평균 (계측 전에는 알 수 없는 값)
  - 결측, 상수 컬럼, 결측이 대부분인 컬럼, 무관한 센서, 계측 품질 bad 행
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_WAFERS = 3000
N_POINTS = 9
# 측정 지점의 반경 위치: P1 중심, P2~P5 중간 고리, P6~P9 가장자리
RADIUS = np.array([0.0] + [0.5] * 4 + [1.0] * 4)

TRUTH = {
    "note": "합성 데이터 생성에 실제로 쓴 변수. LLM 제안기에는 전달하지 않는다.",
    "key_feature": {"operator": "ratio", "numerator": "GAS1_SLM", "denominator": "GAS2_SLM"},
    "relevant_columns": [
        "GAS1_SLM", "GAS2_SLM", "DC_POWER_KW", "DEP_TIME_S",
        "PRESSURE_MTORR", "SPACING_MM", "TARGET_KWH", "CHAMBER",
    ],
    "leakage_columns": ["METRO_AVG"],
}


def generate(n: int = N_WAFERS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 시간: 평균 3시간 간격. lot은 25장 단위
    ts = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.cumsum(rng.integers(60, 300, n)), unit="min")
    lot = np.arange(n) // 25
    chamber = np.array(["CH_A", "CH_B", "CH_C"])[rng.integers(0, 3, n)]

    # 레시피 변동 (lot 단위 조건 + 웨이퍼별 흔들림)
    def by_lot(lo: float, hi: float, jitter: float) -> np.ndarray:
        return rng.uniform(lo, hi, lot.max() + 1)[lot] + rng.normal(0, jitter, n)

    power = by_lot(9.0, 11.0, 0.08)
    dep_time = by_lot(55.0, 65.0, 0.2)
    pressure = by_lot(2.5, 4.5, 0.05)
    spacing = by_lot(48.0, 56.0, 0.1)
    gas2 = rng.uniform(2.0, 6.0, n)
    gas1 = gas2 * rng.uniform(0.5, 2.0, n)

    # 타깃(스퍼터 타깃) 사용량: PM마다 0으로 돌아가는 톱니파
    used = power * dep_time / 3600.0
    kwh = np.empty(n)
    total = 0.0
    for i in range(n):
        total = 0.0 if total > 80.0 else total + used[i]
        kwh[i] = total

    ratio = gas1 / gas2
    ch_gain = pd.Series(chamber).map({"CH_A": 1.0, "CH_B": 1.015, "CH_C": 0.98}).to_numpy()
    mean_thk = (
        500.0
        * (power / 10.0)
        * (dep_time / 60.0)
        * (1.0 + 0.06 * (ratio - 1.2) - 0.12 * (ratio - 1.2) ** 2)
        * (1.0 - 0.015 * (pressure - 3.5))
        * (1.0 - 0.003 * (spacing - 52.0))
        * (1.0 - 0.0004 * kwh)
        * ch_gain
    )
    # 반경 방향 불균일: 압력·간격·타깃 마모에 따라 가장자리가 얇아진다
    edge_drop = 0.025 + 0.008 * (pressure - 3.5) - 0.0015 * (spacing - 52.0) + 0.0002 * kwh
    wafer_noise = rng.normal(0, 3.0, n)
    thk = (
        mean_thk[:, None] * (1.0 - edge_drop[:, None] * RADIUS[None, :] ** 2)
        + wafer_noise[:, None]
        + rng.normal(0, 1.5, (n, N_POINTS))
    )

    qc = np.where(rng.random(n) < 0.005, "bad", "good")
    thk[qc == "bad"] += rng.normal(0, 40.0, ((qc == "bad").sum(), N_POINTS))

    voltage = 450.0 + 0.3 * kwh + 5.0 * (power - 10.0) + rng.normal(0, 4.0, n)
    df = pd.DataFrame({
        "WAFER_ID": [f"B{i:06d}" for i in range(n)],
        "LOT_ID": [f"LOT{v:04d}" for v in lot],
        "PROCESS_TIME": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "CHAMBER": chamber,
        "DC_POWER_KW": power,
        "DEP_TIME_S": dep_time,
        "PRESSURE_MTORR": pressure,
        "SPACING_MM": spacing,
        "GAS1_SLM": gas1,
        "GAS2_SLM": gas2,
        "TARGET_KWH": kwh,
        # 아래는 두께에 직접 영향이 없는 값 (VOLTAGE/CURRENT는 원인 변수와 상관만 있다)
        "VOLTAGE_V": voltage,
        "CURRENT_A": power * 1000.0 / voltage + rng.normal(0, 0.1, n),
        "HEATER_TEMP_C": rng.normal(300, 3, n),
        "CHUCK_TEMP_C": rng.normal(60, 1.5, n),
        "BASE_PRESSURE_TORR": rng.lognormal(np.log(2e-7), 0.2, n),
        "ROTATION_RPM": rng.normal(20, 0.3, n),
        "COOLING_WATER_LPM": rng.normal(12, 0.5, n),
        "ROOM_HUMIDITY_PCT": rng.normal(45, 4, n),
        "GAS3_SLM": rng.uniform(0.1, 0.5, n),
        "STEP_NO": 3,
        "AUX_SENSOR": np.where(rng.random(n) < 0.8, np.nan, rng.normal(0, 1, n)),
    })
    for col, frac in {"HEATER_TEMP_C": 0.08, "PRESSURE_MTORR": 0.02, "ROOM_HUMIDITY_PCT": 0.12}.items():
        df.loc[rng.random(n) < frac, col] = np.nan

    for j in range(N_POINTS):
        df[f"THK_P{j + 1}"] = thk[:, j].round(2)
    df["METRO_AVG"] = thk.mean(axis=1).round(2)
    df["QC_FLAG"] = qc
    return df


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    out_dir = Path(argv[0]) if argv else Path(__file__).resolve().parent.parent / "data" / "company_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out_dir / "pvd_b.csv", index=False, float_format="%.8g", lineterminator="\n")
    (out_dir / "truth_variables.json").write_text(
        json.dumps(TRUTH, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved: {out_dir} ({len(df)} rows)")


if __name__ == "__main__":
    main()
