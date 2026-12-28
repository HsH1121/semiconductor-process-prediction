# 단일 CSV에서 공정 결과 예측하기

한 행에서 계측 전에 알 수 있는 입력을 골라 수치형 출력 한 개 이상을 예측한다. 기존 회사별 YAML 실행과 별도로 동작한다. 로컬 Streamlit과 CLI가 같은 `osaf.process_prediction` 서비스를 사용한다. 기존 React·FastAPI의 기업별 데이터 저장소나 LLM으로 데이터를 전송하지 않는다.

## 1. 실행 환경

Windows x64와 Python 3.12 기준이다. 저장소 루트에서 PowerShell을 열고 실행한다. 이미 `.venv`가 준비돼 있으면 `$py` 지정부터 진행한다. PyCharm의 프로젝트 인터프리터는 해당 폴더의 `.venv\Scripts\python.exe`를 선택한다.

```powershell
uv venv --python 3.12 .venv
$py = ".\.venv\Scripts\python.exe"
uv pip install --python $py --torch-backend cu130 -r requirements-gpu-win.lock
uv pip check --python $py
& $py -c "import torch, xgboost; print(torch.__version__, torch.cuda.is_available(), xgboost.__version__)"
```

버전 목록은 RTX 4070 SUPER에서 검증한 Windows 환경이다. 기존 YAML 기능은 계속 `requirements.txt`만 사용할 수 있다. CPU 전용 설치는 별도 가상환경에서 `uv pip install --python $py --torch-backend cpu -r requirements.txt torch==2.14.1 xgboost==3.5.0`을 사용하고 JSON의 `device`를 `cpu`로 지정한다.

## 2. 예제 준비와 화면 열기

```powershell
# 공개 A사 데이터. 원본 MD5를 확인하고 비교용 CSV와 예측용 CSV로 분리한다.
& $py scripts/download_company_a.py
& $py -m scripts.prepare_process_prediction_a

# 합성 B사 데이터. 예측 입력 예시는 examples/company_b_predict.csv에 있다.
& $py scripts/generate_company_b.py

& $py -m streamlit run ui/app.py --server.address 127.0.0.1
```

[공정 결과 예측 화면](http://127.0.0.1:8501/?mode=process_prediction)에서 `company_a_process_prediction.json` 또는 `company_b_process_prediction.json`을 선택한다. **설정과 CSV 검사**로 입력 역할, 결측, 제외 행과 분할 수를 확인한다. **MLP와 XGBoost 학습**을 누르면 별도 실행 폴더가 생성된다. 기존 결과가 있다면 **공정 예측 실행**에서 파일명과 실행 ID를 확인하고 **저장 모델로 예측**을 누른다. 새 CSV를 올리면 설정의 `predict_csv` 대신 사용한다. 학습을 다시 할 필요가 없다.

이전 `runs/regression/` 결과는 화면의 **기존** 표시로 구분한다. 저장된 모델과 데이터 파일 경로는 그대로 유지한다.

같은 흐름을 터미널에서도 실행할 수 있다.

```powershell
& $py -m osaf process-prediction validate configs/company_a_process_prediction.json
& $py -m osaf process-prediction train configs/company_a_process_prediction.json
# 학습 로그의 실행 폴더를 지정한다.
$run = "runs/process_prediction/<실행ID>"
& $py -m osaf process-prediction predict $run
& $py -m osaf process-prediction predict $run data/my_new_inputs.csv
& $py -m pytest -q
```

## 3. 내 데이터 연결

`configs/dataset.json`은 형식 예시다. `configs/local.json`에 복사해 실제 열 이름으로 수정한다. `data/`와 `configs/local*.json`, `runs/`는 Git에서 제외된다. 상대 경로는 저장소 루트 기준이다. JSON 구조는 `configs/dataset.schema.json`에서 확인할 수 있다.

```json
{
  "train_csv": "data/train.csv",
  "predict_csv": "data/predict.csv",
  "numeric_inputs": ["temperature_c", "pressure_mtorr", "time_min"],
  "categorical_inputs": ["equipment"],
  "targets": ["thickness_nm", "uniformity_pct"],
  "units": {"thickness_nm": "nm", "uniformity_pct": "%"},
  "split": {"strategy": "group", "column": "lot_id"},
  "device": "auto"
}
```

- CSV는 UTF-8 또는 UTF-8 BOM, 쉼표 구분, 헤더 한 줄, 소수점은 점이다. 결측은 빈칸으로 둔다. `001`과 `1`은 다른 범주다. 수치형과 범주형 중 쓰지 않는 쪽은 빈 배열로 둔다.
- 학습에는 입력, 정답, 분할에 필요한 열이 있어야 한다. 정답 중 하나라도 비면 두 모델에서 같은 행을 제외한다. 누락이나 중복 열, 역할 중복, 비수치·무한값, 빈 학습 열, 상수 학습 정답, 예측 표시 열이 있으면 학습을 차단한다. 미지정 열은 사용하지 않는다.
- `predict_csv`와 출력 단위 `units`는 선택 사항이다. 단위는 표시용이다. 실제 값의 단위와 정의는 양쪽 CSV에서 같아야 한다. 예측용 파일의 필수 입력은 이름으로 정렬하며 행 순서와 설정의 출력 순서를 유지한다.
- 행 식별자, 실측 기반 평균, 검사 결과처럼 예측 시점에 알 수 없는 값은 입력에서 뺀다. 사용자가 지정한 열의 의미까지 자동 검증할 수는 없다. 대상 공정, 데이터 출처와 버전, 한 행의 의미, 예측 시점, 허용 오차는 별도로 기록한다.

| 데이터 | split 설정 | 평가 의미 |
|---|---|---|
| 독립 행 | `{"strategy":"random"}` | 시드 42로 테스트 20%를 떼고 나머지의 20%를 검증에 사용 |
| 반복 LOT | `{"strategy":"group","column":"lot_id"}` | LOT 단위로 분리해 서로 다른 세트 사이 중복 방지 |
| 미래 예측 | `{"strategy":"time","column":"run_at"}` | ISO 8601 시각을 UTC 기준으로 정렬하고 동일 시각을 함께 배치 |
| 지정된 분할 | `{"strategy":"predefined","column":"PARTITION"}` | `train`, `valid`, `test`를 모두 포함해야 하며 지정된 구간과 행을 그대로 사용 |

[D사 CMP 기존 실험](../data_preparation/company_d/cmp/company_d_cmp.md)에서는 지정 분할과 단일 출력 옵션 `compare_train_below`를 사용한다. 옵션을 지정하면 전체 학습과 정답이 상한 미만인 학습을 같은 검증 행에서 비교한다. 표준화 점수의 분모에는 항상 전체 학습 구간의 표준편차를 사용한다. 동점이면 전체 학습, 기본 설정, MLP 순으로 우선한다. 제한된 후보가 선택될 때만 재학습 데이터에 상한을 적용한다. 검증과 최종 평가의 정답은 걸러내지 않는다.

그룹 크기와 동일 시각의 행 수에 따라 64/16/20 비율은 달라질 수 있다. 시간 분할은 LOT 격리를 보장하지 않는다. 두 조건이 모두 필요하면 별도 정책이 필요하다.

## 4. 모델 선택과 결과 해석

### 고정 설정과 공통 평가 절차

1. 학습 구간에서만 범주 최빈값과 원-핫 목록, 출력별 평균과 표준편차를 구한다. 미등록 범주는 해당 묶음을 0으로 채우고 건수를 표시한다. 밀집 입력 배열은 5천만 원소로 제한한다.
2. MLP는 수치 결측을 중앙값으로 채워 표준화한다. 은닉층 64·64, Tanh, 드롭아웃 0.1, MSE, AdamW(학습률 0.003, 가중치 감쇠 0.01)를 사용한다. 학습 행의 약 15%로 조기 종료 시점(최대 1,000 에포크, 대기 50회)을 정한 뒤 전체 학습 행으로 그만큼 다시 학습한다. 시간 분할은 최근 구간을, 그룹 분할은 그룹 단위로 떼어 둔다. XGBoost는 회사별 YAML 흐름과 같은 구현을 쓴다. 결측이 절반 이상인 열과 상수 열을 빼고, 결측 표시 열을 더한 뒤 중앙값으로 채운다. 모델 설정(트리 400개, 학습률 0.05, 깊이 6)은 `osaf/models/registry.py` 한 곳에서 관리한다.
3. `auto`는 GPU를 우선하고 CPU 전환 사유를 기록한다. `cuda`는 실제 장치를 확인해 CPU 전환 시 실패한다. `cpu`는 CPU를 강제한다. 이 설정은 MLP에만 적용되며 XGBoost는 항상 CPU로 학습한다. 메모리 부족이나 데이터 오류를 CPU 전환으로 숨기지 않는다.
4. 테스트를 뺀 학습·검증 합본을 기본 5번 나눠 모든 후보를 같은 행에서 비교한다. 출력별 RMSE를 해당 분할의 학습 표준편차로 나눠 동일 가중치로 평균하고, 분할별 점수를 기하평균한다. 비율로 비교하므로 극단값이 몰린 한 분할이 결과를 좌우하는 것을 줄인다. 그룹 분할은 그룹을 통째로 나누고, 시간 분할은 전체 시각의 뒤쪽 절반을 차례로 예측한다. `random`과 `predefined`는 `tuning.group_column`이 있으면 그 그룹을, 없으면 행을 나눈다. 그룹이나 시각이 모자라면 분할 수를 줄인다. 최상위 `"selection_folds"`로 횟수를 바꾸며 `1`이면 기존처럼 검증 구간에서 한 번만 비교한다. 더 낮은 모델을 고르고 완전히 같을 때만 MLP를 선택한다. 학습 평균 예측은 비교 기준으로만 쓴다.
5. 선택된 모델과 전처리를 학습·검증 합본으로 새로 맞춘 뒤 테스트를 한 번 평가한다. MAE와 RMSE는 원단위다. 정답이 일정하거나 평가 표본이 2개 미만이면 R²는 `null`이다. 같은 테스트 결과를 보고 설정을 반복 수정하면 별도 미사용 평가 데이터가 필요하다.

`runs/process_prediction/<실행ID>/` 아래에 `manifest.json`(설정, 데이터 SHA-256, 장치, 버전, 재학습 정보), `split.csv`(헤더가 1번인 CSV 레코드 번호), `metrics.json`(검증, 선택, 테스트, 경고), `preprocess.joblib`, `mlp.pt` 또는 `xgboost.joblib` 등이 저장된다. 이전 구현이 `xgb_000.ubj`로 저장한 XGBoost 실행은 평가 결과만 볼 수 있고, 예측하려면 다시 학습해야 한다. `OSAF_RUNS_DIR`로 상위 경로를 지정할 수 있다. 직접 생성한 신뢰할 수 있는 실행 폴더만 불러온다. 복원은 CPU에서 한다. 예측은 `predictions.csv`에 `is_prediction=True`와 함께 저장하고 반복 시 새 이름을 부여한다.

### Optuna

기존 가상환경은 `uv pip install --python $py "optuna>=4,<5"`로 갱신한다. 화면에서 **공정 결과 예측 → Optuna 자동 튜닝**을 선택하면 이번 실행에만 적용한다. CLI 사용 시 기존 설정의 최상위에 다음 `tuning` 항목을 추가하고 같은 `validate`, `train` 명령을 사용한다. `"tuning": {}`도 아래 기본값으로 동작한다. 항목을 생략하면 기존 고정 설정을 유지한다.

```json
{
  "tuning": {
    "trials": 20,
    "folds": 3,
    "max_steps": 500,
    "patience": 30
  }
}
```

MLP와 XGBoost를 각각 탐색해 `mlp`, `xgboost`, `mlp_tuned`, `xgboost_tuned` 네 후보를 비교한다. 탐색의 첫 시도는 항상 각 모델의 기본 설정이다. XGBoost의 기본 설정은 `osaf/models/registry.py`에서 가져온다.

1. 원래 학습 행만 내부 교차 검증으로 나눈다. 그룹 분할은 그룹을 통째로, 시간 분할은 동일 시각을 묶어 과거에서 미래로 검증한다. `random`과 `predefined`는 기본적으로 행을 섞는다. 이때 반복 측정된 개체가 있으면 `tuning` 안에 `"group_column": "WAFER_ID"`처럼 그룹 열을 지정한다. 이 열은 모델 입력에서 제외하며 예측 CSV에는 없어도 된다. 원래 분할 사이에 그룹이 겹치면 경고한다. 전체 구간에서 그룹을 분리하려면 처음부터 `split.strategy`를 `group`으로 설정한다.
2. 후보별로 최대 20개 설정을 탐색한다. 각 분할의 학습 행에서만 결측 대체, 범주 인코딩 및 표준화를 맞춘다. MLP는 AdamW로 학습하며 은닉층 수와 너비, 활성화 함수, 학습률, 가중치 감쇠, 드롭아웃, MSE 또는 Huber 손실을 탐색한다. XGBoost는 깊이, 학습률, 최소 자식 가중치, 행·열 샘플링, L2 규제를 탐색한다. `compare_train_below`가 활성화된 경우 상한 미만 후보도 독립적으로 탐색한다.
3. 검증 오차가 `patience`회 연속 개선되지 않으면 그 분할의 학습을 멈추고 최적 시점을 복원한다. `max_steps`는 MLP의 최대 에포크 수다. XGBoost의 최대 트리 수는 공통 설정의 값(400)이다. 내부 검증 오차는 해당 분할의 학습 표준편차로 표준화한 출력별 RMSE의 평균이다. Optuna는 분할별 점수의 평균을 최소화하며, 먼저 끝난 후보들과 중간 점수를 비교해 일부 탐색을 중단할 수 있다.
4. Optuna가 제안한 설정의 분할별 최적 학습 횟수 중앙값을 올림해 고정한다. 기본 설정(`mlp`, `xgboost`)과 튜닝 설정(`mlp_tuned`, `xgboost_tuned`) 각각을 해당 비교의 학습 행에서 다시 학습한다. 반복 검증에서는 분할마다 Optuna 탐색도 새로 하므로 검증 행이 탐색에 쓰이지 않는다. 기본 설정의 학습은 Optuna 탐색 횟수에 포함되지 않는다.
5. **같은 모델에서 별도 검증 점수가 기본 설정보다 낮을 때만 튜닝 설정을 채택한다.** 동점이면 기본 설정을 유지한다. 같은 검증 행에서 반올림 전의 평균 표준화 RMSE로 비교하며, 상한 미만 후보도 별도로 비교한다. 내부 교차 검증 점수는 튜닝 설정을 제안할 때만 쓴다.
6. 채택된 후보 중 점수가 가장 좋은 모델을 같은 설정으로 학습·검증 합본에서 재학습한다. 튜닝 후보가 선택되면 반복 검증에서는 합본에서 Optuna를 한 번 더 실행해 최종 설정을 정하고, 한 번만 검증할 때는 앞에서 고정한 설정과 횟수를 재사용한다. 최종 테스트는 모델 선택과 재학습을 마친 뒤에만 평가한다.

화면에 기본 점수, 튜닝 점수와 채택 설정이 함께 표시된다. `metrics.json`의 `validation`에 전체 후보별 검증 결과, `setting_choices`에 모델별 비교와 채택 결과를 남긴다. `fold_scores`는 분할별 점수, `fold_tuning`은 분할별 튜닝 설정이다. `manifest.json`의 `selected`와 `tuned`는 최종 모델과 튜닝 채택 여부다. 설정 파일에 `tuning`이 있어도 최종 모델로는 기본 설정이 선택될 수 있다.

**Optuna 탐색 결과**에서 최적 설정과 분할별 학습·검증 오차를 비교한다. 검증 오차가 지속적으로 크면 과적합이나 분포 차이를 점검한다. 내부 점수는 설정과 학습 횟수를 고르는 데 사용했으므로 일반화 성능은 별도 평가로 확인한다. 튜닝이 항상 성능을 높이지는 않는다. 검증에서 가장 좋은 후보가 테스트에서도 가장 좋다는 보장은 없다. `metrics.json`의 `validation.<튜닝 후보>.tuning`에 탐색 이력, 최적 설정, 분할별 점수와 학습 횟수를 저장한다. `seconds`는 해당 단계의 시간으로, 탐색과 모델 학습은 따로 기록한다.

## 5. 첫 비교 기록

> 아래 XGBoost 수치는 2026-12-27에 제거한 이전 구현의 기록이다. 현재 구현의 성능이 아니다.

공개 A사는 [Mević 외, PVD AlCu v2, Zenodo 23442538](https://zenodo.org/records/23442538) 자료를 사용했다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)으로 제공된 원본에서 두께 품질 불량 12행을 제외하고 지정 열을 추출해 CSV로 바꿨다. 공정 종료 후 계측 전 예측이며 두께 단위는 원본에 기재되지 않았다. 최신 5행은 별도 예측 실습에만 썼다. B사는 기존 생성기로 만든 합성 데이터이며 신규 입력 2행도 예시다.

| 데이터 | 학습 / 검증 / 테스트 | 평균 기준 | MLP | XGBoost | 선택 |
|---|---|---:|---:|---:|---|
| A · 시간순 | 3,322 / 831 / 1,038 | 0.9562 | 0.5875 | 0.5847 | XGBoost |
| B · LOT | 1,900 / 500 / 600 | 0.9250 | 0.1107 | 0.2912 | MLP |

점수는 GPU에서 계산한 검증 평균 표준화 RMSE다. A의 두 후보 차이는 작으며 한 번의 분할로 일반적인 우열을 확정할 수 없다. 두 데이터 모두 MLP가 반복 상한에 도달해 수렴을 확인하지 못했다.

| 최종 테스트 | MAE | RMSE | R² |
|---|---:|---:|---:|
| A · RAW_VALUE_t_1 | 1.804 | 2.407 | 0.795 |
| A · RAW_VALUE_t_17 | 1.649 | 2.121 | 0.452 |
| B · THK_P1 (nm) | 3.441 | 4.941 | 0.986 |
| B · THK_P9 (nm) | 3.360 | 5.088 | 0.984 |

A의 동일 학습 구간에서 장치별로 한 번 예열하고 세 번 학습한 시간의 중앙값은 MLP가 CPU 0.229초, RTX 4070 SUPER 0.670초였고 XGBoost는 각각 0.199초, 0.348초였다. 데이터 로드, 전처리, 평가, 저장은 제외했다. 이 규모에서는 CPU가 빨랐다.

### A사 입력 확대 (2026-12-27)

A사 설정의 입력을 10개에서 85개(수치 83, 범주 2)로 늘렸다. 식별자·시각·계측 결과 열을 빼고, 테스트를 제외한 반복 검증의 모든 학습 구간에서 결측이 50% 미만이며 3분할 튜닝의 학습 구간에서도 전체가 비지 않는 열만 남겼다. 현재 XGBoost 구현으로 같은 행을 비교했다.

| 입력 | 검증 점수 MLP | 검증 점수 XGBoost | 테스트 R² t_1 | 테스트 R² t_17 |
|---|---:|---:|---:|---:|
| 10개 | 0.5613 | 0.5130 | 0.817 | 0.488 |
| 85개 | 0.5618 | 0.4773 | 0.833 | 0.559 |

검증 점수는 낮을수록 좋고, 테스트 값은 두 경우 모두 선택된 XGBoost의 결과다.

출력별 합격 기준은 미정이다. 이 기록으로 양산 성능이나 조건 추천의 신뢰도를 판정할 수 없다. 위 첫 비교는 Optuna를 적용하기 전에 실행했다. 역탐색, 시뮬레이터, LLM 자동 재학습, 앙상블은 이번 단계에서 제외했다.
