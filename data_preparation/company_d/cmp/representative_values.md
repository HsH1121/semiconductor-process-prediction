# D사 CMP 대표값 추출

PHM 2016 CMP 자료를 D사가 보유한 로그라고 가정한 **회사 측 전처리 예제**다. `WAFER_ID`와 `STAGE`의 조합으로 한 회차를 구분한다. 같은 웨이퍼가 A와 B를 모두 거쳤다면 두 행이다. 한 회차가 여러 파일에 걸쳐 있어도 한 행으로 모은다. 목표 열은 회차별 실제 평균 제거율 `AVG_REMOVAL_RATE`다.

**사용량 첫 기록값 4개를 기본 입력으로 사용하고, 추가 축소 여부는 검증으로 결정한다.** 회전속도 3개는 양수 중앙값으로 시작한다. C라인 공급 시간과 주압 양수 구간 압력은 각각 따로 평가할 수 있다. [기존 통계값 실험](company_d_cmp.md)에서는 평균·표준편차·최댓값 등을 사용했다.

## 실행

Python 3.10 이상과 pandas, NumPy를 사용한다. 서비스 패키지를 가져오지 않는다. 프로젝트 루트에서 아래 명령을 실행한다. `$source`는 두 PHM 데이터셋 폴더를 압축 해제해 둔 위치다.

```powershell
$py = ".\.venv\Scripts\python.exe"
$source = "D:\Education\Hanwha\Capstone"
& $py -m data_preparation.company_d.cmp $source
```

- `2016 PHM DATA CHALLENGE CMP DATA SET/CMP-data/` 아래의 `training`과 `test`, `2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET/validation`에서 각각 `000`부터 `184`까지 읽는다.
- 각 세트의 상위 데이터셋 폴더에서 `CMP-<세트명>-removalrate.csv`를 읽어 회차별로 1대1 대응을 검사한다. `PHM16TestValidationAnswers` 폴더 또는 같은 이름의 ZIP이 있으면 test와 validation의 정답을 추가 대조한다. 정답을 중복 추가하지 않는다.
- 기본 출력은 `data/company_d/representatives/`다. 재실행하면 이 폴더의 같은 이름 결과를 갱신한다. `--out`으로 별도 출력 경로를 지정할 수 있다. 기존 실험 폴더 `data/company_d/`와 원본 폴더는 출력 경로로 지정하지 않는다.

정답 없이 변환할 때는 완결된 회차의 센서 CSV만 별도 폴더에 넣는다. 회차 일부를 누락해도 정답 없이 자동 감지할 수는 없다.

```powershell
& $py -m data_preparation.company_d.cmp "D:\path\to\new_traces" --predict-only
```

이 모드는 `new_inputs.csv`와 `new_inputs_audit.json`을 쓴다. 두 모드는 같은 대표값 계산 함수를 사용한다.

## 한 행을 만드는 기준

전체가 같은 행은 하나만 남긴다. 회차·시각·챔버·장비가 같은 나머지 중복 관측은 센서별 중앙값으로 합친다. 시각순으로 정렬하고 시각이 같으면 챔버 번호순으로 처리한다. 이 자료에서 장비는 한 종류이고 `MACHINE_DATA`와 `CHAMBER`가 일치하는지 검사한다.

| 원본 | 회차 대표값 |
| --- | --- |
| 사용량 4개 | 백킹 필름, 드레서, 연마 테이블, 드레서 테이블의 시간순 첫 관측값 |
| `*_PRESSURE` 6개 | 같은 안정 구간의 압력별 중앙값. 비교용 `*_MAIN_ON`은 회차 전체에서 주압이 양수인 행으로 계산 |
| `WAFER_ROTATION`, `STAGE_ROTATION`, `HEAD_ROTATION` | 각각 양수 중앙값. `*_MODE`에 양수 최빈값을 따로 보존 |
| `SLURRY_FLOW_LINE_A`, `SLURRY_FLOW_LINE_C` | 양수 중앙값. C라인은 양수 평균, 최빈값, 공급 시간도 비교용으로 계산 |
| `SLURRY_FLOW_LINE_B` | 양수 최빈값. 모든 최빈값은 동률일 때 작은 값 선택 |
| `DRESSING_WATER_STATUS` | 중복 처리 후 관측값 평균. 물 공급이 켜진 표본 비율이며 시간 가중치는 적용하지 않음 |
| `CHAMBER` | 연속 반복만 줄인 방문 경로. 예를 들어 `5>6>4>5>6`은 재방문을 보존함 |

유량·회전속도가 내내 0이면 0을 유지한다. `WAFER_ID`는 문자열로 읽는다. 장비 ID, 웨이퍼 ID, 품질 검사 열, 데이터 분할 열은 학습 입력에서 제외한다.

### 시작 상태와 회전속도

원본에서 사용량 6개를 모두 읽고 회차 첫 기록을 대조한다. PHM training 1,981건에서 `USAGE_OF_MEMBRANE`은 `USAGE_OF_BACKING_FILM`의 약 0.0118577배, `USAGE_OF_PRESSURIZED_SHEET`는 0.3배로 일치했다. 두 열은 대표값 표와 학습 설정에서 제외한다. 새 자료에서도 이 관계가 성립하는지는 `audit.json`의 `usage_checks`에서 확인한다. 배율은 일치 여부를 확인할 때만 쓴다.

회전속도 중앙값과 최빈값이 같은 회차는 웨이퍼 1,588건, 스테이지 213건(10.75%), 헤드 1,452건이었다. 각 변수의 차이를 보려면 최빈값 3개를 쓰는 대조군에서 하나씩 중앙값으로 바꾼다. 합계에는 양수가 없어 두 값이 모두 0인 경우도 들어간다.

### C라인 공급 시간

`SLURRY_FLOW_LINE_C_ON_SECONDS`는 양수로 관측된 유량이 다음 관측까지 유지된다고 보고 추정한 시간이다. 같은 회차·챔버에서 현재 C라인 유량이 양수이고 다음 관측과의 간격이 0초 초과 2초 이하이면 그 간격만 더한다. 예를 들어 1.00초에 켜져 1.25초에 꺼졌다면 0.25초를 더한다. 마지막 관측 이후, 중복 시각, 챔버 이동, 긴 기록 공백은 합산하지 않는다.

2초는 `C_MAX_GAP_SECONDS`로 지정한 잠정 기준이다. 압력 안정 구간 기준과 각각 조정할 수 있다. `C_SKIPPED_INTERVALS`는 시작 유량이 양수였지만 구간 조건을 충족하지 못한 간격 수다. 측정 간격이 길면 실제 공급 시간을 과소평가할 수 있다. 공급 시간이 0인 회차도 양수 유량이 기록된 적은 있을 수 있다.

### 압력 구간 판정

`representatives.py`의 `MIN_POINTS`, `GAP_SECONDS`, `TOLERANCE`는 탐색용 기본값이다. 실제 장비의 허용 오차는 공정 담당자가 확인해야 한다.

1. `PRESSURIZED_CHAMBER_PRESSURE`가 양수이고 챔버가 같은 연속 구간을 찾는다. 관측 간격이 2초를 넘거나 압력 6개 중 하나라도 두 값 중 큰 값 대비 5%를 넘게 변하면 구간을 끊는다.
2. 5개 표본 이상인 구간에서 압력별 모든 값이 각 중앙값의 ±5% 이내인지 확인한다. 조건을 통과한 구간 중 표본 수가 가장 많은 구간을 고른다. 동률이면 먼저 나온 구간을 쓴다.
3. `PRESSURE_SOURCE`에 정상 선택은 `stable`, 안정 구간이 없어 주압 양수 표본의 중앙값을 사용한 경우는 `fallback`으로 기록한다. 주압이 내내 0이고 다른 압력만 있으면 전체 표본의 중앙값으로 대체한다. 압력 6개가 모두 내내 0이면 `off`로 남긴다. 이 표기는 기록값만 설명하며 설비 정지 여부는 알 수 없다.

`TRACE_SAMPLES`는 중복 처리 후 표본 수다. `PRESSURE_SAMPLES`는 압력 산출에 쓴 표본 수이고 `off`이면 0이다. `PRESSURE_CHAMBER`는 안정 구간이 선택된 경우에만 채운다.

비교용 `*_MAIN_ON` 6개는 `PRESSURIZED_CHAMBER_PRESSURE > 0`인 동일 시점들에서 압력별 중앙값을 구한다. 다른 압력의 0도 포함한다. 해당 시점이 없으면 비교값 6개는 0으로 두고 `PRESSURE_MAIN_ON_SAMPLES`에 0을 기록한다. 기본 압력의 선택 챔버와 표본 수는 그대로 남긴다.

## 결과 확인

| 파일 | 용도 |
| --- | --- |
| `training.csv`, `test.csv`, `validation.csv` | 원본 세트별 대표값과 정답 |
| `cmp.csv` | 세 세트를 합친 표. 대회 순서에 따라 원본 training → train, test → valid, validation → test로 `PARTITION` 부여 |
| `predict.csv` | 최종 평가 입력을 재현하기 위해 validation에서 정답과 분할 열을 제외한 표 |
| `audit.json` | 중복·빈 파일·회차 수, 압력 선택 상태, 정답 대조, 세트 간 웨이퍼 중복 |
| `training_variation.csv` | 학습 세트에서 단계와 챔버 경로별로 변수의 0 개수, 고유값 수, 최빈값 비중 등을 확인하는 표 |
| `dataset.json` | 기본 후보. 수치 17개(사용량 4, 압력 6, 유량 3, 회전속도 3, 물 공급 비율 1)와 단계·경로 |
| `initial_state.json` | 첫 사용량 4개와 단계·경로. 공정 전에 경로를 아는 경우에만 사전 예측에 사용 |
| `comparisons/*.json` | 동일한 CSV에서 비교할 입력 열만 교체하는 설정. 학습에는 지정한 열만 사용 |

서비스가 설치된 프로젝트에서 다음 명령으로 표를 검사할 수 있다.

```powershell
& $py -m osaf process-prediction validate data/company_d/representatives/dataset.json
& $py -m osaf process-prediction validate data/company_d/representatives/initial_state.json
& $py -m osaf process-prediction validate data/company_d/representatives/comparisons/median_c_duration.json
```

## 대표값 비교 근거

### 팀원이 공유한 Extra Trees 실험

팀원은 training 1,981건을 웨이퍼별로 묶어 5분할 검증했다. 다음 MAE는 전달받은 수치다. 사용량 4개, 회전속도 최빈값, C라인 중앙값, 안정 구간 압력을 공통 비교 기준으로 둔다. MAE는 작을수록 좋다.

| 비교 항목 | MAE |
| --- | --- |
| 사용량 제외 / 백킹 필름만 / 4개 / 6개 | 20.66 / 19.76 / 18.12 / 18.04 |
| 회전속도 3개 최빈값 / 중앙값 | 18.12 / 17.25 |
| C라인 중앙값 / 평균 / 최빈값 / 중앙값과 공급 시간 | 18.12 / 18.03 / 18.46 / 17.79 |
| 안정 구간 압력 / 주압 양수 구간 압력 | 18.12 / 18.08 |

사용량 4개와 6개의 MAE 차이는 0.08이었다. 4개 중 하나를 뺐을 때의 효과는 분할마다 달랐다. 각 열의 필요성은 추가 검증 대상이다. A·B 유량과 드레싱 워터는 팀원 비교에서 차이가 작아 기존 기준을 유지했다. 팀원의 공급 시간 산출 세부 규칙과 여기서 사용한 간격 기준의 동일성은 확인되지 않았다.

### 이 프로젝트의 MLP·XGBoost 비교

training 1,981건에서 `WAFER_ID`로 묶은 5개 분할을 모든 설정에 재사용했다. 각 행을 해당 웨이퍼가 학습에 쓰이지 않은 모델로 한 번씩 예측한 뒤 1,981건의 절대오차를 평균했다. 기존 고정 설정, GPU, 시드 42로 실행했고 정답이 매우 큰 4건도 포함했다. 이 비교에서는 Optuna, 원본 test, 원본 validation을 사용하지 않았다.

아래에서 `dataset.json`을 제외한 파일은 `comparisons/`에 있다. 첫 행을 기준으로 한 항목씩 바꾼다. 마지막 두 행은 회전속도 3개가 모두 중앙값인 `dataset.json`을 기준으로 한다.

| 설정 | 변경점 | MLP MAE | XGBoost MAE |
| --- | --- | ---: | ---: |
| `rotation_mode.json` | 대조군. 회전속도 3개 모두 최빈값 | 43.16 | 13.41 |
| `stage_rotation_median.json` | 스테이지만 중앙값 | 41.91 | 13.42 |
| `wafer_rotation_median.json` | 웨이퍼만 중앙값 | 43.48 | 13.37 |
| `head_rotation_median.json` | 헤드만 중앙값 | 37.74 | 11.38 |
| `dataset.json` | 회전속도 3개 모두 중앙값 | 34.81 | 11.48 |
| `c_duration.json` | C라인 공급 시간 추가 | 40.39 | 13.45 |
| `c_mean.json` | C라인 양수 평균 | 42.54 | 13.56 |
| `c_mode.json` | C라인 양수 최빈값 | 44.17 | 13.42 |
| `pressure_main_on.json` | 주압 양수 구간 압력 | 42.13 | 13.42 |
| `median_c_duration.json` | 회전속도 중앙값에 C라인 공급 시간 추가 | 32.01 | 11.48 |
| `median_pressure_main_on.json` | 회전속도 중앙값에 주압 양수 구간 압력 적용 | 36.27 | 11.44 |

회전속도 3개를 중앙값으로 바꾸자 두 모델 모두 대조군보다 MAE가 줄었다. C라인 공급 시간은 MLP에서 효과가 있었고 XGBoost에서는 차이가 작았다. 압력 기준별 결과도 모델마다 달랐다. 기본값은 첫 비교를 위한 선택이며 최종 조합은 별도 평가 자료로 검증한다. 기본 MLP에서 반복 상한에 도달한 경우가 있어 수렴이 확인되지 않았다.

### 입력값 추천 시 주의점

회차별 압력·유량·회전속도는 기록된 운전 수준이다. 실제 설정 가능한 항목과 범위, 허용 조합을 확인한 뒤에만 추천 후보로 삼는다. 사용량과 단계 등 고정 조건은 탐색 중 바꾸지 않는다. 공정 전 추천에는 종료 후에만 알 수 있는 물 공급 비율, C라인 공급 시간 추정값, 실제 방문 경로를 그대로 넣지 않는다. 사용량 6개와 회전속도 최빈값을 사용한 기존 모델에는 당시의 전처리 표를 사용한다. 변경된 표로 예측하려면 새로 학습해야 한다.
