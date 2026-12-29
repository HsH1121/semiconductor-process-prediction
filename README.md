# OSAF 프로토타입

**OSAF (OpenSemi Agent Framework)** 는 반도체 공정 데이터로 계측값(두께, 식각 깊이 등)을 예측하는 프레임워크의 프로토타입입니다.

확인하려는 것은 하나입니다. **새 회사나 새 공정을 코어 코드 수정 없이 설정 파일(YAML) 추가만으로 붙일 수 있는가.**
공통 연산자로 표현할 수 없는 Feature는 plugin으로 추가합니다.

## 주요 기능

- **설정 주도 실행**: 데이터 경로, 타깃, 누수 컬럼, Feature 연산자, 모델을 회사별 YAML에 적습니다.
- **학습 전 검사**: 없는 컬럼, 타깃·누수 컬럼 사용, 타깃과 상관이 지나치게 높은 입력 등을 발견하면 학습하지 않습니다.
- **시간순·lot 단위 분할**: 무작위로 섞지 않고, 나중에 들어온 웨이퍼를 예측하는 상황을 평가합니다. 데이터에 학습·검증·평가 구분이 적혀 있으면 그대로 쓸 수 있습니다(`split.method: predefined`).
- **모델 후보 비교**: XGBoost와 MLP(PyTorch)를 기본 설정과 자동 튜닝(Optuna)으로 학습해, 반복 검증 점수가 가장 좋은 것을 씁니다.
- **사전·사후 보고서**: 계측 전 예측과, 실측이 나온 뒤의 오차를 보고합니다.
- **LLM 설정 제안**: LLM은 설정만 제안합니다. 코드를 만들거나 실행하지 않으며, 검사를 통과하고 사람이 승인해야 저장됩니다.

```
YAML 설정 → 데이터 읽기 → 검사 → Feature 연산자 → 후보 비교 → 학습(본 모델 + 기준선) → 평가 → 사전 예측 → 보고서
```

## 시작하기

Python 3.10 이상이 필요합니다. 명령은 저장소 루트에서 실행합니다.

```bash
pip install -r requirements.txt
python -m pytest -q                              # 실제 데이터 없이 합성 데이터로 실행

python scripts/download_company_a.py             # A사 공개 데이터 내려받기 (약 15 MB, MD5 확인)
python -m osaf validate configs/company_a.yaml   # 설정·데이터 검사
python -m osaf run configs/company_a.yaml        # 후보 비교, 학습, 평가, 사전 예측, 사전 보고서 (10분 남짓)
python -m osaf post-report runs/<run_id>         # 실측 대비 사후 보고서
python -m osaf operators                         # 사용할 수 있는 연산자·알고리즘 목록
```

저장소의 설정은 MLP도 후보로 비교하므로 PyTorch를 함께 설치합니다. NVIDIA GPU로 학습하려면 CUDA용 PyTorch를 먼저 설치합니다.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
uv pip install --torch-backend cu130 -r requirements-gpu-win.lock   # 또는 검증한 버전 그대로 (Windows, Python 3.12)
```

결과는 `runs/<run_id>/`에 저장됩니다.

| 파일 | 내용 |
|---|---|
| `pre_report.md` | 데이터 요약, Feature 설정, 후보 비교, 검증 성능(기준선 비교), 신규 웨이퍼 예측 |
| `predictions.csv` | 신규 웨이퍼 예측값 (`is_prediction=True`, 모델 버전, run ID 포함) |
| `post_report.md` | 실측과 예측 비교, 지점별 오차, 오차가 큰 웨이퍼 |
| `retrain_candidates.csv` | 재학습 후보. 실측값만 사용 |
| `metadata.json` | 설정, 데이터 MD5, 분할 정보, 검사 기록, 검증 지표 |
| `models.joblib` | 학습한 모델 |

실행 결과 예시는 `example_run/`에 있습니다(후보 비교를 넣기 전에 실행한 결과).

## 데이터

원본 데이터는 저장소에 포함하지 않습니다.

| 설정 | 데이터 | 준비 방법 |
|---|---|---|
| `configs/company_a.yaml` (`_rs`, `_rho`는 면저항·비저항) | 공개 PVD AlCu v2, [Zenodo 23442538](https://zenodo.org/records/23442538) (Mević et al., ECAI 2025, CC BY 4.0) | `python scripts/download_company_a.py` |
| `configs/company_b.yaml` | 직접 만든 **합성** PVD 데이터 | `python scripts/generate_company_b.py` |
| `configs/company_c.yaml` | 공개 BOSCH 플라즈마 식각, [Zenodo 17122442](https://zenodo.org/records/17122442) (CC BY 4.0) | 원본을 브라우저로 받아 `data/company_c/`에 두고 `python scripts/prepare_company_c.py` |
| `configs/company_d.yaml` | 공개 CMP 센서 기록, [PHM Society 2016 Data Challenge](https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf) | 원본 압축을 풀고 `python -m scripts.prepare_company_d <원본폴더>` ([설명](data_preparation/README.md)) |

A·C·D의 결과는 각각 공개 데이터 1건, B의 결과는 합성 데이터 기준입니다. 실제 양산 라인의 성능을 뜻하지 않습니다.
A사 데이터의 두께 단위는 원본에 적혀 있지 않습니다.

## 새 회사·공정 추가

1. `configs/`에 YAML을 만듭니다. 데이터 경로와 읽기 옵션, ID·시간 컬럼, 타깃, 누수 컬럼, 연산자, 모델을 적습니다.
2. 공통 연산자로 부족하면 별도 모듈에서 `@register_operator`로 등록하고 YAML의 `plugins`에 모듈 경로를 적습니다.
3. `python -m osaf validate <설정>`을 통과한 뒤 `python -m osaf run <설정>`을 실행합니다.

## 모델 설정

`model`에 알고리즘과 파라미터를 적습니다. 적지 않은 파라미터는 기본값을 씁니다.

```yaml
model:
  algorithm: mlp
  params: {hidden_size: 64, n_layers: 2, dropout: 0.1}
```

MLP는 입력과 타깃을 표준화하고, 학습 행의 뒤쪽 15%로 멈출 시점을 정한 뒤 전체 행으로 다시 학습합니다.
결측을 처리하지 못하므로 `impute` 연산자가 필요합니다. GPU가 있으면 GPU를 쓰고, `device: cpu`로 고정할 수 있습니다.

XGBoost와 MLP는 `tuning`을 적으면 파라미터를 자동으로 찾습니다(Optuna).

```yaml
model:
  algorithm: xgboost
  params: {n_estimators: 400, learning_rate: 0.05, max_depth: 6}   # 첫 시도
  tuning: {trials: 20, folds: 3, patience: 30}                     # 적지 않으면 이 값
```

학습 구간 안에서만 교차검증하며, 시간순·lot 분할이면 그 순서와 lot을 지켜 나눕니다. 트리 수와 epoch도 조기 종료로 함께 정합니다.
찾은 값은 사전 보고서에 나오고, `params`에 옮겨 적으면 튜닝 없이 같은 모델을 학습합니다.

### 후보 비교

`selection`을 적으면 `model`과 후보를 비교해 가장 좋은 것을 본 모델로 씁니다. 적지 않으면 `model`만 학습합니다.
저장소의 설정은 XGBoost와 MLP를 각각 기본 설정과 튜닝 설정으로 비교합니다.

```yaml
selection:
  folds: 5
  candidates:                                    # model은 항상 첫 번째 후보
    - {algorithm: xgboost, tuning: {trials: 20}}
    - {algorithm: mlp}
    - {algorithm: mlp, tuning: {trials: 20}}
```

1. 신규 구간을 뺀 데이터를 5번 나눠 모든 후보를 같은 행에서 검증합니다. 튜닝 후보는 나눌 때마다 학습 쪽 행만으로 다시 탐색합니다.
2. 타깃별 RMSE를 표준편차로 나눈 점수가 가장 낮은 후보를 고릅니다. 같으면 먼저 적은 후보입니다.
3. 고른 모델과 기준선을 학습·검증 구간 전체로 다시 학습해 신규 구간을 예측합니다.

신규 구간은 선택에 쓰지 않으므로 실제 성능은 사후 보고서에서 확인합니다.
A사 데이터(4,154행, 타깃 17개)는 10분 남짓, C사(75행, 89개)는 4분쯤 걸립니다(6코어 CPU, RTX 4070 SUPER). 후보나 `trials`를 줄이면 빨라집니다.

## LLM 설정 제안 (선택)

```bash
python -m osaf propose configs/company_a.yaml                 # 로그인한 Claude Code CLI 사용
python -m osaf propose configs/company_a.yaml --backend api   # Claude API 인증 사용
```

승인하면 `configs/company_a.llm-v1.yaml`처럼 새 파일로 저장하며, 원본 설정은 바뀌지 않습니다.

> **외부 전송 주의**: 이 기능과 웹의 설정 초안 기능은 Anthropic의 LLM에 정보를 보냅니다.
> CLI는 컬럼 이름, 학습 구간 요약 통계, 공정 설명을 보내고, 웹은 컬럼 이름, 컬럼 요약(타입·결측 비율·고유값 수), 공정 설명, 올린 데이터 설명 문서를 보냅니다.
> 원본 데이터 행은 보내지 않습니다. 회사 데이터를 쓰기 전에 전송해도 되는 정보인지 확인하세요.

## 화면

두 가지가 있으며 모두 선택 사항입니다.

**Streamlit** (로컬에서 결과 확인)

```bash
python -m streamlit run ui/app.py   # http://localhost:8501
```

**웹** (계정과 회사별 분리, React + FastAPI, Node 18 이상 필요)

```bash
cd web && npm install && npm run build && cd ..
python -m api.manage seed                                       # 초기 관리자 admin / admin 생성
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000     # http://127.0.0.1:8000
```

> **보안 주의**: 초기 계정 `admin / admin`은 누구나 아는 값입니다. 서버를 켜면 바로 로그인해 비밀번호를 바꾸세요.
> 웹은 프로토타입이며 HTTPS를 제공하지 않습니다. 외부에 공개된 서버에 그대로 올리지 마세요.
> 운영할 때는 `OSAF_JWT_SECRET`을 설정하고, HTTPS 프록시 뒤에서는 `OSAF_COOKIE_SECURE=1`을 지정합니다.

## 폴더 구조

```
configs/            회사별 설정
osaf/               공통 코어 (검사, Feature 연산자, 모델, 보고서, LLM 제안)
scripts/            데이터 내려받기·생성·전처리
data_preparation/   D사 센서 시계열을 학습용 표로 바꾸는 예제
ui/                 Streamlit 화면
api/, web/          웹 서버와 화면
tests/              pytest
```

## 현재 한계

- 모델 성능 목표를 아직 달성하지 못했습니다. 목표 수치도 확정 전입니다.
- C사의 새 lot에서는 모델이 단순 기준선(처리 순서)과 비슷한 수준입니다.
- 학습 범위를 벗어난 입력 경고는 오차가 큰 웨이퍼를 가려내지 못합니다.
- MLflow, 작업 큐 같은 운영 기능은 없습니다.
