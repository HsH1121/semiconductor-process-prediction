# D사 CMP 기존 실험 기록 · 평균 재료 제거율 예측

D사는 예제 식별자다. [PHM Society 2016 CMP Data Challenge](https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf)의 공개 센서 기록을 사용한다. 한 예측은 웨이퍼 한 장의 A 또는 B 단계에 해당한다. 공정 단계가 끝난 뒤의 센서 이력으로 별도 계측값 `AVG_REMOVAL_RATE`를 추정한다. 공개 센서 값은 비공개 배율로 조정되어 있다. 결과를 장비 레시피나 물리 단위로 해석하지 않는다.

## 회사에서 미리 대표값을 계산하는 경우

[D사 CMP 대표값 추출](representative_values.md)은 회사 측에서 실행하는 독립 예제다. 사용량 첫 관측 4개, 안정 구간 압력, 가동 중 유량과 회전속도 중앙값 등을 `data/company_d/representatives/`에 저장한다. 회전속도 최빈값, C라인 공급 시간, 주압 양수 구간에 대한 비교는 그 문서를 따른다. 아래의 명령과 성능 수치는 기존 집계 방식으로 실행한 실험에 해당한다.

## 기존 집계 실험 실행

[가상환경 설치 안내](../../../docs/process_prediction.md)를 따른다. 저장소 루트에서 다음을 실행한다. 원본 폴더에는 `2016 PHM DATA CHALLENGE CMP DATA SET`, `2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET`을 압축 해제해 둔다. `PHM16TestValidationAnswers`가 있으면 test와 validation 정답을 각각 대조한다. 원본은 읽기 전용으로 사용하며 `data/company_d/` 아래에 집계본과 `audit.json`을 만든다.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.prepare_company_d "D:\Education\Hanwha\Capstone"
& $py -m osaf process-prediction validate configs/company_d_cmp.json
& $py -m osaf process-prediction train configs/company_d_cmp.json
$run = "runs/process_prediction/<실행ID>"
& $py -m osaf process-prediction predict $run
```

[로컬 화면](http://127.0.0.1:8501/?mode=process_prediction&dataset=company_d_cmp)에서 `company_d_cmp.json`을 선택해도 된다. 기본 `predict.csv`는 최종 평가용 입력 424건을 같은 순서로 다시 예측하기 위한 파일이다. 새 센서 이력은 한 단계 전체를 포함한 동일 형식 CSV 파일만 한 폴더에 넣고 다음처럼 변환한다. 한 웨이퍼·단계가 여러 파일에 걸쳐 있을 수 있으므로 일부만 넣지 않는다.

```powershell
& $py -m scripts.prepare_company_d "D:\path\to\new_traces" --predict-only
& $py -m osaf process-prediction predict $run data/company_d/new_inputs.csv
```

예측 파일 행 순서는 입력 CSV와 같다. `WAFER_ID`는 매칭에만 쓴다. 예측에는 원본 시계열 대신 집계 CSV를 입력한다.

## 전처리와 분할

| 원본 | 용도 | 센서 행 | 웨이퍼·단계 | 헤더만 있는 파일 |
|---|---|---:|---:|---:|
| training | 학습 | 672,744 | 1,981 | 1 |
| test | 모델 비교 | 156,262 | 424 | 30 |
| validation | 최종 평가 | 144,148 | 424 | 27 |

- 원 대회에서 test는 중간 비교, validation은 최종 평가용이다. 각 폴더의 185개 파일을 먼저 합친다. `predefined`로 분할을 유지한다. 공정 순서에 따른 미래 예측이나 웨이퍼 단위 완전 격리 실험과는 차이가 있다.
- `osaf/process_prediction/timeseries.py`에서 중복 2,351행을 제거하고 웨이퍼·단계·챔버·시각이 같은 추가 관측 554행을 센서별 중앙값으로 통합했다. 0도 관측값으로 유지한다.
- 19종 신호의 평균·표본 표준편차·최댓값, 첫 기록과 마지막 기록 간격의 log1p, 6개 챔버별 관측 비율을 사용한다. 수치 64열과 단계 A/B의 원-핫 2열을 합친다. ID, 절대 시각, 분할 열과 정답은 입력에 포함하지 않는다. 정답은 `WAFER_ID + STAGE`로 1:1 결합한다.
- 학습 정답 중 4건이 4,129~4,326이고 나머지 최댓값은 162.64다. `compare_train_below=1000`은 이 간격에 둔 실험 기준이다. 오류라고 확정할 근거는 없다. 원본과 전체 비교군은 보존한다. 두 후보군의 검증·최종 평가 행은 제외하지 않는다.

## 첫 GPU 비교

RTX 4070 SUPER에서 4개 후보 모두 CUDA로 학습했다. MLP는 64×64 Tanh, float32, LBFGS 최대 100회, XGBoost는 hist 기본 설정이다. 공통 시드는 42다. 모델별 전처리와 출력 표준화는 각 후보의 학습 구간에 맞춘다. 선정에는 전체 학습 표준편차를 공통 분모로 사용한다. 단일 출력이므로 아래 원단위 검증 RMSE 순위와 같다.

| 검증 모델 | 학습 건수 | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| 전체 학습 평균 | 1,981 | 27.149 | 30.814 | −0.0865 |
| MLP | 1,981 | 38.483 | 131.387 | −18.7544 |
| XGBoost | 1,981 | 4.034 | 19.805 | 0.5511 |
| MLP · 4건 보류 | 1,977 | 3.741 | 5.062 | 0.9707 |
| XGBoost · 4건 보류 | 1,977 | 2.596 | 3.398 | 0.9868 |

두 MLP 모두 최적화 상한에 도달해 수렴은 미확인이다. 선택 후 XGBoost만 2,401건으로 재학습했다. 선택된 후보의 학습 상한은 재학습에도 적용했다. 최종 평가 424건의 MAE는 2.369, RMSE는 3.161, R²는 0.9879다.

| 최종 평가 부분집합 | 건수 | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| 학습·검증에서 본 웨이퍼의 다른 단계 | 149 | 2.368 | 3.179 | 0.8695 |
| 학습·검증에 없던 웨이퍼 | 275 | 2.369 | 3.151 | 0.9908 |
| A 단계 | 252 | 2.251 | 3.039 | 0.9926 |
| B 단계 | 172 | 2.542 | 3.332 | 0.8769 |

두 분류 기준은 서로 겹친다. 이 수치는 첫 실행 기록이며 과거의 학습 데이터 내부 교차검증 결과와 직접 비교하지 않는다. 이미 살펴본 최종 세트로 설정을 추가 조정하면 별도의 평가 자료가 필요하다. 실제 양산 라인, 극단적 제거율 구간, 사전 조건 추천은 이 실험으로 검증되지 않았다.
