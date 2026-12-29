"""Algorithm Registry. 모든 알고리즘은 다중 출력(지점 N개) 회귀를 지원해야 한다."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from .mlp import MLPRegressor


@dataclass(frozen=True)
class Algorithm:
    name: str
    factory: Callable[[dict[str, Any]], Any]
    supports_nan: bool
    description: str = ""

    def build(self, params: dict[str, Any] | None = None):
        return self.factory(dict(params or {}))


_ALGOS: dict[str, Algorithm] = {}


def register_algorithm(algo: Algorithm) -> Algorithm:
    _ALGOS[algo.name] = algo
    return algo


def get_algorithm(name: str) -> Algorithm:
    if name not in _ALGOS:
        raise KeyError(f"등록되지 않은 알고리즘: {name} (등록됨: {sorted(_ALGOS)})")
    return _ALGOS[name]


def list_algorithms() -> dict[str, str]:
    return {n: a.description for n, a in sorted(_ALGOS.items())}


def _xgb(params):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor  # 선택 의존성: 쓸 때만 import

    defaults = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                    colsample_bytree=0.6, tree_method="hist", n_jobs=-1, random_state=42)
    defaults.update(params)
    # 타깃을 표준화해 학습하고 예측은 원래 단위로 되돌린다. 값이 아주 작은 타깃(예: 0.003 수준)은
    # XGBoost 의 분기 이득 최소값에 걸려 거의 학습되지 않는다.
    return TransformedTargetRegressor(regressor=XGBRegressor(**defaults), transformer=StandardScaler())


class _RandomForest(RandomForestRegressor):
    def fit(self, X, y):  # 타깃이 하나일 때 2차원으로 넘기면 sklearn이 매번 경고한다
        return super().fit(X, y[:, 0] if y.shape[1] == 1 else y)


def _rf(params):
    defaults = dict(n_estimators=300, min_samples_leaf=2, max_features=0.33, n_jobs=-1, random_state=42)
    defaults.update(params)
    return _RandomForest(**defaults)


register_algorithm(Algorithm("mean", lambda p: DummyRegressor(strategy="mean"), True,
                             "학습 구간 지점별 평균을 그대로 예측 (기준선)"))
register_algorithm(Algorithm("linear", lambda p: Ridge(**{"alpha": 1.0, **p}), False,
                             "Ridge 선형회귀 (기준선, standardize 연산자와 함께 사용)"))
register_algorithm(Algorithm("random_forest", _rf, True, "sklearn RandomForest 다중 출력 회귀"))
register_algorithm(Algorithm("xgboost", _xgb, True, "XGBoost 다중 출력 회귀 (hist)"))
register_algorithm(Algorithm("mlp", lambda p: MLPRegressor(**p), False,
                             "PyTorch MLP 다중 출력 회귀 (표준화·조기 종료 포함, impute 연산자와 함께 사용)"))
