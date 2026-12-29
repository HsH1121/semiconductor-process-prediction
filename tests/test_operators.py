import numpy as np
import pandas as pd
import pytest

from osaf.config import OperatorSpec
from osaf.features import FeaturePipeline, Operator, get_operator, list_operators, register_operator


def test_impute_uses_train_statistics_only():
    tr = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan]})
    te = pd.DataFrame({"a": [np.nan, 100.0]})
    op = get_operator("impute")().fit(tr)
    assert op.transform(te)["a"].tolist() == [2.0, 100.0]


def test_one_hot_unseen_level_is_all_zero():
    op = get_operator("one_hot")(columns=["c"]).fit(pd.DataFrame({"c": ["x", "y"]}))
    out = op.transform(pd.DataFrame({"c": ["z"]}))
    assert list(out.columns) == ["c==x", "c==y"] and out.values.sum() == 0


def test_one_hot_skips_a_category_dropped_as_constant():
    pipe = FeaturePipeline([OperatorSpec(name="drop_constant"), OperatorSpec(name="one_hot", params={"columns": ["c"]})])
    assert list(pipe.fit_transform(pd.DataFrame({"a": [1, 2], "c": ["x", "x"]}))) == ["a"]
    assert list(pipe.transform(pd.DataFrame({"a": [3], "c": ["y"]}))) == ["a"]


def test_pipeline_keeps_train_columns():
    tr = pd.DataFrame({"a": [1.0, np.nan, np.nan, np.nan], "b": [1.0, 2.0, 3.0, 4.0], "k": [5, 5, 5, 5]})
    te = pd.DataFrame({"a": [1.0], "b": [9.0], "k": [7]})
    pipe = FeaturePipeline([OperatorSpec(name="drop_high_missing", params={"threshold": 0.5}),
                            OperatorSpec(name="drop_constant")])
    assert list(pipe.fit_transform(tr).columns) == ["b"]
    assert list(pipe.transform(te).columns) == ["b"]


def test_non_numeric_left_raises():
    pipe = FeaturePipeline([OperatorSpec(name="impute")])
    with pytest.raises(TypeError):
        pipe.fit_transform(pd.DataFrame({"a": [1.0, 2.0], "s": ["x", "y"]}))


def test_ratio_and_group_stats():
    X = pd.DataFrame({"f1": [2.0, 4.0], "f2": [1.0, 0.0], "g_a": [1.0, 3.0], "g_b": [3.0, 5.0]})
    r = get_operator("ratio")(numerator="f1", denominator="f2", output="r").transform(X)
    assert r["r"].iloc[0] == 2.0 and np.isnan(r["r"].iloc[1])
    g = get_operator("group_row_stats")(pattern="g_.*", stats=["mean"], prefix="g").fit_transform(X)
    assert g["g__mean"].tolist() == [2.0, 4.0]


def test_standardize_clip():
    tr = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0]})
    op = get_operator("standardize")(clip=2.0).fit(tr)
    assert op.transform(pd.DataFrame({"a": [1000.0]}))["a"].iloc[0] == 2.0


def test_plugin_registration_and_duplicates():
    @register_operator
    class Double(Operator):
        name = "test_double"
        description = "테스트용"

        def transform(self, X):
            return X * 2

    assert "test_double" in list_operators()

    class Clash(Operator):
        name = "impute"

    with pytest.raises(ValueError):
        register_operator(Clash)


@pytest.mark.filterwarnings("error")
def test_random_forest_accepts_a_single_target():
    from osaf.models.registry import get_algorithm

    X = pd.DataFrame({"x": np.arange(20.0)})
    model = get_algorithm("random_forest").build({"n_estimators": 5, "n_jobs": 1}).fit(X, X.to_numpy())
    assert model.predict(X).shape == (20,)


def test_xgboost_learns_tiny_scale_targets():
    """면저항처럼 값이 아주 작은 타깃도 같은 XGBoost 로 학습된다."""
    import numpy as np
    from osaf.models.registry import get_algorithm

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    Y = 0.003 + 1e-4 * np.column_stack([X[:, 0], X[:, 1]])
    model = get_algorithm("xgboost").build({"n_estimators": 100})
    model.fit(X[:300], Y[:300])
    err = model.predict(X[300:]) - Y[300:]
    assert np.sqrt((err ** 2).mean()) < 0.5 * Y.std()
