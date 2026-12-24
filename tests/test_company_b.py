"""B사 합성 데이터 생성기와 configs/company_b.yaml 검사."""
import importlib.util
from pathlib import Path

import pandas as pd

from osaf.config import load_config
from osaf.loader import load_measured
from osaf.validator import validate

ROOT = Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location("gen_b", ROOT / "scripts" / "generate_company_b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(tmp_path):
    _generator().main([str(tmp_path)])
    cfg = load_config(ROOT / "configs" / "company_b.yaml")
    return cfg, load_measured(cfg, tmp_path / "pvd_b.csv")


def test_generator_is_reproducible():
    gen = _generator()
    pd.testing.assert_frame_equal(gen.generate(300), gen.generate(300))


def test_company_b_config_passes_and_hides_leak(tmp_path):
    cfg, df = _load(tmp_path)
    res = validate(cfg, df)
    res.raise_if_failed()
    assert len(cfg.targets.resolve()) == 9
    assert not {"METRO_AVG", "QC_FLAG", "LOT_ID"} & set(res.input_columns)
    truth = _generator().TRUTH
    assert set(truth["relevant_columns"]) <= set(res.input_columns)


def test_undeclared_metro_avg_is_blocked(tmp_path):
    """누수 목록에 적지 않아도 상관 검사가 METRO_AVG(만)를 막는다."""
    cfg, df = _load(tmp_path)
    cfg.inputs.leakage_columns = ["QC_FLAG"]
    errors = [i for i in validate(cfg, df).issues if i.level == "error"]
    assert [i.code for i in errors] == ["suspected_leakage"]
    assert "METRO_AVG" in errors[0].message
