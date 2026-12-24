"""별칭 매핑: LLM에는 원래 이름이 안 나가고, 응답은 원래 이름으로 돌아온다."""
import json

import pytest

from osaf.llm import proposer as P
from osaf.llm.workflow import propose_features

from .conftest import write_cfg

SENSORS = [f"S{i}" for i in range(8)]
ALIASES = {**{s: f"SENSOR_{i}" for i, s in enumerate(SENSORS)}, "tool": "UNIT"}


class Capture:
    def __init__(self, make_ops):
        self.make_ops = make_ops

    def propose(self, profile, process_description, operator_catalog, columns):
        self.sent = json.dumps([profile, process_description, columns], ensure_ascii=False)
        self.profile, names = profile, list(columns)
        ops = [{"name": n, "params_json": json.dumps(p), "reason": f"{names[0]} 관련"}
               for n, p in self.make_ops(names)]
        return P.parse_response({"operators": ops}, "fake", "fake")


def _ops(names):
    num, tool = names[:-1], names[-1]
    return [("impute", {}), ("one_hot", {"columns": [tool]}),
            ("ratio", {"numerator": num[0], "denominator": num[2]}),
            ("group_row_stats", {"pattern": f"({num[0]}|{num[2]})"})]


@pytest.mark.parametrize("mode", ["alias", "full"])
def test_names_hidden_and_restored(tmp_path, toy, mode):
    d = toy[2]
    d["llm"] = {"anonymize": mode, "aliases": ALIASES, "hide_target_stats": True}
    fake = Capture(_ops)
    r = propose_features(write_cfg(tmp_path, d), fake)
    assert r.ok, r.errors
    for name in SENSORS + ["tool", "METRO_AVG"]:
        assert f'"{name}"' not in fake.sent
    assert "target_summary" not in fake.profile and "time_range" not in fake.profile
    specs = {a.spec.name: a.spec.params for a in r.proposal.operators}
    assert specs["one_hot"] == {"columns": ["tool"]}
    assert specs["ratio"] == {"numerator": "S0", "denominator": "S2"}
    assert specs["group_row_stats"] == {"pattern": "(?:S0|S2)"}
    assert r.proposal.operators[0].reason == "S0 관련"


def test_missing_alias_stops_before_llm_call(tmp_path, toy):
    d = toy[2]
    d["llm"] = {"anonymize": "alias", "aliases": {"S0": "A"}}
    fake = Capture(_ops)
    with pytest.raises(P.ProposerError, match="별칭이 없는"):
        propose_features(write_cfg(tmp_path, d), fake)
    assert not hasattr(fake, "sent")
