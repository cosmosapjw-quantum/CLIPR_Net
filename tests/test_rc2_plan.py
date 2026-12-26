import json
import pytest
from tools.check_rc2_plan import PLAN, validate


def test_live_graph():
    out = validate(json.loads(PLAN.read_text()))
    assert out["total"] == 22 and out["publication"] == "held_before_tag"
    assert out["reviewed"] + len(out["remaining"]) == 13


@pytest.mark.parametrize("defect", ["missing", "duplicate", "orphan", "cycle", "claim",
                                    "ghost", "skip", "delete", "release"])
def test_plan_rejects_invalid_progress(defect):
    p = json.loads(PLAN.read_text())
    nodes = {n["id"]: n for n in p["nodes"]}
    if defect == "missing":
        p["nodes"].pop()
    elif defect == "duplicate":
        p["nodes"].append(nodes["L1"])
    elif defect == "orphan":
        nodes["R5"]["depends"] = ["J2"]
    elif defect == "cycle":
        nodes["R3"]["depends"].append("R5")
    elif defect == "claim":
        nodes["R3"]["status"] = "passed"
    elif defect == "ghost":
        nodes["L1"].update(status="reviewed", evidence="production/rc2/validation/L1/missing.lock")
    elif defect == "skip":
        nodes["P1"]["depends"] = ["L1"]
    elif defect == "delete":
        nodes["F1"]["evidence"] = "no-evidence"
    else:
        p["publication"] = "released"
    with pytest.raises(ValueError):
        validate(p)
