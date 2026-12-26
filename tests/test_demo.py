from neolink import demo
from neolink.core.files import read_json


def test_the_whole_run(tmp_path):
    s = demo.run(tmp_path, say=lambda *_: None)
    assert s["found"] >= s["hidden"] - 1
    assert s["wrong"] == 0
    assert s["images_right"]
    assert s["false_hit_budget_used"] < 0.05
    state = read_json(tmp_path / "runs" / "demo" / "run.json")
    assert all(x["status"] == "done" for x in state["steps"].values()) and len(state["steps"]) == 12
