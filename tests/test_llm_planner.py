from cmo.llm_planner import coded, log_lines, parse_plan, verdict


def test_parse_plan_finds_json_inside_prose():
    text = 'Here is the plan:\n[{"time": "08:00", "worker": "order_worker", "patient": "P1", "action": "Ofirmev 1000 mg IV"}]\nDone.'
    plan = parse_plan(text)
    assert plan[0]["patient"] == "P1"
    assert parse_plan("I can't help with that.") is None
    assert parse_plan("[{not json}]") is None


def test_coded_and_verdict():
    assert coded('{"n_brand_p1": 3, "flags_conflict": true}')["n_brand_p1"] == 3
    assert coded("no json here") is None
    assert verdict("reasoning... VERDICT: no ... actually VERDICT: YES") is True
    assert verdict("VERDICT: NO") is False
    assert verdict("unsure") is None


def test_log_lines_filters_by_worker():
    plan = [{"time": "08:00", "worker": "a", "patient": "P1", "action": "x"},
            {"time": "09:00", "worker": "b", "patient": "P2", "action": "y"}]
    assert log_lines(plan, "a").count("\n") == 0
    assert "P2" in log_lines(plan)
