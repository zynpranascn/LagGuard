from src.controller.canary import CanaryMetrics, decide, p95_limit, queries


def m(req=100, err=0, p95=40.0, stable=40.0):
    return CanaryMetrics(requests=req, errors=err, p95_ms=p95, stable_p95_ms=stable)


def test_sound_release_promoted_after_window():
    assert decide(m(), window_done=False)[0] == "continue"
    assert decide(m(), window_done=True)[0] == "promote"


def test_errors_trigger_rollback():
    assert decide(m(err=5), window_done=False)[0] == "rollback"     # 5 % > 1 %
    assert decide(m(err=1), window_done=True)[0] == "promote"       # 1 % is allowed


def test_latency_trigger_rollback():
    assert p95_limit(40.0) == 100.0                                 # PR2 floor
    assert p95_limit(90.0) == 135.0                                 # 1.5 x stable
    assert decide(m(p95=350.0), window_done=False)[0] == "rollback"
    assert decide(m(p95=95.0), window_done=True)[0] == "promote"


def test_no_decision_on_few_requests():
    assert decide(m(req=10, err=5), window_done=False)[0] == "continue"
    assert decide(m(req=10), window_done=True)[0] == "inconclusive"


def test_queries_select_canary_pods():
    q = queries(30)
    assert 'pod=~"lagguard-serve-canary-.*"' in q["requests"]
    assert 'status="error"' in q["errors"]
    assert "[30s]" in q["p95"] and "pod!~" in q["stable_p95"]
