import pandas as pd

from src.monitoring.unnecessary import count_run


def test_two_definitions():
    ev = pd.DataFrame({
        "event": ["retrain", "retrain", "retrain", "retrain", "adwin_pred"],
        "promoted": [True, True, False, False, None],
        "improved_next90": [True, False, True, False, None],
    })
    c = count_run(ev)
    assert c["retrains"] == 4
    assert c["U1_broad"] == 3          # everything except promoted-and-improved
    assert c["U2_need"] == 2           # candidate not better, gate decision ignored
    assert c["wasted_promotions"] == 1
    assert c["missed_gains"] == 1
    assert c["needed"] == 2


def test_reads_csv_strings():
    ev = pd.DataFrame({"event": ["retrain"], "promoted": ["False"], "improved_next90": ["True"]})
    c = count_run(ev)
    assert (c["U1_broad"], c["U2_need"], c["missed_gains"]) == (1, 0, 1)
