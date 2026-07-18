import pandas as pd

from crowdwisdom_quant.features import _no_event_features


def test_no_event_features_are_populated():
    frame = pd.DataFrame({"trade_time": pd.to_datetime(["2025-01-01"], utc=True), "pnl": [1.0]})
    result = _no_event_features(frame)
    assert result.loc[0, "event_type"] == "no_event"
    assert result.loc[0, "minutes_since_event"] == -1.0
