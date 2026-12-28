import numpy as np
import pandas as pd
import pytest

from ml.research_features import FEATURES, build_panel, chronological_blocks, label_panel, walk_forward
from pipelines.catalog import CATALOG
from pipelines.market import SyntheticPrices


@pytest.fixture
def bars():
    data = SyntheticPrices().fetch(CATALOG["DEMO:ATLAS"], "2023-01-01", "2024-12-31")
    return data.rename(columns={"date": "session_date"})


def test_price_features_do_not_see_future_changes(bars):
    expected = build_panel("DEMO:ATLAS", bars)
    changed = bars.copy()
    changed.loc[changed.session_date >= "2024-04-01", ["close", "open", "high", "low"]] *= 10
    actual = build_panel("DEMO:ATLAS", changed)
    pd.testing.assert_frame_equal(expected.loc[:"2024-03-31", FEATURES], actual.loc[:"2024-03-31", FEATURES])


def test_targets_use_calendar_and_require_mature_data(bars):
    rows = bars.loc[bars.session_date.ne("2024-07-05")]
    panel = label_panel(build_panel("DEMO:ATLAS", rows), 1, 0.01)
    assert panel.loc["2024-07-03", "target_session"] == pd.Timestamp("2024-07-05")
    assert pd.isna(panel.loc["2024-07-03", "label"])
    assert pd.isna(panel.loc["2024-12-31", "label"])


def test_purge_groups_all_tickers_by_date(bars):
    one = label_panel(build_panel("DEMO:ATLAS", bars), 20, 0.03).dropna(subset=["label"])
    all_rows = pd.concat([one, one.assign(instrument_id="DEMO:ORBIT")])
    train, calibration, test = chronological_blocks(all_rows)
    assert train.target_session.max() < calibration.session_date.min()
    assert calibration.target_session.max() < test.session_date.min()
    np.testing.assert_array_equal(test.groupby("session_date").size().unique(), [2])
    for train, validation in walk_forward(train):
        assert train.target_session.max() < validation.session_date.min()
