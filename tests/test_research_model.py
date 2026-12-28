import numpy as np
import pandas as pd

from ml.research_features import FEATURES, build_panel, label_panel
from ml.research_model import infer
from ml.research_train import train_horizon
from pipelines.catalog import CATALOG
from pipelines.market import SyntheticPrices


def test_reproducibility_calibration_and_probability_sum():
    bars = SyntheticPrices().fetch(CATALOG["DEMO:ATLAS"], "2021-01-01", "2025-12-31")
    panel = build_panel("DEMO:ATLAS", bars.rename(columns={"date": "session_date"}))
    model, report, test = train_horizon([panel], 5, 0.018, "none")
    second, _, repeated = train_horizon([panel], 5, 0.018, "none")
    assert model == second
    pd.testing.assert_frame_equal(test, repeated)
    probabilities, contributions = infer(model, test[FEATURES])
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities >= 0).all()
    assert contributions.shape == (len(test), 3, len(FEATURES))
    assert report["periods"]["calibration"]["last_label"] < report["periods"]["test"]["start"]


def test_label_does_not_cross_split():
    bars = SyntheticPrices().fetch(CATALOG["DEMO:ATLAS"], "2025-01-01", "2025-07-01")
    bars.loc[bars.date.eq("2025-05-01"), "split"] = 2
    panel = label_panel(build_panel("DEMO:ATLAS", bars.rename(columns={"date": "session_date"})), 1, 0.01)
    assert pd.isna(panel.loc["2025-04-30", "label"])
