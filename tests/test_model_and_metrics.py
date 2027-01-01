import numpy as np
import pandas as pd

from triage.evaluate import bursts, ece, flag, score
from triage.features import FEATURES
from triage.models import Logistic, fit_lgbm
from triage.monitor import psi
from triage.train import train_rows


def test_flag_respects_budget_even_with_ties():
    assert flag(np.zeros(1000)).sum() == 100
    top = flag(np.r_[np.zeros(90), np.ones(10)])
    assert top[90:].all() and not top[:90].any()


def test_burst_is_one_row(features):
    twice = pd.concat([features, features.assign(jid=features.jid + 10_000)])
    assert len(bursts(twice)) == len(bursts(features))


def test_training_rows_had_finished(features):
    shifted = features.assign(
        end_ts=features.end_ts + 1_590_969_600 - 1_590_000_000 - 2 * 86400
    )  # move the trace so it straddles 1 June 2020
    rows = train_rows(shifted, "2020-06")
    assert 0 < len(rows) < len(shifted)
    assert rows.end_ts.max() < 1_590_969_600


def test_ece_and_psi_are_zero_when_nothing_differs():
    y = np.tile([0, 1], 500)
    assert ece(y, np.full(1000, 0.5)) < 1e-9
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == 0
    assert psi(x, x + 2) > 0.25


def test_models_fit_and_give_probabilities(features):
    for p in (
        fit_lgbm(features, rounds=5, threads=1).predict(features[FEATURES]),
        Logistic().fit(features).predict(features),
    ):
        assert ((p >= 0) & (p <= 1)).all()
        assert 0 < score(features, p)["pr_auc"] <= 1
