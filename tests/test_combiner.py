import numpy as np
import pytest

from textsleuth.calibration import LinearModel
from textsleuth.combiner import Combiner
from textsleuth.types import Finding


def test_fit_drops_negative_weights():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = np.clip(0.5 + (y - 0.5) * 0.6 + rng.normal(0, 0.1, 400), 0.01, 0.99)
    anti = 1 - good  # an agent that is reliably wrong should not get trusted in reverse
    P = np.column_stack([good, anti])
    R = np.ones_like(P)
    c = Combiner.fit(["good", "anti"], P, R, y)
    assert c.coef["good"] > 0
    assert c.coef["anti"] == 0


def test_combine_ignores_skipped_agents():
    c = Combiner(agents=["a", "b"], coef={"a": 1.0, "b": 1.0})
    p, w = c.combine([Finding("a", 0.9, 1.0), Finding("b", None, 0.0, skipped="short")])
    assert p == pytest.approx(0.9, abs=1e-3)
    assert w == {"a": 1.0}


def test_combine_with_nothing_returns_none():
    c = Combiner(agents=["a"], coef={"a": 1.0})
    assert c.combine([Finding("a", None, 0.0, skipped="x")]) == (None, {})


def test_reliability_scales_weight():
    c = Combiner(agents=["a", "b"], coef={"a": 1.0, "b": 1.0})
    _, w = c.combine([Finding("a", 0.9, 1.0), Finding("b", 0.2, 0.25)])
    assert w["a"] == pytest.approx(0.8)


def test_thresholds_respect_fpr_budget():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(1000), np.ones(1000)]
    p = np.r_[rng.beta(2, 5, 1000), rng.beta(5, 2, 1000)]
    c = Combiner(agents=[], coef={})
    c.set_thresholds(p, y, fpr=0.05, miss=0.05)
    assert (p[y == 0] >= c.t_ai).mean() == pytest.approx(0.05, abs=0.01)
    assert c.t_human <= c.t_ai


def test_linear_model_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    m = LinearModel.fit(X, y, ["a", "b", "c"])
    m.save(tmp_path / "m.json")
    m2 = LinearModel.load(tmp_path / "m.json")
    np.testing.assert_allclose(m.predict_proba(X), m2.predict_proba(X))
    assert m.shift_score(X[0]) < m.shift_score(X[0] + 50)
