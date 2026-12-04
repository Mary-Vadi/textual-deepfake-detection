"""Standardised logistic models that the agents use to turn features into P(AI).

Fitting needs scikit-learn, but a fitted model is just a few arrays, so it is saved
as plain JSON and inference only needs numpy. No pickles to load from disk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def logit(p, eps: float = 1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


@dataclass
class LinearModel:
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    human_mean: np.ndarray  # raw feature means per class, used for evidence text
    ai_mean: np.ndarray
    ood_mean: float = 0.0  # typical mean |z| of training texts
    ood_std: float = 1.0

    def zscores(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.mean) / self.scale

    def decision(self, x: np.ndarray) -> np.ndarray:
        return self.zscores(x) @ self.coef + self.intercept

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision(x))

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-feature push on the logit; positive values push towards AI."""
        return self.zscores(x) * self.coef

    def shift_score(self, x: np.ndarray) -> float:
        """How unusual this input looks compared with the training texts.

        Measured in training standard deviations of the mean |z|. Values above ~2
        mean the agent is being asked about text unlike anything it was fitted on.
        """
        z = np.abs(self.zscores(x))
        return float((z.mean() - self.ood_mean) / max(self.ood_std, 1e-6))

    @classmethod
    def fit(
        cls, X: np.ndarray, y: np.ndarray, feature_names: list[str], C: float = 1.0, seed: int = 0
    ) -> LinearModel:
        from sklearn.linear_model import LogisticRegression

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale < 1e-9] = 1.0
        Z = (X - mean) / scale
        clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        clf.fit(Z, y)
        abs_z = np.abs(Z).mean(axis=1)
        return cls(
            feature_names=list(feature_names),
            mean=mean,
            scale=scale,
            coef=clf.coef_[0],
            intercept=float(clf.intercept_[0]),
            human_mean=X[y == 0].mean(axis=0),
            ai_mean=X[y == 1].mean(axis=0),
            ood_mean=float(abs_z.mean()),
            ood_std=float(abs_z.std() or 1.0),
        )

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept,
            "human_mean": self.human_mean.tolist(),
            "ai_mean": self.ai_mean.tolist(),
            "ood_mean": self.ood_mean,
            "ood_std": self.ood_std,
        }

    @classmethod
    def from_dict(cls, d: dict) -> LinearModel:
        arr = lambda k: np.asarray(d[k], dtype=float)  # noqa: E731
        return cls(
            feature_names=list(d["feature_names"]),
            mean=arr("mean"),
            scale=arr("scale"),
            coef=arr("coef"),
            intercept=float(d["intercept"]),
            human_mean=arr("human_mean"),
            ai_mean=arr("ai_mean"),
            ood_mean=float(d.get("ood_mean", 0.0)),
            ood_std=float(d.get("ood_std", 1.0)),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: str | Path) -> LinearModel:
        return cls.from_dict(json.loads(Path(path).read_text()))
