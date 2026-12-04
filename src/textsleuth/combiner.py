"""How the meta-agent turns several agent opinions into one probability.

Each agent's probability is moved to the logit scale and multiplied by the agent's
reliability for this text, then a small logistic model (non-negative weights) adds
them up. A skipped agent contributes nothing. Because the weights are
non-negative, they can be read directly as "how much each agent counted".

Two thresholds come out of training, both chosen on held-out data:

* ``t_ai``: flag as AI only above this. Set so that about 5% of human validation
  texts would be flagged (the false-positive budget).
* ``t_human``: call it human only below this. Set so that about 5% of AI
  validation texts would slip through.

Anything in between is reported as uncertain instead of forcing a guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from textsleuth.calibration import logit, sigmoid
from textsleuth.types import Finding


@dataclass
class Combiner:
    agents: list[str]
    coef: dict[str, float]
    intercept: float = 0.0
    t_ai: float = 0.5
    t_human: float = 0.5
    meta: dict = field(default_factory=dict)

    def combine(self, findings: list[Finding]) -> tuple[float | None, dict[str, float]]:
        raw = {}
        z = self.intercept
        for f in findings:
            if not f.ran or f.agent not in self.coef:
                continue
            w = self.coef[f.agent] * f.reliability
            z += w * float(logit(f.probability))
            raw[f.agent] = w
        if not raw:
            return None, {}
        total = sum(raw.values())
        weights = {a: (w / total if total > 0 else 1 / len(raw)) for a, w in raw.items()}
        return float(sigmoid(z)), {a: round(w, 3) for a, w in weights.items()}

    @staticmethod
    def design(P: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Agent probabilities (NaN = skipped) and reliabilities -> model inputs."""
        Z = logit(np.nan_to_num(P, nan=0.5)) * R
        Z[np.isnan(P)] = 0.0
        return Z

    @classmethod
    def fit(cls, agents: list[str], P: np.ndarray, R: np.ndarray, y: np.ndarray) -> Combiner:
        from sklearn.linear_model import LogisticRegression

        Z = cls.design(P, R)
        keep = list(range(len(agents)))
        # Refit without any agent that gets a negative weight; a negative weight
        # would mean "trust the opposite of this agent", which is overfitting here.
        while True:
            clf = LogisticRegression(C=10.0, max_iter=2000).fit(Z[:, keep], y)
            neg = [k for k, c in zip(keep, clf.coef_[0]) if c < 0]
            if not neg or len(keep) == 1:
                break
            keep = [k for k in keep if k not in neg]
        coef = dict.fromkeys(agents, 0.0)
        for k, c in zip(keep, clf.coef_[0]):
            coef[agents[k]] = float(max(c, 0.0))
        return cls(agents=agents, coef=coef, intercept=float(clf.intercept_[0]))

    def predict(self, P: np.ndarray, R: np.ndarray) -> np.ndarray:
        w = np.array([self.coef[a] for a in self.agents])
        return sigmoid(self.design(P, R) @ w + self.intercept)

    def set_thresholds(
        self, p: np.ndarray, y: np.ndarray, fpr: float = 0.05, miss: float = 0.05
    ) -> None:
        p, y = np.asarray(p), np.asarray(y)
        t_ai = float(np.quantile(p[y == 0], 1 - fpr))
        t_human = float(np.quantile(p[y == 1], miss))
        if t_human >= t_ai:  # classes separate well enough that no grey zone is needed
            t_ai = t_human = (t_ai + t_human) / 2
        self.t_ai, self.t_human = round(t_ai, 4), round(t_human, 4)
        self.meta |= {"target_fpr": fpr, "target_miss": miss}

    def to_dict(self) -> dict:
        return {
            "agents": self.agents,
            "coef": self.coef,
            "intercept": self.intercept,
            "t_ai": self.t_ai,
            "t_human": self.t_human,
            "meta": self.meta,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Combiner:
        return cls(**json.loads(Path(path).read_text()))
