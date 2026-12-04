from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from textsleuth.calibration import LinearModel
from textsleuth.text import profile as text_profile
from textsleuth.types import Finding


class NotFittedError(RuntimeError):
    pass


class Agent(ABC):
    """An analyst that looks at a text from one angle.

    Subclasses provide ``extract`` (text -> feature vector) and can override
    ``skip_reason`` and ``base_reliability``. Calibration, the domain-shift check and
    evidence text are shared here so that every agent reports in the same shape.
    """

    name: str = "agent"
    #: features with a human-readable description, used for evidence text
    descriptions: dict[str, str] = {}
    #: how many evidence lines to report
    top_k: int = 3

    def __init__(self, model: LinearModel | None = None):
        self.model = model

    @property
    @abstractmethod
    def feature_names(self) -> list[str]: ...

    @abstractmethod
    def extract(self, text: str) -> np.ndarray: ...

    def skip_reason(self, prof: dict[str, float]) -> str | None:
        return None

    def base_reliability(self, prof: dict[str, float]) -> float:
        return 1.0

    def analyse(self, text: str, prof: dict[str, float] | None = None) -> Finding:
        prof = prof or text_profile(text)
        reason = self.skip_reason(prof)
        if reason:
            return Finding(self.name, None, 0.0, skipped=reason)
        if self.model is None:
            raise NotFittedError(f"{self.name} agent has no fitted model; run training first")
        x = self.extract(text)
        return self.finding_from_features(x, prof)

    def finding_from_features(self, x: np.ndarray, prof: dict[str, float]) -> Finding:
        assert self.model is not None
        p = float(self.model.predict_proba(x))
        shift = self.model.shift_score(x)
        reliability = self.base_reliability(prof)
        evidence = self.describe(x)
        if shift > 2.0:
            # Far from the training data: keep the score, trust it less.
            reliability /= 1.0 + (shift - 2.0)
            evidence.append(
                f"This text looks unlike the {self.name} agent's training data "
                f"(shift score {shift:.1f}), so its weight was reduced."
            )
        return Finding(
            agent=self.name,
            probability=round(p, 4),
            reliability=round(float(np.clip(reliability, 0.0, 1.0)), 3),
            evidence=evidence,
            features=self.display_features(x) | {"shift_score": round(shift, 2)},
        )

    def display_features(self, x: np.ndarray) -> dict[str, float]:
        return {n: round(float(v), 4) for n, v in zip(self.feature_names, x)}

    def describe(self, x: np.ndarray) -> list[str]:
        """Turn the biggest per-feature contributions into sentences."""
        assert self.model is not None
        contrib = self.model.contributions(x)
        names = self.model.feature_names
        order = [i for i in np.argsort(-np.abs(contrib)) if names[i] in self.descriptions]
        lines = []
        for i in order[: self.top_k]:
            if abs(contrib[i]) < 0.15:
                break
            direction = "AI" if contrib[i] > 0 else "human"
            lines.append(
                f"{self.descriptions[names[i]]}: {_fmt(x[i])} "
                f"(human texts average {_fmt(self.model.human_mean[i])}, "
                f"AI texts {_fmt(self.model.ai_mean[i])}). Points towards {direction}."
            )
        return lines


def _fmt(v: float) -> str:
    v = float(v)
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"
