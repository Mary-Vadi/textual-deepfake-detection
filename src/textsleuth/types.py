from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Finding:
    """What one analyst agent reports about a text.

    ``probability`` is the agent's calibrated P(AI-generated). It is None when the
    agent was skipped, in which case ``skipped`` says why.
    ``reliability`` (0 to 1) is the agent's own estimate of how much its answer can
    be trusted for this particular text: short texts, unusual inputs and texts far
    from the training data all lower it.
    """

    agent: str
    probability: float | None
    reliability: float
    evidence: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)
    skipped: str | None = None

    @property
    def ran(self) -> bool:
        return self.probability is not None


@dataclass
class Segment:
    """A run of sentences scored on its own during mixed-authorship checks."""

    start: int  # character offsets into the original text
    end: int
    probability: float
    text: str


@dataclass
class Report:
    verdict: str  # "ai", "human" or "uncertain"
    probability: float | None
    findings: list[Finding]
    weights: dict[str, float]
    disagreement: float
    explanation: str
    trace: list[str]
    segments: list[Segment] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    profile: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
