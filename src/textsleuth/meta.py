"""The meta-agent: plans the analysis, weighs the analysts and decides.

Steps for each text:

1. Profile it (length, sentences, script) and stop early if it is too short.
2. Plan which analysts to run; each one can decline with a reason.
3. Collect their findings and combine them, weighting by learned trust and by
   each analyst's reliability for this text.
4. If the analysts disagree, or the combined score lands in or near the grey
   zone, escalate: score overlapping windows of sentences on their own to see whether
   only part of the text was generated.
5. Decide (ai / human / mixed / uncertain) and explain why.

Every step is written to ``Report.trace`` so a reader can follow the reasoning.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from textsleuth.agents import (
    Agent,
    HFCausalLM,
    SemanticAgent,
    SentenceTransformerEmbedder,
    StatisticalAgent,
    StylometricAgent,
)
from textsleuth.calibration import LinearModel, logit
from textsleuth.combiner import Combiner
from textsleuth.text import profile as text_profile
from textsleuth.text import split_sentences
from textsleuth.types import Finding, Report, Segment

MIN_WORDS = 25
VERDICT_TEXT = {
    "ai": "likely AI-generated",
    "human": "likely human-written",
    "mixed": "probably mixed: part human, part AI",
    "uncertain": "uncertain",
}


class MetaAgent:
    def __init__(
        self,
        agents: list[Agent],
        combiner: Combiner,
        narrator=None,
        window: int = 4,
        disagreement_trigger: float = 0.25,
    ):
        self.agents = agents
        self.combiner = combiner
        self.narrator = narrator
        self.window = window
        self.disagreement_trigger = disagreement_trigger

    # ------------------------------------------------------------------ public

    def analyse(self, text: str, scan_segments: bool = True) -> Report:
        trace: list[str] = []
        prof = text_profile(text)
        trace.append(
            f"Profiled the text: {prof['words']:.0f} words, {prof['sentences']:.0f} sentences, "
            f"{prof['paragraphs']:.0f} paragraphs."
        )
        if prof["words"] < MIN_WORDS:
            trace.append(f"Stopped: under {MIN_WORDS} words is too short for any analyst.")
            return self._report(
                "uncertain",
                None,
                [],
                {},
                0.0,
                [],
                trace,
                prof,
                note="The text is too short to analyse reliably.",
            )

        findings: list[Finding] = []
        planned: list[Agent] = []
        for agent in self.agents:
            reason = agent.skip_reason(prof)
            if reason:
                findings.append(Finding(agent.name, None, 0.0, skipped=reason))
                trace.append(f"Skipped the {agent.name} agent: {reason}.")
            else:
                planned.append(agent)
        trace.append("Plan: run " + ", ".join(a.name for a in planned) + ".")

        for agent in planned:
            f = agent.analyse(text, prof)
            findings.append(f)
            trace.append(
                f"{agent.name} agent: P(AI) = {f.probability:.2f}, reliability {f.reliability:.2f}."
            )

        p, weights = self.combiner.combine(findings)
        if p is None:
            trace.append("No analyst could give an answer.")
            return self._report("uncertain", None, findings, {}, 0.0, [], trace, prof)
        disagreement = self._disagreement(findings, weights)
        trace.append(
            f"Combined score P(AI) = {p:.2f} (thresholds: human below {self.combiner.t_human:.2f}, "
            f"AI above {self.combiner.t_ai:.2f}); disagreement {disagreement:.2f}."
        )

        verdict = self._verdict(p)
        segments: list[Segment] = []
        reasons = []
        if verdict == "uncertain":
            reasons.append("the score is in the grey zone")
        elif self._close_call(p):
            reasons.append("the score is close to a threshold")
        if disagreement >= self.disagreement_trigger:
            reasons.append("the analysts disagree")
        if scan_segments and reasons and prof["sentences"] >= 2 * self.window:
            why = " and ".join(reasons)
            trace.append(f"Escalating because {why}: scoring {self.window}-sentence windows.")
            segments = self.scan(text, planned)
            if segments:
                hi = [s for s in segments if s.probability >= self.combiner.t_ai]
                lo = [s for s in segments if s.probability <= self.combiner.t_human]
                trace.append(
                    f"Scanned {len(segments)} windows: {len(hi)} look AI-written, "
                    f"{len(lo)} look human-written."
                )
                if hi and lo:
                    verdict = "mixed"
                    trace.append("Both kinds of window are present, so the verdict is mixed.")
        trace.append(f"Verdict: {VERDICT_TEXT[verdict]}.")
        return self._report(verdict, p, findings, weights, disagreement, segments, trace, prof)

    def scan(self, text: str, agents: list[Agent] | None = None) -> list[Segment]:
        """Score overlapping windows of sentences independently."""
        agents = agents or self.agents
        sents = split_sentences(text)
        step = max(1, self.window // 2)
        out = []
        for i in range(0, max(len(sents) - self.window + 1, 1), step):
            chunk = sents[i : i + self.window]
            start, end = chunk[0].start, chunk[-1].end
            span = text[start:end]
            prof = text_profile(span)
            fs = [a.analyse(span, prof) for a in agents if not a.skip_reason(prof)]
            p, _ = self.combiner.combine(fs)
            if p is not None:
                out.append(Segment(start, end, round(p, 4), span))
        return out

    # ---------------------------------------------------------------- internals

    def _close_call(self, p: float, margin: float = 1.0) -> bool:
        """Within ``margin`` logits of either threshold. Half-human, half-AI texts
        tend to land here, so it is worth a closer look even outside the grey zone."""
        z = float(logit(p))
        return any(
            abs(z - float(logit(t))) < margin for t in (self.combiner.t_ai, self.combiner.t_human)
        )

    def _verdict(self, p: float) -> str:
        if p >= self.combiner.t_ai:
            return "ai"
        if p <= self.combiner.t_human:
            return "human"
        return "uncertain"

    @staticmethod
    def _disagreement(findings: list[Finding], weights: dict[str, float]) -> float:
        ps = np.array([f.probability for f in findings if f.agent in weights])
        ws = np.array([weights[f.agent] for f in findings if f.agent in weights])
        if len(ps) < 2 or ws.sum() == 0:
            return 0.0
        mean = np.average(ps, weights=ws)
        return round(float(np.sqrt(np.average((ps - mean) ** 2, weights=ws))), 3)

    def _report(
        self,
        verdict,
        p,
        findings,
        weights,
        disagreement,
        segments,
        trace,
        prof,
        note: str | None = None,
    ) -> Report:
        report = Report(
            verdict=verdict,
            probability=None if p is None else round(p, 4),
            findings=findings,
            weights=weights,
            disagreement=disagreement,
            explanation="",
            trace=trace,
            segments=segments,
            thresholds={"t_ai": self.combiner.t_ai, "t_human": self.combiner.t_human},
            profile=prof,
        )
        report.explanation = note or explain(report)
        if self.narrator is not None and note is None:
            try:
                report.explanation = self.narrator.narrate(report)
                report.trace.append("Explanation written by the narrator LLM.")
            except Exception as exc:  # the template explanation is a fine fallback
                report.trace.append(f"Narrator failed ({type(exc).__name__}); used the template.")
        return report

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(
        cls,
        models_dir: str | Path,
        lm=None,
        embedder=None,
        narrator=None,
        device: str | None = None,
    ) -> MetaAgent:
        """Build the detector from a folder written by ``textsleuth train``."""
        models_dir = Path(models_dir)
        manifest = json.loads((models_dir / "manifest.json").read_text())
        agents: list[Agent] = []
        for name in manifest["agents"]:
            model = LinearModel.load(models_dir / f"{name}.json")
            if name == "stylometric":
                agents.append(StylometricAgent(model))
            elif name == "statistical":
                lm = lm or HFCausalLM(
                    manifest["lm"], device=device, max_tokens=manifest.get("max_tokens", 512)
                )
                agents.append(StatisticalAgent(model, lm=lm))
            elif name == "semantic":
                embedder = embedder or SentenceTransformerEmbedder(manifest["embedder"], device)
                agents.append(SemanticAgent(model, embedder=embedder))
            else:
                raise ValueError(f"unknown agent in manifest: {name}")
        combiner = Combiner.load(models_dir / "combiner.json")
        return cls(agents, combiner, narrator=narrator, window=manifest.get("window", 4))


def explain(report: Report) -> str:
    """Plain-language summary built from the findings. No LLM needed."""
    if report.probability is None:
        return "None of the analysts could score this text."
    ran = [f for f in report.findings if f.ran]
    lead = f"Verdict: {VERDICT_TEXT[report.verdict]} (combined P(AI) = {report.probability:.2f})."
    parts = [lead]

    top = max(ran, key=lambda f: report.weights.get(f.agent, 0.0))
    agree_ai = [f.agent for f in ran if f.probability >= 0.5]
    agree_h = [f.agent for f in ran if f.probability < 0.5]
    if agree_ai and agree_h:
        parts.append(
            f"The analysts disagree: {_join(agree_ai)} {_lean(agree_ai)} AI, "
            f"{_join(agree_h)} {_lean(agree_h)} human."
        )
    elif len(ran) > 1:
        side = "AI" if agree_ai else "human"
        parts.append(f"All {len(ran)} analysts lean {side}.")
    parts.append(
        f"The {top.agent} agent counted most ({report.weights.get(top.agent, 0):.0%} of the weight)."
    )
    if top.evidence:
        parts.append("Its strongest signal: " + top.evidence[0])

    if report.verdict == "mixed" and report.segments:
        worst = max(report.segments, key=lambda s: s.probability)
        preview = worst.text[:80].replace("\n", " ")
        parts.append(f'The most AI-like passage starts: "{preview}..."')
    skipped = [f for f in report.findings if not f.ran]
    if skipped:
        parts.append("Not used: " + "; ".join(f"{f.agent} ({f.skipped})" for f in skipped) + ".")
    weak = [f.agent for f in ran if f.reliability < 0.5]
    if weak:
        parts.append(
            f"Low reliability for {_join(weak)} on this text, so treat the result with care."
        )
    parts.append("A detector score is evidence, not proof of authorship.")
    return " ".join(parts)


def _lean(items: list[str]) -> str:
    return "leans" if len(items) == 1 else "lean"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]
